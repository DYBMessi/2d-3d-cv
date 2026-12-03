import argparse
from dataclasses import dataclass, replace
from functools import partial
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import gradio as gr
from PIL import Image, ImageDraw

from frontend.scene import scene_controls
from frontend.world import world_controls
from pipeline.asset_model import AssetGenerator
from pipeline.config import PROFILES, load_profile
from pipeline.depth_edges import repair_depth_edges
from pipeline.pointcloud import PREVIEW_MODES, export_preview, export_target
from pipeline.run import Pipeline, Result
from pipeline.segmentation import REGION_MODES
from pipeline.surface_cloud import write_surface_cloud
from pipeline.vlm import LocalizationError
from pipeline.voice import SAMPLE_RATE, ChineseTranscriber
from pipeline.world import build_planned_world, selected_object_plan


LOG = logging.getLogger(__name__)
FRONTEND = Path(__file__).resolve().parent / "frontend"
EXAMPLES = FRONTEND.parent / "assets/examples"
SAMPLES = (
    ("苹果与梨", "apple-and-pear.jpg", "找黄色梨左边的红苹果"),
    ("咖啡杯", "coffee-and-spoon.jpg", "请选择白盘子右上方的咖啡杯"),
    ("玻璃茶杯", "tea-cups.jpg", "选离镜头最近的玻璃茶杯"),
    ("交叠银勺", "overlapping-spoons.jpg", "请选择蛋糕右侧叠放的勺子中，勺柄向左下方伸出的那一只。"),
    ("木勺", "wooden-spoon.jpg", "请选择图片右下角、搭在粉色布上的浅木色勺子。"),
    ("前后两杯", "overlapping-cups.jpg", "选中前面靠左、杯沿有深色酱汁的那只杯子。"),
)
POINT_VIEWS = [("场景", "scene"), ("自动取景", "focus"), ("过滤远点", "trim"), ("仅目标", "target"),
               ("仅目标 · 修正边缘", "repaired_target")]
COMPLETED_VIEW = ("全表面 · 单图估计", "full_surface")


def example_input(filename: str, prompt: str):
    return str(EXAMPLES / filename), prompt


@dataclass(frozen=True, eq=False)
class CompletedCloud:
    path: Path
    count: int
    method: str


@dataclass(frozen=True, eq=False)
class Selection:
    photo: str
    initial: Result
    result: Result
    preview: str
    completed: CompletedCloud | None = None
    points: tuple[tuple[float, float, int], ...] = ()
    box_corner: tuple[float, float] | None = None


def annotation_image(selection: Selection) -> Image.Image:
    result = selection.result
    image = result.image.copy()
    image.thumbnail((980, 980))
    width, height = image.size
    mask = Image.fromarray(result.target_mask).convert("L").resize(image.size, Image.Resampling.NEAREST)
    shade = Image.new("RGB", image.size, "#ffae48")
    image.paste(Image.blend(image, shade, 0.42), mask=mask)
    draw = ImageDraw.Draw(image)
    if result.target.box:
        x0, y0, x1, y1 = result.target.box
        draw.rectangle((x0 * width, y0 * height, x1 * width, y1 * height), outline="#ffae48", width=2)
    markers = selection.points
    if selection.box_corner:
        markers = (*markers, (*selection.box_corner, 1))
    for x, y, label in markers:
        center_x, center_y = x * (width - 1), y * (height - 1)
        draw.ellipse((center_x - 4, center_y - 4, center_x + 4, center_y + 4),
                     fill="#38d487" if label else "#ec4656", outline="white")
    return image


def build_app(pipeline: Pipeline, workspace: Path, voice: ChineseTranscriber | None = None,
              asset_model: AssetGenerator | None = None) -> gr.Blocks:
    scale = "估算米制尺度" if pipeline.profile.depth_is_metric else "相对尺度"
    voice = voice or ChineseTranscriber()
    # Built-in sample icons must survive Gradio's cleanup of temporary results.
    gr.set_static_paths([EXAMPLES / filename for _, filename, _ in SAMPLES])

    def transcribe(recording: str | None, use_recording: bool):
        if not use_recording:
            return gr.skip(), "录音已取消。", None
        if not recording:
            return gr.skip(), "没有录到声音，请按住说话后松开。", None
        started = perf_counter()
        try:
            transcript, seconds = voice.transcribe(recording)
        except Exception:
            LOG.exception("Voice transcription failed")
            return gr.skip(), "转写失败，请重新录音或直接输入。", None
        LOG.info("Voice recording %.3f s transcribed in %.3f s", seconds, perf_counter() - started)
        if not transcript:
            return gr.skip(), "没有识别到语音，请重试或直接输入。", None
        return transcript, "转写完成。可在目标描述中修改，再生成点云。", None

    def describe(result: Result) -> str:
        return f"目标：{result.target.label} · {result.target_points:,} 个目标点 · {scale}"

    def predict(photo: dict | None, instruction: str | None):
        path = photo.get("path") if photo else None
        try:
            result = pipeline.run(path, instruction, workspace / uuid4().hex)
        except (ValueError, LocalizationError) as error:
            LOG.info("Request rejected", exc_info=isinstance(error, LocalizationError))
            return None, None, gr.update(value=None, label="下载目标点云"), str(error), None
        except RuntimeError:
            LOG.exception("Point cloud pipeline failed")
            return (None, None, gr.update(value=None, label="下载目标点云"),
                    "深度模型运行失败，请检查 GPU 或模型状态后重试。", None)
        LOG.info("result %s", json.dumps({
            "target": result.target.label,
            "point": result.target.point,
            "box": result.target.box,
            "scene_points": result.scene_points,
            "target_points": result.target_points,
            "region_method": result.region_method,
            **result.timing,
        }, ensure_ascii=False))
        selection = Selection(path, result, result, pipeline.profile.preview_mode)
        return (result.image, result.scene_path, gr.update(value=result.target_path, label="下载目标点云"),
                describe(result), selection)

    def mask_view(selection: Selection | None):
        return annotation_image(selection) if selection else None

    def preview_at(result: Result, mode: str, completed: CompletedCloud | None = None) -> Path:
        if mode == COMPLETED_VIEW[1] and completed is not None:
            return completed.path
        if mode == "target":
            return result.target_path
        if mode == "repaired_target":
            path = result.target_path.with_name("target-edge-repaired.ply")
            if not path.exists():
                frame = repair_depth_edges(result.depth_frame, result.target_mask)
                export_target(frame, result.target_mask, pipeline.profile.max_points, path)
            return path
        if mode == pipeline.profile.preview_mode:
            return result.scene_path
        directory = workspace / uuid4().hex
        directory.mkdir()
        path = directory / "scene.ply"
        export_preview(result.cloud, path, mode)
        return path

    def download_for(result: Result, mode: str, preview: Path):
        if mode == COMPLETED_VIEW[1]:
            return gr.update(value=preview, label="下载全表面估计 PLY")
        if mode == "repaired_target":
            return gr.update(value=preview, label="下载边缘修正版 PLY")
        return gr.update(value=result.target_path, label="下载目标点云")

    def change_preview(mode: str, selection: Selection | None):
        if not selection:
            return (gr.skip(),) * 4
        options = (*POINT_VIEWS, COMPLETED_VIEW) if selection.completed else POINT_VIEWS
        if mode not in {value for _, value in options}:
            return (gr.skip(),) * 4
        preview = preview_at(selection.result, mode, selection.completed)
        message = describe(selection.result)
        if mode == COMPLETED_VIEW[1]:
            message = describe_completion(selection)
        return preview, download_for(selection.result, mode, preview), message, replace(selection, preview=mode)

    def describe_completion(current: Selection):
        completed = current.completed
        return (f"目标：{current.result.target.label} · {completed.count:,} 点 · {completed.method} · "
                "单图估计的全表面，侧背形状和颜色由模型推定。")

    def complete_target(photo_data, current: Selection | None, progress=gr.Progress()):
        if not current or not photo_data or current.photo != photo_data.get("path"):
            return gr.skip(), gr.skip(), "请先对当前照片生成目标点云。", gr.skip()
        if current.completed is None:
            result = current.result
            output = workspace / uuid4().hex
            try:
                progress(.20, desc="估计物体侧面和背面")
                mesh, metadata = build_planned_world(pipeline, result.image, None, selected_object_plan(result),
                                                     output, selected=result, generator=asset_model)
                asset = metadata["objects"][0]
                method = asset["geometry"]
                if asset.get("crown_form"):
                    method = "树冠与树干形状拟合"
                elif method == "cup-profile":
                    handle = {"left": "左侧杯把", "right": "右侧杯把", "both": "双侧杯把"}.get(
                        asset.get("handle_side"), "未识别到杯把开孔")
                    method = f"杯口与杯身拟合 · {handle}"
                elif method == "plate-profile":
                    method = "沿可见外沿拟合浅盘" if asset.get("dish_outline") == "contour" else "圆盘盘沿拟合"
                elif method == "flat-tool":
                    method = "沿照片轮廓和开孔拟合薄工具"
                elif method == "spoon-profile":
                    method = "按勺碗凹面、勺颈和细柄拟合"
                elif method == "fruit-profile":
                    method = "按梨肩、果颈与果腹轮廓拟合" if asset.get("fruit_kind") == "pear" else "按苹果冠部与果腹轮廓拟合"
                elif method == "silhouette":
                    setup = "请安装图生 3D 模型后再尝试。" if asset_model is None else "可修正目标掩码后重试。"
                    return gr.skip(), gr.skip(), f"当前只得到可见轮廓的近似厚度。{setup}", gr.skip()
                path = output / "target-full-surface-estimate.ply"
                progress(.80, desc="在网格前后表面采样")
                count = write_surface_cloud(mesh, path, max_points=pipeline.profile.max_points // 2,
                                            object_only=True, camera_aligned=True)
                current = replace(current, completed=CompletedCloud(path, count, method))
            except (ValueError, OSError, RuntimeError) as error:
                LOG.warning("Target completion failed: %s", error)
                return gr.skip(), gr.skip(), f"全表面估计失败。{error}", gr.skip()
        return change_preview(COMPLETED_VIEW[1], current)

    def preview_options(current):
        options = (*POINT_VIEWS, COMPLETED_VIEW) if current and current.completed else POINT_VIEWS
        return gr.update(choices=list(options), value=current.preview if current else pipeline.profile.preview_mode)

    def restore(selection: Selection | None):
        if not selection:
            return (gr.skip(),) * 5
        result = selection.initial
        mode = "target" if selection.preview == COMPLETED_VIEW[1] else selection.preview
        restored = replace(selection, result=result, preview=mode, completed=None, points=(), box_corner=None)
        preview = preview_at(result, mode)
        return preview, download_for(result, mode, preview), restored, describe(result), "已恢复自动掩码。"

    def adjust(photo: dict | None, selection: Selection | None, mode: str, event: gr.SelectData):
        keep = (gr.skip(),) * 4
        if not photo or not selection or selection.photo != photo.get("path"):
            return *keep, "请先为当前照片生成点云。"
        if not isinstance(event.index, (tuple, list)) or len(event.index) != 2:
            return *keep, gr.skip()
        width, height = annotation_image(selection).size
        x, y = event.index
        if not 0 <= x < width or not 0 <= y < height:
            return *keep, gr.skip()
        point = x / max(1, width - 1), y / max(1, height - 1)
        target = selection.result.target
        if mode == "box":
            if selection.box_corner is None:
                return gr.skip(), gr.skip(), replace(selection, box_corner=point), gr.skip(), "点击目标框的另一角。"
            x0, x1 = sorted((selection.box_corner[0], point[0]))
            y0, y1 = sorted((selection.box_corner[1], point[1]))
            if x1 - x0 < 0.01 or y1 - y0 < 0.01:
                return gr.skip(), gr.skip(), replace(selection, box_corner=None), gr.skip(), "框过小，请重新选择两角。"
            target = replace(target, point=((x0 + x1) / 2, (y0 + y1) / 2), box=(x0, y0, x1, y1))
            points = ()
        else:
            points = (*selection.points, (*point, int(mode == "positive")))
        try:
            result = pipeline.refine(selection.result, target, points, workspace / uuid4().hex)
        except (ValueError, RuntimeError) as error:
            LOG.info("Mask adjustment failed: %s", error)
            return *keep, "这次修正未得到有效目标，请尝试其他位置。"
        mode = "target" if selection.preview == COMPLETED_VIEW[1] else selection.preview
        adjusted = replace(selection, result=result, preview=mode, completed=None, points=points, box_corner=None)
        preview = preview_at(result, adjusted.preview)
        return preview, download_for(result, adjusted.preview, preview), adjusted, describe(result), "已按标注更新掩码。"

    with gr.Blocks(title="单图 3D 工作台", delete_cache=(3600, 3600)) as demo:
        selection = gr.State(time_to_live=900)
        model_name = pipeline.profile.vlm_model.split("/")[-1]
        gr.HTML(f'<header class="studio-head"><div><h1>单图 <span>3D</span> 工作台</h1>'
                '<p>从照片提取可见表面，或估计包含侧面与背面的物体形状。</p></div>'
                f'<span class="studio-profile">{model_name} · {scale}</span></header>')
        with gr.Row(elem_id="studio-layout"):
            with gr.Column(scale=1, min_width=218, elem_id="source-rail"):
                gr.Markdown("## 输入照片")
                photo = gr.Image(sources=["upload"], type="filepath", label="上传照片", height=228,
                                 placeholder="拖入照片，或点击选择", elem_id="photo")
                gr.Markdown("### 试用样例")
                sample_buttons = []
                with gr.Row(elem_id="sample-strip"):
                    for label, filename, prompt in SAMPLES:
                        button = gr.Button(label, icon=str(EXAMPLES / filename), min_width=48, size="sm")
                        sample_buttons.append((button, filename, prompt))
            with gr.Tabs(elem_id="studio-modes", overflow_behavior="wrap"):
                with gr.Tab("目标点云", elem_id="target-panel", render_children=True):
                    instruction = gr.Textbox(label="目标描述", placeholder="例如：桌子左边的杯子", lines=1,
                                             max_lines=3, elem_id="instruction")
                    with gr.Row(elem_id="target-actions"):
                        submit = gr.Button("生成点云", variant="primary", elem_id="submit-cloud", min_width=120)
                        controller = (FRONTEND / "voice.js").read_text(encoding="utf-8")
                        gr.HTML(
                            '<button id="voice-hold" type="button" aria-pressed="false" '
                            'aria-describedby="voice-feedback" data-state="idle">按住说话</button>'
                            '<p id="voice-feedback" role="status" aria-live="polite">松开后转写，可编辑再提交。</p>',
                            js_on_load=f"({controller})();",
                            elem_id="voice-control",
                            css_template="""
                                #voice-hold { width: 100%; padding: .55rem; border-radius: .5rem;
                                    background: var(--button-secondary-background-fill); touch-action: none; }
                                #voice-hold[data-state=recording] { outline: 2px solid var(--color-accent); }
                                #voice-feedback { margin: .3rem 0 0; font-size: .8rem; }
                            """,
                        )
                    microphone = gr.Audio(
                        sources=["microphone"], type="filepath", visible="hidden", elem_id="voice-audio",
                        waveform_options=gr.WaveformOptions(sample_rate=SAMPLE_RATE),
                    )
                    use_recording = gr.Checkbox(visible=False)
                    voice_feedback = gr.Textbox(visible=False)
                    cloud = gr.Model3D(
                        label="3D 点云 · 拖动旋转", display_mode="point_cloud", clear_color=(0.07, 0.09, 0.13, 1),
                        camera_position=(90, 90, None), height=330, interactive=False, elem_id="scene-cloud",
                    )
                    with gr.Row():
                        status = gr.Textbox(label="处理结果", interactive=False, elem_id="result-status", scale=3,
                                            placeholder="生成后显示识别目标和点数")
                        target = gr.DownloadButton("下载目标点云", elem_id="target-download", scale=1, min_width=140)
                    preview_mode = gr.Radio(
                        choices=POINT_VIEWS,
                        value=pipeline.profile.preview_mode, label="预览方式", elem_id="preview-mode",
                    )
                    with gr.Row():
                        complete = gr.Button("补全物体点云", elem_id="complete-target", min_width=130)
                        front = gr.Button("正面", size="sm", min_width=52, elem_id="cloud-front")
                        side = gr.Button("侧面", size="sm", min_width=52, elem_id="cloud-side")
                        back = gr.Button("背面", size="sm", min_width=52, elem_id="cloud-back")
                    if pipeline.masker is not None:
                        with gr.Accordion("修正目标区域", open=False, elem_id="mask-editor"):
                            action = gr.Radio(
                                choices=[("添加目标点", "positive"), ("排除背景点", "negative"), ("重画目标框", "box")],
                                value="positive", label="在标注图上点击", elem_id="mask-action",
                            )
                            annotation = gr.Image(
                                label="目标掩码", interactive=False, height=330, elem_id="annotation",
                            )
                            reset_mask = gr.Button("恢复自动掩码")
                            mask_status = gr.Textbox(label="修正结果", interactive=False, elem_id="mask-status")
                        selection.change(mask_view, selection, annotation, api_visibility="private", show_progress="hidden")
                        annotation.select(
                            adjust, [photo, selection, action], [cloud, target, selection, status, mask_status],
                            preprocess=False, concurrency_id="vision", api_visibility="private",
                        )
                        reset_mask.click(
                            restore, selection, [cloud, target, selection, status, mask_status],
                            concurrency_id="vision", api_visibility="private",
                        )
                    with gr.Accordion("查看生成时的原图", open=False):
                        original = gr.Image(label="原图", interactive=False, height=300, elem_id="original")
                layers, layer_outputs, clear_layers = scene_controls(pipeline, workspace, photo, selection)
                world_outputs = world_controls(pipeline, workspace, photo, selection, asset_model)
        for button, filename, prompt in sample_buttons:
            button.click(partial(example_input, filename, prompt), outputs=[photo, instruction],
                         api_visibility="private", show_progress="hidden")
        preview_mode.input(
            change_preview, [preview_mode, selection], [cloud, target, status, selection],
            concurrency_id="vision", api_visibility="private",
        )
        complete.click(complete_target, [photo, selection], [cloud, target, status, selection],
                       preprocess=False, concurrency_id="vision", api_visibility="private")
        selection.change(preview_options, selection, preview_mode, api_visibility="private", show_progress="hidden")
        for button, angle in ((front, 90), (side, 0), (back, 270)):
            button.click(partial(gr.update, camera_position=(angle, 90, None)), outputs=cloud, queue=False,
                         api_visibility="private", show_progress="hidden")
        mask_outputs = [mask_status] if pipeline.masker is not None else []

        def clear_photo_results(current_layers):
            return (None, None, gr.update(value=None, label="下载目标点云"), None, None, *clear_layers(current_layers),
                    None, None, "", "", None, None, None, None, None, "", *[None for _ in mask_outputs])

        photo.change(clear_photo_results, layers,
                     [original, cloud, target, status, selection, *layer_outputs, *world_outputs, *mask_outputs],
                     concurrency_id="vision", api_visibility="private", show_progress="hidden")
        gr.on(
            [submit.click, instruction.submit], predict, [photo, instruction], [original, cloud, target, status, selection],
            # Gradio still validates the uploaded file path. The pipeline owns image decoding and errors.
            api_name="generate", concurrency_limit=1, concurrency_id="vision", preprocess=False,
        )
        microphone.stop_recording(
            transcribe, [microphone, use_recording], [instruction, voice_feedback, microphone],
            js="(clip) => [clip, document.querySelector('#voice-hold')?.dataset.state === 'transcribing']",
            show_progress="hidden", concurrency_limit=1, api_visibility="private",
        ).then(
            None, voice_feedback, None, queue=False, api_visibility="private",
            js="(message) => { document.dispatchEvent(new CustomEvent('voice-transcription-finished', {detail: message})); return []; }",
        )
    return demo.queue()


def main() -> None:
    parser = argparse.ArgumentParser(description="在浏览器中从单张照片提取 3D 目标")
    parser.add_argument("--profile", choices=PROFILES, default="lab96")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--depth-resolution", type=int)
    parser.add_argument("--depth-memory-gib", type=float, help="Cap the PyTorch allocator for a memory-budget test.")
    parser.add_argument("--region", choices=REGION_MODES, help="Override the profile's target region method.")
    parser.add_argument("--preview", choices=PREVIEW_MODES, help="Choose the starting point-cloud view.")
    parser.add_argument("--asset-device", help="Enable the optional image-to-3D model on this CUDA device.")
    parser.add_argument("--asset-resolution", type=int, default=96, choices=(64, 80, 96, 128, 160, 192),
                        help="Resolution of the density grid used to extract an asset mesh.")
    parser.add_argument("--context-depth-ratio", type=float,
                        help="Limit background depth relative to the target. Set 0 to show all background.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    profile = load_profile(args.profile)
    if args.preview is not None:
        profile = replace(profile, preview_mode=args.preview)
    ratio = profile.context_depth_ratio if args.context_depth_ratio is None else args.context_depth_ratio
    if ratio and not 1 <= ratio < float("inf"):
        parser.error("--context-depth-ratio must be 0 or a finite number at least 1")
    if args.depth_resolution is not None:
        if args.depth_resolution < 28:
            parser.error("--depth-resolution must be at least 28.")
        profile = replace(profile, depth_resolution=args.depth_resolution)
    if args.depth_memory_gib is not None:
        import torch

        total = torch.cuda.get_device_properties(0).total_memory
        fraction = args.depth_memory_gib * 1024**3 / total
        if not 0 < fraction <= 1:
            parser.error("--depth-memory-gib must be positive and fit the selected GPU.")
        torch.cuda.set_per_process_memory_fraction(fraction, device=0)
    pipeline = Pipeline(profile, region_mode=args.region or profile.region_mode, context_depth_ratio=ratio or None)
    asset_model = AssetGenerator(args.asset_device, args.asset_resolution) if args.asset_device else None
    if asset_model is not None and not asset_model.available:
        parser.error("--asset-device requires bash scripts/setup_asset_model.sh.")
    pipeline.load()
    voice = ChineseTranscriber()
    started = perf_counter()
    try:
        voice.warmup()
        LOG.info("CPU INT8 voice model loaded and warmed in %.3f s", perf_counter() - started)
    except Exception:
        LOG.exception("Voice warmup failed. Text input is available, and voice can retry on demand.")
    with TemporaryDirectory(prefix="visual-demo-") as workspace:
        demo = build_app(pipeline, Path(workspace), voice, asset_model)
        demo.launch(server_name=args.host, server_port=args.port, share=False, max_file_size="64mb",
                    css_paths=FRONTEND / "studio.css", footer_links=[],
                    theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate",
                                         font=["Inter", "Noto Sans CJK SC", "system-ui", "sans-serif"]).set(
                                             body_text_color_subdued="#4e6266",
                                             block_label_text_color="#164f4a",
                                             input_placeholder_color="#52656b",
                                             button_primary_background_fill="#11645d",
                                             button_primary_background_fill_hover="#0b504a",
                                             button_primary_text_color="white",
                                         ))


if __name__ == "__main__":
    main()
