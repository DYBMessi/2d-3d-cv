"""Plan, assemble, reopen, and navigate a scene mesh."""
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
from struct import unpack
from time import perf_counter
from uuid import uuid4

import gradio as gr
from PIL import Image

from pipeline.asset_model import AssetGenerator, NAME as ASSET_MODEL_NAME
from pipeline.run import Pipeline, read_image
from pipeline.scene_detail import refine_local_scene
from pipeline.scene_instances import associate_tools
from pipeline.scene_plan import Assumption, PlanningError, SCENE_TYPES, ScenePlan, plan_local_scene, read_scene_plan, request_scene_plan
from pipeline.surface_cloud import write_surface_cloud
from pipeline.world import build_planned_world, selected_object_plan


LOG = logging.getLogger(__name__)
MULTIVIEW_MESH_LABELS = {
    "multiview-tsdf": ("多视角 TSDF", "连续表面由多视角可见深度融合。"),
    "multiview-depth-grid": ("多视角深度网格", "三角面沿深度边界生成，并用重叠视角核对。"),
    "multiview-tsdf-patches": ("多视角补片网格", "用重叠照片共同支持的三角形补充局部表面。"),
    "multiview-rgbd": ("多视角 RGB-D", "表面来自已配准的实测深度与相机位姿。"),
}


@dataclass(frozen=True)
class ReviewedPlan:
    inputs: tuple[str, str, str, str | None, str]
    plan: ScenePlan
    source: str
    outlines: dict


def plan_inputs(photo, supplement, kind, saved_plan, planner):
    saved = saved_plan.get("path") if isinstance(saved_plan, dict) else saved_plan
    return photo, (supplement or "").strip(), kind, saved, planner


def _mesh_metadata(path: Path) -> dict:
    with path.open("rb") as file:
        header = file.read(20)
        if len(header) != 20:
            raise ValueError("GLB 文件头不完整。")
        magic, version, length, json_length, chunk_type = unpack("<4sIIII", header)
        if magic != b"glTF" or version != 2 or length != path.stat().st_size or chunk_type != 0x4E4F534A:
            raise ValueError("请输入有效的 glTF 2 GLB 文件。")
        if json_length > 2 * 1024**2:
            raise ValueError("GLB 的场景描述过大。")
        data = json.loads(file.read(json_length))
    scenes = data.get("scenes", [])
    index = data.get("scene", 0)
    if not isinstance(index, int) or not 0 <= index < len(scenes):
        raise ValueError("GLB 缺少可浏览的场景。")
    world = scenes[index].get("extras", {}).get("world", {})
    if not isinstance(world, dict) or "camera" not in world:
        raise ValueError("请导入本项目导出的场景 GLB。")
    return world


def world_controls(pipeline: Pipeline, workspace: Path, photo: gr.Image, selection: gr.State,
                   asset_model: AssetGenerator | None = None):
    bundle = Path(__file__).resolve().parents[1] / ".cache/world-web/viewer.js"
    script = bundle.read_text(encoding="utf-8") if bundle.exists() else None
    online_available = bool(os.environ.get("DEEPSEEK_API_KEY"))

    def prepare_plan(image, supplement, kind, saved_plan, planner, progress):
        saved = saved_plan.get("path") if isinstance(saved_plan, dict) else saved_plan
        if saved:
            progress(.15, desc="读取场景规划")
            plan = read_scene_plan(Path(saved))
            if kind != "auto" and plan.scene_type != kind:
                raise PlanningError("导入的 JSON 类型与手动选择不一致。")
            return plan, "导入规划"
        if planner == "deepseek" and online_available:
            progress(.15, desc="等待 DeepSeek 分析照片")
            return request_scene_plan(image, supplement or "", kind), "DeepSeek 规划"
        progress(.15, desc="本地模型正在分析照片")
        plan = plan_local_scene(image, pipeline.profile, supplement or "", kind)
        if planner == "local_detail" and plan.objects:
            progress(.40, desc="本地模型正在复核物体局部和外观")
            try:
                return refine_local_scene(image, pipeline.profile, plan, supplement or ""), "本地细化规划"
            except PlanningError as error:
                plan.assumptions.append(Assumption(target_id=None, reason=f"{error} 已保留初步规划。"))
        return plan, "本地规划"

    def save_plan(plan, source, output):
        path = output / "scene-plan.json"
        path.write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")
        summary = f"{source} · {SCENE_TYPES[plan.scene_type]}\n{plan.description}"
        if plan.assumptions:
            summary += "\n\n补全与待确认项\n" + "\n".join(item.reason for item in plan.assumptions)
        return path, summary

    def review_tools(image, plan, source):
        if source == "导入规划" or plan.scene_type == "uncertain":
            return plan, {}
        from pipeline.instance_detector import detect
        return associate_tools(plan, detect(image, masker=pipeline.masker), allow_add=True)

    def analyze(item, supplement, kind, saved_plan, planner, progress=gr.Progress()):
        path = item.get("path") if isinstance(item, dict) else item
        if not path:
            return "请先上传一张照片。", "", None, None
        try:
            start = perf_counter()
            image, _ = read_image(path)
            plan, source = prepare_plan(image, supplement, kind, saved_plan, planner, progress)
            plan, outlines = review_tools(image, plan, source)
            output = workspace / uuid4().hex
            output.mkdir()
            plan_file, summary = save_plan(plan, source, output)
            review = ReviewedPlan(plan_inputs(path, supplement, kind, saved_plan, planner), plan, source, outlines)
            return f"分析完成 · {source} · {perf_counter()-start:.2f} 秒", summary, str(plan_file), review
        except (ValueError, OSError, PlanningError) as error:
            return f"照片分析失败。{error}", "", None, None

    def generate(item, supplement, kind, saved_plan, planner, mesh_mode, reviewed, progress=gr.Progress(), *, selected=None):
        path = item.get("path") if isinstance(item, dict) else item
        if not path:
            return None, None, "请先上传一张照片。", "", None, None
        plan_file = None
        summary = ""
        try:
            start = perf_counter()
            image, focal = (selected.image, None) if selected is not None else read_image(path)
            if selected is not None:
                source = "已选目标"
                plan = selected_object_plan(selected)
                outlines = {}
            elif reviewed and reviewed.inputs == plan_inputs(path, supplement, kind, saved_plan, planner):
                plan = reviewed.plan
                source = f"{reviewed.source}（复用已分析规划）"
                outlines = reviewed.outlines
            else:
                plan, source = prepare_plan(image, supplement, kind, saved_plan, planner, progress)
                plan, outlines = review_tools(image, plan, source)
            planned = perf_counter()
            output = workspace / uuid4().hex
            output.mkdir()
            plan_file, summary = save_plan(plan, source, output)
            generator = asset_model if mesh_mode == "learned" else None
            if generator is not None:
                progress(.60, desc=f"{ASSET_MODEL_NAME} 正在根据照片生成物体网格")
            else:
                progress(.60, desc="校准布局并组装三角网格")
            glb, metadata = build_planned_world(pipeline, image, focal, plan, output, selected=selected,
                                                generator=generator, instance_outlines=outlines)
            now = perf_counter()
            count = len(metadata["objects"])
            if metadata["warnings"]:
                summary += "\n\n几何检查\n" + "\n".join(metadata["warnings"])
            LOG.info("World layout ready: source=%s, type=%s, plan_s=%.3f, build_s=%.3f, faces=%s",
                     source, plan.scene_type, planned-start, now-planned, metadata["mesh_faces"])
            learned = any(item["geometry"] == ASSET_MODEL_NAME for item in metadata["objects"])
            model_name = f" · {ASSET_MODEL_NAME}" if learned else ""
            status = f"生成完成 · {source}{model_name} · {count} 个物体 · {now-start:.2f} 秒 · 相对尺度"
            reference = image.copy() if script else None
            if reference is not None:
                reference.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            return str(glb), str(glb), status, summary, str(plan_file), reference
        except (ValueError, OSError, PlanningError) as error:
            LOG.warning("World generation failed: %s", error)
            return None, None, f"场景生成失败。{error}", summary, str(plan_file) if plan_file else None, None
        except RuntimeError:
            LOG.exception("World model inference failed")
            return None, None, "场景构建失败，请重试或检查本地深度服务。", summary, str(plan_file) if plan_file else None, None

    def generate_target(item, current, mesh_mode, progress=gr.Progress()):
        path = item.get("path") if isinstance(item, dict) else item
        if current is None or current.photo != path:
            return None, None, "请先在「目标点云」中提取当前照片的目标。", "", None, None
        return generate(item, "", "object", None, "local", mesh_mode, None, progress, selected=current.result)

    def reopen(filename: str | None):
        if not filename:
            return None, None, "请选择场景 GLB。", "", None, None
        try:
            path = Path(filename)
            metadata = _mesh_metadata(path)
            multiview = MULTIVIEW_MESH_LABELS.get(str(metadata.get("engine", "")))
            if multiview:
                label, description = multiview
                layers = f"{label} · {metadata.get('mesh_faces', 0):,} 个三角面"
                return str(path), str(path), f"已打开 · {layers}", description, None, None
            description = metadata.get("scene_plan", {}).get("description", "")
            return str(path), str(path), f"已打开 · {metadata.get('mesh_faces', 0):,} 个三角面", description, None, None
        except (ValueError, OSError, KeyError, TypeError, AttributeError) as error:
            return None, None, f"场景导入失败。{error}", "", None, None

    def sample_scene(filename: str | None, scope: str):
        if not filename:
            return None, None, "请先生成或打开场景 GLB。"
        try:
            source = Path(filename)
            metadata = _mesh_metadata(source)
            multiview = str(metadata.get("engine", "")) in MULTIVIEW_MESH_LABELS
            object_only = scope == "objects"
            if multiview and object_only:
                return None, None, "多视角网格按整场景融合。请选择「物体与环境」采样。"
            directory = workspace / uuid4().hex
            directory.mkdir()
            name = ("multiview-surfaces.ply" if multiview else
                    "object-surfaces-estimate.ply" if object_only else "scene-surfaces-estimate.ply")
            output = directory / name
            count = write_surface_cloud(source, output, max_points=pipeline.profile.max_points,
                                        object_only=object_only)
            group = "物体" if object_only else "物体与环境"
            origin = "多视角融合" if multiview else "侧后形状沿用单图估计"
            return output, output, f"{group} · {count:,} 个网格表面采样点 · {origin}。"
        except (ValueError, OSError) as error:
            LOG.info("Scene surface sampling failed: %s", error)
            return None, None, f"采样失败。{error}"

    with gr.Tab("单图生成 3D 场景", elem_id="world-panel", render_children=True):
        reviewed = gr.State(time_to_live=900)
        with gr.Row():
            with gr.Column(scale=1, min_width=210):
                if online_available:
                    gr.Markdown("选择 DeepSeek 时会发送照片和补充说明。导入 JSON 时使用该文件中的规划。")
                else:
                    gr.Markdown("生成独立物体网格，可漫游并导出 GLB。")
                planners = [("本地快速", "local"), ("本地细化", "local_detail")]
                if online_available:
                    planners.append(("DeepSeek 规划", "deepseek"))
                planner = gr.Radio(planners, value="local", label="规划方式", elem_id="world-planner")
                mesh_mode = gr.Radio([("快速轮廓与布局", "preview"), (f"照片生成资产 · {ASSET_MODEL_NAME}", "learned")],
                                     value="learned" if asset_model is not None else "preview", label="物体网格",
                                     visible=asset_model is not None, elem_id="world-mesh-mode")
                supplement = gr.Textbox(label="已知的画外信息（可选）", lines=2, elem_id="world-supplement",
                                       placeholder="例如床头靠左墙，或杯子右侧有把手")
                analyze_photo = gr.Button("仅分析照片，生成提示词", elem_id="world-analyze")
                create = gr.Button("从照片生成整场景", variant="primary", elem_id="world-create")
                target_only = gr.Button("仅生成已选目标", elem_id="world-target")
                status = gr.Textbox(label="生成结果", interactive=False, elem_id="world-status")
                with gr.Accordion("场景类型与文件导入", open=False, elem_id="world-import"):
                    kind = gr.Dropdown([("自动识别", "auto"), *((label, key) for key, label in SCENE_TYPES.items())],
                                       value="auto", label="场景类型", elem_id="world-kind", filterable=False)
                    saved_plan = gr.File(label="导入本张照片的规划 JSON（可选）", file_types=[".json"], elem_id="world-plan-input")
                    upload = gr.File(label="重开场景 GLB", file_types=[".glb"], elem_id="world-file")
                    load = gr.Button("打开 GLB", elem_id="world-load")
                download = gr.DownloadButton("下载 3D 场景 GLB", elem_id="world-download")
                export_plan = gr.DownloadButton("下载场景规划 JSON", elem_id="world-plan-output")
            with gr.Column(scale=3, min_width=275):
                reference = gr.Image(visible="hidden", format="webp")
                if script:
                    file = gr.File(visible="hidden")
                    gr.HTML(
                        """
                        <div data-world-view></div>
                        <div class="world-camera-buttons">
                            <button type="button" data-world-camera="source">原视角</button>
                            <button type="button" data-world-camera="left">左移</button>
                            <button type="button" data-world-camera="right">右移</button>
                            <button type="button" data-world-camera="front">前进</button>
                            <button type="button" data-world-camera="back">后退</button>
                            <button type="button" data-world-camera="flank">侧后方</button>
                        </div>
                        <label data-world-object-picker hidden>查看物体
                            <select aria-label="查看物体" data-world-object></select>
                        </label>
                        <button type="button" data-world-camera="detail" hidden>放大物体</button>
                        <figure data-world-reference hidden>
                            <figcaption>原照局部</figcaption><canvas></canvas>
                        </figure>
                        <p data-world-message role="status">上传照片生成场景，或打开已有场景。</p>
                        """,
                        elem_id="world-canvas",
                        js_on_load=f"(() => {{ {script}\nVisualDemoWorld.mount(element); }})()",
                        css_template="""
                            [data-world-view] {
                                aspect-ratio: 1.55; min-height: 210px; max-height: 560px;
                                overflow: hidden; background: #202834; border-radius: .55rem;
                            }
                            [data-world-view] canvas { display: block; width: 100%; height: 100%; touch-action: none; }
                            .world-camera-buttons { display: flex; gap: .4rem; flex-wrap: wrap; margin-top: .45rem; }
                            .world-camera-buttons button { border: 1px solid var(--border-color-primary);
                                border-radius: .4rem; padding: .35rem .65rem; }
                            [data-world-camera=detail] { margin-inline-start: .35rem; border: 1px solid var(--border-color-primary);
                                border-radius: .4rem; padding: .3rem .55rem; }
                            [data-world-reference] { margin: .45rem 0 0; }
                            [data-world-reference] figcaption { font-size: .85rem; }
                            [data-world-reference] canvas { max-width: 100%; border-radius: .35rem; }
                            [data-world-object-picker] { margin-top: .45rem; }
                            [data-world-object] { border: 1px solid var(--border-color-primary);
                                border-radius: .4rem; padding: .3rem .55rem; }
                            [data-world-message] { margin: .4rem 0 0; }
                        """,
                    )
                else:
                    gr.Markdown("运行 `bash scripts/setup_world_viewer.sh` 可启用步行查看器。")
                    file = gr.Model3D(label="场景网格", display_mode="solid", interactive=False, height=430)
                description = gr.Textbox(label="场景规划与生成提示词", interactive=False, lines=6,
                                         buttons=["copy"], elem_id="world-description")
                with gr.Accordion("场景表面点云", open=False):
                    surface_scope = gr.Radio([("仅物体", "objects"), ("物体与环境", "scene")],
                                             value="objects", label="采样范围")
                    sample = gr.Button("从当前网格采样点云", elem_id="sample-world")
                    surface_view = gr.Model3D(label="估计表面点云", display_mode="point_cloud",
                                              clear_color=(.07, .09, .13, 1), camera_position=(90, 72, None),
                                              height=320, interactive=False, elem_id="world-surface-view")
                    surface_download = gr.DownloadButton("下载场景表面 PLY", elem_id="world-surface-download")
                    surface_status = gr.Textbox(label="采样结果", interactive=False, elem_id="world-surface-status")
    outputs = [file, download, status, description, export_plan, reference]
    surface_outputs = [surface_view, surface_download, surface_status]
    sample.click(sample_scene, [file, surface_scope], surface_outputs, concurrency_id="vision",
                 api_visibility="private")
    gr.on([file.change, surface_scope.input], lambda: (None, None, ""), outputs=surface_outputs,
          concurrency_id="vision", api_visibility="private", show_progress="hidden")
    pending_js = """(...inputs) => {
            const message = document.querySelector('#world-canvas [data-world-message]');
            if (message) message.textContent = '已提交，正在准备生成场景…';
            return inputs;
        }""" if script else None
    generate_event = create.click(
        generate, [photo, supplement, kind, saved_plan, planner, mesh_mode, reviewed], outputs, preprocess=False,
        concurrency_id="vision", api_visibility="private", js=pending_js,
    )
    analyze_photo.click(analyze, [photo, supplement, kind, saved_plan, planner], [status, description, export_plan, reviewed],
                        preprocess=False, concurrency_id="vision", api_visibility="private")
    target_event = target_only.click(generate_target, [photo, selection, mesh_mode], outputs, preprocess=False,
                                     concurrency_id="vision", api_visibility="private", js=pending_js)
    open_event = load.click(reopen, upload, outputs, concurrency_id="vision", api_visibility="private")
    # Clear photo-specific settings immediately, even while a GPU job is queued.
    photo.change(None, photo, [saved_plan, supplement, kind], queue=False, api_visibility="private",
                 js="""(image) => {
                     const input = document.querySelector('#photo');
                     const path = image?.path || '';
                     const previous = input.dataset.plannedPhoto;
                     input.dataset.plannedPhoto = path;
                     window.dispatchEvent(new CustomEvent('visual-demo-world', {detail: {asset: null, status: ''}}));
                     const keep = {__type__: 'update'};
                     return previous && previous !== path ? [null, '', 'auto'] : [keep, keep, keep];
                 }""")
    if script:
        # An older in-flight job can finish after the user has replaced its photo.
        # The queued workspace reset clears the file again after that job exits.
        file.change(None, [file, status], None, queue=False, api_visibility="private",
                    js="""(asset, status) => {
                        if (!asset) window.dispatchEvent(new CustomEvent('visual-demo-world',
                            {detail: {asset: null, status}}));
                        return [];
                    }""")
        for event in (generate_event, target_event, open_event):
            event.success(
                None, [file, status, reference], None, queue=False, api_visibility="private",
                js="""(asset, status, reference) => {
                    window.dispatchEvent(new CustomEvent("visual-demo-world", {detail: {asset, status, reference}}));
                    return [];
                }""",
            )
    return [*outputs, reviewed, *surface_outputs]
