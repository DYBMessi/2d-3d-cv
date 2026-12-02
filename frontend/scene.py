"""Gradio controls for browsing and exporting point-cloud scenes."""
from dataclasses import dataclass
import logging
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import gradio as gr
import numpy as np

from pipeline.pointcloud import write_ply
from pipeline.run import Pipeline
from pipeline.scene import VIEW_POINTS, Scene, clean_scene, combine, read_scene, write_scene_bundle
from pipeline.scene_views import SLICE_AXES, SLICE_BANDS, VIEWS, orthographic_views, point_section
from pipeline.vlm import LocalizationError


LOG = logging.getLogger(__name__)
DETAIL_POINTS = 300_000


@dataclass(frozen=True, eq=False)
class SceneView:
    raw: Scene
    clean: Scene


def scene_controls(pipeline: Pipeline, workspace: Path, photo: gr.Image, selection: gr.State):
    def preview(scene: Scene, layers: list[int], axis: str = "depth", band: int = 0, limit: int = VIEW_POINTS):
        layers = [index for index in layers if len(scene.layers[index].xyz)]
        if not layers:
            return None, 0, [None]*len(VIEWS), "所有图层均已隐藏。"
        xyz, color = combine(scene, layers)
        bounds = np.stack((xyz.min(axis=0), xyz.max(axis=0)))
        xyz, color, interval = point_section(xyz, color, axis or "depth", band or 0)
        points = len(xyz)
        if points > limit:
            keep = np.linspace(0, points-1, limit, dtype=int)
            xyz, color = xyz[keep], color[keep]
        path = None
        if points:
            path = workspace / f"scene-preview-{uuid4().hex}.ply"
            write_ply(path, xyz, color)
        detail = f"当前显示 {len(xyz):,} 点。"
        if interval:
            units = "米" if scene.units != "relative" else "相对单位"
            detail += f"切片 {band}/{SLICE_BANDS}，坐标 {interval[0]:.3g} → {interval[1]:.3g}（{units}），共 {points:,} 点。"
        return path, len(xyz), orthographic_views(xyz, color, bounds), detail

    def present(raw: Scene, started: float) -> tuple:
        clean = clean_scene(raw)
        directory = workspace / uuid4().hex
        directory.mkdir()
        bundle = write_scene_bundle(raw, directory)
        full = directory / "scene_clean.ply"
        write_ply(full, *combine(clean))
        active = list(range(len(clean.layers)))
        view, visible, projections, _ = preview(clean, active)
        names = [(f"{layer.name}（{index+1}）", index) for index, layer in enumerate(raw.layers)]
        lengths = [(layer.name, len(layer.xyz), len(filtered.xyz))
                   for layer, filtered in zip(raw.layers, clean.layers, strict=True)]
        LOG.info("Scene ready in %.3f s, layers (raw, clean): %s", perf_counter() - started, lengths)
        summary = "相对尺度" if raw.units == "relative" else (
            "米（单目估算）" if raw.scale_source == "monocular-estimate" else "显示单位：米"
        )
        counts = "，".join(f"{name} {before:,} → {after:,}" for name, before, after in lengths)
        return (SceneView(raw, clean), gr.update(choices=names, value=active),
                gr.update(choices=names, value=None), "clean", view,
                f"{summary}，当前显示 {visible:,} 点。各层原始 → 清理：{counts}。", full, bundle,
                "depth", 0, VIEW_POINTS, *projections)

    def error_message(error: Exception) -> tuple:
        LOG.info("Scene request error: %s", error)
        return (*[gr.skip() for _ in range(5)], str(error), *[gr.skip() for _ in range(5+len(VIEWS))])

    def from_photo(item, lines, previous) -> tuple:
        started = perf_counter()
        path = item.get("path") if isinstance(item, dict) else item
        previous = previous.result if previous and previous.photo == path else None
        instructions = [line.strip() for line in (lines or "").splitlines() if line.strip()]
        try:
            return present(pipeline.build_scene(path, instructions, previous), started)
        except (ValueError, LocalizationError) as error:
            return error_message(error)
        except RuntimeError:
            LOG.exception("Photo scene inference failed")
            return error_message(RuntimeError("场景生成失败，请检查模型服务后重试。"))

    def from_file(filename: str | None) -> tuple:
        try:
            if not filename:
                raise ValueError("请先选择 PLY 或场景 ZIP 文件。")
            started = perf_counter()
            return present(read_scene(Path(filename)), started)
        except (ValueError, OSError) as error:
            return error_message(error)

    def switch(current: SceneView | None, active: list[int], solo: int | None, rendition: str,
               axis: str, band: int, density: int) -> tuple:
        if current is None:
            return gr.skip(), "请先生成或导入场景。", *[gr.skip() for _ in VIEWS]
        scene = current.raw if rendition == "raw" else current.clean
        solo = solo if solo is not None and 0 <= solo < len(scene.layers) else None
        layers = [index for index in active if 0 <= index < len(scene.layers)]
        if solo is not None:
            layers = [solo]
        limit = DETAIL_POINTS if density == DETAIL_POINTS else VIEW_POINTS
        view, _, projections, detail = preview(scene, layers, axis, band, limit)
        if solo is not None:
            detail = f"聚焦「{scene.layers[solo].name}」。" + detail
        return view, detail, *projections

    def reset(current, active, rendition, axis, density) -> tuple:
        return None, 0, *switch(current, active, None, rendition, axis, 0, density)

    with gr.Tab("点云分层预览", elem_id="cloud-workspace", render_children=True):
        current = gr.State(time_to_live=900)
        with gr.Row():
            with gr.Column(scale=1, min_width=210):
                prompts = gr.Textbox(
                    label="场景中的其他物体", lines=3, elem_id="scene-instructions",
                    placeholder="每行一条描述，已提取的目标会自动加入",
                )
                create = gr.Button("从当前照片建场景", variant="primary", elem_id="build-point-scene")
                upload = gr.File(label="PLY 或场景 ZIP", file_types=[".ply", ".zip"], elem_id="scene-input")
                load = gr.Button("导入场景", elem_id="import-point-scene")
                with gr.Row():
                    download = gr.DownloadButton("下载清理版 PLY", elem_id="save-scene-ply")
                    package = gr.DownloadButton("下载场景包", elem_id="save-scene-zip")
            with gr.Column(scale=2, min_width=275):
                with gr.Tab("旋转点云", render_children=True):
                    viewer = gr.Model3D(label="场景预览", display_mode="point_cloud", height=410,
                                        clear_color=(0.07, 0.09, 0.13, 1), camera_position=(90, 90, None),
                                        interactive=False, elem_id="point-scene-view")
                with gr.Tab("六向正交视图", render_children=True):
                    gr.Markdown("六个方向观察同一份点云。原照遮挡处没有采样。")
                    projections = []
                    for start in (0, 3):
                        with gr.Row():
                            for index, (label, _) in enumerate(VIEWS[start:start+3], start):
                                projections.append(gr.Image(label=label, height=190, min_width=120,
                                                            interactive=False, elem_id=f"point-ortho-{index}"))
                with gr.Row():
                    layers = gr.CheckboxGroup(label="显示图层", elem_id="point-scene-layers")
                    focus = gr.Dropdown(label="聚焦图层", elem_id="point-scene-focus", filterable=False)
                with gr.Row():
                    axis = gr.Dropdown(SLICE_AXES, value="depth", label="切片轴", filterable=False,
                                       elem_id="point-slice-axis")
                    band = gr.Dropdown([("全部", 0), *((f"{i}/{SLICE_BANDS}", i) for i in range(1, SLICE_BANDS+1))],
                                       value=0, label="切片", filterable=False, elem_id="point-slice-band")
                with gr.Row():
                    rendition = gr.Radio([("清理版", "clean"), ("原始点云", "raw")],
                                         value="clean", label="预览", elem_id="point-scene-rendition")
                    density = gr.Radio([("12 万", VIEW_POINTS), ("30 万", DETAIL_POINTS)], value=VIEW_POINTS,
                                       label="预览点数上限", elem_id="point-scene-density")
                    restore = gr.Button("恢复场景视角", elem_id="point-scene-reset")
                feedback = gr.Textbox(label="场景结果", interactive=False, elem_id="point-scene-status")
    outputs = [current, layers, focus, rendition, viewer, feedback, download, package, axis, band, density, *projections]
    create.click(from_photo, [photo, prompts, selection], outputs, preprocess=False,
                 concurrency_id="vision", api_visibility="private")
    load.click(from_file, upload, outputs, concurrency_id="vision", api_visibility="private")
    view_outputs = [viewer, feedback, *projections]
    gr.on([layers.input, focus.input, rendition.input, axis.input, band.input, density.input], switch,
          [current, layers, focus, rendition, axis, band, density], view_outputs, concurrency_id="vision",
          api_visibility="private", trigger_mode="always_last")
    restore.click(reset, [current, layers, rendition, axis, density], [focus, band, *view_outputs],
                  concurrency_id="vision", api_visibility="private")

    def clear_scene(current_scene):
        return (None, gr.update(choices=[], value=[]), gr.update(choices=[], value=None), "clean",
                None, "", None, None, "depth", 0, VIEW_POINTS, *[None for _ in VIEWS], "" if current_scene else gr.skip())

    return current, [*outputs, prompts], clear_scene
