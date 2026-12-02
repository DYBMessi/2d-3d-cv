"""Replay the published photo-upload benchmark on a running app with Playwright Chromium."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import requests
import trimesh
from PIL import Image, ImageDraw
from playwright.sync_api import Error as BrowserError
from playwright.sync_api import expect, sync_playwright
from scipy.spatial import ConvexHull

from eval.mesh_projection import triangle_depth
from pipeline.surface_cloud import write_surface_cloud
from pipeline.world_occlusion import _ray_depths


def cached_download(url, path, digest):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        response = requests.get(url, timeout=90)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {path.name}")
        path.write_bytes(response.content)
    return path


def upload(page, url, path):
    page.goto(url, wait_until="domcontentloaded", timeout=30000)
    page.locator("#photo input[type=file]").set_input_files(str(path.resolve()))
    expect(page.locator("#photo img").first).to_be_visible(timeout=20000)


def download(page, label, path):
    with page.expect_download(timeout=20000) as item:
        page.get_by_text(label, exact=True).click()
    item.value.save_as(path)


def run_browser(browser, case, photo, url, directory, workflow):
    page = browser.new_page(accept_downloads=True)
    try:
        upload(page, url, photo)
        if workflow == "target":
            page.locator("#instruction textarea").fill(case["prompt"])
            page.locator("#submit-cloud").click()
            page.wait_for_function(
                "document.querySelector('#result-status textarea')?.value.trim()", timeout=90000
            )
            status = page.locator("#result-status textarea").input_value()
            if not status.startswith("目标："):
                raise ValueError(status)
            page.locator("#complete-target").click()
            expect(page.get_by_text("下载全表面估计 PLY", exact=True)).to_be_visible(timeout=90000)
            download(page, "下载全表面估计 PLY", directory / "target.ply")
        page.get_by_role("tab", name="单图生成 3D 场景").click()
        button = "#world-target" if workflow == "target" else "#world-create"
        page.locator(button).click()
        page.wait_for_function("document.querySelector('#world-status textarea')?.value.trim()", timeout=150000)
        status = page.locator("#world-status textarea").input_value()
        if "生成完成" not in status:
            raise ValueError(status)
        viewer = page.locator("[data-world-view][data-ready=true]")
        expect(viewer).to_be_visible(timeout=150000)
        glb = directory / f"{workflow}.glb"
        download(page, "下载 3D 场景 GLB", glb)
        page.locator("[data-world-camera=flank]").click()
        expect(viewer).to_have_attribute("data-pose", "flank")
        return glb
    finally:
        page.close()


def class_match(label, kind):
    words = {
        "cup": ["cup", "mug", "tumbler", "glass", "杯"],
        "round_plate": ["plate", "dish", "saucer", "盘", "碟"],
        "shaped_plate": ["plate", "dish", "saucer", "tray", "盘", "碟"],
        "scissors": ["scissor", "剪刀"],
        "mouse": ["mouse", "鼠标"],
    }
    return any(w in label.casefold() for w in words[kind])


def box_iou(a, b):
    widths = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0)
    inter = np.prod(widths)
    return float(inter / (np.prod(np.subtract(a[2:], a[:2])) + np.prod(np.subtract(b[2:], b[:2])) - inter))


def reference_mask(row, annotations, size):
    source_size = annotations["images"][row["coco_id"]]
    if "reference_outline_pixels" in row:
        polygons = [row["reference_outline_pixels"]]
    else:
        polygons = [
            np.array(points).reshape(-1, 2) for points in annotations["outlines"][row["annotation_id"]]
        ]
    image = Image.new("1", size)
    for points in polygons:
        scaled = np.asarray(points) * np.array(size) / source_size
        ImageDraw.Draw(image).polygon([tuple(v) for v in scaled], fill=1)
    return np.asarray(image)


def measured_iou(scene, mesh, row, annotations):
    camera = scene.metadata["world"]["camera"]
    actual = annotations["images"][row["coco_id"]]
    width, height = (np.array(actual) * min(1.0, 320 / max(actual))).round().astype(int)
    fx, fy, cx, cy = camera["intrinsics_uv"]
    k = np.array([[fx * width, 0, cx * width - 0.5], [0, fy * height, cy * height - 0.5], [0, 0, 1]])
    camera_xyz = (mesh.vertices @ np.asarray(camera["rotation"])) * [1, -1, -1]
    projected = np.isfinite(triangle_depth(camera_xyz, mesh.faces, k, (height, width)))
    ref = reference_mask(row, annotations, (width, height))
    return float(np.sum(projected & ref) / np.sum(projected | ref))


def shape_metrics(mesh, item, case, camera_rotation):
    kind = case["expected"]
    x, height, z = mesh.extents
    if kind in ("mouse", "scissors"):
        passed = item["geometry"] not in ("plate-profile", "cup-profile", "silhouette")
        return passed, {"generic_asset_routing": passed}
    genus = int((2 - mesh.euler_number) // 2) if mesh.is_watertight and mesh.body_count == 1 else None
    vertex = mesh.vertices
    if kind == "cup":
        rim = vertex[vertex[:, 1] > mesh.bounds[1, 1] - 0.03 * height][:, [0, 2]]
        center = (rim.max(0) + rim.min(0)) / 2
        axes = np.ptp(rim, axis=0)
    else:
        center = mesh.bounds.mean(0)[[0, 2]]
        axes = np.array([x, z])
    origin = mesh.bounds[1, 1] + 1

    def depth_at(offset):
        x0, z0 = center + offset * axes
        return _ray_depths(vertex - [x0, origin, z0], mesh.faces, np.array([[0.0, -1.0, 0.0]]))[0] - 1

    centers = [depth_at(p) for p in np.array([[0, 0], [0.08, 0], [-0.08, 0], [0, 0.08], [0, -0.08]])]
    metrics = {"closed": bool(mesh.is_watertight), "components": int(mesh.body_count), "through_holes": genus}
    if kind == "cup":
        # Check where the vertices actually protrude in the source camera's horizontal direction.
        horizontal = np.asarray(camera_rotation)[:, 0][[0, 2]]
        horizontal /= np.linalg.norm(horizontal)
        reach = (vertex[:, [0, 2]] - center) @ horizontal / (0.5 * np.mean(axes))
        handles = [
            side for side, distance in (("left", -reach.min()), ("right", reach.max())) if distance > 1.12
        ]
        deep = min(centers) / height if np.isfinite(centers).all() else 0.0
        metrics.update(handles=handles, interior_depth_ratio=round(deep, 3))
        return item["geometry"] == "cup-profile" and handles == case["expected_handles"] and genus == len(
            handles
        ) and deep > 0.25, metrics
    hull = ConvexHull(vertex[:, [0, 2]])
    outline = vertex[hull.vertices][:, [0, 2]]
    # Sample radial range against uniformly spaced azimuths so densely triangulated edges do not dominate.
    angles = np.linspace(-np.pi, np.pi, 96, endpoint=False)
    support = (outline - center) @ np.vstack([np.cos(angles), np.sin(angles)])
    eccentricity = float(np.ptp(support.max(axis=0)) / max(axes))
    center_relief = min(centers) / max(axes) if np.isfinite(centers).all() else 0.0
    shallow = height / max(axes) < 0.19
    is_round = eccentricity < 0.035
    metrics.update(
        height_to_diameter=round(height / max(axes), 3),
        center_below_lip_diameters=round(center_relief, 3),
        radial_span_diameters=round(eccentricity, 3),
        outline=item.get("dish_outline", "round" if item["geometry"] == "plate-profile" else "model"),
    )
    return item["geometry"] == "plate-profile" and genus == 0 and shallow and center_relief > 0.008 and (
        is_round == (kind == "round_plate")
    ), metrics


def score(path, row, annotations):
    if not path.is_file():
        return {"pass": False, "reason": "no_export"}
    scene = trimesh.load_scene(path, process=False)
    candidates = [
        obj for obj in scene.metadata["world"]["objects"] if class_match(obj["label"], row["expected"])
    ]
    if not candidates:
        return {"pass": False, "reason": "object_missing"}
    obj = max(candidates, key=lambda o: box_iou(o["box_uv"], row["reference_bbox_uv"]))
    geometry = scene.geometry["object " + obj["id"]]
    overlap = measured_iou(scene, geometry, row, annotations)
    b = box_iou(obj["box_uv"], row["reference_bbox_uv"])
    ok, metrics = shape_metrics(geometry, obj, row, scene.metadata["world"]["camera"]["rotation"])
    return {
        "pass": bool(b >= 0.5 and overlap >= 0.60 and ok),
        "label": obj["label"],
        "geometry": obj["geometry"],
        "bbox_iou": round(b, 3),
        "silhouette_iou": round(overlap, 3),
        "shape_pass": bool(ok),
        "shape": metrics,
    }


def load_annotations(path):
    raw = json.loads(path.read_text())
    return {
        "images": {v["id"]: [v["width"], v["height"]] for v in raw["images"]},
        "outlines": {v["id"]: v["segmentation"] for v in raw["annotations"]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    parser.add_argument("--chromium", type=Path, help="Optional path to an installed Chromium executable")
    parser.add_argument("--photos", type=Path, default=Path(".runs/tableware-inputs"))
    parser.add_argument("--output", type=Path, default=Path(".runs/tableware-replay.json"))
    parser.add_argument("--split", choices=("all", "diagnostic", "holdout"), default="all")
    args = parser.parse_args()
    requests.get(args.url.rstrip("/") + "/config", timeout=15).raise_for_status()
    manifest = json.loads(Path(__file__).with_suffix(".json").read_text())
    metadata = manifest["instance_annotations"]
    annotations = load_annotations(
        cached_download(metadata["url"], args.photos / "instances.json", metadata["sha256"])
    )
    results = {}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=args.chromium, args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
        )
        for case in manifest["cases"]:
            if args.split != "all" and case["split"] != args.split:
                continue
            name = f"{case['coco_id']:012d}.jpg"
            photo = cached_download(
                manifest["photo_base_url"] + name, args.photos / name, case["photo_sha256"]
            )
            results[name] = {}
            with TemporaryDirectory() as tmp:
                for workflow in ("target", "scene"):
                    try:
                        glb = run_browser(browser, case, photo, args.url, Path(tmp), workflow)
                        result = score(glb, case, annotations)
                        if workflow == "target":
                            ply = Path(tmp) / "target.ply"
                            with ply.open("rb") as source:
                                header = source.read(1024).split(b"end_header", 1)[0]
                            vertices = next(
                                int(line.split()[2])
                                for line in header.splitlines()
                                if line.startswith(b"element vertex")
                            )
                            replay = Path(tmp) / "sampled.ply"
                            write_surface_cloud(
                                glb, replay, max_points=vertices, object_only=True, camera_aligned=True
                            )
                            result["ply_vertices"] = vertices
                            result["same_ply"] = (
                                hashlib.sha256(ply.read_bytes()).digest()
                                == hashlib.sha256(replay.read_bytes()).digest()
                            )
                            result["pass"] = bool(result["pass"] and result["same_ply"])
                    except (AssertionError, BrowserError, OSError, ValueError, RuntimeError, StopIteration) as error:
                        result = {"pass": False, "error": str(error)}
                    results[name][workflow] = result
                    print(name, workflow, json.dumps(result, ensure_ascii=False), flush=True)
        browser.close()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
