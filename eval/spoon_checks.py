"""Measure the source outline, handle and visible bowl section of a downloaded spoon GLB."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from eval.mesh_projection import triangle_depth
from pipeline.world_occlusion import _ray_depths


def project_masks(mesh, camera, case):
    original = np.asarray(case["size"])
    width, height = np.rint(512 * original / max(original)).astype(int)
    dims = np.array([width, height])
    fx, fy, cx, cy = camera["intrinsics_uv"]
    k = np.array([[fx * width, 0, cx * width - .5], [0, fy * height, cy * height - .5], [0, 0, 1]])
    xyz = mesh.vertices @ camera["rotation"] * [1, -1, -1]
    rendered = np.isfinite(triangle_depth(xyz, mesh.faces, k, (height, width)))
    outline = Image.new("1", (width, height))
    draw = ImageDraw.Draw(outline)
    for polygon in case["reference_polygons"]:
        draw.polygon([tuple(p) for p in np.array(polygon) * dims / original], fill=1)
    return rendered, np.asarray(outline), k


def bowl_section(mesh, camera, k, bowl, axis, across, position, limits):
    """Raycast three source-camera rays. A flat inclined plate yields zero signed relief."""
    lo, hi = limits
    uv = bowl + axis * position + (lo + np.array([.08, .50, .92]) * (hi-lo))[:, None] * across
    rays = (np.column_stack((uv, np.ones(3))) @ np.linalg.inv(k).T * [1, -1, -1]) @ np.asarray(camera["rotation"]).T
    distances = _ray_depths(mesh.vertices, mesh.faces, rays)
    if not np.isfinite(distances).all():
        return None
    lft, middle, right = distances[:, None] * rays
    chord = right - lft
    chord_length = np.linalg.norm(chord)
    if chord_length < 1e-8:
        return None
    along = chord / chord_length
    away = middle - along * (middle @ along)
    norm = np.linalg.norm(away)
    if norm < 1e-8:
        return None
    return float(((middle-lft) @ (away/norm)) / chord_length)


def score_object(scene, item, case, gates):
    mesh = scene.geometry["object " + item["id"]].copy()
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    camera = scene.metadata["world"]["camera"]
    rendered, ref, k = project_masks(mesh, camera, case)
    h, w = ref.shape
    bowl = np.asarray(case["bowl_uv"]) * [w, h] - .5
    direction = np.asarray(case["handle_uv"]) * [w, h] - .5 - bowl
    direction /= np.linalg.norm(direction)
    across = np.array([-direction[1], direction[0]])
    y, x = np.indices(ref.shape)
    delta = np.stack([x - bowl[0], y - bowl[1]], axis=-1)
    longitudinal, transverse = delta @ direction, delta @ across
    span = np.ptp(longitudinal[ref])
    handle = ref & (longitudinal >= .42*span)
    handle_recall = np.count_nonzero(handle & rendered) / max(1, np.count_nonzero(handle))
    iou = np.count_nonzero(rendered & ref) / max(1, np.count_nonzero(rendered | ref))

    def section_limits(t):
        measurements = transverse[rendered & (np.abs(longitudinal-t) <= max(1., .006 * span))]
        return np.quantile(measurements, [.02, .98]) if len(measurements) >= 3 else None

    def cross_width(t):
        limits = section_limits(t)
        return np.ptp(limits) if limits is not None else 0.

    # Scan three adjacent sections around the hand-marked bowl center. Compare to the
    # narrow shaft, not a decorative/bulbous handle end. All positions derive from the photo.
    stations = np.array([-.045, 0, .045]) * span
    bowl_w = np.median([cross_width(t) for t in stations])
    shaft_w = np.median([cross_width(t * span) for t in [.31, .37, .43]])
    width_ratio = float(bowl_w / shaft_w) if shaft_w > 1 else 0.
    relief = []
    for t in stations:
        limits = section_limits(t)
        if limits is not None:
            value = bowl_section(mesh, camera, k, bowl, direction, across, t, limits)
            if value is not None:
                relief.append(value)
    depth = float(np.median(relief)) if len(relief) >= 2 else None
    parts = mesh.split(only_watertight=False)
    body = max(parts, key=lambda part: part.area)
    share = body.area / sum(part.area for part in parts)
    return {
        "pass": bool(iou >= gates["source_silhouette_iou_min"] and handle_recall >= gates["handle_recall_min"]
                     and width_ratio >= gates["bowl_width_over_shaft_min"] and depth is not None
                     and depth >= gates["visible_bowl_relief_over_chord_min"]
                     and (body.is_watertight or not gates["require_watertight_body"])
                     and share >= gates["connected_area_min"]),
        "id": item["id"], "label": item["label"], "geometry": item["geometry"],
        "silhouette_iou": round(float(iou), 4), "handle_recall": round(float(handle_recall), 4),
        "bowl_width_over_shaft": round(width_ratio, 4),
        "visible_bowl_relief_over_chord": None if depth is None else round(depth, 4),
        "measurable_sections": len(relief), "watertight_body": bool(body.is_watertight),
        "connected_area": round(float(share), 4),
    }


def score(glb, case, gates):
    scene = trimesh.load_scene(glb)
    objects = scene.metadata["world"]["objects"]
    candidates = [o for o in objects if any(term in o["label"].casefold() for term in ("spoon", "勺", "匙"))]
    if not candidates:
        return {"pass": False, "reason": "no_spoon_in_scene", "labels": [o["label"] for o in objects]}
    return max((score_object(scene, item, case, gates) for item in candidates), key=lambda r: r["silhouette_iou"])


def replay(record, names, url, chromium):
    from playwright.sync_api import Error as BrowserError
    from playwright.sync_api import sync_playwright

    from eval.tableware_uploads import cached_download, run_browser

    cache = Path(".runs/spoon-inputs")
    results = {}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=chromium, args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
        )
        for name in names:
            case = record["cases"][name]
            if "local_photo" in case:
                photo = Path(case["local_photo"])
                if hashlib.sha256(photo.read_bytes()).hexdigest() != case["sha256"]:
                    raise ValueError(f"Unexpected photo contents for {name}")
            else:
                file_name = f"{case['coco_id']:012d}.jpg"
                photo = cached_download(record["photo_base"] + file_name, cache / file_name, case["sha256"])
            results[name] = {}
            with TemporaryDirectory() as directory:
                for flow in ("target", "scene"):
                    try:
                        glb = run_browser(browser, case, photo, url, Path(directory), flow)
                        result = score(glb, case, record["gates"])
                    except (BrowserError, ValueError) as error:
                        result = {"pass": False, "error": str(error)}
                    results[name][flow] = result
        browser.close()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", help="Case key in eval/spoon_checks.json")
    parser.add_argument("glb", nargs="?", type=Path, help="Selected-object or tabletop GLB exported by the app")
    parser.add_argument("--replay", metavar="APP_URL", help="Upload the chosen case or all cases through Chromium")
    parser.add_argument("--chromium", type=Path, help="Optional Chromium executable for browser replay")
    options = parser.parse_args()
    record = json.loads(Path(__file__).with_suffix(".json").read_text())
    if options.case and options.case not in record["cases"]:
        parser.error("Unknown case. Available keys: " + ", ".join(record["cases"]))
    if options.replay and options.glb is None:
        names = [options.case] if options.case else record["cases"]
        values = replay(record, names, options.replay, options.chromium)
    elif options.case and options.glb and not options.replay:
        values = score(options.glb, record["cases"][options.case], record["gates"])
    else:
        parser.error("Supply CASE and GLB, or use --replay APP_URL with an optional case.")
    print(json.dumps(values, ensure_ascii=False, indent=2))
