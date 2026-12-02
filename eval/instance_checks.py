"""Score independently selected meshes and assembled scenes against photographed instances."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
import trimesh

from eval.mesh_projection import triangle_depth


CATEGORIES = {
    "spoon": r"\b(?:spoons?|teaspoons?|tablespoons?|ladles?)\b|勺|匙|调羹",
    "fork": r"\bforks?\b|叉",
    "bottle": r"\bbottles?\b|瓶",
    "cup": r"\b(?:cups?|mugs?|glasses|glass|tumblers?|goblets?|beer steins?)\b|杯",
    "wine glass": r"\b(?:wine ?glasses|wine ?glass|goblets?|stemware|glasses|glass)\b|(?:酒|高脚)杯",
    "apple": r"\bapples?\b|苹果",
    "orange": r"\b(?:oranges?|mandarins?|tangerines?)\b|橙|橘|桔",
}


def rasterize(polygons, size, original):
    scale = np.asarray(size) / original
    image = Image.new("1", size)
    draw = ImageDraw.Draw(image)
    for polygon in polygons:
        xy = np.asarray(polygon, dtype=float) * scale
        draw.polygon([tuple(p) for p in xy], fill=1)
    return np.asarray(image, dtype=bool)


def projected_instances(glb, case, flow):
    scene = trimesh.load_scene(glb)
    world = scene.metadata["world"]
    camera = world["camera"]
    original = np.asarray(case["size"])
    w, h = (512*original/original.max()).round().astype(int)
    fx, fy, cx, cy = camera["intrinsics_uv"]
    intrinsics = np.array([[w*fx, 0, w*cx-.5], [0, h*fy, h*cy-.5], [0, 0, 1.]])
    rotation = np.asarray(camera["rotation"])
    hits = []
    nearest = np.full((h, w), np.inf)
    owner = np.full((h, w), -1)
    for index, obj in enumerate(world["objects"]):
        node = "object " + obj["id"]
        transform, geometry = scene.graph.get(node)
        mesh = scene.geometry[geometry]
        xyz = trimesh.transform_points(mesh.vertices, transform) @ rotation * [1., -1., -1.]
        depth = triangle_depth(xyz, mesh.faces, intrinsics, (h, w))
        closer = depth < nearest
        nearest[closer] = depth[closer]
        owner[closer] = index
        if re.search(CATEGORIES[case["category"]], obj["label"], flags=re.I):
            hits.append((index, obj, np.isfinite(depth)))
    refs = np.asarray([rasterize(a["polygons"], (w, h), original) for a in case["instances"]])
    candidates = [(item, (owner == index if flow == "scene" else full)) for index, item, full in hits]
    return world["objects"], refs, candidates


def compare(prediction, refs, k, gates):
    ref = refs[k]
    union = np.count_nonzero(prediction | ref)
    iou = np.count_nonzero(prediction & ref) / max(1, union)
    other = np.any(np.delete(refs, k, axis=0), axis=0) & ~ref if len(refs) > 1 else np.zeros_like(ref)
    leakage = np.count_nonzero(prediction & other) / max(1, min(np.count_nonzero(other), np.count_nonzero(prediction)))
    return {"iou": round(iou, 4), "neighbor_leakage": round(leakage, 4),
            "pass": bool(iou >= gates["visible_iou_min"] and leakage <= gates["competitor_leakage_max"])}


def match_instances(path, case, flow, gates):
    objects, refs, candidates = projected_instances(path, case, flow)
    indexes = list(range(len(refs))) if flow == "scene" else [case["target_index"]]
    pairs = [[compare(mask, refs, k, gates) for _, mask in candidates] for k in indexes]
    matched = {k: {"pass": False, "reason": "no_distinct_class_mesh"} for k in indexes}
    if candidates:
        # Prefer a valid one-to-one assignment before comparing small IoU differences.
        quality = np.array([[len(indexes)*int(y["pass"])+y["iou"] for y in row] for row in pairs])
        row, col = linear_sum_assignment(quality, maximize=True)
        for i, j in zip(row, col):
            k = indexes[i]
            item = candidates[j][0]
            matched[k] = dict(pairs[i][j], node=item["id"], label=item["label"], geometry=item["geometry"])
    return {
        "pass": all(found["pass"] for found in matched.values()),
        "available_class_nodes": len(candidates),
        "scene_labels": [item["label"] for item in objects],
        "assigned": [dict(v, reference_index=k) for k, v in matched.items()],
    }


def inspect_scene_geometry(path, case):
    """Inspect each same-category GLB node alone and after scene depth testing."""
    scene = trimesh.load_scene(path)
    world = scene.metadata["world"]
    _, _, alone = projected_instances(path, case, "target")
    _, _, assembled = projected_instances(path, case, "scene")
    visible = {item["id"]: mask for item, mask in assembled}
    nodes = []
    for item, silhouette in alone:
        transform, name = scene.graph.get("object " + item["id"])
        mesh = scene.geometry[name].copy()
        mesh.apply_transform(transform)
        components = mesh.split(only_watertight=False)
        surface_area = float(mesh.area)
        largest_area = max((part.area for part in components), default=0.)
        pixels = int(silhouette.sum())
        visible_pixels = int(visible[item["id"]].sum())
        nodes.append({
            "node": item["id"], "geometry": name, "generator": item["geometry"],
            "faces": int(len(mesh.faces)), "watertight": bool(mesh.is_watertight),
            "components": len(components),
            "largest_component_area_fraction": round(largest_area / surface_area, 5) if surface_area else 0.,
            "projected_pixels_alone": pixels, "visible_pixels_in_scene": visible_pixels,
            "occluded_pixels": pixels-visible_pixels,
        })
    return {"projection_long_edge_px": 512, "nodes": nodes, "spoon_layers": world.get("spoon_layers", [])}


def compare_in_isolation(path, case, gates, assembled):
    """Keep the assembled-scene assignment, then remove other objects' occlusion."""
    _, refs, candidates = projected_instances(path, case, "target")
    masks = {item["id"]: mask for item, mask in candidates}
    rows = []
    for assignment in assembled["assigned"]:
        k = assignment["reference_index"]
        node = assignment.get("node")
        metrics = compare(masks[node], refs, k, gates) if node in masks else {"pass": False}
        rows.append(dict(metrics, reference_index=k, node=node))
    return {"pass": all(row["pass"] for row in rows), "assigned": rows}


def replay(record, names, url, chromium):
    from playwright.sync_api import Error as BrowserError, sync_playwright
    from eval.tableware_uploads import cached_download, run_browser

    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=chromium, args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        results = {}
        for name in names:
            case = record["cases"][name]
            file = f"{case['coco_id']:012d}.jpg"
            base = record["protocol"]["image_base"] + case["coco_split"] + "/"
            photo = cached_download(base+file, Path(".runs/instance-inputs")/file, case["sha256"])
            results[name] = {}
            with TemporaryDirectory() as tmp:
                for flow in ("target", "scene"):
                    try:
                        glb = run_browser(browser, case, photo, url, Path(tmp), flow)
                        measured = match_instances(glb, case, flow, record["protocol"])
                        measured["glb_sha256"] = hashlib.sha256(glb.read_bytes()).hexdigest()
                        results[name][flow] = measured
                    except (OSError, ValueError, RuntimeError, AssertionError, BrowserError) as error:
                        results[name][flow] = {"pass": False, "error": str(error)}
        browser.close()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", help="Case identifier, or omit when replaying all photos")
    parser.add_argument("glb", type=Path, nargs="?")
    parser.add_argument("--flow", choices=("target", "scene"), default="scene")
    parser.add_argument("--records", type=Path, default=Path(__file__).with_suffix(".json"), help="Path to the first or second independent photo manifest")
    parser.add_argument("--geometry", action="store_true", help="Inspect individual mesh components and their occlusion in the assembled GLB")
    parser.add_argument("--isolation", action="store_true", help="Compare the assembled scene with each matched mesh projected alone")
    parser.add_argument("--replay", metavar="APP_URL")
    parser.add_argument("--chromium", type=Path)
    args = parser.parse_args()
    data = json.loads(args.records.read_text())
    if args.replay:
        result = replay(data, [args.case] if args.case else data["cases"], args.replay, args.chromium)
    elif args.case in data["cases"] and args.glb:
        if args.geometry:
            result = inspect_scene_geometry(args.glb, data["cases"][args.case])
        elif args.isolation:
            case = data["cases"][args.case]
            assembled = match_instances(args.glb, case, "scene", data["protocol"])
            result = {"assembled": assembled, "isolated": compare_in_isolation(args.glb, case, data["protocol"], assembled)}
        else:
            result = match_instances(args.glb, data["cases"][args.case], args.flow, data["protocol"])
    else:
        parser.error("Provide a case and GLB file, or use --replay")
    print(json.dumps(result, ensure_ascii=False, indent=2))
