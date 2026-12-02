"""Score a downloaded scene or selected-object GLB against a photographed fruit outline."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
import trimesh

from eval.mesh_projection import triangle_depth


def reference_mask(size, original_size, polygon):
    points = np.asarray(polygon) * np.array(size) / original_size
    image = Image.new("1", size)
    ImageDraw.Draw(image).polygon([tuple(point) for point in points], fill=1)
    return np.asarray(image)


def shoulder_ratios(widths):
    """Compare the upper shoulder (15–30%) with the belly (40–85%), excluding a thin stem."""
    support = np.flatnonzero(widths[:, 0] > 0.12 * widths[:, 0].max())
    if len(support) < 3:
        raise ValueError("Fruit outline has no measurable body")
    widths = widths[support[0]:support[-1] + 1]
    u = np.linspace(0, 1, len(widths))
    upper = np.median(widths[(u >= 0.15) & (u <= 0.30)], axis=0)
    belly = np.quantile(widths[(u >= 0.40) & (u <= 0.85)], 0.95, axis=0)
    return upper / belly


def mesh_shoulder_ratios(body):
    vertices = body.vertices
    first, second = vertices[body.edges_unique].transpose(1, 0, 2)
    heights = vertices[:, 1]
    widths = []
    for fraction in np.linspace(0.015, 0.985, 65):
        y = heights.max() - fraction * np.ptp(heights)
        cut = (np.minimum(first[:, 1], second[:, 1]) <= y) & (np.maximum(first[:, 1], second[:, 1]) > y)
        a, b = first[cut], second[cut]
        points = a + (b - a) * ((y - a[:, 1]) / (b[:, 1] - a[:, 1]))[:, None]
        widths.append(np.ptp(points[:, [0, 2]], axis=0) if len(points) > 1 else [0, 0])
    return shoulder_ratios(np.asarray(widths))


def silhouette_dent(body):
    """Maximum distance from a filled convex silhouette to its fruit across eight azimuths."""
    # Parallel views preserve proportions and give a scale-free measurement.
    vertices = body.vertices - body.bounds.mean(axis=0)
    hull = body.convex_hull
    hull_vertices = hull.vertices - body.bounds.mean(axis=0)
    scale = 240 / np.max(np.linalg.norm(vertices, axis=1)) / 2
    max_ratio = 0.0
    for theta in np.arange(8) * np.pi / 8:
        direction = np.array([np.cos(theta), 0, np.sin(theta)])

        def raster(points, faces):
            uv = np.stack([points @ direction, -points[:, 1]], axis=1) * scale + 128
            image = Image.new("1", (256, 256))
            draw = ImageDraw.Draw(image)
            for face in uv[faces].round().astype(int):
                draw.polygon(face.reshape(-1).tolist(), fill=1)
            return np.asarray(image)

        fill = raster(vertices, body.faces)
        outline = raster(hull_vertices, hull.faces)
        diameter = max(1, np.ptp(np.nonzero(outline)[1]))
        max_ratio = max(max_ratio, distance_transform_edt(~fill)[outline].max() / diameter)
    return float(max_ratio)


def score_object(scene, asset, case, fruit, gate):
    mesh = scene.geometry["object " + asset["id"]].copy()
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    camera = scene.metadata["world"]["camera"]
    size = np.asarray(case["size"])
    width, height = np.round(size * 320 / size.max()).astype(int)
    fx, fy, cx, cy = camera["intrinsics_uv"]
    k = np.array([[fx * width, 0, cx * width - 0.5], [0, fy * height, cy * height - 0.5], [0, 0, 1]])
    xyz = mesh.vertices @ camera["rotation"] * [1, -1, -1]
    rendered = np.isfinite(triangle_depth(xyz, mesh.faces, k, (height, width)))
    reference = reference_mask((width, height), size, case["reference"][fruit])
    iou = np.sum(rendered & reference) / max(1, np.sum(rendered | reference))
    reference_shoulder = shoulder_ratios(np.sum(reference, axis=1)[:, None])[0]
    parts = mesh.split(only_watertight=False)
    body = max(parts, key=lambda p: p.area)
    area_share = body.area / sum(part.area for part in parts)
    solidity = abs(body.volume) / body.convex_hull.volume
    depth_width = body.extents[2] / body.extents[0]
    shoulder = mesh_shoulder_ratios(body)
    lower, upper = gate["depth_over_width_range"]
    aligned = iou >= gate["source_silhouette_iou_min"]
    passed = (aligned and body.is_watertight and area_share >= gate["body_min_area_fraction"]
              and solidity >= gate["body_convex_volume_ratio_min"] and lower <= depth_width <= upper)
    if fruit == "pear":
        passed = passed and max(abs(shoulder - reference_shoulder)) <= gate["max_abs_shoulder_ratio_difference"]
    if case["split"] in ("bite_control", "second_cut_control"):
        passed = aligned and asset["geometry"] != "fruit-profile" and asset.get("shape_prior") != "round-fruit-depth"
    return {
        "pass": bool(passed), "label": asset["label"], "method": asset["geometry"],
        "silhouette_iou": round(float(iou), 4), "body_closed": bool(body.is_watertight),
        "body_area_fraction": round(float(area_share), 4), "volume_over_convex_hull": round(float(solidity), 4),
        "depth_over_width": round(float(depth_width), 4), "source_shoulder_ratio": round(float(reference_shoulder), 4),
        "mesh_shoulder_ratio_xz": shoulder.round(4).tolist(),
        "largest_silhouette_dent_over_width": round(silhouette_dent(body), 4),
    }


def score_scene(path, case, fruit, gate):
    scene = trimesh.load_scene(path)
    objects = scene.metadata["world"]["objects"]
    candidates = [obj for obj in objects if fruit in obj["label"].casefold()
                  or ("苹果" if fruit == "apple" else "梨") in obj["label"]]
    if not candidates:
        return {"pass": False, "reason": "fruit_not_found", "labels": [obj["label"] for obj in objects]}
    return max((score_object(scene, obj, case, fruit, gate) for obj in candidates), key=lambda row: row["silhouette_iou"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", help="Case ID from fruit_checks.json")
    parser.add_argument("fruit", choices=("apple", "pear"))
    parser.add_argument("glb", type=Path)
    args = parser.parse_args()
    records = json.loads(Path(__file__).with_name("fruit_checks.json").read_text())
    print(json.dumps(score_scene(args.glb, records["cases"][args.case], args.fruit, records["protocol"]), indent=2))
