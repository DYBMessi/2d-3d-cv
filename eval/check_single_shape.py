"""Replay a source-only TripoSR correction against fixed calibrated side and rear frames."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_closing, binary_erosion
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
import torch
import trimesh

from eval.check_rgbd_orbit import FRONT, REAR, observations, coordinates
from eval.mesh_projection import triangle_depth
from pipeline.asset_model import AssetGenerator, NAME as ASSET_MODEL_NAME
from pipeline.pointcloud import backproject
from pipeline.vlm import Target
from pipeline.world import Camera, build_planned_world, selected_object_plan
from pipeline.world_occlusion import _ray_depths


SIDE = 1305032387.330577
CROPS = {"front": (125, 177, 390, 472), "side": (40, 37, 359, 397), "rear": (40, 170, 325, 480)}
CABINET_INDICES = {"front": 3, "side": 10, "rear": 16}
CABINET_POLYGONS = {
    "front": ((196, 0), (457, 0), (430, 425), (233, 437)),
    "side": ((316, 0), (567, 0), (502, 479), (321, 479)),
    "rear": ((240, 26), (453, 25), (423, 415), (246, 415)),
}
DEPTH_TOLERANCE_M = .03


@dataclass(frozen=True)
class RayDepthFit:
    vertices: np.ndarray
    training_rays: int
    validation_rays: int
    before: float
    after: float
    passes_source_gate: bool


def fit_ray_depth(camera, vertices: np.ndarray, faces: np.ndarray, mask: np.ndarray) -> RayDepthFit | None:
    """Fit a smooth, bounded correction using source-view rays only.

    The existing placed mesh is the reference. All vertices stay on their
    source-view rays, so the correction cannot alter its source silhouette.
    """
    core = binary_erosion(mask & camera.frame.valid, iterations=3)
    y, x = np.nonzero(core)
    if len(y) < 128:
        return None
    indices = np.linspace(0, len(y) - 1, min(288, len(y)), dtype=int)
    y, x = y[indices], x[indices]
    height, width = mask.shape
    uv = np.column_stack(((x + .5) / width, (y + .5) / height))
    bounds = uv.max(axis=0) - uv.min(axis=0)
    if np.any(bounds < .02):
        return None
    center = (uv.max(axis=0) + uv.min(axis=0)) * .5

    def features(points):
        unit = np.clip(2. * (points - center) / bounds, -1., 1.)
        return np.column_stack((np.ones(len(points)), unit))

    rays = camera.rays(uv)
    model = _ray_depths(vertices, faces, rays)
    measured = camera.frame.depth[y, x]
    valid = (np.isfinite(model) & (model > 0) & np.isfinite(measured) & (measured > 0))
    validation = (np.arange(len(y)) % 3 == 0) & valid
    train = valid & ~validation
    if train.sum() < 64 or validation.sum() < 32:
        return None

    mapping = features(uv)
    measured_log = np.log(measured)
    train_error = np.log(model[train]) - measured_log[train]

    def residual(parameters):
        return np.append(train_error + mapping[train] @ parameters, 2. * parameters[1:])

    fit = least_squares(residual, np.zeros(3), loss="huber", f_scale=.03,
                        bounds=([-0.12, -.10, -.10], [.12, .10, .10]))
    offsets = np.clip(features(camera.project(vertices)) @ fit.x, -.16, .16)
    corrected = vertices * np.exp(offsets[:, None])
    before = float(np.median(np.abs(np.log(model[validation]) - measured_log[validation])))
    refined = _ray_depths(corrected, faces, rays[validation])
    if not (np.isfinite(refined) & (refined > 0)).all():
        return None
    after = float(np.median(np.abs(np.log(refined) - measured_log[validation])))
    passes_source_gate = before - after >= max(.007, .10 * before)
    return RayDepthFit(corrected, int(train.sum()), int(validation.sum()), before, after, passes_source_gate)


def plant_mask(frame, crop):
    left, top, right, bottom = crop
    r, g, b = frame.rgb[top:bottom, left:right].astype(np.int16).transpose((2, 0, 1))
    color = ((g > r + 8) & (g > b + 10)) | ((b > r + 24) & (b > g + 18))
    mask = np.zeros_like(frame.valid)
    mask[top:bottom, left:right] = binary_closing(color, iterations=2)
    mask &= frame.valid & (frame.depth < 1.2)
    if mask.sum() < 5000:
        raise ValueError("Too few foreground measurements in the frozen crop")
    return mask


def cabinet_mask(frame, polygon):
    image = Image.new("1", frame.depth.shape[::-1])
    ImageDraw.Draw(image).polygon(polygon, fill=1)
    return np.asarray(image) & frame.valid & (frame.depth < 4.)


def _score(mesh, source, view, measurement):
    rotation = np.array([1., -1., -1.])
    transform = view.world_to_camera @ np.linalg.inv(source.world_to_camera)
    vertices = coordinates(mesh.vertices * rotation, transform)
    depth = triangle_depth(vertices, mesh.faces, view.frame.intrinsics, view.frame.depth.shape)
    rendered = np.isfinite(depth)
    intersection = rendered & measurement
    coverage = rendered & measurement & (np.abs(depth - view.frame.depth) <= DEPTH_TOLERANCE_M)
    camera_mesh = trimesh.Trimesh(vertices=vertices, faces=mesh.faces, process=False)
    geometry, _ = trimesh.sample.sample_surface(camera_mesh, 80_000, seed=42)
    truth, _ = backproject(view.frame, measurement)
    errors, _ = cKDTree(geometry).query(truth)
    return {
        "mask_pixels": int(measurement.sum()),
        "rendered_pixels": int(rendered.sum()),
        "silhouette_iou": round(float(intersection.sum() / (rendered | measurement).sum()), 5),
        "correct_depth_3cm_fraction": round(float(coverage.sum() / measurement.sum()), 5),
        "median_surface_error_m": round(float(np.median(errors)), 5),
        "surface_near_3cm_fraction": round(float(np.mean(errors <= DEPTH_TOLERANCE_M)), 5),
    }


def _source_mesh(views, masks, label, output, device, resolution):
    front = views["front"]
    mask = masks["front"]
    y, x = np.nonzero(mask)
    w, h = mask.shape[::-1]
    box = float(x.min() / w), float(y.min() / h), float((x.max() + 1) / w), float((y.max() + 1) / h)
    image = Image.fromarray(front.frame.rgb)
    target = Target(label, (float(np.mean(x) / w), float(np.mean(y) / h)), box)
    selected = SimpleNamespace(target=target, depth_frame=front.frame, target_mask=mask, image=image)
    model = AssetGenerator(device, resolution)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    path, metadata = build_planned_world(None, image, None, selected_object_plan(selected),
                                        output, selected=selected, generator=model)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    mesh_seconds = round(perf_counter() - started, 3)
    peak_allocated_mib = (round(torch.cuda.max_memory_allocated(device) / 1024**2, 1)
                          if device.type == "cuda" else None)
    if metadata["objects"][0]["geometry"] != ASSET_MODEL_NAME:
        raise RuntimeError("The evaluator requires an actual TripoSR mesh.")
    scene = trimesh.load_scene(path, process=False)
    mesh = scene.geometry["object target"]
    camera = Camera(front.frame, np.asarray(metadata["camera"]["rotation"], dtype=float))
    fit = fit_ray_depth(camera, mesh.vertices, mesh.faces, mask)
    base = np.asarray(mesh.vertices) @ camera.rotation
    at = trimesh.Trimesh(vertices=base, faces=mesh.faces, process=False)
    variants = {"baseline": at}
    if fit:
        delta = np.max(np.abs(camera.project(mesh.vertices) - camera.project(fit.vertices)))
        if delta > 1e-7:
            raise AssertionError(f"Source projection changed by {delta:g}")
        variants["source_ray_fit"] = trimesh.Trimesh(vertices=fit.vertices @ camera.rotation,
                                                     faces=mesh.faces, process=False)
    results = {name: {key: _score(mesh, front, view, masks[key]) for key, view in views.items()}
               for name, mesh in variants.items()}
    held_views = ("side", "rear")
    if fit:
        reference, candidate = results["baseline"], results["source_ray_fit"]
        iou_changes = [candidate[key]["silhouette_iou"] - reference[key]["silhouette_iou"] for key in held_views]
        accuracy_ok = all(candidate[key]["median_surface_error_m"] <= reference[key]["median_surface_error_m"]
                          for key in held_views)
        passes_holdout_gate = min(iou_changes) >= -.02 and np.mean(iou_changes) >= .02 and accuracy_ok
    centers = {key: np.linalg.inv(view.world_to_camera)[:3, 3] for key, view in views.items()}
    object_points, _ = backproject(front.frame, mask)
    center = np.median(coordinates(object_points, np.linalg.inv(front.world_to_camera)), axis=0)
    unit = {name: (point - center)[:2] for name, point in centers.items()}
    angle = {name: round(float(np.degrees(np.arccos(np.clip(np.dot(unit[name], unit["front"]) /
                                                           (np.linalg.norm(unit[name]) *
                                                            np.linalg.norm(unit["front"])), -1., 1.)))), 2)
             for name in ("side", "rear")}
    return {
        "mesh_generator": ASSET_MODEL_NAME,
        "mesh_resolution": resolution,
        "mesh_seconds": mesh_seconds,
        "peak_torch_allocated_mib": peak_allocated_mib,
        "source_only_fit": (
            {"training_rays": fit.training_rays, "validation_rays": fit.validation_rays,
             "validation_log_error_before": fit.before, "validation_log_error_after": fit.after,
             "max_source_pixel_shift": float(delta * max(w, h)),
             "passes_source_gate": fit.passes_source_gate}
            if fit else None),
        "passes_holdout_gate": bool(fit is not None and passes_holdout_gate),
        "adopt_candidate": bool(fit is not None and fit.passes_source_gate and passes_holdout_gate),
        "timestamps": {key: [view.rgb_time, view.depth_time, view.pose_time] for key, view in views.items()},
        "camera_azimuth_from_source_degrees": angle,
        "metrics": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path, help="Prepared TUM RGB-D sequence folder")
    parser.add_argument("--scene", choices=("plant", "cabinet"), default="plant")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resolution", type=int, default=128)
    args = parser.parse_args()
    started = perf_counter()
    if args.scene == "cabinet":
        from eval.check_tsdf_real import _cabinet

        _, frames, _ = _cabinet(args.sequence)
        views = {key: frames[index] for key, index in CABINET_INDICES.items()}
        masks = {key: cabinet_mask(view.frame, CABINET_POLYGONS[key]) for key, view in views.items()}
        report = {
            "sequence": "TUM RGB-D freiburg3_large_cabinet",
            "inputs": "one RGB, source instance polygon, source Kinect depth, measured poses",
            "frame_indices": CABINET_INDICES,
            "polygon_xy": CABINET_POLYGONS,
            "visible_only": "The source and side images clip the cabinet at the frame boundary.",
        }
        label = "shelving cabinet"
    else:
        views = dict(zip(("front", "side", "rear"), observations(args.sequence, (FRONT, SIDE, REAR)), strict=True))
        masks = {key: plant_mask(view.frame, CROPS[key]) for key, view in views.items()}
        report = {
            "sequence": "TUM RGB-D freiburg1_plant",
            "inputs": "one RGB, source foreground mask from fixed crop and color, source Kinect depth, measured poses",
            "crop_xyxy": CROPS,
        }
        label = "potted plant"
    report.update(_source_mesh(views, masks, label, args.output, torch.device(args.device), args.resolution))
    report["seconds"] = round(perf_counter() - started, 3)
    info = json.dumps(report, indent=2)
    (args.output / "results.json").write_text(info + "\n", encoding="utf-8")
    print(info)


if __name__ == "__main__":
    main()
