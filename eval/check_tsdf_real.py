"""Score dense points and a TSDF mesh against frozen RGB-D holdout views."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from plyfile import PlyData
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

from eval.check_rgbd_orbit import DEPTH_DELAY, FRONT, INTRINSICS, REAR, Observation, _file_index, coordinates
from pipeline.depth import DepthMap
from pipeline.multiview import fuse_views
from pipeline.pointcloud import backproject

CABINET_INTRINSICS = np.array([[535.4, 0., 320.1], [0., 539.2, 247.6], [0., 0., 1.]])
CABINET_GRID = np.linspace(1341841601., 1341841633., 25)
CABINET_HOLDOUT = (6, 12, 18)
PLANT_SIDE_TIMES = (1305032369.461995, 1305032387.330577)
TEDDY_HOLDOUT = (6, 13, 20)
REDWOOD_HOLDOUT = (1, 3)
REGIONS = {"cabinet": (0.5, 3.), "plant": (0.5, 2.), "teddy": (0.5, 3.)}


def cabinet_pair(rgb, depth, trajectory, requested, depth_delay=0., tolerance=.025):
    """Associate each color frame with registered depth and a synchronized mocap pose."""
    for rgb_stamp, rgb_name in sorted(rgb, key=lambda row: abs(row[0] - requested)):
        if abs(rgb_stamp - requested) > .25:
            break
        depth_stamp, depth_name = min(depth, key=lambda row: abs(row[0] - depth_delay - rgb_stamp))
        capture_time = depth_stamp - depth_delay
        pose = trajectory[np.argmin(np.abs(trajectory[:, 0] - capture_time))]
        if abs(rgb_stamp - capture_time) <= tolerance and abs(pose[0] - capture_time) <= tolerance:
            return (rgb_name, depth_name, rgb_stamp, depth_stamp, pose)
    raise ValueError(f"No synchronized triplet within 250 ms of {requested:.3f}")


def _read_depth_frame(directory, rgb_name, depth_name, intrinsics, depth_unit):
    with Image.open(directory / rgb_name) as rgb, Image.open(directory / depth_name) as depth:
        color = np.asarray(rgb.convert("RGB"))
        meters = np.asarray(depth, dtype=np.float32) / depth_unit
    return DepthMap(color, meters, np.isfinite(meters) & (meters > 0.), intrinsics)


def tum_pairs(directory, scene):
    """Select the frozen RGB-D and motion-capture triplets before image extraction."""
    rgb, depth = _file_index(directory, "rgb"), _file_index(directory, "depth")
    trajectory = np.loadtxt(directory / "groundtruth.txt")
    if scene == "cabinet":
        pairs = [cabinet_pair(rgb, depth, trajectory, time) for time in CABINET_GRID]
        return pairs, CABINET_INTRINSICS, CABINET_HOLDOUT
    if scene == "teddy":
        start = max(rgb[0][0], depth[0][0] - DEPTH_DELAY, trajectory[0, 0])
        end = min(rgb[-1][0], depth[-1][0] - DEPTH_DELAY, trajectory[-1, 0])
        times = np.linspace(start + 1.5, end - 1.5, 27)
        pairs = [cabinet_pair(rgb, depth, trajectory, time, DEPTH_DELAY, .02) for time in times]
        return pairs, INTRINSICS, TEDDY_HOLDOUT

    orbit = np.linspace(1305032354.826087, 1305032390.6, 23)
    times = sorted([FRONT, REAR, *(time for time in orbit if abs(time - REAR) >= .95 and abs(time - FRONT) >= .25)])
    pairs = [cabinet_pair(rgb, depth, trajectory, time, DEPTH_DELAY, .02) for time in times]
    holdout = tuple(index for index, pair in enumerate(pairs)
                    if any(abs(pair[2] - time) <= .06 for time in (REAR, *PLANT_SIDE_TIMES)))
    if len(holdout) != 3:
        raise ValueError("The original plant orbit must contain both side frames and the rear frame.")
    return pairs, INTRINSICS, holdout


def _tum(directory, scene):
    pairs, intrinsics, holdout = tum_pairs(directory, scene)
    paths, observations = [], []
    for rgb_name, depth_name, rgb_stamp, depth_stamp, pose in pairs:
        rotation = Rotation.from_quat(pose[4:]).as_matrix().T
        world_to_camera = np.eye(4)
        world_to_camera[:3, :3] = rotation
        world_to_camera[:3, 3] = -rotation @ pose[1:4]
        frame = _read_depth_frame(directory, rgb_name, depth_name, intrinsics, 5000.)
        observations.append(Observation(frame, world_to_camera, rgb_stamp, depth_stamp, float(pose[0])))
        paths.append(directory / rgb_name)
    return paths, observations, holdout


def _cabinet(directory):
    return _tum(directory, "cabinet")


def _redwood(directory):
    calibration = json.loads((directory / "camera_primesense.json").read_text())
    intrinsics = np.asarray(calibration["intrinsic_matrix"], dtype=float).reshape(3, 3).T
    entries = [line.split() for line in (directory / "rgbd.match").read_text().splitlines()
               if line.strip() and not line.startswith("#")]
    trajectory = (directory / "trajectory.log").read_text().splitlines()
    paths, observations = [], []
    for index, (depth_name, rgb_name) in enumerate(entries):
        transform = np.asarray([line.split() for line in trajectory[5*index + 1:5*index + 5]], dtype=float)
        frame = _read_depth_frame(directory, rgb_name, depth_name, intrinsics, 1000.)
        observations.append(Observation(frame, np.linalg.inv(transform), index, index, index))
        paths.append(directory / rgb_name)
    return paths, observations, REDWOOD_HOLDOUT


def _manifest(scene, paths, views, holdout):
    return {
        "scene": scene,
        "frames": [{"index": index, "rgb": path.name, "rgb_stamp": view.rgb_time,
                    "depth_stamp": view.depth_time, "pose_stamp": view.pose_time,
                    "set": "holdout" if index in holdout else "input"}
                   for index, (path, view) in enumerate(zip(paths, views, strict=True))],
    }


def _load_da3(run, input_paths, poses):
    details = json.loads((run / "run.json").read_text(encoding="utf8"))
    if details["images"] != [path.name for path in input_paths] or not details["dense"]:
        raise ValueError("DA3 must run on the fixed input RGB list with --dense.")
    if details["units"] != "m" or not ({"tsdf", "depth-grid", "tsdf-patches"} & details.keys()):
        raise ValueError("DA3 must export a calibrated metric point cloud and a surface mesh.")
    with np.load(run / "geometry.npz", allow_pickle=False) as geometry:
        original_poses = geometry["input_extrinsics"] if "input_extrinsics" in geometry else geometry["extrinsics"]
        if not np.allclose(original_poses[:, :3], poses[:, :3], atol=1e-5):
            raise ValueError("DA3 must use the frozen measured camera poses and metric scale.")
        transform = geometry["world_to_scene"]
        axes = transform[:3, :3]
        if not np.allclose(axes @ axes.T, np.eye(3), atol=1e-5):
            raise ValueError("Scene coordinates must preserve the scale of the measured camera trajectory.")
    vertex = PlyData.read(run / "scene.ply")["vertex"]
    xyz = np.column_stack((vertex["x"], vertex["y"], vertex["z"]))
    mesh = trimesh.load_scene(run / "surface.glb", process=False).to_geometry()
    return xyz, mesh, transform, details


def _fuse_sensor(frames, poses):
    from pipeline.tsdf import fuse_surface

    started = perf_counter()
    fusion = fuse_views(frames, poses, scale=1., dense=True)
    point_seconds = perf_counter() - started
    started = perf_counter()
    surface = fuse_surface(frames, poses, fusion)
    mesh = trimesh.Trimesh(vertices=surface.vertices, faces=surface.faces, process=False)
    details = {
        "point_seconds": round(point_seconds, 3), "surface_seconds": round(perf_counter() - started, 3),
        "retained_views": sum(not view["reason"] for view in fusion.views),
        "points": len(fusion.support), "faces": len(mesh.faces), "vertices": len(mesh.vertices),
    }
    return fusion.scene.layers[0].xyz, mesh, fusion.world_to_scene, details


def _capture_single(view, path, output, profile_name, resolution):
    """Infer on one photograph, calibrate its scale with its own registered depth only."""
    import torch
    from pipeline.config import load_profile
    from pipeline.depth import DepthEstimator
    from scripts.fuse_scene import BASE_MODEL, BASE_REVISION

    profile = load_profile("gpu16")
    if profile_name == "lab96":
        profile = replace(profile, depth_model=BASE_MODEL, depth_revision=BASE_REVISION, depth_resolution=756)
    resolution = resolution or (336 if profile_name == "gpu16" else profile.depth_resolution)
    started = perf_counter()
    source = view.frame
    estimator = DepthEstimator(profile)
    estimator.load()
    # A lone camera pose cannot resolve DA3's relative scale. Estimate one scalar
    # with registered depth from the source image; all holdout depth stays unseen.
    prediction = estimator.model.inference([source.rgb], process_res=resolution)
    predicted = np.asarray(prediction.depth[0], dtype=np.float32)
    height, width = predicted.shape
    source_height, source_width = source.depth.shape
    intrinsics = np.diag([width / source_width, height / source_height, 1.]) @ source.intrinsics
    measured = np.asarray(Image.fromarray(source.depth).resize((width, height), Image.Resampling.NEAREST))
    valid = np.isfinite(predicted) & (predicted > 0)
    if prediction.sky is not None:
        valid &= ~np.asarray(prediction.sky[0], dtype=bool)
    calibration = valid & (measured >= .5) & (measured <= 3.)
    if calibration.sum() < 100:
        raise ValueError("Too few registered source pixels to calibrate the single-view DA3 depth scale.")
    gain = float(np.median(measured[calibration] / predicted[calibration]))
    if prediction.conf is not None:
        confidence = np.asarray(prediction.conf[0])
        finite = valid & np.isfinite(confidence)
        if finite.any():
            valid = finite & (confidence >= np.quantile(confidence[finite], .20))
    frame = DepthMap(prediction.processed_images[0], predicted * gain, valid, intrinsics)
    xyz_world = coordinates(backproject(frame, frame.valid)[0], np.linalg.inv(view.world_to_camera))
    details = {
        "input_rgb": path.name, "model": profile.depth_model, "revision": profile.depth_revision,
        "resolution": resolution, "scale_from_registered_source_depth": gain,
        "scale_calibration_pixels": int(calibration.sum()), "points": len(xyz_world),
        "elapsed_s": round(perf_counter() - started, 3),
        "torch_peak_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
    }
    np.savez_compressed(output / "single-da3.npz", single_xyz_world=xyz_world, single_details=json.dumps(details))
    print(json.dumps(details, indent=2))


def _evaluate(points, mesh, world_to_scene, views, holdout, roi_dir, distance_range, single_world,
              *, match_sample_counts=None):
    from eval.mesh_projection import depth_scores, distance_checks, point_depth, triangle_depth

    scene_to_world = np.linalg.inv(world_to_scene)
    # Equal sample counts keep nearest-surface distance comparable to the point baseline.
    mesh_points = trimesh.sample.sample_surface(mesh, len(points), seed=521)[0]
    point_tree = cKDTree(points)
    mesh_tree = cKDTree(mesh_points)
    matched_trees = {count: cKDTree(trimesh.sample.sample_surface(mesh, count, seed=521)[0])
                     for count in set((match_sample_counts or {}).values()) if count != len(points)}
    single_tree = cKDTree(coordinates(single_world, world_to_scene)) if single_world is not None else None
    out = []
    for index in holdout:
        view = views[index]
        frame = view.frame
        target = frame.valid.copy()
        if distance_range:
            height, width = target.shape
            crop = np.zeros_like(target)
            crop[height // 8:height - height // 8, width // 8:width - width // 8] = True
            target &= crop & (frame.depth >= distance_range[0]) & (frame.depth <= distance_range[1])
        if roi_dir:
            with Image.open(roi_dir / f"{index}.png") as label:
                mask = np.asarray(label.convert("L")) > 0
            if mask.shape != target.shape:
                raise ValueError("Frozen ROI image size differs from the holdout depth image.")
            target &= mask
        if not target.any():
            raise ValueError("The evaluation ROI has no valid depth.")
        scene_to_camera = view.world_to_camera @ scene_to_world
        baseline_depth = point_depth(coordinates(points, scene_to_camera), frame.intrinsics, frame.depth.shape)
        surface_depth = triangle_depth(coordinates(mesh.vertices, scene_to_camera), mesh.faces,
                                       frame.intrinsics, frame.depth.shape)
        reference_xyz = backproject(frame, target)[0]
        reference_xyz = coordinates(reference_xyz, np.linalg.inv(scene_to_camera))

        baseline = depth_scores(baseline_depth, frame.depth, target)
        surface = depth_scores(surface_depth, frame.depth, target)
        comparisons = [(baseline, point_tree, baseline_depth), (surface, mesh_tree, surface_depth)]
        single = None
        if single_world is not None:
            single_depth = point_depth(coordinates(single_world, view.world_to_camera), frame.intrinsics,
                                       frame.depth.shape)
            single = depth_scores(single_depth, frame.depth, target)
            comparisons.append((single, single_tree, single_depth))
        for method, tree, zbuffer in comparisons:
            distance = tree.query(reference_xyz)[0]
            method["median_nearest_mm"] = round(1000*float(np.median(distance)), 4)
            method["nearest_within_3cm"] = round(float(np.mean(distance <= .03)), 6)
            method["span_measurements"] = distance_checks(zbuffer, frame.depth, target, frame.intrinsics)
        coverage_delta = surface["coverage_radius2"] - baseline["coverage_radius2"]
        foreground_delta = surface["false_foreground_radius2"] - baseline["false_foreground_radius2"]
        nearest_delta = surface["median_nearest_mm"] - baseline["median_nearest_mm"]
        out.append({
            "index": index, "target_pixels": int(target.sum()), "dense_points": baseline, "tsdf": surface,
            **({"single_da3": single} if single is not None else {}),
            "coverage_radius2_delta_pp": 100 * coverage_delta,
            "false_foreground_radius2_delta_pp": 100 * foreground_delta,
            "median_nearest_delta_mm": nearest_delta,
            "passes_strict_d14": coverage_delta >= .10 and foreground_delta <= .05 and nearest_delta <= 5.,
        })
        if match_sample_counts:
            distances = {count: round(1000 * float(np.median(tree.query(reference_xyz)[0])), 4)
                         for count, tree in matched_trees.items()}
            distances[len(points)] = surface["median_nearest_mm"]
            out[-1]["matched_sample_nearest_mm"] = {profile: distances[count]
                                                    for profile, count in match_sample_counts.items()}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=("cabinet", "plant", "teddy", "redwood"))
    parser.add_argument("directory", type=Path, help="Extracted registered RGB-D data.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true", help="Freeze the split and write DA3 reference cameras.")
    parser.add_argument("--da3-run", type=Path, help="Compare from one calibrated --dense --tsdf completion.")
    parser.add_argument("--roi-dir", type=Path, help="Use fixed per-holdout masks (INDEX.png) for an object-level score.")
    parser.add_argument("--capture-single", action="store_true", help="Run separate source-only DA3 for the baseline.")
    parser.add_argument("--single-da3", type=Path, help="Include the independently inferred single-da3.npz.")
    parser.add_argument("--profile", choices=("lab96", "gpu16"), default="gpu16", help="Single-view DA3 profile.")
    parser.add_argument("--resolution", type=int, help="Single-view network input resolution.")
    args = parser.parse_args()

    paths, views, holdout = (_redwood(args.directory) if args.scene == "redwood"
                             else _tum(args.directory, args.scene))
    train = [index for index in range(len(views)) if index not in holdout]
    poses = np.stack([views[index].world_to_camera for index in train])
    rgb_names = [paths[index] for index in train]
    frames = [views[index].frame for index in train]
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / "cameras.npz", extrinsics=poses, intrinsics=np.stack([frame.intrinsics for frame in frames]))
    (args.output / "rgb-files.txt").write_text("".join(f"{name}\n" for name in rgb_names), encoding="utf8")
    region_range = REGIONS.get(args.scene)
    region = {"central_fraction": .75 if region_range else 1., "depth_m": region_range,
              "additional_mask_directory": str(args.roi_dir) if args.roi_dir else None}
    manifest = {**_manifest(args.scene, paths, views, holdout), "reference_region": region}
    anchor = (min(train, key=lambda index: abs(views[index].rgb_time - FRONT)) if args.scene == "plant" else train[0])
    manifest["single_view_index"] = anchor
    (args.output / "split.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    if args.capture_single:
        _capture_single(views[anchor], paths[anchor], args.output, args.profile, args.resolution)
        return
    if args.prepare_only:
        return
    xyz, mesh, transform, details = (_load_da3(args.da3_run, rgb_names, poses) if args.da3_run
                                      else _fuse_sensor(frames, poses))
    single_world = single_details = None
    if args.single_da3:
        with np.load(args.single_da3, allow_pickle=False) as data:
            single_world = data["single_xyz_world"]
            single_details = json.loads(data["single_details"].item())
        if single_details["input_rgb"] != paths[anchor].name:
            raise ValueError("The independent single-view baseline must use the frozen source image.")
        if args.da3_run and any(single_details[key] != details[key] for key in ("model", "revision", "resolution")):
            raise ValueError("The single-view baseline must match the multi-view model and resolution.")
    result = {
        "scene": args.scene, "reference": "registered sensor depth and recorded camera trajectory",
        "input_depth": "DA3" if args.da3_run else "registered sensor depth",
        "input_views": len(train), "heldout_views": list(holdout), "method": details,
        "reference_region": region,
        **({"single_da3": single_details} if single_details is not None else {}),
        "frames": _evaluate(xyz, mesh, transform, views, holdout, args.roi_dir, region_range, single_world),
    }
    (args.output / "scores.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
