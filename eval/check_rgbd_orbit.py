"""Evaluate depth coverage at a held-out rear view of TUM freiburg1_plant."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from pipeline.depth import DepthMap
from pipeline.multiview import fuse_views
from pipeline.pointcloud import backproject


# TUM RGB-D benchmark paper, Table II. Depth is registered to the color camera.
INTRINSICS = np.array([[517.3, 0., 318.6], [0., 516.5, 255.3], [0., 0., 1.]])
# Section VI-D reports that uncorrected depth timestamps arrive about 20 ms later.
DEPTH_DELAY = .02
FRONT = 1305032365.026354
REAR = 1305032381.198441
CROP = (40, 170, 325, 480)
TOLERANCE_METERS = .03


@dataclass(frozen=True)
class Observation:
    frame: DepthMap
    world_to_camera: np.ndarray
    rgb_time: float
    depth_time: float
    pose_time: float


def _file_index(directory, stream):
    rows = []
    for line in (directory / f"{stream}.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            timestamp, path = line.split(maxsplit=1)
            rows.append((float(timestamp), path))
    return sorted(rows)


def observations(directory, times):
    rgb, depth = _file_index(directory, "rgb"), _file_index(directory, "depth")
    trajectory = np.loadtxt(directory / "groundtruth.txt")
    for requested in times:
        # Triplets must pass temporal association even near a missing Kinect frame.
        pair = None
        for stamp_rgb, rgb_name in sorted(rgb, key=lambda row: abs(row[0] - requested)):
            if abs(stamp_rgb - requested) > .25:
                break
            stamp_depth, depth_name = min(depth, key=lambda row: abs(row[0] - DEPTH_DELAY - stamp_rgb))
            capture_time = stamp_depth - DEPTH_DELAY
            pose = trajectory[np.argmin(np.abs(trajectory[:, 0] - capture_time))]
            if abs(stamp_rgb - capture_time) <= .02 and abs(pose[0] - capture_time) <= .02:
                pair = rgb_name, depth_name
                break
        if pair is None:
            raise ValueError(f"No synchronized Kinect and motion-capture triplet near {requested:.3f}")
        with Image.open(directory / pair[0]) as image, Image.open(directory / pair[1]) as distance:
            color = np.asarray(image.convert("RGB"))
            meters = np.asarray(distance, dtype=np.float32) / 5000.
        rotation = Rotation.from_quat(pose[4:]).as_matrix().T
        world_to_camera = np.eye(4)
        world_to_camera[:3, :3], world_to_camera[:3, 3] = rotation, -rotation @ pose[1:4]
        yield Observation(DepthMap(color, meters, meters > 0, INTRINSICS), world_to_camera,
                          stamp_rgb, stamp_depth, float(pose[0]))


def coordinates(points, transform):
    return points @ transform[:3, :3].T + transform[:3, 3]


def score(world_points, rear, target):
    points = coordinates(world_points, rear.world_to_camera)
    visible = points[points[:, 2] > 0]
    pixel_coords = visible @ rear.frame.intrinsics.T
    xy = pixel_coords[:, :2] / visible[:, 2, None]
    h, w = rear.frame.depth.shape
    in_frame = np.all((xy >= -.5) & (xy < [w - .5, h - .5]), axis=1)
    x, y = np.rint(xy[in_frame]).astype(int).T
    zbuffer = np.full((h, w), np.inf)
    np.minimum.at(zbuffer, (y, x), visible[in_frame, 2])
    truth, _ = backproject(rear.frame, target)
    distances, _ = cKDTree(points).query(truth)
    pixel_matches = int(np.count_nonzero(np.abs(zbuffer[target] - rear.frame.depth[target]) <= TOLERANCE_METERS))
    point_matches = int(np.count_nonzero(distances <= TOLERANCE_METERS))
    expanded = minimum_filter(zbuffer, size=5, mode="constant", cval=np.inf)
    expanded_matches = int(np.count_nonzero(np.abs(expanded[target] - rear.frame.depth[target]) <= TOLERANCE_METERS))
    return {
        "covered_pixels": pixel_matches,
        "covered_points": point_matches,
        "pixel_coverage_fraction": round(pixel_matches / len(truth), 5),
        "pixel_coverage_fraction_with_2px_radius": round(expanded_matches / len(truth), 5),
        "point_coverage_fraction": round(point_matches / len(truth), 5),
        "median_nearest_point_m": round(float(np.median(distances)), 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path, help="Extracted rgbd_dataset_freiburg1_plant directory")
    parser.add_argument("--da3-inputs", type=Path, help="Save exact RGB paths and camera NPZ for scripts.fuse_scene.")
    parser.add_argument("--da3-output", type=Path, help="Score scripts.fuse_scene output made with the saved cameras.")
    args = parser.parse_args()
    orbit = np.linspace(1305032354.826087, 1305032390.6, 23)
    # Exclude near-duplicate frames adjacent to the rear evaluation exposure.
    orbit = sorted([FRONT, *(t for t in orbit if abs(t - REAR) >= .95 and abs(t - FRONT) >= .25)])
    views = list(observations(args.sequence, orbit))
    front = views[orbit.index(FRONT)]
    rear = next(observations(args.sequence, [REAR]))
    rear_gap = min(abs(view.depth_time - rear.depth_time) for view in views)
    if rear_gap < .5:
        raise ValueError("The reconstruction and held-out timestamps are too close")
    frames = [view.frame for view in views]
    poses = np.stack([view.world_to_camera for view in views])
    rgb_index = dict(_file_index(args.sequence, "rgb"))
    paths = [args.sequence / rgb_index[view.rgb_time] for view in views]
    if args.da3_inputs:
        args.da3_inputs.mkdir(parents=True, exist_ok=True)
        (args.da3_inputs / "rgb-files.txt").write_text("".join(f"{path}\n" for path in paths), encoding="utf-8")
        intrinsics = np.stack([view.frame.intrinsics for view in views])
        np.savez(args.da3_inputs / "cameras.npz", intrinsics=intrinsics, extrinsics=poses)
    fusion = fuse_views(frames, poses, scale=1.)
    measured, _ = backproject(front.frame, front.frame.valid)
    single_world = coordinates(measured, np.linalg.inv(front.world_to_camera))
    fused_world = coordinates(fusion.scene.layers[0].xyz, np.linalg.inv(fusion.world_to_scene))

    # Fixed crop chosen from the held-out photo. Retain green leaves and blue pot
    # with valid nearby sensor depth, excluding the table and distant room.
    left, top, right, bottom = CROP
    r, g, b = rear.frame.rgb.astype(np.int16).transpose((2, 0, 1))
    plants = ((g > r + 8) & (g > b + 10)) | ((b > r + 24) & (b > g + 18))
    crop = np.zeros_like(plants)
    crop[top:bottom, left:right] = True
    target = crop & plants & rear.frame.valid & (rear.frame.depth < 1.05)
    if target.sum() < 1000:
        raise ValueError("Too few measured plant pixels in the fixed rear crop")
    result = {
        "dataset": "TUM RGB-D freiburg1_plant", "inputs": "registered Kinect depth and recorded camera poses",
        "front": [front.rgb_time, front.depth_time, front.pose_time],
        "rear": [rear.rgb_time, rear.depth_time, rear.pose_time],
        "rear_nearest_input_s": round(rear_gap, 3),
        "orbit_depth_timestamps": [view.depth_time for view in views],
        "crop_xyxy": CROP, "tolerance_m": TOLERANCE_METERS, "estimated_depth_timestamp_delay_s": DEPTH_DELAY,
        "rear_points": int(target.sum()),
        "single": score(single_world, rear, target),
        "fused": score(fused_world, rear, target),
        "views": fusion.views,
    }
    if args.da3_output:
        report = json.loads((args.da3_output / "run.json").read_text(encoding="utf-8"))
        with np.load(args.da3_output / "geometry.npz", allow_pickle=False) as geometry:
            if report["images"] != [path.name for path in paths] or not np.allclose(
                poses[:, :3], geometry["extrinsics"][:, :3], atol=1e-5,
            ):
                raise ValueError("DA3 output must use the same photographs and recorded camera poses")
            to_world = np.linalg.inv(geometry["world_to_scene"])
        vertex = PlyData.read(args.da3_output / "scene.ply")["vertex"]
        xyz = np.column_stack((vertex["x"], vertex["y"], vertex["z"]))
        result["da3"] = {
            **{key: report[key] for key in ("model", "resolution", "elapsed_s", "points", "torch_peak_mib")},
            **{key: report[key] for key in ("dense", "voxel_size", "points_before_voxels") if key in report},
            "input_views": len(paths),
            "retained_views": sum(view["kept"] > 0 for view in report["views"]),
            **score(coordinates(xyz, to_world), rear, target),
        }
        if "tsdf" in report:
            import trimesh
            from eval.mesh_projection import depth_scores, point_depth, triangle_depth

            mesh = trimesh.load_scene(args.da3_output / "surface.glb", process=False).to_geometry()
            world_to_rear = rear.world_to_camera @ to_world
            args_view = rear.frame.intrinsics, rear.frame.depth.shape
            point_image = point_depth(coordinates(xyz, world_to_rear), *args_view)
            mesh_image = triangle_depth(coordinates(mesh.vertices, world_to_rear), mesh.faces, *args_view)
            sample = PlyData.read(args.da3_output / "surface.ply")["vertex"]
            sample_xyz = np.column_stack((sample["x"], sample["y"], sample["z"]))
            result["surface_evaluation"] = {
                "settings": report["tsdf"],
                "points": depth_scores(point_image, rear.frame.depth, target),
                "mesh": depth_scores(mesh_image, rear.frame.depth, target),
                "sampled_mesh": score(coordinates(sample_xyz, to_world), rear, target),
            }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
