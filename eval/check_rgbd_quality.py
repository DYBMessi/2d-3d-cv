"""Reuse frozen TUM references to test calibrated RGB-D reconstruction against RGB baselines."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from plyfile import PlyData
import trimesh

from eval.check_tsdf_real import REGIONS, _evaluate, _manifest, _tum, tum_pairs


def compare(base: list[dict], sensor: list[dict], *, profile: str | None = None) -> dict:
    if [(row["index"], row["target_pixels"]) for row in base] != [
        (row["index"], row["target_pixels"]) for row in sensor
    ]:
        raise ValueError("Scoring requires the same held-out indexes and pixel counts.")
    coverage = [
        100. * (new["tsdf"]["coverage_radius2"] - old["dense_points"]["coverage_radius2"])
        for old, new in zip(base, sensor, strict=True)
    ]
    foreground = [
        100. * (new["tsdf"]["false_foreground_radius2"] - old["dense_points"]["false_foreground_radius2"])
        for old, new in zip(base, sensor, strict=True)
    ]
    nearest = [
        (new["matched_sample_nearest_mm"][profile] if profile is not None else new["tsdf"]["median_nearest_mm"])
        - old["dense_points"]["median_nearest_mm"]
        for old, new in zip(base, sensor, strict=True)
    ]
    delta = mean(coverage), mean(foreground), mean(nearest)
    return {"coverage_radius2_pp": delta[0], "false_foreground_pp": delta[1], "nearest_mm": delta[2],
            "passes_original_gate": delta[0] >= 10. and delta[1] <= 5. and delta[2] <= 5.}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=tuple(REGIONS))
    parser.add_argument("directory", type=Path, help="Extracted registered TUM data.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rgbd-run", type=Path, help="Metric RGB-D reconstruction made with scripts.fuse_rgbd.")
    parser.add_argument("--prepare-only", action="store_true", help="Only save training lists and camera calibration.")
    args = parser.parse_args()
    if not args.prepare_only and args.rgbd_run is None:
        parser.error("Score a reconstruction with --rgbd-run, or export training lists with --prepare-only.")
    paths, observations, holdout = _tum(args.directory, args.scene)
    camera_samples, _, _ = tum_pairs(args.directory, args.scene)
    train = [i for i in range(len(paths)) if i not in holdout]
    rgb = [paths[i] for i in train]
    depth = [args.directory / camera_samples[i][1] for i in train]
    poses = np.stack([observations[i].world_to_camera for i in train])
    intrinsics = np.stack([observations[i].frame.intrinsics for i in train])
    if args.prepare_only:
        args.output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output / "cameras.npz", intrinsics=intrinsics, extrinsics=poses)
        for name, members in (("rgb-files.txt", rgb), ("depth-files.txt", depth)):
            (args.output / name).write_text("".join(f"{path}\n" for path in members), encoding="utf8")
        return

    run = args.rgbd_run
    details = json.loads((run / "run.json").read_text(encoding="utf8"))
    if (details["source"] != "registered sensor depth" or details["units"] != "m"
            or details["images"] != [path.name for path in rgb]
            or details["depth_images"] != [path.name for path in depth]):
        raise ValueError("The RGB-D reconstruction must use exactly the frozen training RGB and depth lists.")
    with np.load(run / "geometry.npz", allow_pickle=False) as geometry:
        if not np.allclose(geometry["extrinsics"], poses) or not np.allclose(geometry["intrinsics"], intrinsics):
            raise ValueError("The RGB-D reconstruction must use the frozen metric camera calibration.")
        transform = geometry["world_to_scene"]
    points = PlyData.read(run / "scene.ply")["vertex"]
    xyz = np.column_stack([points[key] for key in ("x", "y", "z")])
    mesh = trimesh.load_scene(run / "surface.glb", process=False).to_geometry()
    published = json.loads(Path(__file__).with_name("tsdf_real_checks.json").read_text(encoding="utf8"))
    dataset = published["datasets"][args.scene]
    manifest = _manifest(args.scene, paths, observations, holdout)
    if manifest["frames"] != dataset["split"]["frames"]:
        raise ValueError("The selected frames differ from the original evaluation split.")
    rgb_baselines = published["results"][args.scene]
    sample_counts = {profile: rgb_baselines[profile]["method"]["points"] for profile in ("gpu16", "lab96")}
    frames = _evaluate(xyz, mesh, transform, observations, holdout, None, REGIONS[args.scene], None,
                       match_sample_counts=sample_counts)
    reference = {profile: compare(rgb_baselines[profile]["frames"], frames, profile=profile)
                 for profile in sample_counts}
    result = {"scene": args.scene, "training_views": len(train), "source": details["source"],
              "holdout_indices": list(holdout), "method": details,
              "against_original_da3_dense": reference, "against_sensor_dense": compare(frames, frames),
              "matched_mesh_sample_counts": sample_counts,
              "frames": frames}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "scores.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps({key: value for key, value in result.items() if key != "frames"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
