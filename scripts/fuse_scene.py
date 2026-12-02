"""Reconstruct a scene bundle from overlapping photographs with DA3."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from pipeline.config import load_profile
from pipeline.depth import DepthEstimator, DepthMap
from pipeline.multiview import camera_matrices, fuse_views
from pipeline.pointcloud import write_ply
from pipeline.run import read_image
from pipeline.scene import combine, write_scene_bundle


BASE_MODEL = "depth-anything/DA3-BASE"
BASE_REVISION = "f4a6c9b3c95e41c82048423d3493a81ec3fa810e"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=("lab96", "gpu16"), default="lab96")
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--dense", action="store_true", help="Keep more source samples with half-size fusion voxels.")
    parser.add_argument("--tsdf", action="store_true", help="Also export a continuous surface from overlapping depths.")
    parser.add_argument("--memory-gib", type=float)
    parser.add_argument("--meters-per-unit", type=float, help="Use only with an independently determined scale.")
    parser.add_argument("--cameras", type=Path, help="NPZ containing intrinsics and world-to-camera extrinsics.")
    args = parser.parse_args()
    if not 2 <= len(args.images) <= 24:
        parser.error("Provide 2–24 overlapping images.")
    profile = load_profile("gpu16")
    if args.profile == "lab96":
        profile = replace(profile, depth_model=BASE_MODEL, depth_revision=BASE_REVISION, depth_resolution=756)
    resolution = profile.depth_resolution if args.resolution is None else args.resolution
    if resolution < 28:
        parser.error("Resolution must be at least 28.")
    import torch

    if args.memory_gib is not None:
        fraction = args.memory_gib * 1024**3 / torch.cuda.get_device_properties(0).total_memory
        if not 0 < fraction <= 1:
            parser.error("The memory limit must fit on the selected GPU.")
        torch.cuda.set_per_process_memory_fraction(fraction, device=0)
    kwargs = {}
    if args.cameras:
        with np.load(args.cameras, allow_pickle=False) as cameras:
            kwargs["extrinsics"] = camera_matrices(cameras["extrinsics"], len(args.images))
            intrinsics = np.asarray(cameras["intrinsics"], dtype=np.float32)
            if intrinsics.shape != (len(args.images), 3, 3) or not np.isfinite(intrinsics).all():
                parser.error("Provide one finite 3×3 intrinsics matrix per image.")
            kwargs["intrinsics"] = intrinsics
    images = [np.asarray(read_image(path)[0]) for path in args.images]
    started = perf_counter()
    depth = DepthEstimator(profile)
    depth.load()
    output = depth.model.inference(images, process_res=resolution, **kwargs)
    if output.intrinsics is None or output.extrinsics is None:
        parser.error("The model returned no camera parameters.")
    frames = []
    for index, (rgb, values, intrinsics) in enumerate(
            zip(output.processed_images, output.depth, output.intrinsics, strict=True)):
        valid = np.isfinite(values) & (values > 0)
        if output.sky is not None:
            valid &= ~output.sky[index].astype(bool)
        frames.append(DepthMap(rgb, values, valid, intrinsics))
    try:
        fusion = fuse_views(frames, output.extrinsics, output.conf, scale=args.meters_per_unit, dense=args.dense)
    except ValueError as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    write_ply(args.output / "scene.ply", *combine(fusion.scene))
    write_scene_bundle(fusion.scene, args.output)
    np.savez_compressed(
        args.output / "geometry.npz", depth=output.depth, intrinsics=output.intrinsics,
        extrinsics=output.extrinsics, world_to_scene=fusion.world_to_scene, point_support=fusion.support,
    )
    surface_details = None
    if args.tsdf:
        from pipeline.tsdf import export_surface, fuse_surface

        surface_started = perf_counter()
        try:
            surface = fuse_surface(frames, output.extrinsics, fusion, output.conf)
            reference = next(row["index"] for row in fusion.views if not row["reason"])
            surface_details = export_surface(surface, fusion, frames[reference], args.output)
            surface_details["elapsed_s"] = round(perf_counter() - surface_started, 3)
        except (ValueError, OSError) as error:
            surface_details = {"error": str(error), "elapsed_s": round(perf_counter() - surface_started, 3)}
    details = {
        "model": profile.depth_model, "revision": profile.depth_revision, "resolution": resolution,
        "elapsed_s": round(perf_counter() - started, 3),
        "torch_peak_mib": round(torch.cuda.max_memory_allocated()/1024**2, 1),
        "dense": args.dense, "voxel_size": fusion.voxel_size, "points_before_voxels": fusion.points_before_voxels,
        "images": [path.name for path in args.images], "views": fusion.views,
        "reference_view": next(row["index"] for row in fusion.views if not row["reason"]),
        "points": len(fusion.support), "units": fusion.scene.units,
        "multi_supported_points": int(np.count_nonzero(fusion.support >= 2)),
    }
    if surface_details is not None:
        details["tsdf"] = surface_details
    (args.output/"run.json").write_text(json.dumps(details, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(details, ensure_ascii=False))
    if surface_details is not None and "error" in surface_details:
        parser.exit(1, f"TSDF 表面导出失败。已保留融合点云。{surface_details['error']}\n")


if __name__ == "__main__":
    main()
