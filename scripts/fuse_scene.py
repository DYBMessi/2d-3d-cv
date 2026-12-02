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
LARGE_MODEL = "depth-anything/DA3-LARGE-1.1"
LARGE_REVISION = "0e109ae307c5982f319a67cf6f9f99ccdc0ec97c"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=("lab96", "gpu16"), default="lab96")
    parser.add_argument("--depth-backbone", choices=("profile", "large"), default="profile",
                        help="Use the measured high-quality DA3 Large 1.1 reconstruction backbone.")
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--dense", action="store_true", help="Keep more source samples with half-size fusion voxels.")
    mesh = parser.add_mutually_exclusive_group()
    mesh.add_argument("--tsdf", dest="surface_method", action="store_const", const="tsdf",
                      help="Also export a continuous surface from overlapping depths.")
    mesh.add_argument("--surface-method", choices=("tsdf", "depth-grid", "tsdf-patches"),
                      help="Export volume fusion, a supported depth grid, or volume fusion with supported patches.")
    parser.add_argument("--memory-gib", type=float)
    parser.add_argument("--meters-per-unit", type=float, help="Use only with an independently determined scale.")
    parser.add_argument("--cameras", type=Path, help="NPZ containing intrinsics and world-to-camera extrinsics.")
    parser.add_argument("--stereo-refine", action="store_true",
                        help="Check predicted depth against stereo matches from calibrated RGB inputs.")
    parser.add_argument("--distortion", type=float, nargs=5, metavar=("K1", "K2", "P1", "P2", "K3"),
                        help="Optional OpenCV distortion for the input color camera in stereo refinement.")
    args = parser.parse_args()
    if not 2 <= len(args.images) <= 24:
        parser.error("Provide 2–24 overlapping images.")
    if (args.stereo_refine or args.surface_method == "depth-grid") and (
            args.cameras is None or args.meters_per_unit != 1.):
        parser.error("Stereo refinement and the depth grid require calibrated cameras already in meters.")
    if args.surface_method == "tsdf-patches" and not args.stereo_refine:
        parser.error("Supported TSDF patches require --stereo-refine.")
    if args.distortion and (not args.stereo_refine or not np.isfinite(args.distortion).all()):
        parser.error("Provide finite lens coefficients with --stereo-refine.")
    profile = load_profile("gpu16")
    if args.profile == "lab96":
        profile = replace(profile, depth_model=BASE_MODEL, depth_revision=BASE_REVISION, depth_resolution=756)
    if args.depth_backbone == "large":
        profile = replace(profile, depth_model=LARGE_MODEL, depth_revision=LARGE_REVISION,
                          depth_resolution=756 if args.profile == "lab96" else 630)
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
    poses, confidence = output.extrinsics, output.conf
    stereo_info = None
    try:
        if args.stereo_refine:
            from pipeline.mvs_depth import correct_calibrated_depth

            stereo_resolution, planes = (448, 144) if args.profile == "gpu16" else (560, 176)
            frames, poses, stereo_info = correct_calibrated_depth(
                images, kwargs["intrinsics"], kwargs["extrinsics"], frames,
                distortion=args.distortion, resolution=stereo_resolution, planes=planes,
            )
            confidence = None
        fusion = fuse_views(frames, poses, confidence, scale=args.meters_per_unit, dense=args.dense)
    except ValueError as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    write_ply(args.output / "scene.ply", *combine(fusion.scene))
    write_scene_bundle(fusion.scene, args.output)
    original = {"input_extrinsics": kwargs["extrinsics"]} if stereo_info is not None else {}
    np.savez_compressed(args.output / "geometry.npz", depth=np.stack([frame.depth for frame in frames]),
                        intrinsics=np.stack([frame.intrinsics for frame in frames]), extrinsics=poses,
                        world_to_scene=fusion.world_to_scene, point_support=fusion.support, **original)
    surface_details = None
    if args.surface_method:
        from pipeline.tsdf import export_scene_surface, export_surface, fuse_surface

        surface_started = perf_counter()
        try:
            reference = next(row["index"] for row in fusion.views if not row["reason"])
            if args.surface_method != "depth-grid":
                surface = fuse_surface(frames, poses, fusion, confidence)
                extra = {}
                if args.surface_method == "tsdf-patches":
                    from pipeline.supported_surface import extend_with_supported_patches, supported_mesh

                    grid, _ = supported_mesh(frames, poses, fusion.world_to_scene, step=2)
                    surface, count = extend_with_supported_patches(surface, grid)
                    extra["patch_faces"] = count
                surface_details = export_surface(surface, fusion, frames[reference], args.output,
                                                 method=args.surface_method)
                surface_details.update(extra)
            else:
                from pipeline.supported_surface import supported_mesh

                step = max(1, round(frames[reference].depth.shape[1] / 190))
                grid, views = supported_mesh(frames, poses, fusion.world_to_scene, step=step)
                surface_details = export_scene_surface(grid.vertices, grid.faces, grid.visual.vertex_colors[:, :3],
                                                       fusion, frames[reference], args.output, method="depth-grid")
                surface_details.update({"step": step, "views": views})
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
        details[args.surface_method] = surface_details
    if stereo_info is not None:
        details["stereo_refinement"] = stereo_info
    (args.output/"run.json").write_text(json.dumps(details, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(details, ensure_ascii=False))
    if surface_details is not None and "error" in surface_details:
        parser.exit(1, f"表面导出失败。已保留融合点云。{surface_details['error']}\n")


if __name__ == "__main__":
    main()
