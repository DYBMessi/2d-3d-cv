"""Fuse calibrated color images and their registered depth maps into a metric scene."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image

from pipeline.depth import DepthMap
from pipeline.multiview import camera_matrices, fuse_views
from pipeline.pointcloud import write_ply
from pipeline.scene import combine, write_scene_bundle
from pipeline.tsdf import export_surface, fuse_surface


def read_frame(color_path: Path, depth_path: Path, intrinsics: np.ndarray,
               units_per_meter: float, limits: tuple[float, float]) -> DepthMap:
    with Image.open(color_path) as color_image, Image.open(depth_path) as depth_image:
        if depth_image.mode not in ("I", "I;16", "I;16L", "I;16B", "F"):
            raise ValueError(f"深度图需要 16 位整数或浮点单通道数据：{depth_path.name}")
        if color_image.size != depth_image.size:
            raise ValueError(f"已配准的彩照与深度图尺寸须一致：{color_path.name} / {depth_path.name}")
        color = np.asarray(color_image.convert("RGB"))
        depth = np.asarray(depth_image, dtype=np.float32) / units_per_meter
    valid = np.isfinite(depth) & (depth > 0) & (depth >= limits[0]) & (depth <= limits[1])
    return DepthMap(color, depth, valid, intrinsics)


def read_cameras(path: Path, count: int) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        intrinsics = np.asarray(data["intrinsics"], dtype=np.float64)
        poses = camera_matrices(data["extrinsics"], count)
    if (intrinsics.shape != (count, 3, 3) or not np.isfinite(intrinsics).all()
            or np.any(intrinsics[:, (0, 1), (0, 1)] <= 0)
            or not np.allclose(intrinsics[:, 2], [0, 0, 1])
            or not np.allclose(intrinsics[:, (0, 1), (1, 0)], 0)):
        raise ValueError("每帧需要与深度图匹配的无偏斜 3×3 相机内参。")
    return intrinsics, poses


def reconstruct(colors: list[Path], depths: list[Path], cameras: Path, units_per_meter: float,
                limits: tuple[float, float], output: Path) -> dict:
    started = perf_counter()
    intrinsics, poses = read_cameras(cameras, len(colors))
    frames = [read_frame(color, depth, camera, units_per_meter, limits)
              for color, depth, camera in zip(colors, depths, intrinsics, strict=True)]
    fusion = fuse_views(frames, poses, scale=1., dense=True)
    surface = fuse_surface(frames, poses, fusion, measured_depth=True)
    reference = next(row["index"] for row in fusion.views if row["kept"])
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        write_ply(stage / "scene.ply", *combine(fusion.scene))
        write_scene_bundle(fusion.scene, stage)
        np.savez_compressed(stage / "geometry.npz", intrinsics=intrinsics, extrinsics=poses,
                            world_to_scene=fusion.world_to_scene, point_support=fusion.support)
        mesh_details = export_surface(surface, fusion, frames[reference], stage, method="rgbd")
        result = {"source": "registered sensor depth", "units": "m", "depth_units_per_meter": units_per_meter,
                  "depth_limits_m": list(limits) if np.isfinite(limits[1]) else [limits[0], None],
                  "images": [path.name for path in colors], "depth_images": [path.name for path in depths],
                  "points": len(fusion.support), "views": fusion.views, "tsdf": mesh_details,
                  "elapsed_s": round(perf_counter() - started, 3)}
        (stage / "run.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
        for name in ("scene.ply", "scene.zip", "surface.ply", "surface.glb", "geometry.npz", "run.json"):
            (stage / name).replace(output / name)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path, nargs="+", required=True, help="Color images in capture order.")
    parser.add_argument("--depth", type=Path, nargs="+", required=True, help="Registered single-channel depth maps in that order.")
    parser.add_argument("--cameras", type=Path, required=True, help="NPZ with intrinsics and metric world-to-camera extrinsics.")
    parser.add_argument("--depth-units-per-meter", type=float, required=True, help="Depth pixel value that represents one meter.")
    parser.add_argument("--depth-range", type=float, nargs=2, metavar=("NEAR", "FAR"), help="Optional valid sensor range in meters.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.rgb) != len(args.depth) or not 2 <= len(args.rgb) <= 24:
        parser.error("Provide 2–24 matching RGB and depth pairs.")
    if not np.isfinite(args.depth_units_per_meter) or args.depth_units_per_meter <= 0:
        parser.error("Depth units per meter must be finite and positive.")
    if args.depth_range and (not np.isfinite(args.depth_range).all() or not 0 <= args.depth_range[0] < args.depth_range[1]):
        parser.error("Provide finite depth limits with 0 <= NEAR < FAR.")
    limits = tuple(args.depth_range) if args.depth_range else (0., np.inf)
    try:
        result = reconstruct(args.rgb, args.depth, args.cameras, args.depth_units_per_meter, limits, args.output)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
