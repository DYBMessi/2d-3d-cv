from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

from .depth import DepthMap
from .vlm import Target


PREVIEW_MODES = ("scene", "focus", "trim")
PLY_VERTEX_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"),
])


@dataclass(frozen=True)
class PointCloud:
    xyz: np.ndarray
    rgb: np.ndarray
    target: np.ndarray


def target_region(depth: DepthMap, target: Target) -> np.ndarray:
    height, width = depth.depth.shape
    seed_x = round(target.point[0] * (width - 1))
    seed_y = round(target.point[1] * (height - 1))
    if target.box:
        left, top, right, bottom = target.box
        x0, x1 = int(left * (width - 1)), int(np.ceil(right * (width - 1))) + 1
        y0, y1 = int(top * (height - 1)), int(np.ceil(bottom * (height - 1))) + 1
    else:
        radius = max(2, round(min(width, height) * 0.18))
        x0, x1 = max(0, seed_x - radius), min(width, seed_x + radius + 1)
        y0, y1 = max(0, seed_y - radius), min(height, seed_y + radius + 1)

    region = np.zeros_like(depth.valid)
    local_valid = depth.valid[y0:y1, x0:x1]
    ys, xs = np.nonzero(local_valid)
    if not len(xs):
        return region

    local_depth = depth.depth[y0:y1, x0:x1]
    nearest = np.argmin((xs + x0 - seed_x) ** 2 + (ys + y0 - seed_y) ** 2)
    seed_depth = local_depth[ys[nearest], xs[nearest]]
    close_depth = local_valid & (np.abs(local_depth - seed_depth) <= seed_depth * 0.16)
    components, _ = ndimage.label(close_depth)
    region[y0:y1, x0:x1] = components == components[ys[nearest], xs[nearest]]
    return region


def backproject(depth: DepthMap, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v, u = np.nonzero(mask & depth.valid)
    z = depth.depth[v, u]
    fx, fy = depth.intrinsics[0, 0], depth.intrinsics[1, 1]
    cx, cy = depth.intrinsics[0, 2], depth.intrinsics[1, 2]
    xyz = np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z)).astype(np.float32)
    return xyz, depth.rgb[v, u]


def _target_points(depth: DepthMap, region: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray]:
    xyz, rgb = backproject(depth, region)
    if len(xyz) > limit:
        indices = np.linspace(0, len(xyz) - 1, limit, dtype=int)
        return xyz[indices], rgb[indices]
    return xyz, rgb


def build_cloud(
    depth: DepthMap, region: np.ndarray, max_points: int, context_depth_ratio: float | None = None,
) -> PointCloud:
    target_xyz, target_rgb = _target_points(depth, region, max_points // 2)
    background = ~region
    if context_depth_ratio is not None and len(target_xyz):
        limit = np.median(target_xyz[:, 2]) * context_depth_ratio
        background &= depth.depth <= limit
    background_xyz, background_rgb = backproject(depth, background)
    background_limit = max_points - len(target_xyz)
    if len(background_xyz) > background_limit:
        indices = np.linspace(0, len(background_xyz) - 1, background_limit, dtype=int)
        background_xyz, background_rgb = background_xyz[indices], background_rgb[indices]
    xyz = np.concatenate((target_xyz, background_xyz))
    rgb = np.concatenate((target_rgb, background_rgb))
    target = np.arange(len(xyz)) < len(target_xyz)
    return PointCloud(xyz, rgb, target)


def ply_header(vertex_count: int) -> bytes:
    return (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {vertex_count}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    ).encode("ascii")


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    vertices = np.empty(len(xyz), dtype=PLY_VERTEX_DTYPE)
    vertices["x"], vertices["y"], vertices["z"] = xyz.T
    vertices["red"], vertices["green"], vertices["blue"] = rgb.T
    with path.open("wb") as output:
        output.write(ply_header(len(vertices)))
        vertices.tofile(output)


def preview_selection(cloud: PointCloud, mode: str) -> np.ndarray:
    keep = np.ones(len(cloud.xyz), dtype=bool)
    target = cloud.xyz[cloud.target]
    if mode == "scene" or len(target) < 32:
        return keep
    depth = target[:, 2]
    far = depth > np.median(depth) * 3
    if 0 < far.mean() <= 0.05:
        keep[cloud.target] = ~far
        target = target[~far]
    if mode == "trim":
        return keep
    if mode != "focus":
        raise ValueError(f"Unknown preview mode: {mode}")
    lower, upper = np.quantile(target, (0.02, 0.98), axis=0)
    span = upper - lower
    visible_span = max(span[:2])
    scene_span = np.ptp(cloud.xyz[keep], axis=0).max()
    # Preserve the normal scene for substantial targets and stretched target geometry.
    if visible_span >= 0.22 * scene_span or np.ptp(target, axis=0).max() > 3.2 * max(span):
        return keep
    padding = np.maximum(0.43 * span, 0.42 * visible_span)
    local = keep & np.all((cloud.xyz >= lower - padding) & (cloud.xyz <= upper + padding), axis=1)
    return local if np.count_nonzero(local & cloud.target) >= 0.91 * len(target) else keep


def export_preview(cloud: PointCloud, path: Path, mode: str = "scene") -> int:
    keep = preview_selection(cloud, mode)
    xyz = cloud.xyz[keep] * np.array([1, -1, -1], dtype=np.float32)
    preview_rgb = cloud.rgb[keep].copy()
    target = cloud.target[keep]
    preview_rgb[~target] = preview_rgb[~target] * 0.56 + np.array([47, 52, 61]) * 0.44
    preview_rgb[target] = preview_rgb[target] * 0.64 + np.array([255, 172, 73]) * 0.36
    write_ply(path, xyz, preview_rgb)
    return len(xyz)


def export_cloud(cloud: PointCloud, directory: Path, preview_mode: str = "scene") -> tuple[Path, Path]:
    scene_path, target_path = directory / "scene.ply", directory / "target.ply"
    export_preview(cloud, scene_path, preview_mode)
    target = cloud.target
    # Use the same coordinate convention for both outputs.
    _write_target(target_path, cloud.xyz[target], cloud.rgb[target])
    return scene_path, target_path


def export_target(depth: DepthMap, region: np.ndarray, max_points: int, path: Path) -> None:
    _write_target(path, *_target_points(depth, region, max_points // 2))


def _write_target(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    write_ply(path, xyz * np.array([1, -1, -1], dtype=np.float32), rgb)
