"""Fuse overlapping DA3 color/depth predictions into a shared point-cloud scene."""
from dataclasses import dataclass
import numpy as np

from .depth import DepthMap
from .pointcloud import backproject
from .scene import CAMERA_AXES, CAMERA_TO_VIEW, MAX_POINTS, Layer, Scene


@dataclass(frozen=True)
class Fusion:
    scene: Scene
    world_to_scene: np.ndarray
    support: np.ndarray
    views: tuple[dict, ...]
    voxel_size: float
    points_before_voxels: int


def camera_matrices(extrinsics: np.ndarray, count: int) -> np.ndarray:
    matrices = np.asarray(extrinsics, dtype=np.float64)
    if matrices.shape == (count, 3, 4):
        bottom = np.broadcast_to([0, 0, 0, 1], (count, 1, 4))
        matrices = np.concatenate((matrices, bottom), axis=1)
    if matrices.shape != (count, 4, 4) or not np.isfinite(matrices).all():
        raise ValueError("每张图须有一个有效的相机位姿。")
    rotations = matrices[:, :3, :3]
    if (not np.allclose(matrices[:, 3], [0, 0, 0, 1])
            or not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=0.04)
            or not np.allclose(np.linalg.det(rotations), 1, atol=0.04)):
        raise ValueError("相机位姿须为合法的世界到相机刚体变换。")
    return matrices


def _coordinates(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    return points @ transform[:3, :3].T + transform[:3, 3]


def _depth_agreement(points: np.ndarray, frame: DepthMap, valid: np.ndarray,
                     pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    projected = _coordinates(points, pose)
    z = projected[:, 2]
    pixels = projected @ frame.intrinsics.T
    xy = pixels[:, :2] / np.maximum(z[:, None], 1e-8)
    height, width = frame.depth.shape
    inside = (z > 0) & np.isfinite(xy).all(axis=1) & (xy[:, 0] >= -0.5) & (xy[:, 0] < width - 0.5)
    inside &= (xy[:, 1] >= -0.5) & (xy[:, 1] < height - 0.5)
    indices = np.flatnonzero(inside)
    u, v = np.rint(xy[indices]).astype(int).T
    observed = frame.depth[v, u]
    valid = valid[v, u]
    difference = z[indices] / np.maximum(observed, 1e-8) - 1
    agrees = indices[valid & (np.abs(difference) <= 0.11)]
    # A point behind a nearer observation can be occluded. A point in front
    # of a farther observation conflicts with the visible surface.
    conflicts = indices[valid & (difference < -0.11)]
    return agrees, conflicts


def fuse_views(frames: list[DepthMap], extrinsics: np.ndarray, confidence: np.ndarray | None = None,
               *, scale: float | None = None, max_per_view: int | None = None,
               dense: bool = False) -> Fusion:
    if len(frames) < 2:
        raise ValueError("多视角融合至少需要两张重叠照片。")
    if scale is not None and (not np.isfinite(scale) or scale <= 0):
        raise ValueError("实际尺度换算系数须为正的有限数。")
    if max_per_view is None:
        max_per_view = 160_000 if dense else 55_000
    if max_per_view < 1:
        raise ValueError("每个视角至少保留一个样本。")
    poses = camera_matrices(extrinsics, len(frames))
    try:
        inverse = np.linalg.inv(poses)
    except np.linalg.LinAlgError as error:
        raise ValueError("相机位姿无法求逆。") from error
    centers = inverse[:, :3, 3]
    gaps = np.linalg.norm(centers[:, None] - centers[None, :], axis=-1)
    if gaps.max() < 1e-6:
        raise ValueError("相机位置没有有效移动，请提供不同视点。")
    # A stationary camera can reveal more of the image through rotation,
    # but provides no new viewpoints on the same surface.
    gaps[gaps < 1e-6] = np.inf

    validity, samples = [], []
    for index, frame in enumerate(frames):
        valid = frame.valid & np.isfinite(frame.depth) & (frame.depth > 0)
        if confidence is not None:
            scores = confidence[index]
            finite = valid & np.isfinite(scores)
            if finite.any():
                valid = finite & (scores >= np.quantile(scores[finite], 0.20))
        xyz, colors = backproject(frame, valid)
        if len(xyz) > max_per_view:
            indices = np.linspace(0, len(xyz) - 1, max_per_view, dtype=int)
            xyz, colors = xyz[indices], colors[indices]
        validity.append(valid)
        samples.append((_coordinates(xyz, inverse[index]), colors))

    # Validate overlap in both directions before joining camera groups.
    # An unrelated group may overlap internally while floating apart from the main scene.
    empty = np.array([not len(world) for world, _ in samples])
    gaps[empty, :] = np.inf
    gaps[:, empty] = np.inf
    candidate_pairs = {tuple(sorted((index, int(other))))
                       for index in range(len(frames))
                       for other in np.argsort(gaps[index], kind="stable")[:4]
                       if np.isfinite(gaps[index, other])}
    matches = [{} for _ in frames]
    for left, right in sorted(candidate_pairs):
        a, b = samples[left][0], samples[right][0]
        a_to_b = _depth_agreement(a, frames[right], validity[right], poses[right])
        b_to_a = _depth_agreement(b, frames[left], validity[left], poses[left])
        if len(a_to_b[0]) >= .05 * len(a) and len(b_to_a[0]) >= .05 * len(b):
            matches[left][right], matches[right][left] = a_to_b, b_to_a

    remaining = set(range(len(frames)))
    components = []
    while remaining:
        pending = {min(remaining)}
        group = set()
        while pending:
            index = pending.pop()
            group.add(index)
            pending.update(matches[index].keys() - group)
        components.append(group)
        remaining.difference_update(group)
    component = max(components, key=lambda group: (len(group), -min(group)))
    if len(component) < 2:
        raise ValueError("可配准的视角不足。请增加视野重叠，避免拍摄期间移动物体。")

    output_frame = np.diag([*CAMERA_TO_VIEW, 1]) @ poses[min(component)]
    if scale is not None:
        output_frame[:3] *= scale
    point_sets, color_sets, support_sets, view_stats = [], [], [], []
    for index, (world, colors) in enumerate(samples):
        supported = np.ones(len(world), dtype=np.uint8)
        conflicts = np.zeros(len(world), dtype=bool)
        for agrees, disagrees in matches[index].values():
            supported[agrees] += 1
            conflicts[disagrees] = True
        overlap = float(np.count_nonzero(supported >= 2) / max(len(world), 1))
        keep = ~conflicts | (supported >= 2)
        usable = index in component
        reason = "" if usable else ("与主视角组缺少深度重叠" if matches[index] else "可验证的深度重叠不足")
        view_stats.append({
            "index": index, "tested": len(world), "overlap": round(overlap, 4),
            "verified_with": sorted(matches[index]),
            "kept": int(keep.sum()) if usable else 0, "reason": reason,
        })
        if usable:
            point_sets.append(_coordinates(world[keep], output_frame))
            color_sets.append(colors[keep])
            support_sets.append(supported[keep])
    xyz = np.concatenate(point_sets)
    rgb = np.concatenate(color_sets)
    support = np.concatenate(support_sets)
    bounds = np.quantile(xyz, (0.02, 0.98), axis=0)
    # Halve the voxel edge in dense mode to retain close, distinct surface samples.
    divisions = 620 if dense else 310
    voxel = max(float(np.linalg.norm(bounds[1] - bounds[0]) / divisions), 1e-9)
    cells = np.floor((xyz - bounds[0]) / voxel)
    # Prefer the measurement supported by more views in each occupied cell.
    priority = np.argsort(-support.astype(int), kind="stable")
    _, positions = np.unique(cells[priority], axis=0, return_index=True)
    selected = priority[positions]
    if len(selected) > MAX_POINTS:
        selected = selected[np.linspace(0, len(selected) - 1, MAX_POINTS, dtype=int)]
    units, source = ("m", "user-calibrated") if scale is not None else ("relative", "multiview")
    scene = Scene((Layer("多视角融合", xyz[selected].astype(np.float32), rgb[selected]),), units, CAMERA_AXES, source)
    return Fusion(scene, output_frame, support[selected], tuple(view_stats), voxel, len(xyz))
