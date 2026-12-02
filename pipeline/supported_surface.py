"""Triangulate calibrated depth maps while preserving depth discontinuities."""

from dataclasses import replace

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial import cKDTree
import trimesh

from .depth import DepthMap
from .multiview import camera_matrices
from .tsdf import Surface


def _project_depth(depth, intrinsics, transform, rays, source_depth):
    points = (rays @ transform[:3, :3].T) * source_depth[:, None] + transform[:3, 3]
    projected = points @ intrinsics.T
    pixels = projected[:, :2] / np.maximum(points[:, 2:3], 1e-8)
    height, width = depth.shape
    inside = ((points[:, 2] > 0) & (pixels[:, 0] >= -.5) & (pixels[:, 0] < width - .5)
              & (pixels[:, 1] >= -.5) & (pixels[:, 1] < height - .5))
    indices = np.flatnonzero(inside)
    x, y = np.rint(pixels[indices]).astype(int).T
    return indices, points[indices, 2], depth[y, x]


def _edge_safe_depth(frame):
    valid = frame.valid & np.isfinite(frame.depth) & (frame.depth > 0)
    high = maximum_filter(np.where(valid, frame.depth, -np.inf), size=3)
    low = minimum_filter(np.where(valid, frame.depth, np.inf), size=3)
    return np.where(valid & (high - low <= np.maximum(.02, .04 * frame.depth)), frame.depth, np.nan)


def _supported_vertices(frame, nearby, relative, observations, step, support_min, conflict, max_jump, correction):
    height, width = frame.depth.shape
    xx, yy = np.meshgrid(np.arange(0, width, step), np.arange(0, height, step))
    grid_shape = xx.shape
    depth = frame.depth[yy, xx].ravel()
    rgb = frame.rgb[yy, xx].reshape(-1, 3)
    indices = np.flatnonzero(frame.valid[yy, xx].ravel() & (depth > 0) & np.isfinite(depth))
    pixels = np.column_stack((xx.ravel()[indices], yy.ravel()[indices], np.ones(len(indices))))
    rays = (pixels @ np.linalg.inv(frame.intrinsics).T).astype(np.float32)
    depth = depth[indices].astype(np.float32)

    votes = np.zeros(len(depth), dtype=np.uint8)
    vetoes = np.zeros_like(votes)
    consistency = []
    for other in nearby:
        measured_depth, intrinsics = observations[other]
        transform = relative[other]
        seen, prediction, measured = _project_depth(measured_depth, intrinsics, transform, rays, depth)
        tolerance = np.maximum(.008, np.abs(prediction) * max_jump)
        residual = measured - prediction
        agrees = np.abs(residual) <= tolerance
        votes[seen[agrees]] += 1
        # A farther source point can be occluded. A closer source point can
        # contradict the empty region in front of a measured surface.
        vetoes[seen[residual > np.maximum(.024, 2 * tolerance)]] += 1
        if correction:
            refined = np.full(len(depth), np.nan, dtype=np.float32)
            supported = seen[agrees]
            slope = rays[supported] @ transform[2, :3]
            stable = slope > .25
            refined[supported[stable]] = depth[supported[stable]] + residual[agrees][stable] / slope[stable]
            consistency.append(refined)

    keep = votes >= support_min
    if conflict:
        keep &= (vetoes < 2) | (votes >= vetoes)
    if consistency:
        estimates = np.stack(consistency)
        inferred = np.nansum(estimates, axis=0) / np.maximum(1, np.isfinite(estimates).sum(axis=0))
        measured = (inferred > 0) & keep
        depth[measured] = depth[measured] * (1 - correction) + inferred[measured] * correction

    retained = indices[keep]
    xyz = rays[keep] * depth[keep, None]
    grid_depth = np.full(xx.size, np.inf, dtype=np.float32)
    grid_depth[retained] = depth[keep]
    ids = np.full(xx.size, -1, dtype=np.int32)
    ids[retained] = np.arange(len(retained), dtype=np.int32)
    return xyz, rgb[retained], grid_depth.reshape(grid_shape), ids.reshape(grid_shape), votes, vetoes


def _faces(depth, ids, max_jump, step):
    a, b, c, d = depth[:-1, :-1], depth[:-1, 1:], depth[1:, :-1], depth[1:, 1:]
    ai, bi, ci, di = ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]
    with np.errstate(invalid="ignore"):
        diagonal = (np.abs(a - d) <= np.abs(b - c)) | ~(np.isfinite(b) & np.isfinite(c))
    choices = (((a, b, d), (ai, bi, di)), ((a, d, c), (ai, di, ci)),
               ((a, b, c), (ai, bi, ci)), ((b, d, c), (bi, di, ci)))
    triangles = []
    for index, (corners, corner_ids) in enumerate(choices):
        low = np.minimum.reduce(corners)
        high = np.maximum.reduce(corners)
        with np.errstate(invalid="ignore"):
            valid = np.isfinite(high) & (high - low <= np.maximum(.008, low * max_jump * step))
        valid &= diagonal if index < 2 else ~diagonal
        triangles.append(np.column_stack([arr[valid] for arr in corner_ids]))
    return np.concatenate(triangles)


def supported_mesh(frames: list[DepthMap], extrinsics: np.ndarray, scene_transform: np.ndarray, *,
                   support_min: int = 1, step: int = 3, conflict: bool = True, max_jump: float = .022,
                   correction: float = .45, neighbors: int = 8) -> tuple[trimesh.Trimesh, list[dict]]:
    """Build camera-local triangles from jointly observed depths in metric units."""
    if len(frames) < 2 or not 1 <= support_min <= neighbors <= 254 or step < 1:
        raise ValueError("曲面需有至少两张照片，步长和支持视角数量须为正数。")
    if not 0 < max_jump <= .2 or not 0 <= correction <= 1:
        raise ValueError("深度连续性和修正权重超出有效范围。")
    poses = camera_matrices(extrinsics, len(frames))
    inverse = np.linalg.inv(poses)
    centers = inverse[:, :3, 3]
    baselines = np.linalg.norm(centers[:, None] - centers[None, :], axis=-1)
    angles = poses[:, 2, :3] @ poses[:, 2, :3].T
    priority = np.argsort(baselines + .45 * (1 - angles), axis=1)
    observations = [(_edge_safe_depth(frame), frame.intrinsics) for frame in frames]

    vertices, faces, colors, stats = [], [], [], []
    vertex_count = 0
    for index, frame in enumerate(frames):
        nearby = [other for other in priority[index] if baselines[index, other] > .025
                  and angles[index, other] > .15][:neighbors]
        relative = (poses @ inverse[index]).astype(np.float32)
        xyz, rgb, depth, ids, votes, vetoes = _supported_vertices(
            frame, nearby, relative, observations, step, support_min, conflict, max_jump, correction,
        )
        triangles = _faces(depth, ids, max_jump, step)
        if len(triangles):
            used, transfer = np.unique(triangles, return_inverse=True)
            world = scene_transform @ inverse[index]
            vertices.append(xyz[used] @ world[:3, :3].T + world[:3, 3])
            faces.append(transfer.reshape(-1, 3) + vertex_count)
            colors.append(rgb[used])
            vertex_count += len(used)
        stats.append({"frame": index, "neighbors": len(nearby), "pixels": len(votes),
                      "support": int((votes >= support_min).sum()), "conflicts": int((vetoes >= 2).sum()),
                      "faces": len(triangles)})
    if not faces:
        raise ValueError("没有找到同时受多个独立视角支持的曲面。")
    return trimesh.Trimesh(vertices=np.concatenate(vertices), faces=np.concatenate(faces),
                           vertex_colors=np.concatenate(colors), process=False), stats


def extend_with_supported_patches(surface: Surface, grid: trimesh.Trimesh) -> tuple[Surface, int]:
    """Add local corroborated patches around holes in a voxel-extracted mesh."""
    if not len(grid.faces):
        return surface, 0
    voxel = surface.voxel_size
    triangles = grid.triangles
    centers = grid.triangles_center
    radii = np.linalg.norm(triangles - centers[:, None, :], axis=-1).max(axis=1)
    distance, _ = cKDTree(surface.vertices).query(centers)
    # A marching-cubes face lies within one cell. Account for the radius of a
    # proposed patch as well, so its corners cannot reach the original mesh.
    use = (distance > np.maximum(1.5 * voxel, voxel + radii)) & (distance <= 4 * voxel)
    added_faces = grid.faces[use]
    if not len(added_faces):
        return surface, 0
    # Retain only one copy of coincident triangles from repeated observations.
    quantized = np.rint(triangles[use] * 1_000_000).astype(np.int64)
    order = np.lexsort((quantized[:, :, 2], quantized[:, :, 1], quantized[:, :, 0]), axis=1)
    sorted_triangles = np.take_along_axis(quantized, order[..., None], axis=1)
    _, unique = np.unique(sorted_triangles.reshape(-1, 9), axis=0, return_index=True)
    added_faces = added_faces[np.sort(unique)]
    vertices_used, remapped_faces = np.unique(added_faces, return_inverse=True)
    return replace(
        surface,
        vertices=np.concatenate((surface.vertices, grid.vertices[vertices_used])).astype(np.float32),
        faces=np.concatenate((surface.faces, len(surface.vertices) + remapped_faces.reshape(-1, 3))).astype(np.int32),
        colors=np.concatenate((surface.colors, grid.visual.vertex_colors[vertices_used, :3])),
    ), len(added_faces)
