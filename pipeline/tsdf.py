"""Reconstruct supported multiview surfaces from projective signed distances."""

from dataclasses import dataclass
from itertools import product
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import binary_dilation, maximum_filter, minimum_filter
from scipy.spatial import cKDTree

from .depth import DepthMap
from .multiview import Fusion, camera_matrices
from .pointcloud import write_ply
from .scene import MAX_POINTS
from .world_assets import paint


MAX_VOXELS = 18_000_000
MAX_BLOCKS = 2_000_000
BLOCK_EDGE = 4
TILE_EDGE = 64
CHUNK_VOXELS = 240_000


@dataclass(frozen=True)
class Surface:
    vertices: np.ndarray
    faces: np.ndarray
    colors: np.ndarray
    voxel_size: float
    dimensions: tuple[int, int, int]
    active_voxels: int
    minimum_views: int = 2
    free_space_carving: bool = False


def _grid(points: np.ndarray, voxel: float):
    low, high = np.quantile(points, (.005, .995), axis=0)
    span = high - low
    for _ in range(6):
        dims = np.ceil(span / voxel).astype(np.int64) + 7
        block_shape = (dims + BLOCK_EDGE - 1) // BLOCK_EDGE
        count = math.prod(block_shape)
        if count > MAX_BLOCKS:
            voxel *= 1.07 * (count / MAX_BLOCKS) ** (1 / 3)
            continue
        origin = low - 3 * voxel
        active = _active_blocks(points, origin, dims, voxel, block_shape)
        work = np.count_nonzero(active) * BLOCK_EDGE**3
        if work <= MAX_VOXELS:
            return origin, tuple(int(size) for size in dims), voxel, active
        voxel *= 1.07 * (work / MAX_VOXELS) ** (1 / 3)
    raise ValueError("场景范围过大，无法在体素预算内分配融合网格。")


def _active_blocks(points, origin, dims, voxel, block_shape):
    blocks = np.zeros(block_shape, dtype=bool)
    inside = np.all((points >= origin) & (points < origin + dims * voxel), axis=1)
    indices = np.floor((points[inside] - origin) / (voxel * BLOCK_EDGE)).astype(int)
    blocks[tuple(indices.T)] = True
    return binary_dilation(blocks, structure=np.ones((3, 3, 3), dtype=bool))


def _valid_depth(frame, confidence, truncation):
    depth = frame.depth
    valid = frame.valid & np.isfinite(depth) & (depth > 0)
    # Reject measurements straddling a depth discontinuity before backprojection.
    minimum = minimum_filter(np.where(valid, depth, np.inf), size=3, mode="nearest")
    maximum = maximum_filter(np.where(valid, depth, -np.inf), size=3, mode="nearest")
    smooth = maximum - minimum <= np.maximum(2 * truncation, .045 * depth)
    if confidence is not None:
        finite = valid & np.isfinite(confidence)
        if finite.any():
            valid = finite & (confidence >= np.quantile(confidence[finite], .20))
    return valid & smooth


def _accumulate(points, observations, sums, weights, free_space_carving=False):
    for frame, valid, transform, truncation in observations:
        xyz = points @ transform[:, :3].T + transform[:, 3]
        z = xyz[:, 2]
        pix = xyz @ frame.intrinsics.astype(np.float32).T
        uv = pix[:, :2] / np.maximum(z[:, None], 1e-8)
        height, width = valid.shape
        frame_visible = ((z > 0) & (uv[:, 0] >= -.5) & (uv[:, 0] < width - .5)
                         & (uv[:, 1] >= -.5) & (uv[:, 1] < height - .5))
        seen = np.flatnonzero(frame_visible)
        x, y = np.rint(uv[seen]).astype(int).T
        distance = frame.depth[y, x] - z[seen]
        # Registered sensor rays also observe the empty space in front of a hit.
        # Use a bounded positive band when the depth comes from an RGB prediction.
        positive_limit = np.inf if free_space_carving else 2 * truncation
        accepted = valid[y, x] & (distance >= -truncation) & (distance <= positive_limit)
        seen = seen[accepted]
        weights[seen] += 1
        sums[seen] += np.minimum(distance[accepted] / truncation, 1)


def _crossing_cells(distance, known):
    size = np.asarray(distance.shape) - 1
    valid = np.ones(size, dtype=bool)
    minimum = np.full(size, np.inf, dtype=np.float32)
    maximum = np.full(size, -np.inf, dtype=np.float32)
    for corner in product((0, 1), repeat=3):
        index = tuple(slice(offset, offset + n) for offset, n in zip(corner, size, strict=True))
        valid &= known[index]
        np.minimum(minimum, distance[index], out=minimum)
        np.maximum(maximum, distance[index], out=maximum)
    return valid, valid & (minimum <= 0) & (maximum > 0)


def _extract_tile(offset, size, blocks, observations, origin, voxel, minimum_views, free_space_carving):
    from skimage.measure import marching_cubes

    tile = blocks[tuple(slice(a // BLOCK_EDGE, (a + b - 1) // BLOCK_EDGE + 1)
                        for a, b in zip(offset, size, strict=True))]
    if not tile.any():
        return None
    for axis in range(3):
        tile = np.repeat(tile, BLOCK_EDGE, axis=axis)
    active = np.flatnonzero(tile[tuple(slice(0, k) for k in size)])
    distance = np.ones(size, dtype=np.float32)
    known = np.zeros(size, dtype=bool)
    offset = np.asarray(offset)
    for start in range(0, len(active), CHUNK_VOXELS):
        selected = active[start:start + CHUNK_VOXELS]
        indices = np.column_stack(np.unravel_index(selected, size))
        xyz = (indices + offset).astype(np.float32) * np.float32(voxel) + origin
        sums = np.zeros(len(selected), dtype=np.float32)
        weights = np.zeros(len(selected), dtype=np.uint16)
        _accumulate(xyz, observations, sums, weights, free_space_carving)
        valid = weights >= minimum_views
        known.flat[selected[valid]] = True
        distance.flat[selected[valid]] = sums[valid] / weights[valid]
    cells, crossing = _crossing_cells(distance, known)
    if not crossing.any():
        return None
    vertices, faces, _, _ = marching_cubes(distance, level=0., gradient_direction="ascent",
                                           allow_degenerate=False, mask=known)
    centers = np.floor(vertices[faces].mean(axis=1)).astype(int)
    centers = np.clip(centers, 0, np.asarray(cells.shape) - 1)
    faces = faces[cells[tuple(centers.T)]]
    if not len(faces):
        return None
    used, mapped = np.unique(faces, return_inverse=True)
    return vertices[used] + offset, mapped.reshape(-1, 3)


def fuse_surface(frames: list[DepthMap], extrinsics: np.ndarray, fusion: Fusion,
                 confidence: np.ndarray | None = None, *, measured_depth: bool = False) -> Surface:
    poses = camera_matrices(extrinsics, len(frames))
    points = np.concatenate([layer.xyz for layer in fusion.scene.layers])
    colors = np.concatenate([layer.rgb for layer in fusion.scene.layers])
    if len(points) < 32 or not np.isfinite(points).all():
        raise ValueError("点云不足以计算连续表面。")
    nominal_voxel = float(fusion.voxel_size)
    if not np.isfinite(nominal_voxel) or nominal_voxel <= 0:
        raise ValueError("融合体素边长须为有限正数。")
    origin, dims, voxel, blocks = _grid(points, nominal_voxel)
    reference = np.linalg.inv(fusion.world_to_scene)
    observations = []
    for row in fusion.views:
        if not row["kept"]:
            continue
        index = row["index"]
        transform = poses[index][:3] @ reference
        truncation = 3 * voxel * np.linalg.norm(transform[2, :3])
        frame = frames[index]
        conf = confidence[index] if confidence is not None else None
        observations.append((frame, _valid_depth(frame, conf, truncation), transform.astype(np.float32), truncation))
    if len(observations) < 2:
        raise ValueError("连续表面融合至少需要两个通过配准的视角。")

    vertex_parts, face_parts = [], []
    start = 0
    minimum_views = 1 if measured_depth else 2
    for offset in product(*(range(0, size - 1, TILE_EDGE) for size in dims)):
        size = tuple(min(TILE_EDGE + 1, n - a) for n, a in zip(dims, offset, strict=True))
        tile = _extract_tile(offset, size, blocks, observations, origin.astype(np.float32), voxel,
                             minimum_views, measured_depth)
        if tile is not None:
            vertices, faces = tile
            vertex_parts.append(vertices)
            face_parts.append(faces + start)
            start += len(vertices)
    if not vertex_parts:
        raise ValueError("重叠观测不足，未提取到具有完整观测支撑的三角面。")

    # Adjacent tiles share one lattice layer. Merge their edge intersections.
    vertices = np.concatenate(vertex_parts)
    _, unique, remap = np.unique(np.rint(vertices * 1000).astype(np.int64), axis=0,
                                 return_index=True, return_inverse=True)
    faces = remap[np.concatenate(face_parts)]
    faces = faces[np.all(faces != np.roll(faces, 1, axis=1), axis=1)].astype(np.int32)
    if not len(faces):
        raise ValueError("连续表面仅包含退化的三角面。")
    used, compact = np.unique(faces, return_inverse=True)
    vertices = (vertices[unique[used]] * voxel + origin).astype(np.float32)
    _, nearest = cKDTree(points).query(vertices)
    return Surface(vertices, compact.reshape(-1, 3).astype(np.int32), colors[nearest], voxel, dims,
                   int(np.count_nonzero(blocks) * BLOCK_EDGE**3), minimum_views, measured_depth)


def export_scene_surface(vertices, faces, colors, fusion: Fusion, frame: DepthMap,
                         directory: Path, *, method: str = "tsdf") -> dict:
    import trimesh

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    scene = trimesh.Scene(paint(mesh, colors, vertices=True))
    h, w = frame.depth.shape
    focal_x, focal_y = frame.intrinsics[0, 0], frame.intrinsics[1, 1]
    camera = {
        "rotation": np.eye(3).tolist(),
        "fov_y": math.degrees(2 * math.atan(h / (2 * focal_y))),
        "aspect": w / h,
        "intrinsics_uv": [float(focal_x / w), float(focal_y / h),
                          float((frame.intrinsics[0, 2] + .5) / w), float((frame.intrinsics[1, 2] + .5) / h)],
    }
    description = ("由已配准的传感器深度和实测相机位姿融合的连续表面。" if method == "rgbd" else
                   "多张重叠照片的连续表面，三角面按多视角深度生成。")
    scene.metadata["world"] = {
        "version": 2, "engine": f"multiview-{method}", "scene_type": "multiview",
        "camera": camera, "objects": [], "bounds": mesh.bounds.tolist(), "scale": fusion.scene.units,
        "scale_reference": max(.1, float(np.median(np.abs(vertices[:, 2])))),
        "mesh_faces": len(mesh.faces),
        "scene_plan": {"description": description},
    }
    directory.mkdir(parents=True, exist_ok=True)
    point_count = min(MAX_POINTS, sum(len(layer.xyz) for layer in fusion.scene.layers))
    xyz, selected, bary = trimesh.sample.sample_surface(mesh, point_count, return_barycentric=True, seed=117)
    point_colors = np.rint(np.einsum("ij,ijk->ik", bary, colors[faces[selected]])).astype(np.uint8)
    with TemporaryDirectory(dir=directory) as temporary:
        staging = Path(temporary)
        (staging / "surface.glb").write_bytes(scene.export(file_type="glb"))
        write_ply(staging / "surface.ply", xyz, point_colors)
        for filename in ("surface.glb", "surface.ply"):
            (staging / filename).replace(directory / filename)
    return {
        "vertices": len(vertices), "faces": len(faces), "sample_points": point_count,
        "surface_glb": "surface.glb", "surface_ply": "surface.ply",
    }


def export_surface(surface: Surface, fusion: Fusion, frame: DepthMap, directory: Path,
                   *, method: str = "tsdf") -> dict:
    return {"voxel_size": surface.voxel_size, "dimensions": surface.dimensions,
            "active_voxels": surface.active_voxels,
            **export_scene_surface(surface.vertices, surface.faces, surface.colors, fusion, frame, directory,
                                   method=method), "minimum_views": surface.minimum_views,
            **({"free_space_carving": True} if surface.free_space_carving else {})}
