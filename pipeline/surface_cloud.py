"""Export colored samples of the reconstructed GLB surfaces in scene coordinates."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from .pointcloud import write_ply
from .scene import MAX_POINTS


@dataclass(frozen=True)
class _Instance:
    mesh: trimesh.Trimesh
    transform: np.ndarray
    face_areas: np.ndarray
    is_object: bool


def _load_instances(glb: Path, object_only: bool, camera_aligned: bool) -> tuple[list[_Instance], np.ndarray]:
    try:
        # The empty resolver keeps a GLB self-contained, including when imported by a user.
        with glb.open("rb") as source:
            scene = trimesh.load_scene(source, file_type="glb", process=False, resolver={})
    except (OSError, ValueError, KeyError, TypeError, IndexError, NotImplementedError, RuntimeError) as exc:
        raise ValueError("无法读取场景 GLB。请使用本项目导出的 GLB 文件。") from exc

    world = scene.metadata.get("world")
    if not isinstance(world, dict) or not isinstance(world.get("camera"), dict):
        raise ValueError("点云导出需要本项目生成的场景 GLB。")
    rotation = np.eye(3)
    if camera_aligned:
        try:
            rotation = np.asarray(world["camera"].get("rotation"), dtype=float)
        except (TypeError, ValueError):
            raise ValueError("场景缺少可用于对齐点云的原相机方向。") from None
        if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(rotation), 1.)):
            raise ValueError("场景缺少可用于对齐点云的原相机方向。")

    instances = []
    for node in sorted(scene.graph.nodes_geometry):
        transform, name = scene.graph[node]
        is_object = node.startswith(("object ", "completed "))
        if object_only and not is_object:
            continue
        mesh = scene.geometry[name]
        if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
            continue
        if mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
            raise ValueError("场景三角网格包含无效的顶点索引。")
        xyz = trimesh.transform_points(mesh.vertices, transform)
        if not np.isfinite(xyz).all():
            raise ValueError("场景含有无效的三维坐标。")
        face_areas = trimesh.triangles.area(xyz[mesh.faces])
        if np.isfinite(face_areas).all() and face_areas.sum() > 0:
            instances.append(_Instance(mesh, transform, face_areas, is_object))
    if not instances:
        subject = "独立物体" if object_only else "场景"
        raise ValueError(f"{subject}中没有可采样的三角网格。")
    return instances, rotation


def _allocate(areas: np.ndarray, count: int) -> np.ndarray:
    # Leave a small floor for small meshes. The rest follows world-space surface area.
    minimum = count // (10 * len(areas))
    distribution = areas / areas.sum() * (count - minimum * len(areas)) + minimum
    counts = distribution.astype(int)
    remainder = count - counts.sum()
    order = np.argsort(counts - distribution, kind="stable")
    counts[order[:remainder]] += 1
    return counts


def _linear(colors: np.ndarray) -> np.ndarray:
    return np.where(colors <= .04045, colors / 12.92, ((colors + .055) / 1.055) ** 2.4)


def _srgb(colors: np.ndarray) -> np.ndarray:
    colors = np.clip(colors, 0., 1.)
    encoded = np.where(colors <= .0031308, 12.92 * colors, 1.055 * colors ** (1 / 2.4) - .055)
    return np.rint(255 * encoded).astype(np.uint8)


def _surface_colors(mesh: trimesh.Trimesh, picked: np.ndarray, weights: np.ndarray) -> np.ndarray:
    visual = mesh.visual
    face = mesh.faces[picked]
    material = getattr(visual, "material", None)
    color_factor = getattr(material, "baseColorFactor", None)
    base = np.ones(3) if color_factor is None else np.asarray(color_factor[:3]) / 255.
    colors = np.broadcast_to(base, (len(picked), 3)).copy()
    if visual.kind == "texture":
        vertex_colors = visual.vertex_attributes.get("color")
        if vertex_colors is not None:
            colors *= np.einsum("ij,ijk->ik", weights, vertex_colors[face, :3]) / 255.
        texture = getattr(material, "baseColorTexture", None)
        if texture is not None and visual.uv is not None:
            uv = np.einsum("ij,ijk->ik", weights, visual.uv[face])
            pixels = trimesh.visual.color.uv_to_color(uv, texture)
            colors *= _linear(pixels[:, :3] / 255.)
    elif visual.kind == "vertex":
        colors *= np.einsum("ij,ijk->ik", weights, visual.vertex_colors[face, :3]) / 255.
    elif visual.kind == "face":
        colors *= visual.face_colors[picked, :3] / 255.
    return _srgb(colors)


def write_surface_cloud(glb: Path, output: Path, *, max_points: int, object_only: bool = False,
                        camera_aligned: bool = False) -> int:
    """Sample reconstructed surfaces, including occluded sides present in the mesh."""
    if not 1 <= max_points <= MAX_POINTS:
        raise ValueError(f"采样点数须在 1 到 {MAX_POINTS:,} 之间。")
    instances, rotation = _load_instances(glb, object_only, camera_aligned)
    areas = np.asarray([instance.face_areas.sum() for instance in instances])
    objects = np.asarray([instance.is_object for instance in instances])
    if objects.any() and not objects.all():
        background_budget = min(max_points // 2, round(max_points * areas[~objects].sum() / areas.sum()))
        counts = np.zeros(len(instances), dtype=int)
        counts[objects] = _allocate(areas[objects], max_points - background_budget)
        counts[~objects] = _allocate(areas[~objects], background_budget)
    else:
        counts = _allocate(areas, max_points)

    positions, colors = [], []
    generator = np.random.default_rng(117)
    for instance, count in zip(instances, counts, strict=True):
        if not count:
            continue
        xyz, faces, weights = trimesh.sample.sample_surface(
            instance.mesh, int(count), face_weight=instance.face_areas,
            return_barycentric=True, seed=generator,
        )
        positions.append(trimesh.transform_points(xyz, instance.transform))
        colors.append(_surface_colors(instance.mesh, faces, weights))
    xyz = np.concatenate(positions) @ rotation
    if not np.isfinite(xyz).all() or np.abs(xyz).max() > 1e12:
        raise ValueError("场景点云含有无效或超范围的坐标。")
    write_ply(output, xyz, np.concatenate(colors))
    return int(counts.sum())
