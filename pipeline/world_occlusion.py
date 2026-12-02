"""Infer missing tree silhouettes where another detected object blocks the source view."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, label

from .depth import DepthMap
from .scene_plan import SceneObject
from .tree_asset import is_tree


@dataclass(frozen=True)
class TreeCompletion:
    mask: np.ndarray
    added: np.ndarray
    rgb: np.ndarray
    occluders: tuple[str, ...]


def _trunk(frame: DepthMap, mask: np.ndarray) -> tuple[int, float] | None:
    rows, columns = np.nonzero(mask)
    if len(rows) < 64 or np.ptp(rows) < 20:
        return None
    bottom = rows >= rows.max() - max(2, .10*np.ptp(rows))
    if np.ptp(columns[bottom]) > .31*np.ptp(columns):
        return None
    foot = rows >= rows.max() - max(2, .04*np.ptp(rows))
    return round(float(np.median(columns[bottom]))), float(np.median(frame.depth[rows[foot], columns[foot]]))


def complete_tree_occlusions(frame: DepthMap, objects: list[SceneObject], masks: dict[str, np.ndarray]) -> dict[str, TreeCompletion]:
    trees = {item.id: _trunk(frame, masks[item.id]) for item in objects
             if item.id in masks and is_tree(item.label)}
    if len(trees) < 2:
        return {}
    tree_ids = {item.id: item for item in objects if item.id in trees}
    width = frame.depth.shape[1]
    columns = np.arange(width)
    buffer = max(2, round(.012*width))
    results = {}
    for identifier, trunk in trees.items():
        if trunk is None:
            continue
        anchor, depth = trunk
        reflection = 2*anchor-columns
        inside = (reflection >= 0) & (reflection < width)
        mapping = reflection.clip(0, width-1)
        visible = masks[identifier]
        mirrored = visible[:, mapping] & inside
        near_rim = binary_dilation(visible, iterations=buffer)
        filled = np.zeros_like(visible)
        occluders = []
        for other, foreground in trees.items():
            if other == identifier or foreground is None:
                continue
            _, front_depth = foreground
            explicitly_in_front = identifier in tree_ids[other].in_front_of
            if not explicitly_in_front and front_depth >= depth*.992:
                continue
            other_mask = masks[other]
            if np.count_nonzero(near_rim & other_mask) < 8:
                continue
            covered = mirrored & ~visible & binary_dilation(other_mask, iterations=buffer)
            # Keep hidden components that continue the visible rim into the occluder.
            components, _ = label(covered)
            touching = np.unique(components[covered & near_rim])
            covered &= np.isin(components, touching)
            if np.count_nonzero(covered) >= max(24, .012*visible.sum()):
                filled |= covered
                occluders.append(other)
        if not occluders or filled.sum() > .36*visible.sum():
            continue
        rgb = frame.rgb.copy()
        rows, cols = np.nonzero(filled)
        rgb[rows, cols] = frame.rgb[rows, mapping[cols]]
        results[identifier] = TreeCompletion(visible | filled, filled, rgb, tuple(occluders))
    return results


def _ray_depths(vertices: np.ndarray, faces: np.ndarray, rays: np.ndarray) -> np.ndarray:
    start, second, third = vertices[faces].transpose(1, 0, 2)
    edge1, edge2 = second-start, third-start
    cross1 = np.cross(-start, edge1)
    numerator = np.einsum("ij,ij->i", edge2, cross1)
    depths = []
    for ray in rays:
        cross2 = np.cross(ray, edge2)
        determinant = np.einsum("ij,ij->i", edge1, cross2)
        divisor = np.where(np.abs(determinant) > 1e-8, determinant, np.inf)
        u = np.einsum("ij,ij->i", -start, cross2)/divisor
        v = np.einsum("ij,j->i", cross1, ray)/divisor
        hit = numerator/divisor
        inside = (u >= 0) & (v >= 0) & (u+v <= 1) & (hit > 0)
        depths.append(hit[inside].min(initial=np.inf))
    return np.asarray(depths)


def align_visible_depth(camera, mesh, mask: np.ndarray) -> dict | None:
    """Anchor an isolated mesh to the visible depth without changing its projection."""
    core = binary_erosion(mask & camera.frame.valid, iterations=2)
    y, x = np.nonzero(core)
    if len(y) < 32:
        return None
    indices = np.linspace(0, len(y) - 1, min(96, len(y)), dtype=int)
    y, x = y[indices], x[indices]
    height, width = mask.shape
    rays = camera.rays(np.column_stack(((x + .5) / width, (y + .5) / height)))
    depth = _ray_depths(mesh.vertices, mesh.faces, rays)
    hit = np.isfinite(depth) & (depth > 0)
    if hit.sum() < max(24, .65 * len(rays)):
        return None
    measured = camera.frame.depth[y[hit], x[hit]]
    ratios = np.log(measured / depth[hit])
    correction = float(np.median(ratios))
    if np.median(np.abs(ratios - correction)) > .10:
        return None
    factor = float(np.exp(np.clip(correction, np.log(.80), np.log(1.25))))
    before = float(np.median(np.abs(ratios)))
    after = float(np.median(np.abs(ratios - np.log(factor))))
    if abs(factor - 1.) < .01 or before - after < .005:
        return None
    mesh.vertices *= factor
    return {"rays": int(hit.sum()), "scale": factor, "median_log_error_before": before,
            "median_log_error_after": after}


def _grounded_scale(vertices: np.ndarray, factor: float) -> np.ndarray:
    scaled = vertices*factor
    scaled[:, 1] += vertices[:, 1].min()-scaled[:, 1].min()
    return scaled


def align_occlusion(camera, rear, front, overlap: np.ndarray, scale: float) -> dict:
    """Fit the pair to overlapping source rays while keeping both assets on their support plane."""
    y, x = np.nonzero(overlap)
    result = dict(shared_rays=0, correct_front_rays=0, rear_scale=1., front_scale=1.)
    if not len(y):
        return result
    indices = np.linspace(0, len(y)-1, min(64, len(y)), dtype=int)
    height, width = overlap.shape
    rays = camera.rays(np.column_stack(((x[indices]+.5)/width, (y[indices]+.5)/height)))
    front_d = _ray_depths(front.vertices, front.faces, rays)
    old = _ray_depths(rear.vertices, rear.faces, rays)
    common = np.isfinite(front_d) & np.isfinite(old)
    correct = (front_d+.004*scale < old) & common
    result.update(shared_rays=int(common.sum()), correct_front_rays=int(correct.sum()))
    if not common.any() or correct.sum() >= .97*common.sum():
        return result

    best = (int(correct.sum()-2*(common.sum()-correct.sum())), 0.)
    initial_rear, initial_front = rear.vertices.copy(), front.vertices.copy()
    rear_candidates = {1.: old}
    for factor in (1.06, 1.12, 1.17, 1.22):
        rear_candidates[factor] = _ray_depths(_grounded_scale(initial_rear, factor), rear.faces, rays)
    for front_factor in (1., .97, .94, .92):
        front_depth = (front_d if front_factor == 1. else
                       _ray_depths(_grounded_scale(initial_front, front_factor), front.faces, rays))
        for rear_factor, rear_depth in rear_candidates.items():
            shared = np.isfinite(front_depth) & np.isfinite(rear_depth)
            samples = int(shared.sum())
            if samples < .65*common.sum():
                continue
            shown = int(((front_depth+.004*scale < rear_depth) & shared).sum())
            score = (shown-2*(samples-shown), -(rear_factor-front_factor))
            if score > best:
                best = score
                result = dict(shared_rays=samples, correct_front_rays=shown,
                              rear_scale=rear_factor, front_scale=front_factor)
    rear.vertices = _grounded_scale(initial_rear, result["rear_scale"])
    front.vertices = _grounded_scale(initial_front, result["front_scale"])
    return result
