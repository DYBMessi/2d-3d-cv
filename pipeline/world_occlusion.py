"""Infer missing tree silhouettes where another detected object blocks the source view."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, label

from .depth import DepthMap
from .scene_plan import SceneObject
from .projection import triangle_depth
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


def _ray_depths(vertices: np.ndarray, faces: np.ndarray, rays: np.ndarray, *, far=False) -> np.ndarray:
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
        hits = hit[inside]
        depths.append(hits.max() if far and hits.size else hits.min(initial=np.inf))
    return np.asarray(depths)


def _visible_scoop_axis(masks, heads, ends, dims, length):
    """Trace the major axis of the photographed scoop to the handle that continues its neck."""
    center = np.mean(heads, axis=0) * dims
    radius = .38 * length
    x0, y0 = np.maximum(0, np.floor(center-radius).astype(int))
    x1, y1 = np.minimum(dims, np.ceil(center+radius+1).astype(int))
    y, x = np.ogrid[y0:y1, x0:x1]
    outline = (masks[0][y0:y1,x0:x1] | masks[1][y0:y1,x0:x1]) & (
        np.hypot(x-center[0],y-center[1]) <= radius)
    thickness = distance_transform_edt(outline)
    body = np.column_stack(np.nonzero(thickness > max(1.7,.23*thickness.max())))[:,::-1]
    if len(body) < 36:
        return None
    eigenvalues, axes = np.linalg.eigh(np.cov(body.T))
    if eigenvalues[0] <= 0 or eigenvalues[1] < 1.5*eigenvalues[0]:
        return None
    stems = (ends-heads)*dims
    alignment = np.abs(stems @ axes[:,-1]) / np.linalg.norm(stems,axis=1)
    if alignment.max() > .94 and np.ptp(alignment) > .045:
        return int(alignment.argmax())
    return None


def nest_spoon_pair(camera, meshes, items, masks, inferred_from=None):
    """Separate overlapping scoop shells along source rays while keeping their handle ends fixed."""
    heads, ends = (np.array([getattr(item, attr) for item in items]) for attr in ("point_uv", "handle_uv"))
    h, w = camera.frame.depth.shape
    dims = np.array([w,h])
    length = np.linalg.norm((ends-heads)*dims, axis=1).min()
    if (length < 18 or np.linalg.norm((heads[0]-heads[1])*dims) > .24*length
            or np.linalg.norm((ends[0]-ends[1])*dims) < .15*length):
        return None
    center = heads.mean(axis=0)*dims
    offsets = np.linspace(-.21*length,.21*length,13)
    xy = np.stack(np.meshgrid(offsets,offsets),axis=-1).reshape(-1,2)+center
    pixels = np.rint(xy).astype(int)
    pixels = pixels[np.all((pixels >= 0) & (pixels < dims),axis=1)]
    rays = camera.rays((pixels+.5)/dims)
    near = np.array([_ray_depths(m.vertices,m.faces,rays) for m in meshes])
    hit = np.isfinite(near).all(axis=0)
    if hit.sum() < 12:
        return None
    rays, pixels, near = rays[hit], pixels[hit], near[:,hit]
    visible = np.array([mask[pixels[:,1],pixels[:,0]] for mask in masks])
    exclusive = np.sum(visible & ~visible[::-1],axis=1)
    far = np.array([_ray_depths(m.vertices,m.faces,rays,far=True) for m in meshes])
    gap = .00035*np.median(near)
    factors = np.min((near[::-1]-gap)/far,axis=1)
    if items[1].id in items[0].in_front_of or items[0].id in items[1].in_front_of:
        front = int(items[0].id in items[1].in_front_of)
        reason = "scene-plan"
    elif inferred_from and (inferred_from.get(items[0].id) == items[1].id) != (inferred_from.get(items[1].id) == items[0].id):
        front = int(inferred_from.get(items[0].id) == items[1].id)
        reason = "visible-rim-over-inferred-bowl"
    elif exclusive.max() >= max(6,.20*len(rays)) and abs(int(exclusive[0])-int(exclusive[1])) >= .18*len(rays):
        front = int(exclusive.argmax())
        reason = "visible-mask"
    else:
        traced = _visible_scoop_axis(masks, heads, ends, dims, length)
        front = int(factors.argmax()) if traced is None else traced
        reason = "estimated-from-closest-fit" if traced is None else "visible-scoop-to-handle"
    factor = float(min(1., factors[front]))
    # A large change signals incompatible fits. For a modest discrepancy split
    # the displacement between the two bowls so the handles stay on the dish.
    if factor < .89:
        return None
    front_scale = factor if factor >= .94 else np.sqrt(factor)
    rear_scale = front_scale/factor
    def displace(index, scale):
        mesh = meshes[index]
        uv = camera.project(mesh.vertices)
        axis = (ends[index]-heads[index])*dims
        t = ((uv-heads[index])*dims) @ axis / np.dot(axis,axis)
        weight = np.clip((.94-t)/.53,0,1)
        weight *= weight*(3-2*weight)
        return mesh.vertices * (1.+(scale-1.)*weight[:,None])
    rear = 1-front
    front_trial, rear_trial = displace(front,front_scale), displace(rear,rear_scale)
    depth = _ray_depths(front_trial,meshes[front].faces,rays,far=True)
    behind = near[rear] if rear_scale == 1 else _ray_depths(rear_trial,meshes[rear].faces,rays)
    clear = np.isfinite(behind) & (depth + .5*gap <= behind)
    if clear.mean() < .98:
        return None
    if factor < 1.:
        meshes[front].vertices = front_trial
        if rear_scale > 1.:
            meshes[rear].vertices = rear_trial
    return dict(front=items[front].id, rear=items[1-front].id, order_evidence=reason,
                shared_rays=len(rays), separated_before=int((far[front]+.5*gap<=near[1-front]).sum()),
                separated_after=int(clear.sum()), depth_factor=float(front_scale), rear_depth_factor=float(rear_scale))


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


def align_observed_tools(camera, meshes, outlines, blockers):
    """Resolve a generated object's depth where it covers a separately observed utensil."""
    if not outlines or not blockers:
        return {}
    import cv2
    h,w = camera.frame.depth.shape
    scale = min(1.,256/max(h,w))
    width,height = max(1,round(scale*w)), max(1,round(scale*h))
    k = camera.frame.intrinsics.copy()
    k[:2,2] += .5
    k[0] *= width/w
    k[1] *= height/h
    k[:2,2] -= .5
    def render(identifier):
        mesh=meshes["object "+identifier]
        xyz=mesh.vertices@camera.rotation*[1.,-1.,-1.]
        return triangle_depth(xyz,mesh.faces,k,(height,width))
    backgrounds = {identifier:render(identifier) for identifier in blockers}
    moves = {}
    for tool, mask in outlines.items():
        foreground = render(tool)
        visible = cv2.resize(mask.astype(np.uint8),(width,height),interpolation=cv2.INTER_NEAREST).astype(bool)
        core = visible & np.isfinite(foreground)
        for identifier, background in backgrounds.items():
            both = core & np.isfinite(background)
            buried = both & (background < .998*foreground)
            if buried.sum() < max(12,.12*core.sum()):
                continue
            # Distribute the minimum relative change between the two estimates.
            # A uniform move along camera rays preserves each isolated silhouette.
            ratio = np.quantile(background[both]/foreground[both],.07)
            if ratio < .52 or ratio >= 1.:
                continue
            step = float(np.sqrt(max(.64,.996*ratio)))
            moves[tool] = min(moves.get(tool,1.),step)
            moves[identifier] = max(moves.get(identifier,1.),1./step)
    for identifier, factor in moves.items():
        meshes["object "+identifier].vertices *= factor
    return moves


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
