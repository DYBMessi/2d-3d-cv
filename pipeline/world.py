"""Assemble a shared 3D layout from a validated plan and camera-aligned depth."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

from .asset_model import AssetGenerationError, AssetGenerator, NAME as ASSET_MODEL_NAME
from .cup_asset import cup_rim_rotation, fit_cup_asset, is_cup
from .depth import DepthMap
from .depth_edges import repair_depth_edges
from .fruit_asset import fit_fruit_asset
from .plate_asset import dish_clearance, fit_plate_asset, is_round_plate, is_table_plate
from .run import Pipeline, Result
from .scene_plan import Assumption, SceneObject, ScenePlan, instance_category
from .spoon_asset import complete_shared_bowl, fit_spoon_asset, is_spoon
from .tree_asset import fit_tree_asset
from .vlm import Target
from .world_assets import object_asset, paint, surface_color
from .world_occlusion import align_observed_tools, align_occlusion, align_visible_depth, complete_tree_occlusions, nest_spoon_pair


_FLOOR = {"floor", "ground", "terrain", "road", "tabletop", "地面", "地板", "地形", "桌面", "道路"}
_WALL = {"wall", "墙", "墙面"}
_SIDE_AXES = {"left": (0, 0), "right": (0, 1), "far": (2, 0), "near": (2, 1)}
_FLAT_TOOL = re.compile(r"\b(?:scissors|shears|door key|house key)\b|剪刀|剪子|钥匙", re.IGNORECASE)
_FORK = re.compile(r"\b(?:(?:dinner|dessert|salad|table|metal|small|silver|plastic|wooden) )*forks?\b|叉子|餐叉|小叉|银叉|叉柄", re.I)


def _fork_outline(label, mask):
    if not _FORK.search(label) or re.search(r"holder|rack|tuning|garden|pitchfork|forklift|叉车|叉架", label, re.I):
        return None
    components, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if components < 2:
        return None
    body = labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    points = np.column_stack(np.nonzero(body))
    if len(points) < max(40, .68*mask.sum()):
        return None
    _, axes = np.linalg.eigh(np.cov(points.T))
    short, long = np.ptp(np.quantile(points @ axes, [.015,.985], axis=0), axis=0)
    return body if long >= 24 and long > 2.2 * max(1.,short) else None


def selected_object_plan(result: Result) -> ScenePlan:
    target = result.target
    return ScenePlan(
        scene_type="object", description=f"根据照片估计「{target.label}」的三维形状与相对尺度。",
        surfaces=[], openings=[], background=[],
        objects=[SceneObject(id="target", label=target.label, source="observed", bbox_uv=target.box)],
        assumptions=[Assumption(target_id="target", reason="单图中被遮挡的侧后方几何由模型推定。")],
    )


@dataclass(frozen=True)
class Camera:
    frame: DepthMap
    rotation: np.ndarray

    def rays(self, uv):
        h, w = self.frame.depth.shape
        fx, fy = self.frame.intrinsics[0, 0], self.frame.intrinsics[1, 1]
        cx, cy = self.frame.intrinsics[0, 2], self.frame.intrinsics[1, 2]
        u, v = np.asarray(uv, dtype=float).T
        rays = np.column_stack(((w*u-.5-cx)/fx, (cy-h*v+.5)/fy, -np.ones_like(u)))
        return rays @ self.rotation.T

    def project(self, points):
        h, w = self.frame.depth.shape
        x, y, z = (np.asarray(points) @ self.rotation).T
        depth = np.maximum(-z, 1e-6)
        u = (self.frame.intrinsics[0, 0]*x/depth+self.frame.intrinsics[0, 2]+.5)/w
        v = (-self.frame.intrinsics[1, 1]*y/depth+self.frame.intrinsics[1, 2]+.5)/h
        return np.column_stack((u, v))

    def image_points(self, mask):
        rows, columns = np.nonzero(mask)
        h, w = mask.shape
        uv = np.column_stack(((columns+.5)/w, (rows+.5)/h))
        return self.rays(uv) * self.frame.depth[mask, None]


def _estimate_floor(camera: Camera, floor_hint, distance: float):
    depth = camera.frame
    h, w = depth.depth.shape
    yy = np.arange(h)[:, None]
    candidates = camera.image_points(depth.valid & floor_hint & (yy >= .49*h))
    if len(candidates) < 100:
        candidates = camera.image_points(depth.valid & (yy >= .61*h))
    if not len(candidates):
        return np.eye(3), -.30*distance
    rng = np.random.default_rng(26)
    if len(candidates) > 4500:
        candidates = candidates[rng.choice(len(candidates), 4500, replace=False)]
    triples = candidates[rng.integers(0, len(candidates), size=(210, 3))]
    normals = np.cross(triples[:, 1]-triples[:, 0], triples[:, 2]-triples[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    normals[normals[:, 1] < 0] *= -1
    valid = normals[:, 1] >= .66
    offsets = (normals[valid]*triples[valid, 0]).sum(axis=1)
    normals = normals[valid]
    if not len(normals):
        return np.eye(3), float(np.quantile(candidates[:, 1], .12))
    matches = np.abs(candidates @ normals.T - offsets) < .030*distance
    best = matches.sum(axis=0).argmax()
    if matches[:, best].sum() < .22*len(candidates):
        return np.eye(3), float(np.quantile(candidates[:, 1], .12))
    rotation = Rotation.align_vectors([0., 1., 0.], normals[best])[0].as_matrix()
    positions = candidates[matches[:, best]] @ rotation.T
    return rotation, float(np.median(positions[:, 1]))


def _box_mask(box, shape):
    h, w = shape
    x0, y0, x1, y1 = box
    result = np.zeros(shape, dtype=bool)
    result[math.floor(y0*h):math.ceil(y1*h), math.floor(x0*w):math.ceil(x1*w)] = True
    return result


def _sibling_points(item, objects, shape):
    """Keep competing visible parts apart while leaving shared, ambiguous pixels unconstrained."""
    box = np.asarray(item.bbox_uv)
    scale = np.asarray(shape[::-1])
    size = box[2:]-box[:2]
    own = tuple(point for point in (item.point_uv, item.handle_uv) if point is not None)
    positive = own or (tuple(.5*(box[:2]+box[2:])),)
    radius = max(3., .075*np.linalg.norm(size*scale))
    negative = []
    for peer in objects:
        if peer.id == item.id or not peer.bbox_uv or instance_category(peer.label) != instance_category(item.label):
            continue
        other = np.asarray(peer.bbox_uv)
        overlap = np.minimum(box[2:], other[2:]) - np.maximum(box[:2], other[:2])
        if np.any(overlap <= 0):
            continue
        hints = [p for p in (peer.handle_uv, peer.point_uv) if p is not None]
        if not hints:
            # A center inferred from a neighboring box can be on the foreground instance.
            center = .5*(other[:2]+other[2:])
            if np.any(center < box[:2]) or np.any(center > box[2:]):
                hints.append(tuple(center))
        for point in hints:
            if all(np.linalg.norm((np.asarray(point)-p)*scale) > radius for p in (*positive,*negative)):
                negative.append(point)
    return positive, tuple(negative)


def _surface_hint(surfaces, shape):
    h, w = shape
    mask = Image.new("1", (w, h))
    draw = ImageDraw.Draw(mask)
    for surface in surfaces:
        anchors = surface.anchors_uv
        if surface.source == "observed" and surface.kind.lower() in _FLOOR and anchors and len(anchors) >= 3:
            draw.polygon([(u*(w-1), v*(h-1)) for u, v in anchors], fill=1)
    return np.asarray(mask, dtype=bool)


def _silhouette_mesh(camera: Camera, mask: np.ndarray, *, flat_support: float | None = None,
                     utensil_relief: bool = False) -> trimesh.Trimesh | None:
    """Close a colored, camera-aligned depth surface using the local silhouette width."""
    rows, columns = np.nonzero(mask)
    if len(rows) < 12:
        return None
    y0, y1 = rows.min(), rows.max()+1
    x0, x1 = columns.min(), columns.max()+1
    crop = mask[y0:y1, x0:x1]
    stride = max(1, math.ceil(max(crop.shape)/180))
    surface = crop[::stride, ::stride]
    rows, columns = np.nonzero(surface)
    index = np.full(surface.shape, -1)
    count = len(rows)
    index[rows, columns] = np.arange(count)
    tl, tr, bl, br = (index[:-1, :-1], index[:-1, 1:], index[1:, :-1], index[1:, 1:])
    # Use the alternate diagonal where one corner of the image cell is missing.
    front = np.concatenate((np.stack((tl, bl, tr), -1).reshape(-1, 3),
                            np.stack((br, tr, bl), -1).reshape(-1, 3),
                            np.stack((tl, bl, br), -1)[tr < 0],
                            np.stack((tl, br, tr), -1)[bl < 0]))
    front = front[np.all(front >= 0, axis=1)]
    if len(front) < 8:
        return None

    frame = repair_depth_edges(camera.frame, mask)
    h, w = frame.depth.shape
    sample_rows, sample_cols = y0+rows*stride, x0+columns*stride
    uvs = np.column_stack(((sample_cols+.5)/w, (sample_rows+.5)/h))
    rays = camera.rays(uvs)
    # Smooth depth inside the mask so background depths cannot pull the rim outward.
    raw_depth = frame.depth[y0:y1, x0:x1]
    lower, upper = np.quantile(raw_depth[crop], (.03, .97))
    blurred = gaussian_filter(np.where(crop, raw_depth.clip(lower, upper), 0.), 1.)
    weights = gaussian_filter(crop.astype(np.float32), 1.)
    depth = blurred[rows*stride, columns*stride] / weights[rows*stride, columns*stride]
    # Fill volume along the view rays. A narrow trunk receives less thickness than its crown.
    radius = distance_transform_edt(np.pad(crop, 1))[1:-1, 1:-1][rows*stride, columns*stride]
    thickness = np.clip((1.8*radius+.5)/frame.intrinsics[0, 0], .002, .30)*depth
    if flat_support is not None or utensil_relief:
        # Preserve blade and finger-hole boundaries. Intersect the silhouette
        # with the support plane when it is visible across the entire tool.
        gauge = .026*np.linalg.norm(np.ptp(rays*depth[:, None], axis=0))
        underside = np.zeros(len(rays))
        if flat_support is not None:
            np.divide(flat_support, rays[:, 1], out=underside, where=np.abs(rays[:, 1]) > .08)
        median_depth = np.median(depth)
        if flat_support is not None and flat_support < -gauge and np.all((underside > .35*median_depth) & (underside < 2.3*median_depth)):
            depth = underside*(1+gauge/flat_support)
            thickness = underside-depth
        else:
            # Inverse depth is affine in normalized image coordinates on a plane.
            design = np.column_stack((uvs - .5, np.ones(len(uvs))))
            inv = 1/depth
            coef = np.linalg.lstsq(design, inv, rcond=None)[0]
            err = np.abs(design@coef-inv)
            good = err <= np.quantile(err, .8)
            coef = np.linalg.lstsq(design[good], inv[good], rcond=None)[0]
            depth = 1/np.clip(design@coef, .6/median_depth, 1.6/median_depth)
            thickness = np.full_like(depth, gauge)
        if utensil_relief:
            # Fit the visible metal to its own depth plane. Wider sections can form a
            # basin while handles stay thin. Through-holes retain their boundaries.
            wide = max(2., float(np.quantile(radius,.98)))
            span = wide*median_depth/frame.intrinsics[0,0]
            inner = np.clip(radius/wide,0.,1.)
            depth += .32*span*inner**1.5
            thickness = np.minimum(thickness, max(.0015*median_depth,.075*span))
    vertices = np.vstack((rays*depth[:, None], rays*(depth+thickness)[:, None]))
    edges = front[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, groups, frequencies = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    first, second = edges[frequencies[groups] == 1].T
    sides = np.concatenate((np.column_stack((second, first, first+count)),
                            np.column_stack((second, first+count, second+count))))
    mesh = trimesh.Trimesh(vertices=vertices, faces=np.vstack((front, front[:, ::-1]+count, sides)), process=False)
    pixels = frame.rgb[sample_rows, sample_cols].astype(float)
    paint(mesh, np.vstack((pixels, .89*pixels)), vertices=True)
    mesh.remove_unreferenced_vertices()
    return mesh


def _room_bounds(points, floor, distance):
    low, high = np.quantile(points, (.025, .975), axis=0)
    low = np.minimum(low, (-.35*distance, floor, -1.25*distance))
    high = np.maximum(high, (.35*distance, floor+.65*distance, .36*distance))
    low[1] = floor
    low[[0, 2]] -= .14*distance
    high[[0, 2]] += .14*distance
    return np.stack((low, high))


def _block(scene, name, extents, center, color):
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(center)
    scene.add_geometry(paint(mesh, color), node_name=name, geom_name=name)


def _opening_bounds(opening, camera, axis, coordinate, start, end, bottom, top):
    cross = 2-axis
    if opening.bbox_uv:
        x0, y0, x1, y1 = opening.bbox_uv
        rays = camera.rays([(x0, y0), (x1, y0), (x0, y1), (x1, y1)])
        if np.all(np.abs(rays[:, axis]) > 1e-5):
            depth = coordinate / rays[:, axis]
            if np.all(depth > 0):
                corners = rays * depth[:, None]
                lo, hi = corners[:, [cross, 1]].min(0), corners[:, [cross, 1]].max(0)
                lower = np.maximum(lo, [start, bottom])
                upper = np.minimum(hi, [end, top])
                if np.all(upper-lower > .02*min(end-start, top-bottom)):
                    return *lower, *upper
    width, height = end-start, top-bottom
    position = {"left": .24, "right": .76}.get(opening.position_on_wall, .5)
    # Along a far wall, the lateral axis increases from left to right.
    if axis == 0 and coordinate < 0:
        position = 1-position
    mid = start+position*width
    door = opening.kind in ("door", "门", "门洞")
    half = width*(.11 if door else .18)
    return mid-half, bottom if door else bottom+.38*height, mid+half, bottom+.79*height if door else bottom+.78*height


def _walls(scene, plan, camera, bounds, walls, distance):
    low, high = bounds
    thickness = .018*distance
    surfaces = {surface.id: surface for surface in plan.surfaces}
    openings = []
    for identifier, (axis, coordinate) in walls.items():
        cross = 2-axis
        start, end = low[cross], high[cross]
        bottom, top = low[1], high[1]
        holes = []
        for opening in plan.openings:
            if opening.wall_id != identifier:
                continue
            box = _opening_bounds(opening, camera, axis, coordinate, start, end, bottom, top)
            holes.append(box)
            openings.append({"id": opening.id, "wall_id": identifier, "wall_bounds": list(box)})
        line = sorted({start, end, *(x for x0, _, x1, _ in holes for x in (x0, x1))})
        height = sorted({bottom, top, *(y for _, y0, _, y1 in holes for y in (y0, y1))})
        surface = surfaces.get(identifier)
        color = surface_color(surface.color if surface else None, (186, 179, 163))
        for i, (x0, x1) in enumerate(zip(line, line[1:])):
            for j, (y0, y1) in enumerate(zip(height, height[1:])):
                x, y = (x0+x1)/2, (y0+y1)/2
                if any(a <= x <= c and b <= y <= d for a, b, c, d in holes):
                    continue
                size = np.full(3, thickness)
                position = np.full(3, coordinate)
                size[[cross, 1]], position[[cross, 1]] = (x1-x0, y1-y0), (x, y)
                _block(scene, f"wall {identifier} {i} {j}", size, position, color)
    return openings


def _object_yaw(facing, center, centers):
    angles = {"left": -np.pi/2, "right": np.pi/2, "camera": 0., "away": np.pi}
    if facing in angles:
        return angles[facing]
    if facing in centers:
        direction = centers[facing]-center
        return math.atan2(direction[0], direction[2])
    return 0.


def _projected_box(camera, vertices):
    uv = camera.project(vertices)
    return np.r_[uv.min(0), uv.max(0)]


def _asset_position(camera, mesh):
    return {"box_uv": np.clip(_projected_box(camera, mesh.vertices), 0., 1.).tolist(),
            "center": mesh.bounds.mean(0).tolist(), "bounds": mesh.bounds.tolist()}


def _place_asset(mesh, camera, measure, floor, yaw, scale, walls, item, bounds, *,
                 depth_width_limit=None, crown_depth_ratio=None, preserve_radius=False):
    vertices = mesh.vertices.copy()
    vertices -= [mesh.bounds.mean(0)[0], mesh.bounds[0, 1], mesh.bounds.mean(0)[2]]
    extent = np.maximum(np.ptp(vertices, axis=0), 1e-6)
    rotation = Rotation.from_euler("y", yaw).as_matrix()
    center, width, height = measure
    target = np.asarray(item.bbox_uv) if item.bbox_uv is not None else None
    if (preserve_radius and item.support_id and target is not None
            and target[1] <= .01 and target[3] < .98 and floor < 0):
        # With the rim outside the photograph, the visible foot and its support
        # constrain placement more directly than the median depth of the vessel.
        u = (target[0]+target[2])*.5
        ray = camera.rays([(u, target[3])])[0]
        if ray[1] < -.12:
            contact_depth = floor/ray[1]
            if .20*scale < contact_depth < 3.*scale:
                pixels = (target[2]-target[0])*camera.frame.depth.shape[1]
                width = pixels*contact_depth/camera.frame.intrinsics[0, 0]
                center = ray*(contact_depth + .25*width)
    rotated_width = max(np.ptp((vertices @ rotation.T)[:, 0]), 1e-6)
    horizontal = width / rotated_width
    vertical = horizontal if preserve_radius else height/extent[1]
    base = np.array([horizontal, vertical, horizontal])
    lower, upper = bounds

    def placed(params):
        dx, dz, width_scale, height_scale, *depth_scale = params
        if preserve_radius:
            size = base * [width_scale, width_scale * height_scale, width_scale]
        else:
            size = base * [width_scale, height_scale, depth_scale[0]]
        if crown_depth_ratio is not None:
            size[2] = crown_depth_ratio * size[0] * extent[0] / extent[2]
        elif depth_width_limit is not None:
            size[2] = min(size[2], depth_width_limit * size[0] * extent[0] / extent[2])
        rotated = (vertices*size) @ rotation.T
        lo, hi = rotated.min(0), rotated.max(0)
        xz = center[[0, 2]] + [dx*scale, dz*scale]
        private_low, private_high = lower[[0, 2]]-lo[[0, 2]], upper[[0, 2]]-hi[[0, 2]]
        xz = np.clip(xz, private_low, np.maximum(private_low, private_high))
        if item.against_id in walls:
            axis, coordinate = walls[item.against_id]
            face = lo[axis] if coordinate < (lower[axis]+upper[axis])/2 else hi[axis]
            snapped = coordinate - face + (.012*scale if face == lo[axis] else -.012*scale)
            if item.source != "observed" or abs(snapped-xz[axis//2]) < .16*scale:
                xz[axis//2] = snapped
        return rotated + (xz[0], floor, xz[1])

    initial = [0., 0., 1., 1.] if preserve_radius else [0., 0., 1., 1., 1.]
    if target is not None:
        def residual(params):
            projected = _projected_box(camera, placed(params))
            projected = np.where((target < .025) | (target > .975), projected.clip(0., 1.), projected)
            span = np.maximum(target[2:]-target[:2], .05)
            return np.r_[.88*(projected-target)/np.tile(span, 2),
                         .26*params[:2], .21*(params[2:]-1.)]

        limits = (([-.34, -.33, .40, .80], [.34, .33, 1.68, 1.25]) if preserve_radius else
                  ([-.34, -.33, .40, .42, .46], [.34, .33, 1.68, 1.63, 1.8]))
        fit = least_squares(residual, initial, bounds=limits, max_nfev=35, diff_step=.005)
        mesh.vertices = placed(fit.x)
    else:
        mesh.vertices = placed(initial)
    return mesh


_FLAT_FOOD = re.compile(r"\b(?:pastry|flatbread|pizza|pancakes?|waffles?|cookies?|biscuits?|"
                        r"toast|tart|crepe|omelet|omelette|bread slice|slice of bread)\b|"
                        r"薄饼|煎饼|吐司|面包片|三明治片|披萨|酥饼|曲奇|蛋挞|点心", re.I)


def _place_plated_food(mesh, camera, mask, dish, plate_mask, label, visible_shape=None):
    """Estimate relief over nearby visible plate pixels and place the original mesh on that footprint."""
    upright = re.search(r"\b(?:tower|stack(?:ed)?|standing|upright|tall|thick|high[- ]domed?)\b|"
                        r"立着|直立|堆叠|叠起|高耸|厚实|厚切|厚片|高拱|厚层",
                        f"{label} {visible_shape or ''}", re.I)
    if upright or not _FLAT_FOOD.search(label) or mask is None or plate_mask is None or mask.sum() < 100:
        return None
    h, w = mask.shape
    y, x = np.nonzero(mask)
    span = max(np.ptp(x), np.ptp(y))
    if span < 18 or min(x.min(), y.min(), w-1-x.max(), h-1-y.max()) <= 1:
        return None
    center = np.array([x.mean(), y.mean()])
    # Only nearby photographed ceramic can support an estimate beneath the food.
    support = plate_mask & ~mask & (distance_transform_edt(~mask) < .24*span)
    sy, sx = np.nonzero(support)
    if len(sx) < max(60, .09*len(x)):
        return None
    sectors = np.histogram(np.arctan2(sy-center[1], sx-center[0]), bins=np.linspace(-np.pi, np.pi, 9))[0]
    if np.count_nonzero(sectors > .035*len(sx)) < 4:
        return None

    def design(xpos, ypos):
        xy = (np.column_stack((xpos, ypos))-center)/span
        return np.column_stack((xy, np.ones(len(xy))))

    # A plane has affine inverse depth. A robust fit limits the influence of
    # decoration, crumbs and the raised lip in the surrounding ceramic ring.
    keep = np.linspace(0, len(sx)-1, min(1800, len(sx)), dtype=int)
    sy, sx = sy[keep], sx[keep]
    A = design(sx, sy)
    inverse = 1/camera.frame.depth[sy, sx]
    weight = np.ones(len(sx))
    for _ in range(4):
        coef = np.linalg.lstsq(A*weight[:, None], inverse*weight, rcond=None)[0]
        err = np.abs(A@coef-inverse)
        weight = np.sqrt(np.minimum(1., max(np.median(err), 1e-7)/np.maximum(err, 1e-7)))
    food_inverse = design(x,y)@coef
    if min(food_inverse.min(), (A@coef).min()) <= 0.:
        return None
    rays = camera.rays(np.column_stack(((x+.5)/w, (y+.5)/h)))
    if rays[:,1].max() > -.21:
        return None
    footprint = rays[:,[0,2]]*(dish.support_height/rays[:,1:2])
    length = np.ptp(footprint, axis=0).max()
    if (length <= 1e-8 or dish.outline != "round" or
            np.mean(np.linalg.norm(footprint-dish.center_xz, axis=1) <= 1.04*dish.radius) < .92):
        return None
    relative = (camera.frame.depth[y,x]-1/food_inverse)*rays[:,1]
    height = float(np.quantile(relative, .94))
    noise = float(np.quantile(np.abs(1/(A@coef)-1/inverse), .80)*np.median(abs(rays[:,1])))
    # A tall muffin, a slice standing on edge, or unreliable monocular depth
    # should retain the model's ordinary tall geometry and placement.
    if height < -.04*length or height+2*noise > .24*length or noise > .055*length:
        return None
    axes = np.linalg.eigh(np.cov(footprint.T))[1]
    short = np.ptp(np.quantile(footprint@axes, [.01,.99], axis=0), axis=0).min()
    source_ratio = mesh.extents[1] / max(mesh.extents[[0,2]].max(), 1e-8)
    # Single-image depth can merge a pastry's top with the plate. Preserve part of
    # the modelled crown relative to the measured short axis, including for flaky
    # pastry; use the lower short-axis range for cookies and flatbread.
    if re.search(r"pastry|tart|点心|酥饼|蛋挞", label, re.I):
        minimum = short * np.clip(.60*source_ratio, .28, .38)
    elif re.search(r"waffle|cookies?|biscuits?|toast|曲奇|吐司|面包片", label, re.I):
        minimum = short * np.clip(.42*source_ratio, .08, .18)
    else:
        minimum = short * np.clip(.32*source_ratio, .035, .10)
    relief = float(np.clip(max(height+2*noise, minimum), .025*length, .24*length))
    original = mesh.vertices
    uv = camera.project(original)
    span_uv = np.ptp(uv, axis=0)
    if min(span_uv) <= 1e-6 or np.ptp(original[:, 1]) <= 1e-8:
        return None
    # Retain the asset's own faces, texture and relief ordering while fitting
    # the two image axes to the bounds of its photographed, segmented outline.
    lo = [x.min()/w, y.min()/h]
    hi = [(x.max()+1)/w, (y.max()+1)/h]
    aligned = lo + (uv-uv.min(0))/span_uv * (np.asarray(hi)-lo)
    view = camera.rays(aligned)
    if view[:,1].max() > -.15:
        return None
    # The photographed footprint fixes the horizontal coordinates. Estimate each
    # model vertex's front-to-back position from adjacent projected vertices, so
    # the far crust also occupies volume when the camera grazes the plate.
    image_xy = aligned*[w,h]-.5
    visible = np.zeros(mask.shape, np.uint8)
    for triangle in np.rint(image_xy[mesh.faces]).astype(np.int32):
        cv2.fillConvexPoly(visible,triangle,1)
    distance = distance_transform_edt(visible)
    px = np.rint(image_xy).astype(int).clip([0,0],[w-1,h-1])
    edge = distance[px[:,1],px[:,0]] / max(1.,np.quantile(distance[visible!=0],.94))
    crown = np.sqrt(np.clip(edge,0.,1.)*(2-np.clip(edge,0.,1.)))
    depth = -(original@camera.rotation)[:,2]
    near = cKDTree(image_xy).query(image_xy,k=min(40,len(image_xy)))[1]
    nearest,farthest = np.quantile(depth[near],[.06,.94],axis=1)
    fraction = np.clip((farthest-depth)/np.maximum(farthest-nearest,1e-7),0,1)
    height_fraction = np.clip(.025 + .92*crown*(.10+.90*fraction) +
                              .055*(original[:,1]-original[:,1].min())/np.ptp(original[:,1]),0.,1.)

    pairs = np.vstack((mesh.edges_unique,mesh.edges_unique[:, ::-1]))
    dst,src = pairs.T
    degree = np.maximum(1, np.bincount(dst,minlength=len(original)))
    for _ in range(6):
        local = np.bincount(dst,weights=height_fraction[src],minlength=len(original))/degree
        height_fraction = .60*height_fraction + .40*local
    # The outer lip can lift the food above the nominal plate centre. Correct
    # its complete horizontal footprint together at the new contact height.
    base = dish.support_height
    for _ in range(8):
        vertices = view*((base+.06*relief)/view[:,1])[:,None]
        vertices[:,1] = base + relief*height_fraction
        clearance = dish_clearance(dish, vertices)
        if not np.isfinite(clearance) or abs(clearance) > .20*length:
            return None
        if abs(clearance) < .0006*length:
            break
        base += .0003*length-clearance
    if abs(clearance) > .002*length:
        return None
    vertices[:,1] += .0003*length - clearance
    clearance = dish_clearance(dish, vertices)
    if abs(clearance) > .002*length:
        return None
    mesh.vertices = vertices
    # The blurred top carries the photograph's crust colours. Exposed underside
    # vertices take more of the median food colour to avoid copying the plate.
    _,nearest_pixel = distance_transform_edt(~mask,return_indices=True)
    yp,xp = nearest_pixel[:,px[:,1],px[:,0]]
    rgb = camera.frame.rgb
    typical = np.median(rgb[mask],axis=0)
    samples = rgb[yp,xp]
    blend = .26+.70*fraction
    colors = typical + (samples-typical)*blend[:,None]
    paint(mesh, colors, vertices=True)
    return {"support_samples": len(sx), "depth_relief_over_span": height/length,
            "depth_noise_over_span": noise/length, "height_over_footprint": relief/length,
            "surface_gap_over_span": float(clearance/length)}


def build_planned_world(pipeline: Pipeline, image, focal, plan: ScenePlan, directory: Path, *,
                        selected: Result | None = None, generator: AssetGenerator | None = None,
                        instance_outlines: dict[str,np.ndarray] | None = None):
    if plan.scene_type == "uncertain":
        raise ValueError("当前照片缺少可靠的空间线索，可查看场景规划。")
    if not plan.objects and plan.scene_type in ("object", "tabletop"):
        raise ValueError("场景规划中缺少可以构建的主体。")
    if plan.scene_type == "outdoor" and not any(surface.kind.lower() in _FLOOR for surface in plan.surfaces):
        raise ValueError("户外照片需要可辨认的地面，当前可查看场景规划。")

    frame = selected.depth_frame if selected is not None else pipeline.depth.predict(image, focal)
    if frame.valid.sum() < 40:
        raise ValueError("有效深度过少，无法校准三维场景。")
    distance = float(np.median(frame.depth[frame.valid]))
    masks = {}
    shape_masks = {}
    instance_hints = {}
    floor_hint = frame.valid.copy()
    instance_outlines = instance_outlines or {}
    for item in plan.objects:
        if selected is not None:
            mask = selected.target_mask & frame.valid
            masks[item.id] = shape_masks[item.id] = mask
            floor_hint &= ~mask
            continue
        if not item.bbox_uv:
            continue
        if item.id in instance_outlines:
            observed = cv2.resize(instance_outlines[item.id].astype(np.uint8),frame.depth.shape[::-1],
                                  interpolation=cv2.INTER_NEAREST).astype(bool) & frame.valid
            if observed.sum() >= 12:
                masks[item.id] = shape_masks[item.id] = observed
                floor_hint &= ~observed
                continue
        x0, y0, x1, y1 = item.bbox_uv
        target = Target(item.label, item.point_uv or ((x0+x1)/2, (y0+y1)/2), item.bbox_uv)
        box = _box_mask(item.bbox_uv, frame.depth.shape)
        mask, method, _ = pipeline._mask(image, frame, target)
        if method != "studio-contour":
            mask = mask & box
        mask = mask & frame.valid
        positive, negative = _sibling_points(item, plan.objects, frame.depth.shape)
        separated = None
        if negative and hasattr(pipeline, "separate_instance_mask"):
            separated = pipeline.separate_instance_mask(image, frame, target, mask, positive, negative)
            if separated is not None:
                mask = separated & frame.valid
                instance_hints[item.id] = {"positive_uv": positive, "negative_uv": negative}
        if separated is None and item.point_uv and item.handle_uv and is_spoon(item.label, item.visible_shape):
            refine = getattr(pipeline, "refine_spoon_mask", None)
            if refine is not None:
                candidate = refine(image, frame, target, mask, (item.point_uv, item.handle_uv))
                if candidate is not None:
                    mask = candidate & frame.valid
        if np.count_nonzero(mask) >= 12:
            shape_masks[item.id] = mask
        masks[item.id] = shape_masks.get(item.id, box & frame.valid)
        floor_hint &= ~masks[item.id]
    guided = floor_hint & _surface_hint(plan.surfaces, frame.depth.shape)
    rotation, floor = _estimate_floor(Camera(frame, np.eye(3)), guided if guided.sum() >= 100 else floor_hint, distance)
    if plan.scene_type == "object" and len(plan.objects) == 1:
        item = plan.objects[0]
        if is_cup(item.label, item.visible_shape) and item.id in shape_masks:
            rotation = cup_rim_rotation(shape_masks[item.id], frame.intrinsics, rotation)
    camera = Camera(frame, rotation)
    points = camera.image_points(frame.valid)
    bounds = _room_bounds(points, floor, distance)
    low, high = bounds
    scene = trimesh.Scene()
    surfaces = {surface.id: surface for surface in plan.surfaces}
    supporting = {item.id: floor for item in plan.surfaces if item.kind.lower() in _FLOOR}
    walls = {}
    openings, warnings = [], []
    if plan.scene_type in ("indoor", "outdoor", "tabletop"):
        ground_rgb = (166, 151, 132)
        h = frame.depth.shape[0]
        if plan.scene_type == "outdoor" and floor_hint[3*h//4:].any():
            ground_rgb = np.median(frame.rgb[3*h//4:][floor_hint[3*h//4:]], axis=0)
        floor_color = surface_color(next((s.color for s in plan.surfaces if s.id in supporting and s.color), None),
                                    ground_rgb)
        thickness = .021*distance
        _block(scene, "floor", [high[0]-low[0], thickness, high[2]-low[2]],
               [(low[0]+high[0])/2, floor-thickness/2, (low[2]+high[2])/2], floor_color)
    if plan.scene_type == "indoor":
        free = list(_SIDE_AXES)
        for identifier, surface in surfaces.items():
            if surface.kind.lower() not in _WALL:
                continue
            if not free:
                warnings.append(f"当前平面布局省略了额外墙面「{identifier}」。")
                continue
            side = surface.relative_side if surface.relative_side in free else free[0]
            free.remove(side)
            axis, limit = _SIDE_AXES[side]
            if surface.source == "observed" and surface.anchors_uv and len(surface.anchors_uv) >= 2:
                h, w = frame.depth.shape
                uv = np.asarray(surface.anchors_uv)
                columns = np.minimum((uv[:, 0]*w).astype(int), w-1)
                rows = np.minimum((uv[:, 1]*h).astype(int), h-1)
                good = frame.valid[rows, columns]
                samples = camera.rays(uv[good]) * frame.depth[rows[good], columns[good], None]
                if len(samples) >= 2 and np.ptp(samples[:, axis]) < .18*distance:
                    anchor = float(np.median(samples[:, axis]))
                    if (limit == 0 and anchor < -.24*distance) or (limit == 1 and anchor > .24*distance):
                        bounds[limit, axis] = anchor
            walls[identifier] = axis, bounds[limit, axis]
        for side in free:
            axis, limit = _SIDE_AXES[side]
            walls[f"inferred-{side}-wall"] = axis, bounds[limit, axis]
        openings = _walls(scene, plan, camera, bounds, walls, distance)
        if any(surface.kind.lower() in ("ceiling", "天花板", "顶面") for surface in plan.surfaces):
            _block(scene, "ceiling", [high[0]-low[0], thickness, high[2]-low[2]],
                   [(low[0]+high[0])/2, high[1], (low[2]+high[2])/2], (202, 199, 187))

    measurements = {}
    colors = {}
    for rank, item in enumerate(plan.objects):
        mask = masks.get(item.id)
        if mask is not None and mask.any():
            sample = camera.image_points(mask)
            center = np.median(sample, axis=0)
            span = np.subtract(*np.quantile(sample, (.95, .05), axis=0))
            colors[item.id] = np.median(frame.rgb[mask], axis=0)
            width, height = np.clip(span[:2], .035*distance, .85*distance)
        else:
            center = np.array([.13*distance*((rank % 5)-2), floor, -.82*distance])
            width, height = .17*distance, .20*distance
        if plan.scene_type in ("object", "tabletop") and item.support_id is None and mask is not None and mask.any():
            center[1] = float(np.quantile(sample[:, 1], .04))
        measurements[item.id] = center, width, height

    centers = {key: value[0] for key, value in measurements.items()}
    for item in plan.objects:
        references = [centers[ref][2] for ref in item.in_front_of if ref in centers]
        if references and (item.source != "observed" or not item.bbox_uv):
            centers[item.id][2] = min(-.2*distance, max(centers[item.id][2], max(references)+.08*distance))
    completions = complete_tree_occlusions(frame, plan.objects, shape_masks) if plan.scene_type == "outdoor" else {}
    waiting = {item.id: item for item in plan.objects}
    details = []
    dishes = {}
    used_silhouette = False
    while waiting:
        ready = (item for item in waiting.values() if item.support_id not in waiting)
        # Fit supporting dishes before the cutlery resting on their photographed outlines.
        item = min(ready, key=lambda obj: is_spoon(obj.label))
        waiting.pop(item.id)
        color = surface_color(item.color, colors.get(item.id, (167, 145, 115)))
        geometry = "template"
        shape_mask = shape_masks.get(item.id)
        completion = completions.get(item.id)
        asset_mask = completion.mask if completion else shape_mask
        asset_rgb = completion.rgb if completion else frame.rgb
        support_height = supporting.get(item.support_id, centers[item.id][1] if plan.scene_type == "object" else floor)
        cup, plate, tree = None, None, None
        spoon_options = dict(bowl_uv=item.point_uv, handle_uv=item.handle_uv, material=item.material,
                             visible_shape=item.visible_shape, supporting_dishes=dishes.values())
        seat = support_height if item.support_id else None
        spoon = fit_spoon_asset(item.label, camera, shape_mask, seat, **spoon_options)
        shared_bowl = None
        if item.point_uv and item.handle_uv and shape_mask is not None and is_spoon(item.label):
            for peer in plan.objects:
                if (peer.id == item.id or peer.support_id != item.support_id or not is_spoon(peer.label)
                        or not peer.point_uv or not peer.handle_uv or peer.id not in shape_masks):
                    continue
                inferred = complete_shared_bowl(shape_mask, item.point_uv, item.handle_uv, shape_masks[peer.id],
                                                 peer.point_uv, peer.handle_uv)
                if inferred is not None:
                    # A visible crescent can itself pass the broad-head shape test.
                    # Complete it only if the neighbouring rim restores substantial area.
                    if spoon is not None and np.count_nonzero(inferred & ~shape_mask) < .12*shape_mask.sum():
                        continue
                    candidate = fit_spoon_asset(item.label, camera, inferred, seat, **spoon_options)
                    if candidate is not None:
                        spoon = candidate
                        shared_bowl = peer.id
                        break
        fruit = fit_fruit_asset(item.label, camera, shape_mask, support_height if item.support_id else None,
                                visible_shape=item.visible_shape)
        mesh = None
        dish_label = is_table_plate(item.label, item.visible_shape)
        cup_label = is_cup(item.label, item.visible_shape)
        fork = _fork_outline(item.label, shape_mask) if shape_mask is not None else None
        if spoon is not None:
            mesh, geometry = spoon.mesh, "spoon-profile"
        elif fruit is not None:
            mesh, geometry = fruit.mesh, "fruit-profile"
        elif dish_label and shape_mask is not None:
            plate = fit_plate_asset(camera, shape_mask, support_height, distance, measurements[item.id], color,
                                    box=item.bbox_uv, nonround=not is_round_plate(item.label, item.visible_shape))
            if plate is not None:
                mesh, geometry = plate.mesh, "plate-profile"
        elif cup_label and shape_mask is not None:
            cup = fit_cup_asset(item.label, frame.rgb, shape_mask, color)
            if cup is not None:
                mesh, geometry = cup.mesh, "cup-profile"
        elif shape_mask is not None and (instance_category(item.label) in {"spoon", "ladle"}
                                         or is_spoon(item.label, item.visible_shape)):
            # A hand, food or the frame can interrupt the rim or handle. An
            # unconstrained image-to-mesh estimate may move these narrow parts.
            mesh = _silhouette_mesh(camera, shape_mask, utensil_relief=True)
            geometry = "observed-utensil-shell"
        elif shape_mask is not None and (_FLAT_TOOL.search(item.label) or fork is not None):
            mesh = _silhouette_mesh(camera, fork if fork is not None else shape_mask, flat_support=support_height)
            geometry = "flat-tool"
        if mesh is None and (shape_mask is not None or not (dish_label or cup_label)):
            if generator is not None and asset_mask is not None:
                try:
                    mesh = generator.generate(asset_rgb, asset_mask)
                    geometry = ASSET_MODEL_NAME
                except AssetGenerationError as error:
                    warnings.append(f"「{item.label}」{error} 已尝试用照片轮廓或几何模板补建。")
            tree = fit_tree_asset(item.label, asset_rgb, asset_mask, mesh) if asset_mask is not None else None
            if tree is not None:
                mesh = tree.mesh
                if geometry != ASSET_MODEL_NAME:
                    geometry = "tree-profile"
            elif mesh is None:
                if selected is None:
                    mesh = object_asset(item.label, color)
                if mesh is None and shape_mask is not None:
                    geometry = "silhouette"
                    mesh = _silhouette_mesh(camera, shape_mask)
                completion = None
        if mesh is None:
            warnings.append(f"未生成「{item.label}」，可见轮廓过少或无法分割。")
            continue
        yaw = 0.
        if cup is not None and cup.opposite_centers_uv is not None:
            rays = camera.rays(cup.opposite_centers_uv)
            if np.max(rays[:, 1]) < -.12:
                across = np.diff(rays/(-rays[:, 1:2]), axis=0)[0]
                yaw = float(np.clip(np.arctan2(-across[2], across[0]), -np.pi/3, np.pi/3))
        depth_alignment = None
        if geometry == "silhouette":
            used_silhouette = True
        elif plate is None and fruit is None and spoon is None and geometry not in {"flat-tool","observed-utensil-shell"}:
            depth_width_limit = None
            if geometry == "template":
                yaw = _object_yaw(item.facing, centers[item.id], centers)
            else:
                rows, columns = np.nonzero(asset_mask)
                h, w = shape_mask.shape
                item = item.model_copy(update={"bbox_uv": (columns.min()/w, rows.min()/h,
                                                            (columns.max()+1)/w, (rows.max()+1)/h)})
                if any(name in item.label.casefold() for name in ("tree", "树", "shrub", "bush", "灌木")):
                    depth_width_limit = 1.1
            mesh = _place_asset(mesh, camera, measurements[item.id], support_height, yaw, distance, walls, item, bounds,
                                depth_width_limit=depth_width_limit, crown_depth_ratio=tree.depth_ratio if tree else None,
                                preserve_radius=cup is not None)
            if plan.scene_type == "object" and len(plan.objects) == 1 and shape_mask is not None:
                depth_alignment = align_visible_depth(camera, mesh, shape_mask)
        placement = None
        if item.support_id in dishes and geometry == ASSET_MODEL_NAME:
            placement = _place_plated_food(mesh, camera, shape_mask, dishes[item.support_id],
                                           shape_masks.get(item.support_id), item.label, item.visible_shape)
        scene.add_geometry(mesh, node_name=f"object {item.id}", geom_name=f"object {item.id}")
        supporting[item.id] = plate.support_height if plate is not None else mesh.bounds[1, 1]
        details.append({
            "id": item.id, "label": item.label, "instance_category": instance_category(item.label),
            "source": item.source, "visible_faces": len(mesh.faces),
            "geometry": geometry, **_asset_position(camera, mesh),
            "support_id": item.support_id, "yaw_degrees": math.degrees(yaw),
            "in_front_of": item.in_front_of,
        })
        if item.id in instance_hints:
            details[-1]["instance_hints"] = instance_hints[item.id]
        if item.id in instance_outlines:
            details[-1]["outline_source"] = "instance-detector"
        if shared_bowl is not None:
            details[-1]["bowl_outline_inferred_from"] = shared_bowl
        if tree is not None:
            details[-1].update(crown_form=tree.crown_form, crown_depth_ratio=tree.depth_ratio)
        if cup is not None:
            details[-1]["handle_side"] = cup.handle_side
        if placement is not None:
            details[-1]["plate_depth_fit"] = placement
        if spoon is not None:
            details[-1].update(extended_handle=spoon.extended_handle, scoop_normal=spoon.plane_normal.tolist())
        if plate is not None:
            dishes[item.id] = plate
            details[-1]["dish_center_height"] = plate.support_height
            details[-1]["dish_outline"] = plate.outline
        if fruit is not None:
            details[-1].update(fruit_kind=fruit.kind, fruit_stem=fruit.stem)
        if depth_alignment is not None:
            details[-1]["visible_depth_alignment"] = depth_alignment
        if completion:
            details[-1]["occluded_by"] = list(completion.occluders)
            details[-1]["inferred_pixels"] = int(completion.added.sum())
            warnings.append(f"「{item.label}」被挡住的树冠由同一棵树的可见轮廓推定补全。")

    if plan.scene_type == "tabletop":
        dish_bounds = np.asarray([item["bounds"] for item in details if item["geometry"] == "plate-profile"
                                  and math.isclose(item["bounds"][0][1], floor, abs_tol=1e-6)])
        if len(dish_bounds):
            table_mesh = scene.geometry["floor"]
            axes = [0, 2]
            previous = table_mesh.bounds[:, axes]
            margin = .02*distance
            lower = np.minimum(previous[0], dish_bounds[:, 0, axes].min(axis=0) - margin)
            upper = np.maximum(previous[1], dish_bounds[:, 1, axes].max(axis=0) + margin)
            coordinates = table_mesh.vertices.copy()
            normalized = (coordinates[:, axes] - previous[0]) / (previous[1] - previous[0])
            coordinates[:, axes] = lower + normalized*(upper-lower)
            table_mesh.vertices = coordinates

    occlusion_checks = []
    measured_tools = {obj["id"]:shape_masks[obj["id"]] for obj in details if "outline_source" in obj}
    blockers = [obj["id"] for obj in details if obj["id"] not in measured_tools
                and obj["geometry"] in (ASSET_MODEL_NAME,"template") and obj["source"]=="observed"]
    layer_scales = align_observed_tools(camera, scene.geometry, measured_tools, blockers)
    fitted_ids = set()
    spoon_ids = {item["id"] for item in details if item["geometry"] == "spoon-profile"}
    spoons = [item for item in plan.objects if item.id in spoon_ids and item.point_uv and item.handle_uv]
    spoon_layers = []
    inferred_from = {obj["id"]: obj["bowl_outline_inferred_from"] for obj in details if "bowl_outline_inferred_from" in obj}
    for i, first in enumerate(spoons):
        for second in spoons[i+1:]:
            if first.support_id != second.support_id or first.id in fitted_ids or second.id in fitted_ids:
                continue
            ids = (first.id,second.id)
            pair = nest_spoon_pair(camera, [scene.geometry[f"object {key}"] for key in ids],
                                   (first,second), [shape_masks[key] for key in ids], inferred_from)
            if pair:
                spoon_layers.append(pair)
                fitted_ids.update(ids)
    for item in details:
        if "occluded_by" not in item:
            continue
        completion = completions[item["id"]]
        rear = scene.geometry[f"object {item['id']}"]
        for front_id in completion.occluders:
            front = scene.geometry.get(f"object {front_id}")
            if front is None:
                continue
            overlap = completion.added & shape_masks[front_id]
            result = align_occlusion(camera, rear, front, overlap, distance)
            fitted_ids.update((front_id, item["id"]))
            occlusion_checks.append({"front": front_id, "rear": item["id"], **result})
            if not result["shared_rays"] or result["correct_front_rays"] < .90*result["shared_rays"]:
                warnings.append(f"「{item['label']}」的重叠区域在原视角中仍有摆位偏差。")
    for item in details:
        mesh = scene.geometry[f"object {item['id']}"]
        if item["id"] in fitted_ids or item["id"] in layer_scales:
            item.update(_asset_position(camera, mesh))
        if "plate_depth_fit" in item or "crown_form" in item or item["geometry"] in ("cup-profile", "plate-profile", "fruit-profile", "spoon-profile"):
            # Cache smooth normals for the GLB exporter after the final placement.
            _ = mesh.vertex_normals
    if not details and (plan.scene_type in ("object", "tabletop") or (generator is not None and plan.objects)):
        raise ValueError(warnings[0] if warnings else "当前规划没有可生成的物体。")
    if used_silhouette:
        warnings.append("照片轮廓网格保留可见颜色，背面和厚度从单图推算。")
    if any(item["geometry"] == ASSET_MODEL_NAME for item in details):
        warnings.append(f"{ASSET_MODEL_NAME} 由照片估计物体形体和顶点颜色。")
    if any("crown_form" in item for item in details):
        warnings.append("树冠按照片的冠幅、轮廓和树干位置生成，侧后方体积采用圆冠或锥冠估计。")
    if any(item["geometry"] == "cup-profile" for item in details):
        warnings.append("杯口和杯身按照片轮廓估计，杯把以可见的侧向开孔为依据。")
    if any(item["geometry"] == "plate-profile" for item in details):
        warnings.append("浅盘依照可见盘沿和支撑面拟合，中心保留浅凹面。")
    if any(item["geometry"] == "fruit-profile" for item in details):
        warnings.append("苹果和梨按照片中的果肩、果腹、两侧外沿和可辨果梗生成，背面形状与果皮颜色由单图估计。")
    if any(item["geometry"] == "spoon-profile" for item in details):
        warnings.append("勺碗、勺颈和扁柄来自同一条可见轮廓，凹深、薄壁和裁出画面的柄尾由单图估计。")
    if any(item["geometry"] == "flat-tool" for item in details):
        warnings.append("扁平工具保留照片中的外沿与开孔，厚度按工具尺寸估计。")
    if any(item["geometry"] == "observed-utensil-shell" for item in details):
        warnings.append("部分餐具的可见轮廓间断或带孔，依照原照投影及局部深度生成薄壳，凹深和壁厚为估计值。")
    for i, data in enumerate(details):
        lo, hi = np.asarray(data["bounds"])
        for other in details[:i]:
            if data["support_id"] == other["id"] or other["support_id"] == data["id"]:
                continue
            a, b = np.asarray(other["bounds"])
            if np.all(np.minimum(hi, b) - np.maximum(lo, a) > .035*distance):
                warnings.append(f"「{data['label']}」与「{other['label']}」的包围盒存在交叠。")
    if plan.scene_type == "object":
        bounds = np.stack((np.minimum(scene.bounds[0]-.65*distance, [0., 0., 0.]),
                           np.maximum(scene.bounds[1]+.65*distance, [0., 0., 0.])))
    elif used_silhouette or occlusion_checks or any(item["geometry"] == "plate-profile" for item in details):
        bounds = np.stack((np.minimum(bounds[0], scene.bounds[0]), np.maximum(bounds[1], scene.bounds[1])))
    fov_y = math.degrees(2*math.atan(frame.depth.shape[0]/(2*frame.intrinsics[1, 1])))
    height, width = frame.depth.shape
    intrinsics = frame.intrinsics
    intrinsics_uv = [float(intrinsics[0, 0]/width), float(intrinsics[1, 1]/height),
                     float((intrinsics[0, 2]+.5)/width), float((intrinsics[1, 2]+.5)/height)]
    metadata = {
        "version": 2, "engine": "scene-plan-layout", "scene_type": plan.scene_type, "scale": "relative",
        "scene_plan": plan.model_dump(mode="json"), "warnings": warnings, "openings": openings,
        "camera": {"rotation": rotation.tolist(), "fov_y": fov_y, "aspect": image.width/image.height,
                   "intrinsics_uv": intrinsics_uv},
        "scale_reference": distance, "bounds": bounds.tolist(), "objects": details,
        "occlusion_checks": occlusion_checks, "spoon_layers": spoon_layers, "observed_tool_depth_scales":layer_scales,
        "mesh_faces": int(sum(len(geometry.faces) for geometry in scene.geometry.values())),
    }
    scene.metadata["world"] = metadata
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "world.glb"
    path.write_bytes(scene.export(file_type="glb"))
    (directory/"world.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return path, metadata
