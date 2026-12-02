"""Build a hollow cup with handles supported by its visible silhouette."""

from dataclasses import dataclass, replace
import re

import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes, binary_opening, distance_transform_edt, find_objects, label
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import trimesh

from .world_assets import paint


_CUP = re.compile(r"\b(?:cups?|mugs?|teacups?|demitasses?)\b|杯", re.IGNORECASE)
_OTHER = re.compile(
    r"\b(?:holders?|coasters?|lids?|lidded|covered|stemmed|goblets?|trophy|travel|"
    r"insulated|measuring|square|rectangular|sippy|suction|stacked)\b|upside.down|on its side|"
    r"杯垫|杯架|杯盖|杯套|杯托|杯把|杯柄|吸盘|倒扣|侧躺|奖杯|高脚|酒杯|保温|带盖|吸管|量杯|方形|方口",
    re.IGNORECASE,
)
_SIDES = 96


@dataclass(frozen=True)
class CupAsset:
    mesh: trimesh.Trimesh
    handle_side: str | None
    rim_radius: float
    body_height: float
    opposite_centers_uv: tuple | None = None


@dataclass(frozen=True)
class _Handle:
    side: int
    upper: float
    lower: float
    reach: float
    pixel: tuple[float, float]


def is_cup(name: str, visible_shape: str | None = None) -> bool:
    return bool(_CUP.search(name) and not _OTHER.search(f"{name} {visible_shape or ''}"))


def _rim_bounds(mask):
    if mask is None:
        return None
    y, x = np.nonzero(mask)
    if len(y) < 48 or np.ptp(y) < 14 or np.ptp(x) < 14:
        return None
    top, bottom = int(y.min()), int(y.max())
    span = bottom - top
    rim_rows = slice(top + round(.16 * span), top + round(.29 * span) + 1)
    edges = [np.flatnonzero(row)[[0, -1]] for row in mask[rim_rows] if row.any()]
    if not edges:
        return None
    left, right = np.median(edges, axis=0)
    return top, bottom, left, right, (int(x.min()), int(x.max()))


def cup_rim_rotation(mask: np.ndarray, intrinsics: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Infer a single cup's upright axis from a visible uncropped rim arc."""
    bounds = _rim_bounds(mask)
    if bounds is None:
        return rotation
    top, _, left, right, _ = bounds
    radius = (right - left) * .5
    if top < 2 or left < 2 or right >= mask.shape[1] - 2 or radius < 22:
        return rotation
    center = (left + right) * .5
    columns = np.arange(np.ceil(center - .87*radius), np.floor(center + .87*radius) + 1).astype(int)
    columns = columns[mask[:, columns].any(axis=0)]
    if len(columns) < 1.5*radius:
        return rotation
    top_edge = np.argmax(mask[:, columns], axis=0)
    across = (columns - center) / radius

    def residual(params):
        shift, high, rise, slope = params
        arc = 1 - np.sqrt(np.maximum(0, 1 - (across - shift)**2))
        return high + rise*arc + slope*across - top_edge

    fit = least_squares(residual, [0., top, .42*radius, 0.],
                        bounds=([-.09, top-.04*radius, .12*radius, -.14*radius],
                                [.09, top+.04*radius, .82*radius, .14*radius]),
                        loss="soft_l1", f_scale=1.)
    shift, high, rise, _ = fit.x
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    aperture = (rise / radius) * (fx / fy)
    if not .20 <= aperture <= .74 or np.quantile(np.abs(fit.fun), .9) > max(3.5, .04*radius):
        return rotation
    u, v = center + shift*radius, high + rise
    ray = np.array([(u-intrinsics[0, 2])/fx, (intrinsics[1, 2]-v)/fy, -1.])
    ray /= np.linalg.norm(ray)
    up = rotation[1, :2]
    norm = np.linalg.norm(up)
    if norm < .30 or abs(-rotation[1] @ ray - aperture) < .07:
        return rotation
    up = up / norm
    projected = float(up @ ray[:2])
    forward = -ray[2]
    elevation = aperture / np.hypot(projected, forward)
    if elevation >= 1.:
        return rotation
    pitch = np.arctan2(projected, forward) + np.arcsin(elevation)
    if not 0. <= pitch <= np.deg2rad(65) or abs(pitch - np.arctan2(rotation[1, 2], norm)) > np.deg2rad(35):
        return rotation
    normal = np.r_[up*np.cos(pitch), np.sin(pitch)]
    return Rotation.align_vectors([0., 1., 0.], normal)[0].as_matrix()


def _silhouette(mask: np.ndarray | None, rgb=None):
    """Separate the thick body from thin lateral openings and measure their reach."""
    bounds = _rim_bounds(mask)
    if bounds is None:
        return .95, .40, ()
    top, bottom, left, right, extrema = bounds
    span = bottom - top
    distance = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    thickness = .60*distance.max()
    body = distance_transform_edt(distance < thickness) <= thickness
    _, body_x = np.nonzero(body)
    body_left, body_right = body_x.min(), body_x.max()
    if top == 0:
        # A cropped rim can include two disjoint runs: the handle and the vessel.
        left, right = body_left, body_right
    width = right - left
    if width < 10:
        return .95, .40, ()
    center = (left + right) * .5
    height = float(np.clip(.87 * span / width, .52, 1.45))
    base_row = top + round(.80 * span)
    base = np.flatnonzero(mask[base_row] & (np.abs(np.arange(mask.shape[1]) - center) <= .55 * width))
    foot = float(np.clip(np.ptp(base) * .5 / width, .31, .48)) if len(base) else .40

    # Remove small isolated foreground specks, including within a partially
    # masked handle aperture. An open cup mouth near the center cannot qualify.
    opened = binary_opening(mask, iterations=max(1, round(.008 * span)))
    holes = binary_fill_holes(opened) & ~opened
    if top == 0:
        capped = mask.copy()
        ends = np.flatnonzero(mask[0])
        capped[0, ends[0]:ends[-1]+1] = True
        holes |= binary_fill_holes(capped) & ~capped
    if rgb is not None:
        # Segmentation sometimes includes a dark aperture as foreground. Count it
        # only if it is enclosed by brighter material outside the thick body.
        light = rgb.mean(axis=2)
        ceramic = mask & (light > .45*np.quantile(light[mask], .7))
        ceramic = binary_closing(ceramic, iterations=max(1, round(.016*span)))
        dark_holes = binary_fill_holes(ceramic) & ~ceramic
        dark_holes &= ~body
        holes |= dark_holes
    holes, _ = label(holes)
    by_side = {}
    body_width = body_right - body_left
    body_center = .5*(body_left + body_right)
    for index, crop in enumerate(find_objects(holes), 1):
        if crop is None:
            continue
        yy, xx = np.nonzero(holes[crop] == index)
        mean_x = float(xx.mean() + crop[1].start)
        mean_y = float(yy.mean() + crop[0].start)
        offset = mean_x - body_center
        vertical_min = top + (.06 if top == 0 else .20)*span
        if (not .46 * body_width <= abs(offset) <= .96 * body_width
                or not vertical_min <= mean_y <= top + .85 * span
                or not .0022 * body_width * span <= len(yy) <= .16 * body_width * span
                or np.ptp(xx) < .065 * body_width or np.ptp(yy) < .045 * span):
            continue
        side = 1 if offset > 0 else -1
        body_row = np.flatnonzero(body[round(mean_y)])
        outer_row = np.flatnonzero(mask[round(mean_y)])
        if not len(body_row) or not len(outer_row):
            continue
        reach = outer_row[-1]-body_row[-1] if side > 0 else body_row[0]-outer_row[0]
        length = reach/body_width
        if not .085 <= length <= .65:
            continue
        upper = np.clip((bottom - crop[0].start + .025 * span) / (.82 * span), .46, .91)
        lower = np.clip((bottom - crop[0].stop - .030 * span) / (.82 * span), .16, upper - .23)
        if side not in by_side or by_side[side][0] < len(yy):
            if top > 0 and abs(body_center-center) < .04*body_width:
                length = (extrema[1]-right)/width if side > 0 else (left-extrema[0])/width
            by_side[side] = len(yy), _Handle(side, float(upper), float(lower), float(np.clip(length, .19, .39)),
                                            (mean_x, mean_y))
    return height, foot, tuple(entry[1] for entry in by_side.values())


def _body(height, foot, handles):
    # Profile runs from the underside to the rim, then down to the inner floor.
    outside = np.linspace(.06, .96, 36)
    ring_r = foot + (.50 - foot) * outside**.85
    profile = np.vstack((
        (.88 * foot, 0.), (.98 * foot, .012), (foot, .028),
        np.column_stack((ring_r, outside)),
        (.499, .985), (.496, .997), (.486, 1.), (.466, .997), (.456, .983),
        np.column_stack((ring_r[::-1] - .040, outside[::-1])),
        (foot - .048, .060), (foot - .072, .052),
    ))
    angles = np.arange(_SIDES) * (2 * np.pi / _SIDES)
    radial, elevation = profile.T
    ring_points = np.stack((radial[:, None] * np.cos(angles),
                            np.broadcast_to(elevation[:, None] * height, (len(profile), _SIDES)),
                            -radial[:, None] * np.sin(angles)), axis=2)
    vertices = ring_points.reshape(-1, 3)
    rings = np.arange(len(vertices)).reshape(len(profile), _SIDES)
    side = (np.arange(_SIDES) + 1) % _SIDES
    a, b = rings[:-1], rings[:-1, side]
    c, d = rings[1:], rings[1:, side]
    strips = np.ones((len(profile) - 1, _SIDES), dtype=bool)
    attachments = []
    for handle in handles:
        angle_center = 0 if handle.side > 0 else _SIDES // 2
        bands = (angle_center + np.arange(-2, 2)) % _SIDES
        upper = int(np.argmin(np.abs(outside - handle.upper))) + 3
        lower = int(np.argmin(np.abs(outside - handle.lower))) + 3
        # Open matching holes in the outside wall so the tube shares its vertices.
        for site in (upper, lower):
            strips[site - 1:site + 1, bands] = False
        boundary = tuple([(v, -2) for v in (-1, 0, 1)]
                         + [(1, direction) for direction in (-1, 0, 1, 2)]
                         + [(0, 2), (-1, 2)]
                         + [(-1, direction) for direction in (1, 0, -1)])
        attachments.append((
            np.asarray([rings[upper + v, (angle_center + direction) % _SIDES] for v, direction in boundary]),
            np.asarray([rings[lower - v, (angle_center + direction) % _SIDES] for v, direction in boundary]),
        ))

    walls = np.vstack((np.stack((a, b, c), axis=2)[strips], np.stack((b, d, c), axis=2)[strips]))
    caps = np.vstack((np.column_stack((np.full(_SIDES, len(vertices)), rings[0, side], rings[0])),
                      np.column_stack((rings[-1], rings[-1, side], np.full(_SIDES, len(vertices) + 1)))))
    vertices = np.vstack((vertices, (0., 0., 0.), (0., .052 * height, 0.)))
    return vertices, np.vstack((walls, caps)), attachments


def _add_handle(vertices, faces, attachments, handle):
    """Connect one curved tube directly to the two exterior wall openings."""
    upper, lower = attachments
    endpoints = vertices[np.stack((upper, lower))]
    first, last = endpoints.mean(axis=1)
    reach = handle.reach + .50 - abs((first[0] + last[0]) * .5)
    half_gap = (first[1] - last[1]) * .5
    section_y, section_z = np.ptp(endpoints[0], axis=0)[1:] * .5
    phase = np.arctan2(endpoints[0, :, 2] / section_z, (endpoints[0, :, 1] - first[1]) / section_y)

    # A C-shaped center line exits the body horizontally at each attachment.
    arc = np.linspace(0, np.pi, 65)[1:-1]
    x = (first[0] + last[0]) * .5 + (first[0] - last[0]) * .5 * np.cos(arc)
    x += handle.side * reach * np.sin(arc)
    y = (first[1] + last[1]) * .5 + half_gap * np.cos(arc)
    dx = handle.side * reach * np.cos(arc) - (first[0] - last[0]) * .5 * np.sin(arc)
    dy = -half_gap * np.sin(arc)
    length = np.hypot(dx, dy)
    section = section_y * np.cos(phase)
    x = x[:, None] - (handle.side * dy / length)[:, None] * section
    y = y[:, None] + (handle.side * dx / length)[:, None] * section
    z = np.broadcast_to(section_z * np.sin(phase), x.shape)
    tube = np.stack((x, y, z), axis=2).reshape(-1, 3)
    middle = np.arange(len(vertices), len(vertices) + len(tube)).reshape(len(arc), len(upper))
    rings = np.vstack((upper, middle, lower))
    side = (np.arange(len(upper)) + 1) % len(upper)
    a, b, c, d = rings[:-1], rings[:-1, side], rings[1:], rings[1:, side]
    tube_faces = np.vstack((np.stack((a, b, c), axis=2).reshape(-1, 3),
                            np.stack((b, d, c), axis=2).reshape(-1, 3)))
    return np.vstack((vertices, tube)), np.vstack((faces, tube_faces))


def fit_cup_asset(name: str, rgb: np.ndarray, mask: np.ndarray | None, color) -> CupAsset | None:
    """Return a Y-up cup with a continuous rim and a flat, closed underside."""
    if not is_cup(name):
        return None
    height, foot, handles = _silhouette(mask, rgb)
    opposite_centers = None
    if len(handles) == 2:
        # Opposite handles have a common attachment height. A diagonal pair in
        # the picture gives their azimuth on the support plane.
        h, w = mask.shape
        opposite_centers = tuple(((v.pixel[0]+.5)/w, (v.pixel[1]+.5)/h)
                                 for v in sorted(handles, key=lambda v: v.side))
        upper = .5*(handles[0].upper+handles[1].upper)
        lower = .5*(handles[0].lower+handles[1].lower)
        handles = tuple(replace(v, upper=upper, lower=lower) for v in handles)
    vertices, faces, attachments = _body(height, foot, handles)
    for handle, openings in zip(handles, attachments):
        vertices, faces = _add_handle(vertices, faces, openings, handle)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()
    if color is None:
        color = np.median(rgb[mask], axis=0) if mask is not None and mask.any() else (219, 216, 205)
    paint(mesh, color)
    handle_side = None
    if handles:
        handle_side = "both" if len(handles) == 2 else ("right" if handles[0].side > 0 else "left")
    return CupAsset(mesh, handle_side, .50, height, opposite_centers)
