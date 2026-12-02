"""Complete round tableware using its visible rim and supporting plane."""
from dataclasses import dataclass
import re

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
import trimesh

from .world_assets import paint


_DISH = re.compile(r"\b(?:plates?|saucers?|dish(?:es)?)\b", re.IGNORECASE)
_OTHER = re.compile(r"\b(?:license|number|switch|hot|home|satellite|soap|petri|rack|decorative|"
                    r"standing|upright|wall|stack(?:ed)?)\b|"
                    r"车牌|立着|竖放|挂盘|盘架|盘子架|光碟|碟片|飞碟|卫星|培养皿|肥皂碟",
                    re.IGNORECASE)
_NONROUND = re.compile(r"\b(?:square|rectangular|triangular|oblong|oval)\b|方形|方盘|长方|三角|椭圆", re.IGNORECASE)
_CHINESE = ("盘子", "餐盘", "瓷盘", "白盘", "碟", "菜盘", "圆盘", "浅盘", "方盘", "杯托")
_RIM = .12
_SEAT = .043


@dataclass(frozen=True)
class PlateAsset:
    mesh: trimesh.Trimesh
    support_height: float
    center_xz: np.ndarray
    radius: float
    outline: str


def is_table_plate(label: str, visible_shape: str | None = None) -> bool:
    return not _OTHER.search(f"{label} {visible_shape or ''}") and (
        bool(_DISH.search(label)) or label.strip() == "盘" or any(noun in label for noun in _CHINESE)
    )


def is_round_plate(label: str, visible_shape: str | None = None) -> bool:
    return is_table_plate(label, visible_shape) and not _NONROUND.search(f"{label} {visible_shape or ''}")


def _visible_outline(mask, box, explicit):
    """Return a sufficiently complete outer contour for an irregular convex dish."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(contour)
    x, y, w, h = cv2.boundingRect(hull)
    if min(w, h) < 22 or min(x, y) < 2 or x+w >= mask.shape[1]-1 or y+h >= mask.shape[0]-1:
        return None
    # A straight edge imposed by a localization box is not a photographed rim.
    if box is not None:
        left, top, right, bottom = np.asarray(box) * np.tile(mask.shape[::-1], 2)
        if ((x <= left+1 and mask[:, x].sum() > .25*h) or
                (y <= top+1 and mask[y].sum() > .25*w) or
                (x+w >= right-1 and mask[:, x+w-1].sum() > .25*h) or
                (y+h >= bottom-1 and mask[y+h-1].sum() > .25*w)):
            return None
    area = cv2.contourArea(hull)
    if area < 160 or cv2.contourArea(contour) < .64*area:
        return None
    if not explicit and len(hull) >= 5:
        # Compare filled silhouettes in image coordinates. A projected circle
        # stays elliptical even when the camera has the wrong tabletop pitch.
        local = hull - [x, y]
        convex = np.zeros((h, w), np.uint8)
        ellipse = np.zeros_like(convex)
        local = local.astype(np.int32)
        cv2.fillConvexPoly(convex, local, 1)
        cv2.ellipse(ellipse, cv2.fitEllipse(local), 1, -1)
        uncertainty = max(.035*area, 1.5*cv2.arcLength(hull, True))
        if np.count_nonzero(convex ^ ellipse) < uncertainty:
            return None
    return hull[:, 0, ::-1]


def _on_plane(camera, pixels, shape, height, distance):
    h, w = shape
    rays = camera.rays((pixels[:, ::-1] + .5) / (w, h))
    depth = np.divide(height, rays[:, 1], out=np.zeros(len(rays)), where=np.abs(rays[:, 1]) > 1e-6)
    valid = (depth > .12 * distance) & (depth < 3. * distance)
    return rays[valid][:, [0, 2]] * depth[valid, None]


def _rim_pixels(mask, box):
    rows, columns = np.nonzero(mask)
    h, w = mask.shape
    ymin, xmin = np.full(w, h), np.full(h, w)
    ymax, xmax = np.full(w, -1), np.full(h, -1)
    np.minimum.at(ymin, columns, rows)
    np.maximum.at(ymax, columns, rows)
    np.minimum.at(xmin, rows, columns)
    np.maximum.at(xmax, rows, columns)
    edge = ((rows == ymin[columns]) | (rows == ymax[columns])
            | (columns == xmin[rows]) | (columns == xmax[rows]))
    left, top, right, bottom = box or (0., 0., 1., 1.)
    # Leave picture and crop borders out of the rim fit.
    edge &= ((columns > int(left*w)) & (columns < np.ceil(right*w)-1)
             & (rows > int(top*h)) & (rows < np.ceil(bottom*h)-1))
    return np.column_stack((rows[edge], columns[edge]))


def _fit_footprint(edge, inside, distance):
    if len(edge) < 16 or len(inside) < 60:
        return None
    span = np.ptp(np.quantile(inside, (.02, .98), axis=0), axis=0).max()
    lower = max(.32*span, .024*distance)
    upper = min(1.25*span, 1.05*distance)
    if lower >= upper:
        return None
    origin = np.median(inside, axis=0)
    edge, inside = edge-origin, inside-origin
    triples = edge[np.random.default_rng(531).integers(0, len(edge), size=(480, 3))]
    offsets = triples[:, 1:] - triples[:, :1]
    a, b = offsets[:, 0].T
    c, d = offsets[:, 1].T
    determinant = 2*(a*d - b*c)
    good = np.abs(determinant) > .003*lower**2
    if not good.any():
        return None
    p, q = (offsets[good]**2).sum(axis=2).T
    centers = triples[good, 0] + (np.column_stack((p*d[good]-b[good]*q, a[good]*q-p*c[good]))
                                  / determinant[good, None])
    radii = np.linalg.norm(centers-triples[good, 0], axis=1)
    good = (radii >= lower) & (radii <= upper) & (np.linalg.norm(centers, axis=1) <= 1.1*radii)
    if not good.any():
        return None
    centers, radii = centers[good], radii[good]
    residuals = np.linalg.norm(edge[None] - centers[:, None], axis=2) - radii[:, None]
    tolerance = np.maximum(.05*radii, .004*distance)[:, None]
    inliers = np.abs(residuals) < tolerance
    outside = np.mean(np.linalg.norm(inside[None]-centers[:, None], axis=2) > radii[:, None]+tolerance, axis=1)
    score = inliers.mean(1) - 1.35*outside - .03*radii/upper
    best = int(np.argmax(score))
    matched = edge[inliers[best]]
    if len(matched) < max(14, .23*len(edge)) or outside[best] > .16:
        return None
    angles = np.arctan2(*(matched-centers[best]).T)
    angle_span = 2*np.pi - np.diff(np.r_[np.sort(angles), angles.min()+2*np.pi]).max()
    if angle_span < np.deg2rad(58):
        return None
    start = np.r_[centers[best], radii[best]]
    delta = float(tolerance[best, 0])
    fit = least_squares(lambda x: np.linalg.norm(matched-x[:2], axis=1)-x[2], start,
                        bounds=(start - (delta, delta, delta), start + (delta, delta, delta)),
                        loss="soft_l1", f_scale=.5*delta, max_nfev=25).x
    return origin+fit[:2], float(fit[2])


def _dish_mesh(center, radius, height, color, footprint=None):
    # Revolve a continuous ceramic cross section from the filled base to the rim and back.
    profile = np.array([
        [0., _SEAT], [.54, _SEAT], [.62, .046], [.69, .056], [.79, .081], [.89, .110],
        [.95, .121], [.98, .121], [1., _RIM], [1., .101], [.977, .090],
        [.89, .080], [.79, .059], [.68, .031], [.64, .018], [.62, .002],
        [.58, 0.], [.54, .008], [.52, .018], [0., .018],
    ])
    mesh = trimesh.creation.revolve(profile[::-1] * radius, sections=64)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2, (1, 0, 0)))
    if footprint is not None:
        # Map each ring continuously to the same photographed outline. The
        # center, foot, rim and underside retain their common triangulation.
        points = mesh.vertices.copy()
        xz = points[:, [0, 2]]
        radial = np.linalg.norm(xz, axis=1)
        active = radial > 1e-8 * radius
        directions = xz[active] / radial[active, None]
        planes = ConvexHull(footprint-center).equations
        cosine = directions @ planes[:, :2].T
        intercept = np.divide(-planes[:, 2], cosine, out=np.full_like(cosine, np.inf), where=cosine > 1e-7)
        xz[active] *= (intercept.min(axis=1)/radius)[:, None]
        points[:, [0, 2]] = xz
        mesh.vertices = points
    mesh.apply_translation((center[0], height, center[1]))
    _ = mesh.vertex_normals
    return paint(mesh, color)


def dish_clearance(dish, underside):
    # Heights of the exported dish's upward triangles at the spoon's actual XZ
    # coordinates. Checking the outer rim as well as the seat avoids penetration
    # while allowing a spoon to touch a saucer below its highest edge.
    lower, upper = dish.mesh.bounds
    inside = np.all((underside[:, [0, 2]] >= lower[[0, 2]]) &
                    (underside[:, [0, 2]] <= upper[[0, 2]]), axis=1)
    if not np.any(inside):
        return np.inf
    triangles = dish.mesh.triangles[dish.mesh.face_normals[:, 1] > .01]
    a, b, c = triangles.transpose(1, 0, 2)
    ab, ac = b-a, c-a
    determinant = ab[:, 0]*ac[:, 2] - ab[:, 2]*ac[:, 0]
    samples = underside[inside]
    gap = np.inf
    for start in range(0, len(samples), 160):
        points = samples[start:start+160]
        x = points[:, None, 0] - a[:, 0]
        z = points[:, None, 2] - a[:, 2]
        u = (x*ac[:, 2] - z*ac[:, 0])/determinant
        v = (z*ab[:, 0] - x*ab[:, 2])/determinant
        contact = (u >= 0.) & (v >= 0.) & (u+v <= 1.)
        heights = np.where(contact, a[:, 1]+u*ab[:, 1]+v*ac[:, 1], -np.inf)
        gap = min(gap, np.min(points[:, 1] - heights.max(axis=1)))
    return gap


def fit_plate_asset(camera, mask, height, scene_distance, measurement, color, *, box=None,
                    nonround=False) -> PlateAsset | None:
    """Fit a round rim, or backproject the visible outline of a convex nonround dish."""
    center, width, _ = measurement
    radius = .53 * float(width)
    center = np.asarray(center)[[0, 2]].copy()
    footprint = None
    circle = None
    has_mask = mask is not None and mask.sum() >= 60
    if has_mask:
        outline = _visible_outline(mask, box, nonround)
        if outline is not None:
            projected = _on_plane(camera, outline, mask.shape, height, scene_distance)
            if len(projected) == len(outline):
                moments = cv2.moments(projected.astype(np.float32))
                if moments["m00"] > 1e-8:
                    radius = np.sqrt(moments["m00"]/np.pi)
                    center = np.array([moments["m10"], moments["m01"]])/moments["m00"]
                    footprint = projected
    if nonround and footprint is None:
        return None
    if footprint is None and has_mask:
        pixels = np.column_stack(np.nonzero(mask))
        indices = np.linspace(0, len(pixels)-1, min(len(pixels), 720), dtype=int)
        edge = _on_plane(camera, _rim_pixels(mask, box), mask.shape, height, scene_distance)
        inside = _on_plane(camera, pixels[indices], mask.shape, height, scene_distance)
        circle = _fit_footprint(edge, inside, scene_distance)
        if circle is not None:
            center, radius = circle
    if footprint is not None or circle is not None:
        # Adjust the estimate to the height of the photographed outer rim.
        correction = 1 + _RIM*radius/height if abs(height) > 1e-6 else 1.
        if .72 < correction < 1.15:
            center, radius = center*correction, radius*correction
            if footprint is not None:
                footprint *= correction
    mesh = _dish_mesh(center, radius, height, color, footprint)
    return PlateAsset(mesh, height+_SEAT*radius, center, radius, "contour" if footprint is not None else "round")
