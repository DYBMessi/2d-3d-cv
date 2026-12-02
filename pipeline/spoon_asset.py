"""Recover a single spoon's scoop, neck and handle from its own silhouette."""
from dataclasses import dataclass
import re

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
import trimesh

from .plate_asset import dish_clearance
from .world_assets import paint


_NAME = re.compile(r"\b(?:(?:tea|table|dessert|coffee)?spoon)s?\b|勺|汤匙|湯匙|调羹|餐匙|茶匙", re.I)
_OTHER = re.compile(r"fork|spork|ladle|slotted|measur|spatula|scoop|rest\b|holder|set of|"
                    r"叉|漏勺|量勺|勺架|勺托|长柄汤勺|炒勺|铲", re.I)


def is_spoon(label, visible_shape=None):
    if _OTHER.search(label) or re.search(r"slotted|perforated|漏勺|镂空|带孔|勺面有孔",
                                         visible_shape or "", re.I):
        return False
    found = _NAME.search(label)
    if not found:
        return False
    # Distinguish a spoon from the bowl or plate mentioned next to it.
    if re.search(r"[\u3400-\u9fff]", label):
        return label[found.end():].strip() in ("", "子", "儿")
    return bool(re.match(r"^(?:$|\s+(?:on|in|with|near|next|beside|under|at|to|lying|resting)\b)",
                         label[found.end():], re.I)) and not re.search(
                             r"\b(?:cup|bowl|plate|knife|fork)\s+(?:and|with|beside|near)\s+", label[:found.start()], re.I)


@dataclass(frozen=True)
class SpoonAsset:
    mesh: trimesh.Trimesh
    extended_handle: bool
    plane_normal: np.ndarray


def _outline(mask, bowl_uv, handle_uv):
    rows, cols = mask.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    main = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    xy = np.column_stack(np.nonzero(labels == main)[::-1])
    if len(xy) < max(80, .72*mask.sum()):
        return None
    origin = xy.mean(axis=0)
    axis = np.linalg.eigh(np.cov((xy-origin).T))[1][:, -1]
    right = np.array([-axis[1], axis[0]])
    along, across = (xy-origin) @ axis, (xy-origin) @ right
    length = np.ptp(along)
    if length < 22:
        return None
    bins = np.linspace(along.min(), along.max(), min(85, max(22, round(length/2))))
    indices = np.rint((along-bins[0]) / (bins[1]-bins[0])).astype(int)
    lower, upper = np.full(len(bins), np.inf), np.full(len(bins), -np.inf)
    np.minimum.at(lower, indices, across)
    np.maximum.at(upper, indices, across)
    good = np.isfinite(lower)
    if good.mean() < .93:
        return None
    lower, upper = [gaussian_filter1d(np.interp(bins, bins[good], side[good]), 1.1) for side in (lower, upper)]
    widths = upper-lower+1.
    centers = (lower+upper)*.5
    t = np.linspace(0., 1., len(bins))
    left = np.mean(widths[(t>.04) & (t<.46)])
    right_width = np.mean(widths[(t>.54) & (t<.96)])
    if min(left, right_width)*1.15 >= max(left, right_width):
        return None
    if left < right_width:
        bins, centers, widths = -bins[::-1], -centers[::-1], widths[::-1]
        axis, right = -axis, -right
    peak = np.flatnonzero(t < .53)[np.argmax(widths[t < .53])]
    tail = widths[(t > .55) & (t < .84)]
    bowl_width = widths[peak]
    if not (.045 < t[peak] < .48 and .045 < bowl_width/length < .49 and
            3.8 < bowl_width and np.median(tail) < .68*bowl_width):
        return None
    if bowl_uv is not None and handle_uv is not None:
        hints = np.asarray([bowl_uv, handle_uv])*[cols, rows]-.5
        pixels = np.rint(hints).astype(int).clip([0, 0], [cols-1, rows-1])
        if (np.all(labels[pixels[:, 1], pixels[:, 0]] == main)
                and np.dot(hints[1]-hints[0], axis) < -.28*length):
            return None
    # The first sustained narrowing behind the broad end marks the neck.
    narrow = np.flatnonzero((np.arange(len(t)) > peak) & (widths < .46*bowl_width))
    if not len(narrow) or not .15 < t[narrow[0]] < .72:
        return None
    neck = int(narrow[0])
    projection = (xy-origin) @ axis
    near_border = np.min(np.column_stack((xy, [cols-1, rows-1]-xy)), axis=1) < 1.5
    if np.count_nonzero(near_border & (projection < bins[peak])) > max(2, .08*bowl_width):
        return None
    cropped = np.count_nonzero(near_border & (projection > bins[-1]-.08*length)) >= 2
    if cropped:
        # The cut is evidence for continuation, but not for the full hidden length.
        # Roll a short, rounded butt past the image boundary along the last visible tangent.
        step = bins[1]-bins[0]
        clean = -max(3, round(.035*len(bins)))
        slope = np.polyfit(bins[clean-5:clean], centers[clean-5:clean], 1)[0].clip(-.7, .7)
        butt_width = np.median(widths[clean-3:clean])
        extra = max(3, round(min(.14*length, 2*butt_width)/step))
        gap = np.arange(1, extra+1)*step
        centers[clean:] = centers[clean] + slope*(bins[clean:]-bins[clean])
        widths[clean:] = butt_width
        centers = np.r_[centers, centers[-1]+slope*gap]
        widths = np.r_[widths, butt_width*np.sqrt(np.maximum(0., 1-(gap/gap[-1])**3))]
        bins = np.r_[bins, bins[-1]+gap]
    widths[[0, -1]] = 0.
    # Suppress individual noisy edge pixels while retaining the bend in a real handle.
    curve = origin + bins[:, None]*axis + centers[:, None]*right
    return curve, right, widths, peak, neck, bool(cropped)


def supports_spoon_mask(mask, bowl_uv=None, handle_uv=None):
    """Check that a measured mask contains a broad bowl connected to a long, narrower handle."""
    if mask is None or np.count_nonzero(mask) < 80:
        return False
    return _outline(mask, bowl_uv, handle_uv) is not None


def _shell_faces(count, cross):
    # Each end is a single pole. Intermediate stations run left to right.
    rings = [np.array([0])] + [1 + i*cross + np.arange(cross) for i in range(count-2)]
    rings.append(np.array([1+(count-2)*cross]))
    first, last = rings[1], rings[-2]
    faces = [np.column_stack((np.repeat(0, cross-1), first[:-1], first[1:]))]
    for row, following in zip(rings[1:-2], rings[2:-1]):
        faces.extend((np.column_stack((row[:-1], following[:-1], following[1:])),
                      np.column_stack((row[:-1], following[1:], row[1:]))))
    faces.append(np.column_stack((last[:-1], np.repeat(rings[-1][0], cross-1), last[1:])))
    top = np.vstack(faces)
    boundary = np.r_[rings[0], [row[0] for row in rings[1:-1]], rings[-1],
                     [row[-1] for row in rings[-2:0:-1]]]
    a, b = boundary, np.roll(boundary, -1)
    n = int(rings[-1][0]+1)
    return np.vstack((top, top[:, ::-1]+n,
                      np.column_stack((b, a, a+n)), np.column_stack((b, a+n, b+n))))


def fit_spoon_asset(label, camera, mask, support_height, *, bowl_uv=None, handle_uv=None,
                    material=None, visible_shape=None, supporting_dishes=()):
    if not is_spoon(label, visible_shape) or mask is None or mask.sum() < 80:
        return None
    profile = _outline(mask, bowl_uv, handle_uv)
    if profile is None:
        return None
    curve, right, widths, peak, neck, cropped = profile
    cols, rows = mask.shape[::-1]
    median_depth = float(np.median(camera.frame.depth[mask]))
    cross = np.linspace(-1., 1., 19)
    rr, cc = np.indices((len(curve), len(cross)))
    keep = ((rr!=0) & (rr!=len(curve)-1)) | (cc==len(cross)//2)
    station, offset = rr[keep], cross[cc[keep]]
    xy = curve[station] + (.5*widths[station]*offset)[:, None]*right
    rays = camera.rays((xy+.5)/(cols, rows))
    normal = np.array([0., 1., 0.])
    if support_height is None:
        support_height = np.median(camera.image_points(mask)[:, 1])
    vertical = rays @ normal
    support_depths = support_height/np.minimum(vertical, -1e-8)
    if (np.max(vertical) > -.29 or support_depths.min() < .35*median_depth
            or support_depths.max() > 2.3*median_depth):
        # A tabletop plane cannot explain a front-on or overhead photograph when
        # the estimated camera is level. Use the photo plane at the object's depth.
        normal = camera.rotation[:, 2]
        plane = -median_depth
    else:
        plane = support_height
    projection = rays @ normal
    rim_base = rays * (plane/projection)[:, None]
    across_bowl = rim_base[station==peak]
    width = np.linalg.norm(across_bowl[-1]-across_bowl[0])
    if width < 1e-8:
        return None
    depth, thickness = .18*width, .022*width
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    bowl_t = np.clip(arc[station]/arc[neck], 0., 1.)
    basin = np.sin(np.pi*bowl_t)**.85 * (1-offset**2)
    handle_t = np.clip((arc[station]-arc[neck])/(arc[-1]-arc[neck]), 0., 1.)
    rise = depth*(1-.73*handle_t**1.4) + thickness
    relief = rise - depth*basin
    def surfaces(height):
        top = rays * ((height+relief)/projection)[:, None]
        return top, top-thickness*normal

    top, bottom = surfaces(plane)
    if supporting_dishes and normal[1] == 1.:
        # Re-project at each candidate height, preserving the photographed rim.
        # Evaluate both sides and centre of every cross-section on the same plate.
        for _ in range(6):
            clearance = min(dish_clearance(dish, bottom) for dish in supporting_dishes)
            if not np.isfinite(clearance) or clearance < -.30*median_depth:
                break
            next_plane = max(support_height, plane-clearance+.0005*width)
            if abs(next_plane-plane) < .0005*width:
                break
            plane = next_plane
            top, bottom = surfaces(plane)
    mesh = trimesh.Trimesh(vertices=np.vstack((top, bottom)), faces=_shell_faces(len(curve), len(cross)),
                           process=False)
    if mesh.volume < 0:
        mesh.invert()
    rgb = camera.frame.rgb
    pixels = np.rint(xy).astype(int).clip([0, 0], [cols-1, rows-1])
    sampled = rgb[pixels[:, 1], pixels[:, 0]]
    material_hint = f"{label} {material or ''}"
    metal = not re.search(r"wood|plastic|ceramic|porcelain|bamboo|木|塑料|瓷|竹", material_hint, re.I)
    typical = np.quantile(rgb[mask], .68 if metal else .5, axis=0)
    photo_weight = .16 if metal else .42
    colors = (1.-photo_weight)*typical + photo_weight*sampled
    paint(mesh, np.vstack((colors, .95*colors)), vertices=True)
    mesh.visual.material.metallicFactor = .36 if metal else 0.
    mesh.visual.material.roughnessFactor = .29 if metal else .59
    return SpoonAsset(mesh, cropped, normal)
