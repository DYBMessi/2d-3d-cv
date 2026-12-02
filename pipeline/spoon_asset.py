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
    if re.search(r"slotted|perforated|漏勺|镂空|带孔|勺面有孔", visible_shape or "", re.I):
        return False
    if re.search(r"[\u3400-\u9fff]", label):
        # Chinese grounding labels often start with a description of the head or
        # handle. The final noun names the object; earlier nouns can be references.
        noun = label.rsplit("的", 1)[-1].strip()
        return (not _OTHER.search(noun) and
                re.search(r"(?:勺[子儿]?|汤匙|湯匙|调羹|餐匙|茶匙)$", noun) is not None)
    if _OTHER.search(label):
        return False
    found = _NAME.search(label)
    if not found:
        return False
    # Distinguish a spoon from the bowl or plate mentioned next to it.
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


def trace_spoon_handle(mask, bowl_uv, handle_uv, competing_uv):
    """Follow one continuous visible handle away from a shared bowl."""
    size = np.array(mask.shape[::-1])
    bowl, tip = np.asarray([bowl_uv, handle_uv]) * (size - 1)
    length = np.linalg.norm(tip - bowl)
    if length < 14 or not mask.any():
        return mask
    along = (tip - bowl) / length
    across = np.array([-along[1], along[0]])
    others = np.asarray(competing_uv) * (size - 1) - bowl
    if not np.any((others @ along > .3 * length) & (np.abs(others @ across) < .85 * length)):
        return mask
    axes = np.stack([along, across])
    xy = np.column_stack(np.nonzero(mask)[::-1])
    rotated = (xy - bowl) @ axes.T
    lower = np.floor(rotated.min(axis=0)) - 2
    canvas = np.ceil(rotated.max(axis=0) - lower).astype(int) + 2
    transform = np.column_stack((axes, -axes @ bowl - lower))
    profile = cv2.warpAffine(mask.astype(np.uint8), transform, tuple(canvas), flags=cv2.INTER_NEAREST)
    spans = cv2.morphologyEx(profile, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))
    # Keep the bowl intact. Trace from the identified handle in both directions
    # so that a second prong cannot pull the path across a gap between utensils.
    neck_side = int(np.clip(.15 * length - lower[0], 0, canvas[0] - 1))
    tip_col = int(np.clip(round(length - lower[0]), neck_side, canvas[0] - 1))
    for columns in (range(tip_col, neck_side - 1, -1), range(tip_col, canvas[0])):
        center = -lower[1]
        for column in columns:
            filled = np.r_[False, spans[:, column].astype(bool), False]
            intervals = np.flatnonzero(np.diff(filled)).reshape(-1, 2)
            intervals = intervals[np.diff(intervals, axis=1).ravel() >= max(1., .012 * length)]
            if not len(intervals):
                continue
            midlines = intervals.mean(axis=1)
            delta = np.maximum(np.maximum(intervals[:, 0]-center, center-intervals[:, 1]), 0.)
            i = np.argmin(delta + .15 * np.abs(midlines-center))
            low, high = intervals[i]
            center = .55 * center + .45 * midlines[i]
            profile[:low, column] = profile[high:, column] = 0
    restored = cv2.warpAffine(profile, cv2.invertAffineTransform(transform), tuple(size),
                              flags=cv2.INTER_NEAREST).astype(bool) & mask
    if .32 * mask.sum() <= restored.sum() < .97 * mask.sum():
        return restored
    return mask


def separate_bowl_rim(rgb, mask, bowl_uv, handle_uv, competing_uv):
    """Separate a scoop from a larger reflective surface surrounding its visible rim."""
    from scipy.ndimage import distance_transform_edt

    outline = _outline(mask, bowl_uv, handle_uv)
    if outline is None:
        return None
    curve, _, widths, peak, _, _ = outline
    size = np.asarray(mask.shape[::-1])
    head, tip = np.asarray([bowl_uv, handle_uv]) * (size-1)
    length = np.linalg.norm(tip-head)
    if (length < 35 or widths[peak] < .39*length or
            np.linalg.norm(curve[peak]-head) > .17*length):
        return None
    head = .65*curve[peak] + .35*head
    along = (tip-head)/np.linalg.norm(tip-head)
    across = np.array([-along[1], along[0]])
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (3,3), .7)
    edge = cv2.Canny(gray,38,105) != 0
    if not edge.any():
        return None
    distance, nearest = distance_transform_edt(~edge, return_indices=True)
    gradients = np.stack([cv2.Sobel(gray,cv2.CV_32F,dx,dy) for dx,dy in ((1,0),(0,1))], axis=-1)
    gradients = gradients[tuple(nearest)]
    gradients /= np.maximum(1.,np.linalg.norm(gradients,axis=2,keepdims=True))

    # Score edge strength perpendicular to each candidate rim in eight sectors.
    # A highlight or one straight segment cannot independently support a boundary.
    offsets = np.linspace(-.12,.12,9)
    dx,dy,width,height,angle = [v.ravel() for v in np.meshgrid(
        offsets, offsets, np.arange(.10,.39,.025), np.arange(.20,.55,.025),
        np.deg2rad([-20,-10,0,10,20]), indexing="ij")]
    indices = np.flatnonzero(width < 1.03*height)
    theta = np.linspace(0,2*np.pi,64,endpoint=False)[None,:,None]
    cos, sin = np.cos(theta), np.sin(theta)
    best, ellipse = .49, None
    for batch in np.array_split(indices,max(1,round(len(indices)/700))):
        centers = head + length*(dx[batch,None]*along + dy[batch,None]*across)
        axis = np.cos(angle[batch,None])*along + np.sin(angle[batch,None])*across
        normal = np.column_stack((-axis[:,1],axis[:,0]))
        a, b = height[batch,None,None], width[batch,None,None]
        points = centers[:,None,:] + .5*length*(a*cos*axis[:,None,:] + b*sin*normal[:,None,:])
        x, y = np.rint(points).astype(int).clip(0,size-1).transpose(2,0,1)
        rim_normal = b*cos*axis[:,None,:] + a*sin*normal[:,None,:]
        rim_normal /= np.linalg.norm(rim_normal,axis=2,keepdims=True)
        agreement = np.sum(gradients[y,x]*rim_normal,axis=2)**2 * np.exp(-.43*distance[y,x]**2)
        sectors = agreement.reshape(len(batch),8,-1).mean(axis=2)
        score = .65*agreement.mean(axis=1) + .35*np.quantile(sectors,.25,axis=1) - .33*np.hypot(dx[batch],dy[batch])
        j = int(score.argmax())
        if score[j]>best:
            best = score[j]
            k = batch[j]
            ellipse = (centers[j],length*height[k],length*width[k],np.rad2deg(np.arctan2(*axis[j,::-1])))
    if ellipse is None:
        return None
    center, major, minor, degrees = ellipse
    if minor >= .84*widths[peak]:
        return None
    bowl = np.zeros(mask.shape,np.uint8)
    cv2.ellipse(bowl,(tuple(center),(major,minor),degrees),1,-1)
    if np.count_nonzero(mask & bowl.astype(bool)) < .83*bowl.sum():
        return None
    y, x = np.indices(mask.shape)
    forward = (x-center[0])*along[0] + (y-center[1])*along[1]
    lateral = (x-center[0])*across[0] + (y-center[1])*across[1]
    shaft = mask & (forward>.275*major) & ((np.abs(lateral)<.22*minor) | (forward>.925*major))
    restored = trace_spoon_handle(shaft | (bowl.astype(bool) & mask),bowl_uv,handle_uv,competing_uv)
    return restored if supports_spoon_mask(restored,bowl_uv,handle_uv) else None


def complete_shared_bowl(mask, bowl_uv, handle_uv, peer_mask, peer_bowl_uv, peer_handle_uv):
    """Infer a hidden bowl only where two independently visible handles lead to the same spoon bowl."""
    if any(x is None for x in (mask, bowl_uv, handle_uv, peer_mask, peer_bowl_uv, peer_handle_uv)):
        return None
    size = np.array(mask.shape[::-1]) - 1
    head, tip, peer_head, peer_tip = np.asarray([bowl_uv, handle_uv, peer_bowl_uv, peer_handle_uv])*size
    length = np.linalg.norm(head-tip)
    if length < 18 or np.linalg.norm(head-peer_head) > .25*length or np.linalg.norm(tip-peer_tip)<.13*length:
        return None
    # The other object's data can inform the bowl only. Its visible handle is
    # never copied, even if both SAM masks touch at the neck.
    y, x = np.indices(mask.shape)
    toward_tip = (tip-head) / length
    advance = (x-head[0])*toward_tip[0] + (y-head[1])*toward_tip[1]
    near_bowl = (np.hypot(x-head[0], y-head[1]) < .39*length) & (advance < .32*length)
    along_own_handle = np.hypot(x-tip[0], y-tip[1]) < .18*length
    if not (mask & along_own_handle).any() or np.count_nonzero(peer_mask & near_bowl) < 40:
        return None
    combined = mask | (peer_mask & near_bowl)
    guessed = trace_spoon_handle(combined, bowl_uv, handle_uv, (peer_handle_uv,))
    if supports_spoon_mask(guessed,bowl_uv,handle_uv):
        return guessed
    return None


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
