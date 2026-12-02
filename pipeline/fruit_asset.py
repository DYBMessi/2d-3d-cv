"""Fit a closed apple or pear surface to the fruit's own silhouette and peel."""
from dataclasses import dataclass
import re

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter1d
from scipy.optimize import least_squares
import trimesh

from .world_assets import paint


_NAME = re.compile(r'\b(apples?|pears?)\b|苹果|梨子?', re.I)
_OTHER = re.compile(r"\b(?:cut|bitten|halved?|sliced?|pieces?|cores?|peeled|juice|pie|cake|"
                    r"tree|watch|phone|logo|bottle|box|toy|pair|cluster|pineapple|cactus)\b|"
                    r"切开|切片|半个|咬|啃|削皮|果核|苹果派|梨汁|果汁|果酱|苹果树|梨树|"
                    r"凤梨|鳄梨|刺梨|仙人掌|苹果手机|苹果手表|苹果标志|一堆|一串", re.I)


def fruit_kind(label, visible_shape=None):
    name = label.strip().lower()
    if _OTHER.search(name) or (visible_shape and re.search(r"\b(?:sliced|bitten|halved)\b|切开|切片|咬过", visible_shape, re.I)):
        return None
    found = list(_NAME.finditer(name))
    if not found:
        return None
    if re.search(r'[\u3400-\u9fff]', name):
        match = found[-1]
        if name[match.end():].strip() not in ('', '水果'):
            return None
    else:
        match = found[0]
        if not re.match(r'^(?:$| fruit$| (?:on|at|to|with|beside|behind|in|near|next)\b)', name[match.end():]):
            return None
    return 'apple' if match.group().startswith(('apple', '苹果')) else 'pear'


@dataclass(frozen=True)
class FruitAsset:
    mesh: trimesh.Trimesh
    kind: str
    stem: bool


def _axis(points, kind):
    up = np.array([0., -1.])
    if kind == 'pear':
        values, axes = np.linalg.eigh(np.cov(points.T))
        if values[1] > 1.42*values[0]:
            up = axes[:, 1]
            along = points @ up
            across = points @ np.array([-up[1], up[0]])
            low, high = np.quantile(along, [.008, .992])
            height = (along-low)/(high-low)
            widths = [np.ptp(across[(height > a) & (height < b)]) for a,b in ((.08,.24),(.76,.92))]
            if widths[1] > widths[0]:
                up = -up
    return up


def _body_profile(mask, kind):
    binary = np.ascontiguousarray(mask, dtype=np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if count < 2:
        return None
    main = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    x, y, width, height, area = stats[main]
    if area < 100 or min(width, height) < 13 or area < .55*binary.sum():
        return None
    single = labels == main
    scale = min(width, height)
    if max(single[0].sum(), single[-1].sum(), single[:,0].sum(), single[:,-1].sum()) > .31*scale:
        return None
    opening = max(1, round(.042*scale))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*opening+1, 2*opening+1))
    body = cv2.morphologyEx(single.astype(np.uint8), cv2.MORPH_OPEN, kernel).astype(bool)
    body = binary_fill_holes(body)
    points = np.column_stack(np.nonzero(body)[::-1])
    if not len(points):
        return None
    if kind == "apple":
        hull = np.zeros(body.shape, np.uint8)
        cv2.fillConvexPoly(hull, cv2.convexHull(points.astype(np.int32)), 1)
        points = np.column_stack(np.nonzero(hull)[::-1])
    up = _axis(points, kind)
    right = np.array([-up[1], up[0]])
    across, along = points @ right, points @ up
    levels = np.rint(along-along.min()).astype(int)
    bins = np.arange(levels.max()+1)
    low, high = np.full(len(bins), np.inf), np.full(len(bins), -np.inf)
    np.minimum.at(low, levels, across)
    np.maximum.at(high, levels, across)
    ok = np.isfinite(low)
    sigma = max(1., scale*.024)
    low, high = (gaussian_filter1d(np.interp(bins, bins[ok], side[ok]), sigma) for side in (low, high))
    center = (low+high)/2
    # A smooth axis and the fuller cheek recover a flank hidden by a neighboring fruit.
    center = gaussian_filter1d(center, max(2., .15*scale))
    radius = np.maximum(high-center, center-low)
    return mask, body, up, right, bins+along.min(), center, radius


def _exposed_flesh(body, rgb):
    # A broad connected patch of pale flesh beside a deep indentation can mark a real bite.
    y, x = np.nonzero(body)
    hull = np.zeros(body.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.column_stack((x,y)).astype(np.int32)), 1)
    diameter = min(np.ptp(x),np.ptp(y))
    missing = (hull > 0) & ~body
    if missing.sum() < .028*body.sum() or distance_transform_edt(~body)[missing].max() < .065*diameter:
        return False
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    hue, sat, value = hsv.transpose(2,0,1)
    peel = np.median(sat[body])
    pale = body & (value > 145) & (sat < min(138., .68*peel)) & (hue < 42)
    near_gap = distance_transform_edt(~missing) < .20*diameter
    return (pale & near_gap).sum() > .025*body.sum()


def _stem(mask, body, rgb, up, right, top, center, diameter):
    """Recover a thin stalk extending beyond the peel; ignore highlights and markings."""
    near = cv2.dilate(mask.astype(np.uint8), np.ones((3,3), np.uint8)).astype(bool)
    ys, xs = np.nonzero(near)
    points = np.column_stack((xs, ys))
    along, across = points @ up, points @ right
    hue, sat, value = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)[ys,xs].T
    red, green = rgb[ys,xs,:2].astype(float).T
    brown = (hue >= 6) & (hue <= 26) & (sat > 88) & (value < 205) & (red > 1.15*green)
    crown = (along > top-.18*diameter) & (abs(across-center) < .34*diameter) & brown
    tip_pixels = crown & mask[ys,xs] & ~body[ys,xs] & (along > top+.004*diameter)
    if tip_pixels.sum() < 3:
        return None
    crown &= np.abs(hue.astype(float)-np.median(hue[tip_pixels])) <= 3.5
    start = along[tip_pixels].max()
    step = max(1.6, .015*diameter)
    track = float(np.median(across[tip_pixels & (along > start-step)]))
    path, widths = [], []
    for height in np.arange(start-step/2, top-.17*diameter, -step):
        band = crown & (abs(along-height) <= step/2) & (abs(across-track) < .095*diameter)
        selected = np.sort(across[band])
        if not len(selected):
            break
        runs = np.split(selected, np.flatnonzero(np.diff(selected) > 2.)+1)
        run = min(runs, key=lambda v: np.abs(v-track).min())
        width = np.ptp(run)+1
        if width > .12*diameter or np.abs(run-track).min() > step*1.6:
            break
        track = float(np.median(run))
        path.append(height*up + track*right)
        widths.append(width)
    if len(path) < 3:
        return None
    tip, base = path[0], path[-1]
    length = np.linalg.norm(tip-base)
    width = np.median(widths)
    if not .045*diameter < length < .40*diameter or width > .70*length:
        return None
    colors = rgb[ys[tip_pixels], xs[tip_pixels]]
    return tip, base, np.clip(width*.43, .010*diameter, .042*diameter), np.median(colors, axis=0)


def _upright_surface(camera, xy, front, mask):
    """Lift the fruit profile onto a vertical plane and fit its silhouette in the source camera."""
    h, w = mask.shape
    rays = camera.rays((xy+.5)/[w,h])
    center = rays.mean(axis=0)
    toward_camera = -center.copy()
    toward_camera[1] = 0.
    toward_camera /= np.linalg.norm(toward_camera)
    # Every ring center is in the same vertical plane. Adding depth along horizontal
    # circles keeps an upright fruit upright even when photographed from above.
    plane = rays * ((center @ toward_camera)/(rays @ toward_camera))[:,None]
    fx, fy = camera.frame.intrinsics[[0,1],[0,1]]
    vertices = plane + toward_camera * (front/np.sqrt(fx*fy))[:,None]
    offsets = vertices-center
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline_pixels = np.concatenate(contours).reshape(-1,2)
    theta = np.linspace(0., 2*np.pi, 24, endpoint=False)
    directions = np.array([np.cos(theta), np.sin(theta)])
    # The photographed outline fixes projected position, height, and one common
    # horizontal scale. The unseen diameter shares the latter with the visible width.
    target = (((outline_pixels+.5)/[w,h]) @ directions).max(axis=0)
    sample = np.linspace(0, len(offsets)-1, min(1800,len(offsets))).astype(int)

    def placed(points, parameters):
        dx, dy, spread, height = parameters
        return center + points*[spread,height,spread] + camera.rotation @ [dx,dy,0.]

    def error(parameters):
        current = camera.project(placed(offsets[sample], parameters))
        return np.r_[(current @ directions).max(axis=0)-target, .065*(parameters[2:]-1.)]

    fit = least_squares(error, (0.,0.,1.,1.), bounds=([-.30,-.30,.67,.60],[.30,.30,1.38,1.38]),
                        loss='soft_l1',f_scale=.04,max_nfev=24)
    return placed(offsets, fit.x)


def fit_fruit_asset(label, camera, mask, support_height=None, *, visible_shape=None):
    """Fit in image coordinates, then set the absolute scale from support or visible depth."""
    kind = fruit_kind(label, visible_shape)
    if kind is None or mask is None:
        return None
    fitted = _body_profile(mask, kind)
    if fitted is None:
        return None
    mask, body, up, right, levels, centers, radii = fitted
    frame = camera.frame
    if _exposed_flesh(body, frame.rgb):
        return None
    diameter, span = 2*radii.max(), np.ptp(levels)
    if not .48 < span/diameter < 2.7:
        return None
    stalk = _stem(mask, body, frame.rgb, up, right, levels[-1], centers[-1], diameter)
    # Near the poles, the upper shoulder and the calyx turn inwards toward the axis.
    polar = np.linspace(np.pi, 0., 61)[1:-1]
    height = (np.cos(polar)+1)/2
    along = levels[0]+span*height
    center = np.interp(along, levels, centers)
    observed = np.interp(along, levels, radii)
    prior = np.sin(polar)**.86
    if kind == 'pear':
        # A round Asian pear keeps its measured shoulders.
        upper, belly = np.quantile(radii[int(.67*len(radii)):int(.89*len(radii))], .5), np.max(radii)
        if upper < .80*belly:
            prior *= 1.-.54*height**1.25
    prior /= prior.max()
    radius = .79*observed + .21*diameter*.5*prior
    # Make the final rings converge to their poles even if the mask was clipped by a box.
    radius = np.minimum(radius, diameter*(np.sin(polar)**.72))
    dent = np.exp(-(polar/.29)**2)
    if kind == 'apple':
        along -= .060*diameter*dent
        along += .019*diameter*np.exp(-((np.pi-polar)/.24)**2)
    if stalk is not None:
        tip, base, gauge, stem_color = stalk
        along += dent*(base @ up - along[-1])
        center += dent*(base @ right - center[-1])
        radius = np.maximum(radius, gauge)
    theta = np.arange(104)*2*np.pi/104
    asymmetry = .010 if kind == 'apple' else .006
    r = radius[:, None]*(1.+asymmetry*np.cos(5*theta)[None, :])
    xy = ((center[:,None]+r*np.sin(theta))[:,:,None]*right
          + np.broadcast_to(along[:,None], r.shape)[:,:,None]*up)
    front = r*np.cos(theta)
    # Sample the visible shoulder in the direction of the camera elevation.
    pitch = np.clip(camera.rotation[1, 2], -.25, .32)*(-up[1])
    source_xy = xy - (pitch*front)[:,:,None]*up
    rows, columns = np.rint(source_xy).astype(int).transpose(2,0,1)[::-1]
    valid_color = distance_transform_edt(body) > max(1., .025*diameter)
    nearest = distance_transform_edt(~valid_color, return_distances=False, return_indices=True)
    rows, columns = nearest[:, rows.clip(0, mask.shape[0]-1), columns.clip(0, mask.shape[1]-1)]
    colors = frame.rgb[rows,columns].astype(float)
    mean = gaussian_filter1d(np.median(colors, axis=1), 1.8, axis=0)[:,None,:]
    weight = .26+.74*np.maximum(np.cos(theta), 0.)**.6
    colors = colors*weight[None,:,None] + mean*(1.-weight[None,:,None])
    if stalk is not None:
        # Join the small central crown ring to the stalk so a PLY or GLB contains one fruit.
        fractions = np.array([.04,.29,.60,.90,1.])
        path = base + fractions[:,None]*(tip-base)
        ring = gauge*(1.-.23*fractions[:,None])*np.ones_like(theta)
        xy = np.concatenate((xy, path[:,None,:] + (ring*np.sin(theta))[:,:,None]*right))
        front = np.concatenate((front, ring*np.cos(theta)))
        colors = np.concatenate((colors, np.broadcast_to(stem_color, (*ring.shape,3))))
    bottom = right*centers[0]+up*(levels[0]+(.019*diameter if kind == 'apple' else 0.))
    top = tip if stalk is not None else right*centers[-1]+up*(levels[-1]-(.060*diameter if kind=='apple' else 0.))
    n = len(theta)
    last = (len(xy)-1)*n
    grid = np.arange(xy.shape[0]*n).reshape(-1,n)
    a, b = grid[:-1].ravel(), np.roll(grid[:-1],-1,axis=1).ravel()
    ring = np.arange(n)
    count = grid.size
    caps = np.column_stack((np.full(n,count), (ring+1)%n, ring))
    crown = np.column_stack((last+ring, last+(ring+1)%n, np.full(n,count+1)))
    faces = np.vstack((np.column_stack((a,b,b+n)), np.column_stack((a,b+n,a+n)), caps, crown))
    colors = np.vstack((colors.reshape(-1,3), colors[0].mean(axis=0),colors[-1].mean(axis=0)))
    xy = np.vstack((xy.reshape(-1,2), bottom, top))
    vertices = _upright_surface(camera, xy, np.r_[front.ravel(),0.,0.], mask)
    camera_depth = -(vertices @ camera.rotation)[:,2]
    depth = np.median(frame.depth[mask])/np.median(camera_depth[camera_depth < np.median(camera_depth)])
    lowest = vertices[:,1].min()
    if support_height is not None and lowest < -1e-5 and support_height < 0:
        contact = support_height/lowest
        if .30*depth <= contact <= 3.*depth:
            depth = contact
    mesh = trimesh.Trimesh(vertices=vertices*depth, faces=faces, process=False)
    return FruitAsset(paint(mesh, colors, vertices=True), kind, stalk is not None)
