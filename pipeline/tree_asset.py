"""Fit a single trunk and a bounded crown volume to a tree's photo silhouette."""
from dataclasses import dataclass
import re

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.spatial import cKDTree
import trimesh

from .world_assets import paint


_CONIFER = re.compile(r"\b(?:pine|fir|spruce|conifer|cedar)\b|松树|杉树|云杉|圣诞树", re.IGNORECASE)
_TREE = re.compile(r"\btrees?\b|树", re.IGNORECASE)
_OTHER_FORM = re.compile(r"\b(?:palm|bonsai|dead|leafless|fallen)\b|棕榈|盆景|枯树|倒伏", re.IGNORECASE)


@dataclass(frozen=True)
class TreeAsset:
    mesh: trimesh.Trimesh
    crown_form: str
    depth_ratio: float


def is_tree(label: str) -> bool:
    return bool((_TREE.search(label) or _CONIFER.search(label)) and not _OTHER_FORM.search(label))


def _vertex_colors(mesh, crown_angles, height):
    """Sample the source model's colors at corresponding heights and azimuths."""
    points = mesh.vertices
    color = mesh.visual.vertex_attributes["color"][:, :3].astype(float)/255.
    color = np.where(color <= .0031308, 12.92*color, 1.055*color**(1/2.4)-.055)*255
    lower, upper = mesh.bounds
    extents = np.maximum(upper-lower, 1e-6)
    centers = (lower+upper)/2
    x = (points[:, 0]-centers[0])/extents[0]
    z = (points[:, 2]-centers[2])/extents[2]
    angles = np.arctan2(x, z)
    elevations = (points[:, 1]-lower[1])/extents[1]
    keys = np.column_stack((np.sin(angles)*.32, np.cos(angles)*.32, elevations))
    queries = np.column_stack((np.sin(crown_angles)*.32, np.cos(crown_angles)*.32, height))
    _, nearest = cKDTree(keys).query(queries, k=4)
    return color[nearest].mean(axis=1)


def fit_tree_asset(label: str, rgb: np.ndarray, mask: np.ndarray,
                   learned: trimesh.Trimesh | None = None) -> TreeAsset | None:
    if not is_tree(label):
        return None
    rows, columns = np.nonzero(mask)
    if len(rows) < 96 or np.ptp(rows) < 30 or np.ptp(columns) < 16:
        return None
    top, bottom = rows.min(), rows.max()
    span = bottom-top
    rows_present = np.flatnonzero(mask[top:bottom+1].any(axis=1))
    edges = np.array([np.quantile(np.flatnonzero(mask[top+row]), (.02,.98)) for row in rows_present])
    height_samples = np.arange(span+1)
    smooth = max(1., span*.012)
    left, right = (gaussian_filter1d(np.interp(height_samples, rows_present, edge), smooth) for edge in edges.T)
    widths = right-left
    widest = float(widths.max())
    stem_rows = rows >= bottom-max(3, round(.10*span))
    trunk = float(np.median(columns[stem_rows]))
    trunk_width = np.ptp(columns[stem_rows])
    if trunk_width < 2 or trunk_width > .31*widest:
        return None
    crown_base = int(np.flatnonzero(widths > .33*widest)[-1])
    if not .38*span <= crown_base < .96*span:
        return None
    upper_crown = widths[max(1, int(.17*crown_base)):max(2, int(.35*crown_base))]
    tapered = bool(_CONIFER.search(label) or np.median(upper_crown) < .52*widest)
    form = "conical" if tapered else "rounded"
    ratio = .86 if tapered else .82
    if tapered:
        widths[:crown_base+1] = np.maximum.accumulate(widths[:crown_base+1])
    centers = ((left+right)*.5-trunk).clip(-.11*widest, .11*widest)
    centers[crown_base+1:] *= np.linspace(1., 0., span-crown_base)

    levels, sides = 65, 64
    image_rows = np.linspace(bottom, top, levels)
    image_levels = image_rows-top
    height = (bottom-image_rows)/span
    radius = np.interp(image_levels, height_samples, widths)*.5/span
    radius = np.maximum(radius, .001)
    # Small leaf clusters change the silhouette without moving its center or adding a rear lobe.
    theta = np.linspace(0, 2*np.pi, sides, endpoint=False)
    ripple = (.045*np.cos(7*theta + 13*height[:, None]) + .027*np.sin(13*theta-23*height[:, None]))
    ripple[image_levels > crown_base] *= .25
    rings = radius[:, None]*(1+ripple)
    center_x = np.interp(image_levels, height_samples, centers)/span
    x = center_x[:, None]+rings*np.sin(theta)
    z = ratio*rings*np.cos(theta)
    vertices = np.column_stack((x.ravel(), np.repeat(height, sides), z.ravel()))
    vertices = np.vstack((vertices, [center_x[0], 0., 0.], [center_x[-1], 1., 0.]))

    indices = np.arange(levels*sides).reshape(levels, sides)
    first, second = indices[:-1], np.roll(indices[:-1], -1, axis=1)
    third, fourth = indices[1:], np.roll(indices[1:], -1, axis=1)
    side_faces = np.concatenate((np.stack((first, second, third), -1).reshape(-1, 3),
                                 np.stack((second, fourth, third), -1).reshape(-1, 3)))
    lower_cap = np.column_stack((np.full(sides, len(vertices)-2), np.roll(indices[0], -1), indices[0]))
    upper_cap = np.column_stack((np.full(sides, len(vertices)-1), indices[-1], np.roll(indices[-1], -1)))
    mesh = trimesh.Trimesh(vertices=vertices, faces=np.vstack((side_faces, lower_cap, upper_cap)), process=False)

    nearest = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    photo_x = np.rint(vertices[:, 0]*span+trunk).astype(int).clip(0, mask.shape[1]-1)
    photo_y = np.rint(bottom-vertices[:, 1]*span).astype(int).clip(0, mask.shape[0]-1)
    sampled = rgb[tuple(nearest[:, photo_y, photo_x])].astype(float)
    angles = np.r_[np.tile(theta, levels), 0., 0.]
    profile_row = photo_y-top
    elevation = vertices[:, 1]
    # Use interior foliage colors around the sides so the thin edge of the photo is not stretched.
    side_x = trunk+centers[profile_row]+.38*widths[profile_row]*np.sin(3*angles+17*elevation)
    side_x = np.rint(side_x).astype(int).clip(0, mask.shape[1]-1)
    side_y = photo_y + np.rint(.028*span*np.sin(7*angles+32*elevation)).astype(int)
    side_y = side_y.clip(top, bottom)
    hidden = rgb[tuple(nearest[:, side_y, side_x])].astype(float)
    if learned is not None:
        hidden = .40*hidden + .60*_vertex_colors(learned, angles, elevation)
    photo_weight = np.maximum(np.cos(angles), 0.)[:, None]**.7
    sampled = sampled*photo_weight + hidden*(1-photo_weight)
    return TreeAsset(paint(mesh, sampled, vertices=True), form, ratio)
