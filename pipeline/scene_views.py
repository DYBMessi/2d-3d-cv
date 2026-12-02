"""Orthographic projections and equal-width sections of a shared point cloud."""
import numpy as np
from PIL import Image


VIEWS = (
    ("前视 · +Z", (1, 2, 3)), ("后视 · −Z", (-1, 2, -3)),
    ("左视 · −X", (3, 2, -1)), ("右视 · +X", (-3, 2, 1)),
    ("俯视 · +Y", (1, -3, 2)), ("仰视 · −Y", (1, 3, -2)),
)
SLICE_AXES = (("深度 · 近到远", "depth"), ("高度 · 下到上", "height"), ("横向 · 左到右", "width"))
SLICE_BANDS = 6
_AXIS = {"depth": (2, -1), "height": (1, 1), "width": (0, 1)}


def point_section(xyz: np.ndarray, rgb: np.ndarray, axis: str, band: int):
    """Select a section with non-overlapping boundaries in the indicated direction."""
    column, sign = _AXIS[axis]
    position = xyz[:, column]*sign
    cuts = np.linspace(position.min(), position.max(), SLICE_BANDS+1)
    if band == 0:
        return xyz, rgb, None
    indices = np.searchsorted(cuts[1:-1], position, side="right") if cuts[0] < cuts[-1] else np.zeros(len(xyz))
    inside = indices == band-1
    return xyz[inside], rgb[inside], (float(sign*cuts[band-1]), float(sign*cuts[band]))


def orthographic_views(xyz: np.ndarray, rgb: np.ndarray, bounds: np.ndarray, size=(360, 260)) -> list[Image.Image]:
    """Project the visible samples using one scale for all six camera directions."""
    width, height = size
    center = bounds.mean(axis=0)
    scale = .91*min(width, height)/max(float(np.ptp(bounds, axis=0).max()), 1e-8)
    centered = (xyz-center)*scale
    result = []
    for _, direction in VIEWS:
        horizontal, vertical, distance = (centered[:, abs(axis)-1]*np.sign(axis) for axis in direction)
        u = (width/2 + horizontal).astype(int).clip(0, width-1)
        v = (height/2 - vertical).astype(int).clip(0, height-1)
        order = np.argsort(distance, kind="stable")
        image = np.full((height, width, 3), (20, 27, 40), dtype=np.uint8)
        image[v[order], u[order]] = rgb[order]
        result.append(Image.fromarray(image))
    return result
