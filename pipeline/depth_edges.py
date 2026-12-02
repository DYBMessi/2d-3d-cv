"""Repair mask-boundary pixels whose depth leaks toward the background."""

from dataclasses import replace

import numpy as np
from scipy.ndimage import distance_transform_edt

from .depth import DepthMap


def repair_depth_edges(frame: DepthMap, mask: np.ndarray) -> DepthMap:
    """Keep the mask and RGB intact. Correct short steps toward deeper surroundings."""
    mask = mask & frame.valid
    rows, columns = np.nonzero(mask)
    if len(rows) < 64:
        return frame
    h, w = mask.shape
    area = np.s_[max(0, rows.min() - 6):min(h, rows.max() + 7),
                 max(0, columns.min() - 6):min(w, columns.max() + 7)]
    region = mask[area]
    depth = frame.depth[area]
    background = frame.valid[area] & ~region
    if not background.any():
        return frame

    margin = distance_transform_edt(np.pad(region, 1))[1:-1, 1:-1]
    interior = margin >= 3
    if not interior.any():
        return frame
    rim = (margin > 0) & (margin <= 2)
    y, x = np.nonzero(rim)
    near, inside = distance_transform_edt(~interior, return_indices=True)
    far, outside = distance_transform_edt(~background, return_indices=True)
    iy, ix = inside[:, y, x]
    oy, ox = outside[:, y, x]
    # Two interior samples guard against changing a coherent sloping surface.
    distance = np.maximum(near[y, x], 1)
    jy = np.clip(np.rint(iy + 2 * (iy - y) / distance).astype(int), 0, region.shape[0] - 1)
    jx = np.clip(np.rint(ix + 2 * (ix - x) / distance).astype(int), 0, region.shape[1] - 1)
    middle, inner, outer = depth[y, x], depth[iy, ix], depth[oy, ox]
    jump = outer - inner
    shift = middle - inner
    repair = ((near[y, x] <= 3.2) & (far[y, x] <= 3)
              & interior[jy, jx] & ((iy != jy) | (ix != jx))
              & (np.abs(inner - depth[jy, jx]) <= .035 * inner)
              & (jump > .10 * inner) & (shift > .06 * inner)
              & (shift >= .36 * jump) & (shift <= 1.25 * jump))
    if not repair.any() or repair.sum() > .16 * len(rows):
        return frame
    corrected = frame.depth.copy()
    corrected[area][y[repair], x[repair]] = inner[repair]
    return replace(frame, depth=corrected)
