"""Project a triangle mesh into a calibrated depth camera."""

import numpy as np


def triangle_depth(vertices, faces, intrinsics, shape):
    """Depth at integer pixel centres, using perspective-correct interpolation."""
    height, width = shape
    depth = np.full(shape, np.inf)
    if not len(faces):
        return depth
    valid = np.isfinite(vertices).all(axis=1) & (vertices[:, 2] > 1e-5)
    faces = faces[valid[faces].all(axis=1)]
    z = vertices[faces, 2]
    uv = (vertices[faces] @ intrinsics.T)[..., :2] / z[..., None]
    lower = np.ceil(uv.min(axis=1) - 1e-8).clip([0, 0], [width, height]).astype(int)
    upper = (
        np.floor(uv.max(axis=1) + 1e-8)
        .clip([-1, -1], [width - 1, height - 1])
        .astype(int)
    )
    extent = upper - lower + 1
    keep = np.all(extent > 0, axis=1)
    uv, z, lower, extent = uv[keep], z[keep], lower[keep], extent[keep]
    offsets = np.r_[0, np.cumsum(extent.prod(axis=1))]
    start = 0
    while start < len(extent):
        end = max(
            start + 1,
            np.searchsorted(offsets, offsets[start] + 500_000, side="right") - 1,
        )
        indices = np.repeat(np.arange(start, end), np.diff(offsets[start : end + 1]))
        position = np.arange(offsets[start], offsets[end]) - offsets[indices]
        x = lower[indices, 0] + position % extent[indices, 0]
        y = lower[indices, 1] + position // extent[indices, 0]
        a, b, c = uv[indices].transpose(1, 0, 2)
        ab, ac = b - a, c - a
        ap = np.column_stack((x, y)) - a
        determinant = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        nondegenerate = np.abs(determinant) > 1e-10
        divisor = np.where(nondegenerate, determinant, 1.0)
        wb = (ap[:, 0] * ac[:, 1] - ap[:, 1] * ac[:, 0]) / divisor
        wc = (ab[:, 0] * ap[:, 1] - ab[:, 1] * ap[:, 0]) / divisor
        wa = 1.0 - wb - wc
        hit = nondegenerate & (wa >= -1e-8) & (wb >= -1e-8) & (wc >= -1e-8)
        barycentric = np.column_stack((wa[hit], wb[hit], wc[hit]))
        distance = 1.0 / np.sum(barycentric / z[indices[hit]], axis=1)
        np.minimum.at(depth, (y[hit], x[hit]), distance)
        start = end
    return depth
