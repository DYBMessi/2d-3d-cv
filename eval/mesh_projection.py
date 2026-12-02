"""Project points and triangle surfaces onto the same held-out depth camera."""

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter, binary_dilation


def point_depth(points, intrinsics, shape):
    height, width = shape
    visible = points[np.isfinite(points).all(axis=1) & (points[:, 2] > 0)]
    normalized = (visible @ intrinsics.T)[:, :2] / visible[:, 2, None]
    inside = np.all((normalized >= -.5) & (normalized < [width - .5, height - .5]), axis=1)
    u, v = np.rint(normalized[inside]).astype(int).T
    depth = np.full(shape, np.inf)
    np.minimum.at(depth, (v, u), visible[inside, 2])
    return depth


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
    upper = np.floor(uv.max(axis=1) + 1e-8).clip([-1, -1], [width - 1, height - 1]).astype(int)
    extent = upper - lower + 1
    keep = np.all(extent > 0, axis=1)
    uv, z, lower, extent = uv[keep], z[keep], lower[keep], extent[keep]
    offsets = np.r_[0, np.cumsum(extent.prod(axis=1))]
    start = 0
    while start < len(extent):
        end = max(start + 1, np.searchsorted(offsets, offsets[start] + 500_000, side="right") - 1)
        indices = np.repeat(np.arange(start, end), np.diff(offsets[start:end+1]))
        position = np.arange(offsets[start], offsets[end]) - offsets[indices]
        x = lower[indices, 0] + position % extent[indices, 0]
        y = lower[indices, 1] + position // extent[indices, 0]
        a, b, c = uv[indices].transpose(1, 0, 2)
        ab, ac = b - a, c - a
        ap = np.column_stack((x, y)) - a
        determinant = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        nondegenerate = np.abs(determinant) > 1e-10
        divisor = np.where(nondegenerate, determinant, 1.)
        wb = (ap[:, 0] * ac[:, 1] - ap[:, 1] * ac[:, 0]) / divisor
        wc = (ab[:, 0] * ap[:, 1] - ab[:, 1] * ap[:, 0]) / divisor
        wa = 1. - wb - wc
        hit = nondegenerate & (wa >= -1e-8) & (wb >= -1e-8) & (wc >= -1e-8)
        barycentric = np.column_stack((wa[hit], wb[hit], wc[hit]))
        distance = 1. / np.sum(barycentric / z[indices[hit]], axis=1)
        np.minimum.at(depth, (y[hit], x[hit]), distance)
        start = end
    return depth


def _depth_edges(depth, valid):
    maximum = maximum_filter(np.where(valid, depth, -np.inf), size=3)
    minimum = minimum_filter(np.where(valid, depth, np.inf), size=3)
    return valid & (maximum - minimum > .05)


def depth_scores(zbuffer, measured, region, tolerance=.03):
    """Compare coverage and occlusion in a predeclared region of valid ground truth."""
    valid = np.isfinite(measured) & (measured > 0)
    region = region & valid
    if not region.any():
        raise ValueError("The held-out evaluation region has no valid reference depth.")
    exact = zbuffer[region] - measured[region]
    expanded = minimum_filter(zbuffer, size=5, mode="constant", cval=np.inf)[region] - measured[region]
    exact_hit = np.isfinite(exact)
    reference_edges = _depth_edges(measured, valid) & region
    predicted_edges = _depth_edges(zbuffer, np.isfinite(zbuffer)) & region
    precision = (predicted_edges & binary_dilation(reference_edges, iterations=2)).sum() / max(1, predicted_edges.sum())
    recall = (reference_edges & binary_dilation(predicted_edges, iterations=2)).sum() / max(1, reference_edges.sum())
    return {
        "reference_pixels": int(region.sum()),
        "coverage_exact": float(np.mean(np.abs(exact) <= tolerance)),
        "coverage_radius2": float(np.mean(np.abs(expanded) <= tolerance)),
        "false_foreground_radius2": float(np.mean(expanded < -tolerance)),
        "depth_median_abs_overlap_mm": float(1000 * np.median(np.abs(exact[exact_hit]))) if exact_hit.any() else None,
        "edge_f1": float(2. * precision * recall / (precision + recall)) if precision + recall else 0.,
    }


def distance_checks(zbuffer, measured, region, intrinsics):
    """Measure three predefined spans using endpoints chosen only from reference depth."""
    pixels = np.column_stack(np.nonzero(region & np.isfinite(measured) & (measured > 0)))
    if len(pixels) < 6:
        raise ValueError("Too few reference pixels to select distance endpoints.")
    low, high = np.quantile(pixels, [.05, .95], axis=0)
    anchors = low + np.array([[.50, .20], [.50, .80], [.20, .50], [.80, .50],
                             [.25, .25], [.75, .75]]) * (high - low)
    nearest = pixels[np.argmin(((anchors[:, None] - pixels) ** 2).sum(axis=-1), axis=1)]
    y, x = nearest.T
    reference = measured[y, x]
    predicted = zbuffer[y, x]
    rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(intrinsics).T
    actual = np.linalg.norm(np.diff((rays * reference[:, None]).reshape(3, 2, 3), axis=1)[:, 0], axis=1)
    checks = []
    for i, distance in enumerate(actual):
        endpoints = slice(2 * i, 2 * i + 2)
        values = predicted[endpoints]
        estimated = float(np.linalg.norm(np.diff(rays[endpoints] * values[:, None], axis=0))) if np.isfinite(values).all() else None
        error = abs(estimated / distance - 1) if estimated is not None and distance > 0 else None
        checks.append({
            "pixels_uv": np.column_stack((x[endpoints], y[endpoints])).tolist(),
            "reference_m": float(distance),
            "estimate_m": estimated,
            "relative_error": error,
        })
    return checks
