"""Project points and triangle surfaces onto the same held-out depth camera."""

from pipeline.projection import triangle_depth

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
