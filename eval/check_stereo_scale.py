"""Compare frozen calibrated DA3 depths with a candidate input-RGB stereo correction."""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.optimize import least_squares

from eval.check_tsdf_real import REGIONS, _evaluate, _fuse_sensor, _tum
from pipeline.depth import DepthMap
from pipeline.multiview import camera_matrices


@dataclass(frozen=True)
class StereoCalibration:
    scale: float
    offset_m: float
    training_observations: int
    validation_observations: int
    validation_log_error_before: float
    validation_log_error_after: float
    validation_p90_before: float
    validation_p90_after: float
    accepted: bool

    def apply(self, frames: list[DepthMap]) -> list[DepthMap]:
        if not self.accepted:
            return frames
        return [DepthMap(frame.rgb, frame.depth * self.scale + self.offset_m,
                         frame.valid, frame.intrinsics) for frame in frames]


def _features(rgb):
    detector = cv2.SIFT_create(nfeatures=2400, contrastThreshold=.025)
    gray = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    return np.asarray([keypoint.pt for keypoint in keypoints]).reshape((-1, 2)), descriptors


def _ratio_matches(matcher, left, right):
    return {pair[0].queryIdx: pair[0].trainIdx
            for pair in matcher.knnMatch(left, right, k=2)
            if len(pair) == 2 and pair[0].distance < .75 * pair[1].distance}


def _pairs(poses, centers):
    distance = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
    same_direction = poses[:, 2, :3] @ poses[:, 2, :3].T
    pairs = set()
    for index, row in enumerate(distance):
        available = np.flatnonzero((row > .04) & (same_direction[index] > .55))
        for other in available[np.argsort(row[available])[:4]]:
            pairs.add(tuple(sorted((index, int(other)))))
    return sorted(pairs)


def _observed_depths(uv, frames, native_intrinsics):
    result = []
    for points, frame, intrinsics in zip(uv, frames, native_intrinsics, strict=True):
        pixels = np.column_stack((points, np.ones(len(points))))
        predicted = (pixels @ (frame.intrinsics @ np.linalg.inv(intrinsics)).T)[:, :2]
        x, y = np.rint(predicted).astype(int).T
        height, width = frame.depth.shape
        on_image = (x >= 2) & (x < width - 2) & (y >= 2) & (y < height - 2)
        values = np.full(len(points), np.nan)
        x, y = x[on_image], y[on_image]
        data = frame.depth
        valid = frame.valid & np.isfinite(data) & (data > 0)
        high = maximum_filter(np.where(valid, data, np.inf), size=5)[y, x]
        low = minimum_filter(np.where(valid, data, np.inf), size=5)[y, x]
        smooth = np.isfinite(high) & np.isfinite(low)
        center = data[y, x]
        values[np.flatnonzero(on_image)[smooth]] = np.where(
            high[smooth] - low[smooth] <= .08 * center[smooth], center[smooth], np.nan,
        )
        result.append(values)
    return result


def _triangulated_depths(features, projections, poses, centers, predicted):
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    depths = defaultdict(list)
    for left, right in _pairs(poses, centers):
        left_uv, left_desc = features[left]
        right_uv, right_desc = features[right]
        if left_desc is None or right_desc is None or min(len(left_desc), len(right_desc)) < 2:
            continue
        forward = _ratio_matches(matcher, left_desc, right_desc)
        reverse = _ratio_matches(matcher, right_desc, left_desc)
        matches = [(i, j) for i, j in forward.items() if reverse.get(j) == i]
        if len(matches) < 8:
            continue
        left_idx, right_idx = np.array(matches).T
        visible = np.isfinite(predicted[left][left_idx]) | np.isfinite(predicted[right][right_idx])
        left_idx, right_idx = left_idx[visible], right_idx[visible]
        if len(left_idx) < 8:
            continue
        a, b = left_uv[left_idx], right_uv[right_idx]
        homogeneous = cv2.triangulatePoints(projections[left], projections[right], a.T, b.T).T
        finite = np.isfinite(homogeneous).all(axis=1) & (np.abs(homogeneous[:, 3]) > 1e-8)
        homogeneous, a, b = homogeneous[finite], a[finite], b[finite]
        left_idx, right_idx = left_idx[finite], right_idx[finite]
        xyz = homogeneous / homogeneous[:, 3, None]
        za, zb = xyz @ poses[left, 2], xyz @ poses[right, 2]
        a_proj, b_proj = xyz @ projections[left].T, xyz @ projections[right].T
        a_ray, b_ray = xyz[:, :3] - centers[left], xyz[:, :3] - centers[right]
        cos_angle = ((a_ray * b_ray).sum(axis=1) /
                     np.maximum(np.linalg.norm(a_ray, axis=1) * np.linalg.norm(b_ray, axis=1), 1e-9))
        a_error = np.linalg.norm(a_proj[:, :2] / np.maximum(za[:, None], 1e-9) - a, axis=1)
        b_error = np.linalg.norm(b_proj[:, :2] / np.maximum(zb[:, None], 1e-9) - b, axis=1)
        consistent = ((za > .1) & (zb > .1) & (cos_angle <= np.cos(np.deg2rad(1.8))) &
                      (cos_angle >= np.cos(np.deg2rad(45.))) & (a_error <= 1.) & (b_error <= 1.))
        for i, j, depth_a, depth_b in zip(left_idx[consistent], right_idx[consistent],
                                         za[consistent], zb[consistent], strict=True):
            depths[left, i].append(depth_a)
            depths[right, j].append(depth_b)
    return depths


def _balanced_observations(depths, features, predicted, images):
    observations = defaultdict(list)
    bins = defaultdict(list)
    for (view, keypoint), measurements in depths.items():
        model = predicted[view][keypoint]
        actual = float(np.median(measurements))
        if not np.isfinite(model) or np.ptp(measurements) > .06 * actual:
            continue
        width, height = images[view].shape[:2][::-1]
        grid = tuple((features[view][0][keypoint] / [width, height] * [8, 6]).astype(int))
        bins[view, grid].append((model, actual, len(measurements)))
    for (view, _), values in bins.items():
        observations[view].extend(sorted(values, key=lambda row: -row[2])[:8])
    return {view: np.asarray(values, dtype=float)[:, :2] for view, values in observations.items()
            if len(values) >= 20 and sum(index == view for index, _ in bins) >= 6}


def _fit_depth_bias(training, validation, minimum_depth):
    """Fit bounded metric calibration and validate on cameras excluded from the fit."""
    model, measured = training.T
    trial, targets = validation.T

    def evaluate(scale, offset):
        values = np.abs(np.log(np.maximum(trial * scale + offset, .05) / targets))
        return float(np.median(values)), float(np.quantile(values, .9))

    def fit(affine):
        initial = [1., 0.] if affine else [1.]
        lower = [.65, -.50] if affine else [.65]
        upper = [1.45, .50] if affine else [1.45]

        def residual(parameters):
            offset = parameters[1] if affine else 0.
            return np.log(np.maximum(model * parameters[0] + offset, .05) / measured)

        fitted = least_squares(residual, initial, bounds=(lower, upper), loss="huber", f_scale=.035).x
        return float(fitted[0]), float(fitted[1]) if affine else 0.

    original, original_p90 = evaluate(1., 0.)
    uniform = fit(False)
    models = [uniform]
    if np.quantile(model, .9) >= 1.4 * np.quantile(model, .1):
        models.append(fit(True))
    candidates = []
    for full_scale, full_offset in models:
        for fraction in (.25, .5, .75, 1.):
            scale, offset = 1. + fraction * (full_scale - 1.), fraction * full_offset
            if scale * minimum_depth + offset > .05:
                median, p90 = evaluate(scale, offset)
                candidates.append((median, p90, scale, offset))
    if not candidates:
        return None
    eligible = [row for row in candidates
                if row[0] <= original - max(.01, .20 * original) and row[1] <= original_p90 + .005]
    median, p90, scale, offset = min(eligible or candidates)
    return StereoCalibration(scale, offset, len(training), len(validation),
                             original, median, original_p90, p90, bool(eligible))


def calibrate_stereo_depth(images: list[np.ndarray], intrinsics: np.ndarray, extrinsics: np.ndarray,
                           frames: list[DepthMap]) -> StereoCalibration | None:
    """Estimate metric calibration from RGB correspondences and known camera poses."""
    if len(images) != len(frames) or np.shape(intrinsics) != (len(images), 3, 3):
        raise ValueError("Provide one RGB image and its native camera matrix per predicted depth map.")
    if len(frames) < 8:
        return None
    poses = camera_matrices(extrinsics, len(frames))
    centers = np.linalg.inv(poses)[:, :3, 3]
    projections = intrinsics @ poses[:, :3]
    features = [_features(image) for image in images]
    predicted = _observed_depths([item[0] for item in features], frames, intrinsics)
    depths = _triangulated_depths(features, projections, poses, centers, predicted)
    by_view = _balanced_observations(depths, features, predicted, images)
    validation = [by_view[i] for i in sorted(by_view) if i % 4 == 2]
    train = [by_view[i] for i in sorted(by_view) if i % 4 != 2]
    if len(validation) < 2 or len(train) < 4:
        return None
    training, validation = np.vstack(train), np.vstack(validation)
    if len(training) < 120 or len(validation) < 60:
        return None
    minimum = min(np.min(frame.depth, where=frame.valid, initial=np.inf) for frame in frames)
    return _fit_depth_bias(training, validation, minimum)


def _check_fit():
    true = np.linspace(.7, 4., 300)
    biased = true / 1.12
    training = np.column_stack((biased[::2], true[::2]))
    validation = np.column_stack((biased[1::2], true[1::2]))
    result = _fit_depth_bias(training, validation, biased.min())
    if not result.accepted or abs(result.scale - 1.12) > 1e-5 or abs(result.offset_m) > 1e-5:
        raise AssertionError(f"Known scale was not recovered: {result}")
    identity = _fit_depth_bias(training[:, [1, 1]], validation[:, [1, 1]], true.min())
    if identity.accepted:
        raise AssertionError("Known unbiased depth should be left unchanged.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=tuple(REGIONS))
    parser.add_argument("directory", type=Path, help="Extracted registered TUM RGB-D data.")
    parser.add_argument("da3_run", type=Path, help="Frozen calibrated DA3 run directory.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _check_fit()
    cv2.setNumThreads(2)
    paths, views, held = _tum(args.directory, args.scene)
    train = [index for index in range(len(views)) if index not in held]
    metadata = json.loads((args.da3_run / "run.json").read_text(encoding="utf8"))
    if metadata["images"] != [paths[index].name for index in train]:
        raise ValueError("DA3 inputs must match the fixed training set exactly.")
    poses = np.stack([views[index].world_to_camera for index in train])
    rgb = [views[index].frame.rgb for index in train]
    native_intrinsics = np.stack([views[index].frame.intrinsics for index in train])
    with np.load(args.da3_run / "geometry.npz") as geometry:
        if not np.allclose(geometry["extrinsics"][:, :3], poses[:, :3], atol=1e-5):
            raise ValueError("DA3 must use the measured poses in metric units.")
        frames = [DepthMap(np.asarray(Image.fromarray(image).resize(depth.shape[::-1])), depth,
                           np.isfinite(depth) & (depth > 0.), intrinsics)
                  for image, depth, intrinsics in zip(rgb, geometry["depth"], geometry["intrinsics"], strict=True)]
    started = perf_counter()
    candidate = calibrate_stereo_depth(rgb, native_intrinsics, poses, frames)
    report = {
        "scene": args.scene, "model": metadata["model"], "resolution": metadata["resolution"],
        "training_frames": train, "heldout_frames": list(held), "stereo_seconds": round(perf_counter() - started, 3),
        "scope": "Cached DA3 depths, calibrated cameras, equal no-confidence fusion for both arms.",
        "calibration": asdict(candidate) if candidate else None,
    }
    if candidate and candidate.accepted:
        print(f"{args.scene} selected input-only stereo calibration: {candidate}", flush=True)
        comparison = {}
        for label, values in (("baseline", frames), ("stereo", candidate.apply(frames))):
            points, mesh, transform, details = _fuse_sensor(values, poses)
            comparison[label] = {
                "geometry": details,
                "frames": _evaluate(points, mesh, transform, views, held, None, REGIONS[args.scene], None),
            }
        report["comparison"] = comparison
    args.output.parent.mkdir(parents=True, exist_ok=True)
    contents = json.dumps(report, indent=2)
    args.output.write_text(contents + "\n", encoding="utf8")
    print(contents)


if __name__ == "__main__":
    main()
