"""Small calibrated camera corrections from color-image correspondences."""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from .depth import DepthMap


def rectify_stereo_inputs(images, intrinsics, priors, distortion):
    if distortion is None:
        return images, priors
    coefficients = np.asarray(distortion)
    if coefficients.shape == (5,):
        coefficients = np.broadcast_to(coefficients, (len(images), 5))
    if coefficients.shape != (len(images), 5) or not np.isfinite(coefficients).all():
        raise ValueError("Provide five finite Brown–Conrady coefficients per camera.")
    rgb, depth = [], []
    for image, matrix, prior, vector in zip(images, intrinsics, priors, coefficients, strict=True):
        height, width = image.shape[:2]
        x, y = cv2.initUndistortRectifyMap(matrix, vector, None, matrix, (width, height), cv2.CV_32FC1)
        rgb.append(cv2.remap(image, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
        previous = (pixels @ (prior.intrinsics @ np.linalg.inv(matrix)).T).astype(np.float32)
        values = cv2.remap(prior.depth.astype(np.float32), previous[..., 0], previous[..., 1],
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        validity = cv2.remap(prior.valid.astype(np.uint8), previous[..., 0], previous[..., 1],
                             cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE).astype(bool)
        depth.append(DepthMap(rgb[-1], values, validity & np.isfinite(values) & (values > 0), matrix))
    return rgb, depth


def _sampson(left, right, rays_left, rays_right, rotations, centers):
    camera_left, camera_right = rotations[left], rotations[right]
    world_left = np.einsum("ni,nij->nj", rays_left, camera_left)
    world_right = np.einsum("ni,nij->nj", rays_right, camera_right)
    baseline = centers[right] - centers[left]
    ep_right = np.cross(world_left, baseline)
    ep_left = np.cross(world_right, baseline)
    normal_left = np.einsum("ni,nji->nj", ep_left, camera_left)
    normal_right = np.einsum("ni,nji->nj", ep_right, camera_right)
    error = (ep_right * world_right).sum(axis=-1)
    denominator = np.sqrt((normal_left[:, :2] ** 2).sum(axis=1) + (normal_right[:, :2] ** 2).sum(axis=1))
    return error / denominator.clip(1e-7)


def _ratio_matches(matcher, left, right):
    return {first.queryIdx: first.trainIdx for first, second in matcher.knnMatch(left, right, k=2)
            if first.distance < .79 * second.distance}


def _correspondences(images, intrinsics, rotations, centers, focal_length):
    sift = cv2.SIFT_create(nfeatures=2800, contrastThreshold=.012)
    normalized, features = [], []
    for image, matrix in zip(images, intrinsics, strict=True):
        points, descriptors = sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), None)
        pixels = np.array([point.pt for point in points], np.float32).reshape(-1, 2)
        xy = (pixels - matrix[:2, 2]) / np.diag(matrix)[:2]
        normalized.append(xy.astype(np.float32))
        features.append(descriptors)
    matcher = cv2.BFMatcher()
    rng = np.random.default_rng(219)
    distances = np.linalg.norm(centers[:, None] - centers[None, :], axis=-1)
    for i, rotation in enumerate(rotations):
        if features[i] is None or len(features[i]) < 2:
            continue
        for j in range(i + 1, len(rotations)):
            baseline = distances[i, j]
            if features[j] is None or len(features[j]) < 2:
                continue
            if baseline < .028 or baseline > .65 or (rotations[j] @ rotation.T)[2, 2] < .62:
                continue
            forward = _ratio_matches(matcher, features[i], features[j])
            backward = _ratio_matches(matcher, features[j], features[i])
            matches = [(left, right) for left, right in forward.items() if backward.get(right) == left]
            if len(matches) < 20:
                continue
            pair = np.array(matches, np.int64)
            xy_left, xy_right = normalized[i][pair[:, 0]], normalized[j][pair[:, 1]]
            essential, selected = cv2.findEssentialMat(xy_left, xy_right, np.eye(3), method=cv2.USAC_MAGSAC,
                                                       prob=.999, threshold=.003, maxIters=1000)
            if essential is None or selected is None:
                continue
            valid = selected.ravel().astype(bool)
            count = np.count_nonzero(valid)
            if count < 16:
                continue
            left, right = np.full(count, i), np.full(count, j)
            a = np.column_stack((xy_left[valid], np.ones(count)))
            b = np.column_stack((xy_right[valid], np.ones(count)))
            known = np.abs(_sampson(left, right, a, b, rotations, centers)) * focal_length < 14
            if np.count_nonzero(known) >= 16:
                selected = rng.permutation(np.flatnonzero(known))[:180]
                yield left[selected], right[selected], a[selected], b[selected]


def refine_stereo_poses(images, intrinsics, poses):
    rotations = poses[:, :3, :3]
    centers = np.linalg.inv(poses)[:, :3, 3]
    count = len(poses)
    # Convert normalized ray error to a common pixel-equivalent scale for the fit.
    focal_length = 530.
    pairs = list(_correspondences(images, intrinsics, rotations, centers, focal_length))
    if len(pairs) < 3:
        return poses, {"pairs": len(pairs), "accepted": False}
    train, validate = [], []
    for pair in pairs:
        subset = np.arange(len(pair[0])) % 5 != 0
        train.append(tuple(column[subset] for column in pair))
        validate.append(tuple(column[~subset] for column in pair))
    fit = tuple(np.concatenate(columns) for columns in zip(*train, strict=True))
    check = tuple(np.concatenate(columns) for columns in zip(*validate, strict=True))
    if len(check[0]) < 48:
        return poses, {"pairs": len(pairs), "accepted": False}
    left, right = fit[:2]
    observations = np.bincount(np.r_[left, right], minlength=count)
    prior_weight = np.sqrt(np.clip(observations, 24, 128))[:, None]
    # The surveyed poses fix the metric coordinate system. Restrict drift and
    # give the first camera extra weight to hold the world coordinate frame.
    regularizer = prior_weight / np.array([.016] * 3 + [.025] * 3)
    regularizer[0] *= 100

    def cameras(vector):
        adjustments = vector.reshape(count, 6)
        rotation = Rotation.from_rotvec(adjustments[:, :3]).as_matrix() @ rotations
        return rotation, centers + adjustments[:, 3:]

    def residuals(vector):
        rotation, center = cameras(vector)
        mismatch = focal_length * _sampson(*fit, rotation, center)
        return np.r_[mismatch, (vector.reshape(count, 6) * regularizer).ravel()]

    columns = np.arange(count * 6).reshape(count, 6)
    rows = np.arange(len(left))
    structure = lil_matrix((len(rows) + count * 6, count * 6), dtype=bool)
    for dim in range(6):
        structure[rows, columns[left, dim]] = True
        structure[rows, columns[right, dim]] = True
    diagonal = np.arange(count * 6)
    structure[diagonal + len(rows), diagonal] = True
    bound = np.tile([.040] * 3 + [.035] * 3, count)
    solver = least_squares(residuals, np.zeros(count * 6), bounds=(-bound, bound), loss="soft_l1",
                           f_scale=1.4, jac_sparsity=structure.tocsr(), max_nfev=70)
    rotation, center = cameras(solver.x)
    before = np.quantile(np.abs(_sampson(*check, rotations, centers) * focal_length), [.5, .9])
    after = np.quantile(np.abs(_sampson(*check, rotation, center) * focal_length), [.5, .9])
    accepted = bool(after[0] <= .85 * before[0] and after[1] <= before[1] + .25)
    info = {
        "accepted": accepted, "pairs": len(pairs), "fitted_rgb_matches": len(left),
        "validation_rgb_matches": len(check[0]),
        "before_sampson_pixel_percentiles": before.tolist(), "after_sampson_pixel_percentiles": after.tolist(),
        "max_center_shift_m": float(np.linalg.norm(center - centers, axis=1).max()),
        "max_orientation_deg": float(np.rad2deg(np.linalg.norm(solver.x.reshape(count, 6)[:, :3], axis=1).max())),
    }
    if not accepted:
        return poses, info
    adjusted = poses.copy()
    adjusted[:, :3, :3] = rotation
    adjusted[:, :3, 3] = -np.einsum("nij,nj->ni", rotation, center)
    return adjusted, info
