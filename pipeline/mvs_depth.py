"""Calibrated RGB plane-sweep depth with cross-view geometric verification."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .depth import DepthMap
from .multiview import camera_matrices


@dataclass(frozen=True)
class StereoDepth:
    frame: DepthMap
    measured: np.ndarray
    support: np.ndarray
    sources: tuple[int, ...]


def _scaled_intrinsics(matrix, source, target):
    rows, cols = source
    height, width = target
    scale_x, scale_y = width / cols, height / rows
    affine = np.array([[scale_x, 0., (scale_x - 1.) / 2.],
                       [0., scale_y, (scale_y - 1.) / 2.], [0., 0., 1.]])
    return affine @ matrix


def _camera_rays(calibration, shape, device):
    height, width = shape
    v, u = torch.meshgrid(torch.arange(height, device=device, dtype=torch.float32),
                          torch.arange(width, device=device, dtype=torch.float32), indexing="ij")
    return torch.stack((u, v, torch.ones_like(u)), dim=-1) @ torch.linalg.inv(calibration).T


def _grid(projected, source_shape):
    height, width = source_shape
    depth = projected[..., 2]
    p = projected[..., :2] / depth.clamp_min(1e-6)[..., None]
    scale = p.new_tensor([2. / width, 2. / height])
    return (p + .5) * scale - 1., depth


def _projection(depth, rays, source_from_target, calibration, shape):
    transformed_rays = rays @ (calibration @ source_from_target[:3, :3]).T
    projected_translation = calibration @ source_from_target[:3, 3]
    return _grid(depth[..., None] * transformed_rays + projected_translation, shape)


def _warp(source, pixels):
    return F.grid_sample(source.expand(pixels.shape[0], -1, -1, -1), pixels,
                         mode="bilinear", padding_mode="zeros", align_corners=False)


def _box(image, radius=3):
    width = 2 * radius + 1
    image = F.avg_pool2d(image, (1, width), stride=1, padding=(0, radius), count_include_pad=False)
    return F.avg_pool2d(image, (width, 1), stride=1, padding=(radius, 0), count_include_pad=False)


def _neighbors(index, rays, depth, relative, intrinsics, limit):
    sampled_rays = rays[8::24, 8::24]
    sampled_depth = depth[8::24, 8::24]
    typical_depth = float(depth.median())
    quality = []
    for source in range(len(relative)):
        if source == index:
            continue
        shape = depth.shape
        rotation, translation = relative[source, :3, :3], relative[source, :3, 3]
        parallax = float(torch.linalg.vector_norm(translation[:2])) / typical_depth
        if parallax < .011 or float(rotation[2, 2]) < .46:
            continue
        pixels, z = _projection(sampled_depth, sampled_rays, relative[source], intrinsics[source], shape)
        covered = ((pixels.abs() < .96).all(dim=-1) & (z > 0)).float().mean()
        if covered < .23:
            continue
        score = float(covered) - .20 * abs(np.log(parallax / .075))
        quality.append((score, source))
    return tuple(source for _, source in sorted(quality, reverse=True)[:limit])


def _sweep(gray, prior, rays, relative, intrinsics, index, sources, planes):
    height, width = prior.shape
    device = prior.device
    # The search spans a scene-wide interval, so DA3 mainly supplies the scale of the
    # volume, rather than confining the stereo result to its individual depth pixels.
    bounds = torch.quantile(prior.flatten()[::13], prior.new_tensor([.03, .94]))
    near = (bounds[0] * .55).clamp_min(.25)
    far = torch.maximum(bounds[1] * 1.6, near * 2.5)
    inverse = torch.linspace(1. / far, 1. / near, planes, device=device)
    reference = gray[index]
    mu_ref = _box(reference)
    variance_ref = (_box(reference.square()) - mu_ref.square()).clamp_min(0)
    volume = torch.empty((planes, height, width), dtype=torch.float16, device=device)
    # Matching windows are scaled by processing resolution, not by camera distance.
    for start in range(0, planes, 14):
        levels = inverse[start:start + 14, None, None]
        first = torch.full((len(levels), 1, height, width), 2., device=device)
        second = first.clone()
        for source in sources:
            pixels, z = _projection(1 / levels, rays, relative[source], intrinsics[source], prior.shape)
            warped = _warp(gray[source], pixels)
            mu_source = _box(warped)
            variance_src = (_box(warped.square()) - mu_source.square()).clamp_min(0)
            covariance = _box(warped * reference) - mu_source * mu_ref
            corr = covariance / (variance_ref * variance_src + 3e-9).sqrt()
            cost = (1 - corr.clamp(-1., 1.)) * .5
            visible = ((pixels.abs() < .985).all(dim=-1) & (z > 0))[:, None]
            cost = torch.where(visible, cost, 2.)
            second = torch.minimum(second, torch.maximum(first, cost))
            first = torch.minimum(first, cost)
        prior_cost = .035 * ((levels * prior).log().abs()).clamp_max(1.)
        volume[start:start + len(levels)] = ((.45 * first + .55 * second)[:, 0] + prior_cost).half()
    best_value, best = volume.min(dim=0)
    pos = best.unsqueeze(0)
    low = volume.gather(0, (pos - 1).clamp_min(0))[0].float()
    high = volume.gather(0, (pos + 1).clamp_max(planes - 1))[0].float()
    low_margin, high_margin = low - best_value, high - best_value
    offset = (.5 * (low_margin - high_margin) / (low_margin + high_margin).clamp_min(1e-4)).clamp(-.5, .5)
    levels = (best + offset) * (inverse[1] - inverse[0]) + inverse[0]
    valid = ((best_value < .39) & (variance_ref[0, 0] > 4e-5) &
             (best > 0) & (best < planes - 1))
    return 1 / levels, valid


def _verify(depth, photo_checks, rays, relative, intrinsics, sources, index):
    estimate = depth[index]
    support = torch.zeros_like(estimate, dtype=torch.uint8)
    for source in sources:
        pixels, z = _projection(estimate, rays, relative[source], intrinsics[source], estimate.shape)
        values = torch.stack((depth[source], photo_checks[source].float()))[None]
        sampled, seen = _warp(values, pixels[None])[0]
        matching = (seen > .88) & (z > 0) & ((sampled - z).abs() < .012 + .018 * z)
        support += matching
    return support


@torch.inference_mode()
def estimate_stereo_depth(images, intrinsics, extrinsics, priors, *, resolution=448,
                          planes=144, max_sources=5, device="cuda") -> list[StereoDepth]:
    """Estimate dense RGB stereo depths from calibrated photos and broad DA3 search priors."""
    count = len(images)
    matrices = camera_matrices(extrinsics, count)
    if count < 3 or len(priors) != count or np.shape(intrinsics) != (count, 3, 3):
        raise ValueError("Dense stereo requires at least three calibrated views and one prior per view.")
    if not 224 <= resolution <= 756 or not 48 <= planes <= 256 or max_sources < 2:
        raise ValueError("The stereo resolution, plane count, or source count is outside the supported range.")
    input_shapes = [image.shape[:2] for image in images]
    if len(set(input_shapes)) != 1:
        raise ValueError("Calibrated stereo currently requires consistent image dimensions.")
    rows, cols = input_shapes[0]
    size = (max(1, round(rows * resolution / max(rows, cols))), max(1, round(cols * resolution / max(rows, cols))))
    calibration = np.stack([_scaled_intrinsics(k, (rows, cols), size) for k in intrinsics])
    k = torch.as_tensor(calibration, dtype=torch.float32, device=device)
    poses = torch.as_tensor(matrices, dtype=torch.float32, device=device)
    relatives = poses[None] @ torch.linalg.inv(poses)[:, None]
    colors = [F.interpolate(torch.as_tensor(img.copy(), device=device).permute(2, 0, 1)[None].float(),
                            size=size, mode="bilinear", align_corners=False, antialias=True) for img in images]
    rgb_weights = torch.tensor([.299, .587, .114], dtype=torch.float32, device=device)[None, :, None, None]
    gray = [(color * rgb_weights).sum(dim=1, keepdim=True) / 255 for color in colors]
    rays = [_camera_rays(matrix, size, device) for matrix in k]
    search_priors, prior_masks = [], []
    for ray, frame in zip(rays, priors, strict=True):
        prior = torch.as_tensor(frame.depth, device=device, dtype=torch.float32)
        valid = torch.isfinite(prior) & (prior > 0)
        if not bool(valid.any()):
            raise ValueError("A stereo prior contained no positive depth estimates.")
        fallback = prior[valid].median()
        prior = torch.where(valid, prior, fallback)
        matrix = torch.tensor(frame.intrinsics, device=device, dtype=torch.float32)
        coords, _ = _grid(ray @ matrix.T, frame.depth.shape)
        prior = _warp(prior[None, None], coords[None])[0, 0]
        search_priors.append(torch.where(prior > 0, prior, fallback))
        mask = torch.as_tensor(frame.valid, device=device, dtype=torch.float32)
        prior_masks.append(_warp(mask[None, None], coords[None])[0, 0] >= .5)

    estimates, photo_checks, sources = [], [], []
    for index in range(count):
        prior = search_priors[index]
        candidates = _neighbors(index, rays[index], prior, relatives[index], k, max_sources)
        sources.append(candidates)
        if len(candidates) < 2:
            estimates.append(prior)
            photo_checks.append(torch.zeros_like(prior, dtype=torch.bool))
        else:
            estimate, good = _sweep(gray, prior, rays[index], relatives[index], k, index, candidates, planes)
            estimates.append(estimate)
            photo_checks.append(good)

    result = []
    for index, prior in enumerate(search_priors):
        support = _verify(estimates, photo_checks, rays[index], relatives[index], k, sources[index], index)
        measured = photo_checks[index] & (support >= 1)
        # Let independently matched pixels stand on their own. Keep DA3 only in pixels
        # without convincing stereo observations, where a surface can still be uncertain.
        depth = torch.where(measured, estimates[index], prior)
        rgb = colors[index][0].round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        valid = measured | prior_masks[index]
        frame = DepthMap(rgb, depth.cpu().numpy(), valid.cpu().numpy(), calibration[index])
        result.append(StereoDepth(frame, measured.cpu().numpy(), support.cpu().numpy(), sources[index]))
    return result


def _guide_correction(frame, stereo, device):
    corrected = torch.as_tensor(stereo.frame.depth, device=device)
    mask = torch.as_tensor(stereo.measured, device=device)
    support = torch.as_tensor(stereo.support, device=device)
    matrix = torch.as_tensor(stereo.frame.intrinsics, dtype=torch.float32, device=device)
    rays = _camera_rays(matrix, corrected.shape, device)
    depth = torch.as_tensor(frame.depth, dtype=torch.float32, device=device)
    source_intrinsics = torch.as_tensor(frame.intrinsics, dtype=torch.float32, device=device)
    pixels, _ = _grid(rays @ source_intrinsics.T, depth.shape)
    prior = _warp(depth[None, None], pixels[None])[0, 0]
    prior = torch.where(torch.isfinite(prior) & (prior > 0.), prior, corrected)
    if mask.float().mean() < .045:
        return prior.cpu().numpy()
    residual = (corrected / prior).clamp(.67, 1.5).log()
    intensity = torch.as_tensor(stereo.frame.rgb, device=device).float().mean(-1) / 255.
    brightness = F.avg_pool2d(intensity[None, None], 4, stride=4)[0, 0]
    log_depth = F.avg_pool2d(prior.log()[None, None], 4, stride=4)[0, 0]
    weights = (1 + .3 * support.float()) * mask
    anchors = F.avg_pool2d((weights * residual)[None, None], 4, stride=4)[0, 0]
    evidence = F.avg_pool2d(weights[None, None], 4, stride=4)[0, 0]
    height, width = anchors.shape
    row, col = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device),
                             indexing="ij")
    channels = torch.stack((brightness, log_depth, anchors, evidence))[None]
    total = torch.zeros_like(anchors)
    total_weights = torch.zeros_like(anchors)
    offsets = torch.tensor([-24, -14, -8, -4, 0, 4, 8, 14, 24], device=device)
    for shifts in torch.cartesian_prod(offsets, offsets).split(17):
        rows = row + shifts[:, 0, None, None]
        cols = col + shifts[:, 1, None, None]
        grid = torch.stack((((cols + .5) * 2 / width) - 1., ((rows + .5) * 2 / height) - 1.), dim=-1)
        pixels = _warp(channels, grid)
        # Reduce interpolation across pixels with dissimilar depth or brightness.
        spatial = torch.exp(-shifts.square().sum(1) / 230.)[:, None, None]
        similar_depth = torch.exp(-((pixels[:, 1] - log_depth).abs() / .14).square())
        similar_color = torch.exp(-((pixels[:, 0] - brightness).abs() / .16).square())
        visible = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        guide = spatial * similar_depth * similar_color * visible
        total += (guide * pixels[:, 2]).sum(0)
        total_weights += (guide * pixels[:, 3]).sum(0)
    estimate = (total / (total_weights + .012))[None, None]
    estimate = F.interpolate(estimate, size=prior.shape, mode="bilinear", align_corners=False)[0, 0]
    correction = torch.where(mask & ((residual - estimate).abs() < .08), .48 * residual + .52 * estimate, estimate)
    return (prior * correction.exp()).cpu().numpy()


@torch.inference_mode()
def correct_calibrated_depth(images, intrinsics, extrinsics, priors, *, distortion=None,
                             resolution=448, planes=144, device="cuda"):
    """Use input photos to correct DA3 depth, keeping measured poses as a prior."""
    from .mvs_pose import rectify_stereo_inputs, refine_stereo_poses

    count = len(images)
    intrinsics = np.asarray(intrinsics)
    if count < 3 or len(priors) != count or intrinsics.shape != (count, 3, 3):
        raise ValueError("Stereo refinement requires at least three images with calibrated cameras and DA3 depth.")
    if not np.isfinite(intrinsics).all() or (np.linalg.det(intrinsics) <= 0).any():
        raise ValueError("Stereo camera intrinsics must be finite and invertible.")
    pose = camera_matrices(extrinsics, count)
    images, priors = rectify_stereo_inputs(images, intrinsics, priors, distortion)
    pose, calibration = refine_stereo_poses(images, intrinsics, pose)
    stereo = estimate_stereo_depth(images, intrinsics, pose, priors,
                                  resolution=resolution, planes=planes, device=device)
    frames, support = [], []
    for prior, image in zip(priors, stereo, strict=True):
        depth = _guide_correction(prior, image, device)
        frame = image.frame
        frames.append(DepthMap(frame.rgb, depth, frame.valid & np.isfinite(depth) & (depth > 0), frame.intrinsics))
        support.append(float(np.mean(image.measured)))
    info = {"resolution": resolution, "planes": planes, "source_pairs": [list(s.sources) for s in stereo],
            "stereo_fraction": support, "pose_refinement": calibration, "lens_rectified": distortion is not None}
    return frames, pose, info
