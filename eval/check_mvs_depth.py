"""Test the calibrated stereo depth against an analytic textured plane."""

import unittest

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
import torch

from pipeline.depth import DepthMap
from pipeline.mvs_depth import estimate_stereo_depth


class StereoDepthTests(unittest.TestCase):
    def test_uniform_area_preserves_prior_validity(self):
        shape = (168, 224)
        calibrations = np.broadcast_to([[190., 0., 111.5], [0., 190., 83.5], [0., 0., 1.]], (3, 3, 3))
        poses = np.broadcast_to(np.eye(4), (3, 4, 4)).copy()
        poses[:, 0, 3] = [-.09, 0., .09]
        images = [np.full((*shape, 3), 100, np.uint8) for _ in range(3)]
        valid = np.ones(shape, dtype=bool)
        valid[:40] = False
        priors = [DepthMap(image, np.ones(shape, np.float32), valid, k)
                  for image, k in zip(images, calibrations, strict=True)]
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            estimates = estimate_stereo_depth(images, calibrations, poses, priors, resolution=224, planes=48,
                                             max_sources=2, device="cpu")
        finally:
            torch.set_num_threads(threads)
        for estimate in estimates:
            self.assertFalse(estimate.measured[:40, 5:-5].any())
            self.assertFalse(estimate.frame.valid[:40, 5:-5].any())
            self.assertTrue(estimate.frame.valid[45:-5, 5:-5].all())

    def test_plane_depth_is_recovered_from_color(self):
        height, width = 168, 224
        focal = 190.
        depth = 1.27
        intrinsic = np.array([[focal, 0., (width - 1) / 2],
                              [0., focal, (height - 1) / 2], [0., 0., 1.]])
        translations = np.array([-.15, -.08, 0., .08, .15])
        row, col = np.mgrid[:height, :width]
        poses = np.tile(np.eye(4), (len(translations), 1, 1))
        poses[:, 0, 3] = -translations
        texture = gaussian_filter(np.random.default_rng(52819).random((height, width + 100)), 1.3)
        texture = (texture - texture.min()) / (texture.max() - texture.min())
        images = []
        for shift in translations:
            samples = map_coordinates(texture, np.array([row, col + 50 + shift * focal / depth]),
                                      order=1, mode="nearest")
            image = np.rint(255 * samples).astype(np.uint8)
            images.append(np.repeat(image[..., None], 3, axis=-1))
        priors = [DepthMap(image, np.full((height, width), 1.13, np.float32), np.ones((height, width), dtype=bool),
                           intrinsic) for image in images]
        matrices = np.broadcast_to(intrinsic, (len(images), 3, 3))
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            estimates = estimate_stereo_depth(images, matrices, poses, priors, resolution=224, planes=80,
                                             max_sources=3, device="cpu")
        finally:
            torch.set_num_threads(threads)
        center = estimates[2]
        region = np.s_[20:-20, 20:-20]
        verified = center.measured[region]
        error = np.abs(center.frame.depth[region][verified] - depth)
        self.assertGreater(verified.mean(), .75)
        self.assertLess(np.median(error), .008)
        self.assertLess(np.quantile(error, .9), .015)


if __name__ == "__main__":
    unittest.main()
