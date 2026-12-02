"""Synthetic geometric checks for calibrated multiview surface reconstruction."""

from dataclasses import replace
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh
from plyfile import PlyData

from pipeline.depth import DepthMap
from pipeline.multiview import fuse_views
from pipeline.tsdf import BLOCK_EDGE, MAX_VOXELS, _accumulate, _grid, _valid_depth, export_surface, fuse_surface


def _stepped_planes():
    h, w = 84, 112
    focal = 82.
    intrinsics = np.array([[focal, 0., (w - 1) / 2], [0., focal, (h - 1) / 2], [0., 0., 1.]])
    v, u = np.indices((h, w), dtype=float)
    x = (u - intrinsics[0, 2]) / focal
    y = (v - intrinsics[1, 2]) / focal
    frames, poses = [], []
    for center in (-.20, 0., .20):
        foreground = ((center + 2. * x >= -1.) & (center + 2. * x <= -.15) & (np.abs(2. * y) < .7))
        background = ((center + 2.5 * x >= .15) & (center + 2.5 * x <= 1.) & (np.abs(2.5 * y) < .7))
        depth = np.select([foreground, background], [2., 2.5], default=0.).astype(np.float32)
        colors = np.zeros((h, w, 3), dtype=np.uint8)
        colors[foreground] = (210, 60, 40)
        colors[background & ~foreground] = (40, 150, 200)
        matrix = np.eye(4)
        matrix[0, 3] = -center
        frames.append(DepthMap(colors, depth, depth > 0, intrinsics))
        poses.append(matrix)
    return frames, np.stack(poses)


class TSDFChecks(unittest.TestCase):
    def test_observed_planes_stay_separate_and_export(self):
        frames, poses = _stepped_planes()
        points = fuse_views(frames, poses, scale=1., dense=True)
        surface = fuse_surface(frames, poses, points)

        inverse = np.linalg.inv(points.world_to_scene)
        xyz = surface.vertices @ inverse[:3, :3].T + inverse[:3, 3]
        left = xyz[:, 0] < 0
        self.assertGreater(np.count_nonzero(left), 500)
        self.assertGreater(np.count_nonzero(~left), 500)
        self.assertLess(np.max(np.abs(xyz[left, 2] - 2.)), .008)
        self.assertLess(np.max(np.abs(xyz[~left, 2] - 2.5)), .008)
        self.assertGreater(np.min(np.abs(xyz[:, 0])), .12)
        self.assertTrue(np.all(left[surface.faces].all(axis=1) | (~left[surface.faces]).all(axis=1)))
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            details = export_surface(surface, points, frames[0], directory)
            cloud = PlyData.read(directory / "surface.ply")
            mesh = trimesh.load_scene(directory / "surface.glb")
            self.assertEqual(len(cloud["vertex"]), len(points.scene.layers[0].xyz))
            self.assertEqual(details["faces"], len(surface.faces))
            self.assertEqual(mesh.metadata["world"]["engine"], "multiview-tsdf")
            self.assertEqual(mesh.metadata["world"]["mesh_faces"], len(surface.faces))

    def test_depth_step_is_not_fused_across_pixel_neighbors(self):
        depth = np.ones((12, 16), dtype=np.float32)
        depth[:, 8:] = 2.
        frame = DepthMap(np.zeros((*depth.shape, 3), dtype=np.uint8), depth, depth > 0, np.eye(3))
        valid = _valid_depth(frame, None, .02)
        self.assertTrue(valid[:, :7].all())
        self.assertTrue(valid[:, 9:].all())
        self.assertFalse(valid[:, 7:9].any())

    def test_measured_patch_keeps_single_observation_and_leaves_gap_empty(self):
        frames, poses = _stepped_planes()
        frames[1:] = [replace(frame, valid=frame.valid & (frame.depth > 2)) for frame in frames[1:]]
        fusion = fuse_views(frames, poses, scale=1., dense=True)
        estimated = fuse_surface(frames, poses, fusion)
        measured = fuse_surface(frames, poses, fusion, measured_depth=True)
        inverse = np.linalg.inv(fusion.world_to_scene)
        ordinary_x = estimated.vertices @ inverse[0, :3] + inverse[0, 3]
        measured_x = measured.vertices @ inverse[0, :3] + inverse[0, 3]
        self.assertTrue((ordinary_x > 0).all())
        self.assertGreater(np.count_nonzero(measured_x < -.12), 200)
        self.assertGreater(np.count_nonzero(measured_x > .12), 200)
        self.assertTrue((np.abs(measured_x) > .12).all())
        sides = (measured_x < 0)[measured.faces]
        self.assertTrue((sides.all(axis=1) | (~sides).all(axis=1)).all())

    def test_measured_rays_register_free_space_before_a_valid_hit(self):
        valid = np.ones((7, 7), dtype=bool)
        intrinsics = np.array([[80., 0., 3.], [0., 80., 3.], [0., 0., 1.]])
        view = np.eye(4, dtype=np.float32)[:3]
        colors = np.zeros((7, 7, 3), dtype=np.uint8)
        observations = [(DepthMap(colors, valid.astype(np.float32) * depth, valid, intrinsics), valid, view, .05)
                        for depth in (1., 1.5, 1.5)]
        xyz = np.array([[0., 0., 1.02], [0., 0., 1.48], [0., 0., 1.52], [0., 0., 1.8]], dtype=np.float32)
        sums = np.zeros(len(xyz), dtype=np.float32)
        weights = np.zeros(len(xyz), dtype=np.uint16)
        _accumulate(xyz, observations, sums, weights)
        self.assertLess(sums[0], 0)
        sums.fill(0)
        weights.fill(0)
        _accumulate(xyz, observations, sums, weights, free_space_carving=True)
        self.assertGreater(sums[0], 0)
        self.assertGreater(sums[1], 0)
        self.assertLess(sums[2], 0)
        self.assertEqual(weights[3], 0)

    def test_volume_budget_enlarges_voxels_before_allocation(self):
        points = np.random.default_rng(31).uniform(-100., 100., size=(1000, 3))
        _, _, voxel, active = _grid(points, .01)
        self.assertGreater(voxel, .01)
        self.assertLessEqual(np.count_nonzero(active) * BLOCK_EDGE**3, MAX_VOXELS)


if __name__ == "__main__":
    unittest.main()
