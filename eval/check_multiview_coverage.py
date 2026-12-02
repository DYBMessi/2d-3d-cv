"""Calibrated observations for testing multi-view coverage and registration."""
from itertools import product
import unittest

import numpy as np

from pipeline.depth import DepthMap
from pipeline.multiview import fuse_views
from pipeline.pointcloud import backproject


def _cuboid_views(*, include_elevation=False):
    intrinsics = np.array([[105., 0., 59.5], [0., 105., 47.5], [0., 0., 1.]])
    y, x = np.indices((96, 120))
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
    rays = pixels @ np.linalg.inv(intrinsics).T
    half_extents = np.array([.55, .45, .65])
    frames, poses = [], []
    angles = [(step * np.pi / 4, 0.) for step in range(8)]
    if include_elevation:
        angles.extend(product((np.pi / 4, 5 * np.pi / 4), (-np.pi / 5, np.pi / 5)))
    for azimuth, elevation in angles:
        camera = 3.2 * np.array([np.cos(elevation) * np.sin(azimuth), np.sin(elevation),
                                  -np.cos(elevation) * np.cos(azimuth)])
        forward = -camera / np.linalg.norm(camera)
        right = np.cross([0., 1., 0.], forward)
        right /= np.linalg.norm(right)
        rotation = np.stack((right, np.cross(forward, right), forward))
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = rotation, -rotation @ camera
        world_rays = rays @ rotation
        with np.errstate(divide="ignore"):
            lower = (-half_extents - camera) / world_rays
            upper = (half_extents - camera) / world_rays
        enter = np.minimum(lower, upper).max(axis=-1)
        leave = np.maximum(lower, upper).min(axis=-1)
        valid = (enter > 0) & (leave >= enter)
        depth = np.where(valid, enter, 0).astype(np.float32)
        rgb = np.full((96, 120, 3), [64, 137, 115], dtype=np.uint8)
        frames.append(DepthMap(rgb, depth, valid, intrinsics))
        poses.append(pose)
    return frames, np.asarray(poses), half_extents


def _to_world(points, world_to_local):
    inverse = np.linalg.inv(world_to_local)
    return points @ inverse[:3, :3].T + inverse[:3, 3]


def _depth_plane():
    depth = np.full((40, 48), 2, dtype=np.float32)
    return DepthMap(np.full((40, 48, 3), 158, dtype=np.uint8), depth, depth > 0,
                    np.array([[40., 0., 24.], [0., 40., 20.], [0., 0., 1.]]))


class MultiViewCoverageChecks(unittest.TestCase):
    def test_orbit_covers_the_four_observed_faces_on_a_known_cuboid(self):
        frames, poses, half_extents = _cuboid_views()
        front = _to_world(backproject(frames[0], frames[0].valid)[0], poses[0])
        fused = fuse_views(frames, poses)
        cloud = _to_world(fused.scene.layers[0].xyz, fused.world_to_scene)
        faces = tuple(product((0, 2), (-1, 1)))
        def observed(points):
            return [int(np.count_nonzero(np.isclose(points[:, axis], sign * half_extents[axis], atol=1e-5)))
                    for axis, sign in faces]
        self.assertEqual(observed(front), [0, 0, len(front), 0])
        self.assertTrue(all(count > 900 for count in observed(cloud)))
        self.assertTrue(all(not row["reason"] for row in fused.views))
        # Every output point still lies on an actual measured face.
        distance = np.abs(np.abs(cloud) - half_extents).min(axis=1)
        self.assertLess(distance.max(), 1e-5)
        self.assertEqual(np.count_nonzero(np.isclose(np.abs(cloud[:, 1]), half_extents[1], atol=1e-5)), 0)

    def test_disconnected_camera_groups_do_not_create_detached_cloud(self):
        pose = np.repeat(np.eye(4)[None, :, :], 5, axis=0)
        pose[:, 0, 3] = [-30., -30.2, 0., -.2, -.4]
        fused = fuse_views([_depth_plane()] * len(pose), pose)
        self.assertEqual([row["index"] for row in fused.views if row["kept"]], [2, 3, 4])
        self.assertEqual(fused.views[0]["verified_with"], [1])
        self.assertIn("主视角组", fused.views[0]["reason"])
        self.assertLess(np.max(np.abs(fused.scene.layers[0].xyz[:, 0])), 2)
        np.testing.assert_allclose(fused.world_to_scene[:, 3], [0., 0., 0., 1.])

    def test_elevated_and_lower_views_add_top_and_bottom(self):
        frames, poses, half_extents = _cuboid_views(include_elevation=True)
        fused = fuse_views(frames, poses)
        cloud = _to_world(fused.scene.layers[0].xyz, fused.world_to_scene)
        self.assertTrue(all(not row["reason"] for row in fused.views))
        for axis, sign in product(range(3), (-1, 1)):
            on_face = np.isclose(cloud[:, axis], sign * half_extents[axis], atol=1e-5)
            self.assertGreater(np.count_nonzero(on_face), 500)

    def test_dense_voxels_keep_more_observed_samples(self):
        frames, poses, half_extents = _cuboid_views()
        standard = fuse_views(frames, poses)
        dense = fuse_views(frames, poses, dense=True)
        self.assertEqual(dense.views, standard.views)
        np.testing.assert_allclose(dense.world_to_scene, standard.world_to_scene)
        self.assertAlmostEqual(dense.voxel_size, standard.voxel_size / 2)
        self.assertGreater(len(dense.support), len(standard.support))
        points = _to_world(dense.scene.layers[0].xyz, dense.world_to_scene)
        self.assertLess(np.abs(np.abs(points) - half_extents).min(axis=1).max(), 1e-5)

    def test_stationary_duplicates_do_not_verify_an_unrelated_view(self):
        pose = np.repeat(np.eye(4)[None, :, :], 3, axis=0)
        pose[2, 0, 3] = -30.
        with self.assertRaisesRegex(ValueError, "可配准"):
            fuse_views([_depth_plane()] * len(pose), pose)


if __name__ == "__main__":
    unittest.main()
