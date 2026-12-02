"""Check calibrated image-connected surface geometry on known depths."""

import unittest

import numpy as np
import trimesh

from eval.check_tsdf import _stepped_planes
from pipeline.supported_surface import extend_with_supported_patches, supported_mesh
from pipeline.tsdf import Surface


class SupportedSurfaceChecks(unittest.TestCase):
    def test_depth_step_and_unobserved_space_remain_separate(self):
        frames, poses = _stepped_planes()
        mesh, stats = supported_mesh(frames, poses, np.eye(4), step=2)
        self.assertGreater(len(mesh.faces), 100)
        self.assertEqual(int(sum(view["faces"] for view in stats)), len(mesh.faces))
        self.assertTrue(np.all(np.ptp(mesh.triangles[:, :, 2], axis=1) < .02))
        foremost = mesh.vertices[:, 2] < 2.1
        farthest = mesh.vertices[:, 2] > 2.4
        self.assertGreater(np.count_nonzero(foremost), 30)
        self.assertGreater(np.count_nonzero(farthest), 30)
        self.assertTrue(np.all(foremost | farthest))

    def test_duplicate_cameras_cannot_supply_independent_support(self):
        frames, poses = _stepped_planes()
        stationary = np.broadcast_to(poses[0], poses.shape).copy()
        with self.assertRaisesRegex(ValueError, "独立视角"):
            supported_mesh([frames[0]] * len(frames), stationary, np.eye(4))

    def test_fill_retains_one_local_patch_and_rejects_overlaps(self):
        triangle = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        blue = np.tile([60, 100, 220], (3, 1)).astype(np.uint8)
        surface = Surface(triangle, faces, blue, 1., (12, 12, 12), 512)
        adjacent = triangle + [0., 0., 2.]
        nearby_copy = triangle + [0., 0., .5]
        isolated = triangle + [0., 0., 10.]
        wide_overlap = np.array([[0., 0., 0.], [5., 0., 0.], [1., 4., 0.]])
        vertices = np.concatenate((adjacent, nearby_copy, isolated, wide_overlap))
        patch_faces = np.array([[0, 1, 2], [2, 1, 0], [3, 4, 5], [6, 7, 8], [9, 10, 11]])
        red = np.tile([220, 100, 60], (len(vertices), 1)).astype(np.uint8)
        grid = trimesh.Trimesh(vertices=vertices, faces=patch_faces, vertex_colors=red, process=False)
        result, added = extend_with_supported_patches(surface, grid)
        self.assertEqual(added, 1)
        np.testing.assert_array_equal(result.vertices, np.concatenate((triangle, adjacent)))
        np.testing.assert_array_equal(result.faces, [[0, 1, 2], [3, 4, 5]])
        np.testing.assert_array_equal(result.colors, np.concatenate((blue, red[:3])))


if __name__ == "__main__":
    unittest.main()
