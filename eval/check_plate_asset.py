"""Verify shallow, closed plate geometry and rim fitting with incomplete visibility."""
import unittest

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from pipeline.depth import DepthMap
from pipeline.plate_asset import fit_plate_asset, is_round_plate, is_table_plate
from pipeline.world import Camera


class RoundPlateTests(unittest.TestCase):
    def test_uses_only_round_tableware_labels(self):
        for label in ("plate", "white ceramic dinner plate", "coffee saucer", "ceramic dish with stripes", "蓝边瓷盘", "小碟"):
            self.assertTrue(is_round_plate(label), label)
        for label in ("license plate", "dishwasher", "mug", "rectangular plate", "方形瓷盘", "光碟", "satellite dish"):
            self.assertFalse(is_round_plate(label), label)
        self.assertTrue(is_table_plate("plate", "square with curved corners"))
        self.assertFalse(is_round_plate("plate", "square with curved corners"))
        self.assertFalse(is_table_plate("plate", "standing upright"))

    def test_closed_mesh_has_continuous_center_and_contacts_table(self):
        height = -.8
        measurement = (np.array([.27, -.71, -1.]), .67, .21)
        asset = fit_plate_asset(None, None, height, 1., measurement, [170, 175, 180])
        self.assertIsNone(fit_plate_asset(None, None, height, 1., measurement, [170, 175, 180], nonround=True))
        mesh = asset.mesh
        self.assertTrue(mesh.is_volume)
        self.assertEqual(len(mesh.split()), 1)
        self.assertAlmostEqual(mesh.bounds[0, 1], height)
        self.assertAlmostEqual(mesh.extents[0], mesh.extents[2])
        self.assertLess(mesh.extents[1]/mesh.extents[0], .08)
        at_center = np.linalg.norm(mesh.vertices[:, [0, 2]]-asset.center_xz, axis=1) < 1e-8
        self.assertEqual(np.count_nonzero(at_center), 2)
        self.assertAlmostEqual(mesh.vertices[at_center, 1].max(), asset.support_height)
        self.assertLess(asset.support_height, mesh.bounds[1, 1])

    def test_recovers_round_footprint_from_crop_and_occlusion(self):
        h, w = 360, 480
        frame = DepthMap(np.zeros((h, w, 3), dtype=np.uint8), np.ones((h, w)), np.ones((h, w), dtype=bool),
                         np.array([[410., 0., (w-1)/2], [0., 410., (h-1)/2], [0., 0., 1.]]))
        camera = Camera(frame, Rotation.from_euler("x", -.62).as_matrix())
        radius, base = .61, -.91
        center = np.array([-.40, -1.25])
        angle = np.linspace(0, 2*np.pi, 200, endpoint=False)
        rim = np.column_stack((center[0]+radius*np.cos(angle), np.full_like(angle, base+.12*radius),
                               center[1]+radius*np.sin(angle)))
        projected = camera.project(rim) * (w, h)
        self.assertTrue((projected[:, 0] < 0).any())
        mask = Image.new("1", (w, h))
        draw = ImageDraw.Draw(mask)
        draw.polygon(list(map(tuple, projected)), fill=1)
        draw.ellipse((90, 155, 186, 227), fill=0)
        asset = fit_plate_asset(camera, np.asarray(mask), base, 1.4,
                                (np.array([-.08, -.81, -1.4]), .56, .21), [235, 235, 235])
        self.assertAlmostEqual(asset.radius, radius, delta=.06)
        np.testing.assert_allclose(asset.center_xz, center, atol=.07)
        self.assertAlmostEqual(asset.mesh.bounds[0, 1], base)

    def test_complete_nonround_silhouette_retains_four_corners_without_a_label_hint(self):
        h, w = 360, 480
        frame = DepthMap(np.zeros((h, w, 3), dtype=np.uint8), np.ones((h, w)), np.ones((h, w), dtype=bool),
                         np.array([[410., 0., (w-1)/2], [0., 410., (h-1)/2], [0., 0., 1.]]))
        camera = Camera(frame, Rotation.from_euler("x", -.78).as_matrix())
        base = -.92
        corners = np.array([[-.35, base+.035, -1.5], [.45, base+.035, -1.5],
                            [.45, base+.035, -1.0], [-.35, base+.035, -1.0]])
        mask = Image.new("1", (w, h))
        ImageDraw.Draw(mask).polygon(list(map(tuple, camera.project(corners)*(w, h))), fill=1)
        asset = fit_plate_asset(camera, np.asarray(mask), base, 1.45,
                                (np.array([0, -.8, -1.2]), .7, .21), [230, 230, 230])
        self.assertEqual(asset.outline, "contour")
        self.assertTrue(asset.mesh.is_volume)
        self.assertGreater(asset.mesh.extents[0]/asset.mesh.extents[2], 1.45)
        self.assertAlmostEqual(asset.mesh.bounds[0, 1], base)


if __name__ == "__main__":
    unittest.main()
