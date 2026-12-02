"""Verify shallow, closed plate geometry and rim fitting with incomplete visibility."""
import unittest

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from pipeline.depth import DepthMap
from pipeline.plate_asset import fit_plate_asset, is_round_plate, is_table_plate
from pipeline.world import Camera, _place_plated_food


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

    def test_only_food_with_shallow_depth_above_a_measurable_support_is_laid_on_its_dish(self):
        h, w = 142, 186
        yy, xx = np.indices((h, w))
        K = np.array([[170.,0.,92.5],[0.,170.,70.5],[0.,0.,1.]])
        rotation = Rotation.from_euler("x", -.85).as_matrix()
        frame = DepthMap(np.zeros((h,w,3),np.uint8), np.ones((h,w)), np.ones((h,w),bool), K)
        camera = Camera(frame, rotation)
        rays = camera.rays(np.column_stack(((xx.ravel()+.5)/w,(yy.ravel()+.5)/h)))
        r = rays.reshape(h,w,3)
        center = r[76,91]*(-.81/r[76,91,1])
        dish = fit_plate_asset(None, None, -.83, 1.4, (center,.92,.07), [239,234,225])
        plate = (((xx-91)/64)**2+((yy-76)/45)**2 < 1)
        food = (((xx-91)/29)**2+((yy-76)/14)**2 < 1)
        seed = trimesh.creation.icosphere(subdivisions=3)
        seed.apply_scale([.19,.27,.17]); seed.apply_translation(center+[0,.25,0])
        def trial(name, physical_height, support=plate):
            frame.depth[:] = dish.support_height/r[...,1]
            frame.depth[food] = (dish.support_height+physical_height)/r[...,1][food]
            mesh = seed.copy()
            fit = _place_plated_food(mesh, camera, food, dish, support, name)
            return mesh, fit
        baked, fit = trial("pastry", .013)
        self.assertIsNotNone(fit)
        self.assertGreater(baked.extents[1], .045)
        self.assertLess(baked.extents[1], seed.extents[1]*.45)
        self.assertLess(abs(fit["surface_gap_over_span"]), .001)
        np.testing.assert_array_equal(baked.faces, seed.faces)
        pancake, _ = trial("pancake", .013)
        self.assertLess(pancake.extents[1], baked.extents[1]*.7)
        for name, height, support in [("pastry", .34, plate), ("stacked pancakes", .013, plate),
                                      ("tall pastry", .013, plate), ("厚切吐司", .013, plate),
                                      ("coffee mug", .013, plate), ("pastry", .013, np.zeros_like(plate))]:
            mesh, result = trial(name, height, support)
            self.assertIsNone(result)
            np.testing.assert_array_equal(mesh.vertices, seed.vertices)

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
