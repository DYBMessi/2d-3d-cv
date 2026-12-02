"""Cup shell and single-handle geometry regression fixtures."""

import unittest

import numpy as np

from pipeline.cup_asset import cup_rim_rotation, fit_cup_asset, is_cup


class CupAssetChecks(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((120, 155))
        self.body = ((x >= 41) & (x <= 95) & (y >= 32) & (y <= 103))
        self.body |= ((x - 68) / 27) ** 2 + ((y - 32) / 13) ** 2 <= 1
        self.handle = (((x - 101) / 21) ** 2 + ((y - 63) / 17) ** 2 <= 1
                       ) & (((x - 103) / 13) ** 2 + ((y - 63) / 10) ** 2 > 1)
        self.rgb = np.full((*self.body.shape, 3), (225, 218, 210), dtype=np.uint8)

    def test_open_top_flat_closed_base_and_circular_body(self):
        result = fit_cup_asset("咖啡杯", self.rgb, self.body, None)
        self.assertIsNone(result.handle_side)
        mesh = result.mesh
        self.assertTrue(mesh.is_volume)
        self.assertEqual(mesh.body_count, 1)
        self.assertEqual(mesh.euler_number, 2)
        x, y, z = mesh.vertices.T
        radius = np.hypot(x, z)
        self.assertGreater(radius[y >= .98*y.max()].min(), .44)
        self.assertTrue(np.any((radius == 0) & (y == 0)))
        self.assertTrue(np.any((radius == 0) & (y > 0) & (y < .1*y.max())))
        self.assertAlmostEqual(mesh.extents[0], mesh.extents[2])

    def test_exactly_one_welded_handle_on_the_observed_side(self):
        source = self.body | self.handle
        for mask, side, sign in ((source, "right", 1), (source[:, ::-1], "left", -1)):
            with self.subTest(side=side):
                result = fit_cup_asset("ceramic mug", self.rgb, mask, None)
                self.assertEqual(result.handle_side, side)
                mesh = result.mesh
                self.assertTrue(mesh.is_volume)
                self.assertEqual(mesh.body_count, 1)
                self.assertEqual(mesh.euler_number, 0)
                x, _, z = mesh.vertices.T
                outliers = np.hypot(x, z) > result.rim_radius + .001
                self.assertTrue(np.any(outliers))
                self.assertTrue(np.all(sign * x[outliers] > 0))

    def test_no_handle_is_added_when_only_a_solid_blob_is_visible(self):
        solid = self.body | ((self.handle | np.roll(self.handle, 9, axis=1)))
        solid[52:75, 95:121] = True
        result = fit_cup_asset("茶杯", self.rgb, solid, None)
        self.assertIsNone(result.handle_side)
        self.assertEqual(result.mesh.euler_number, 2)

    def test_related_categories_keep_their_other_geometry(self):
        for label in ("咖啡杯垫", "保温杯", "红酒杯", "cupcake", "wooden cup holder", "suction cup", "travel mug"):
            self.assertIsNone(fit_cup_asset(label, self.rgb, self.body, None))
        self.assertFalse(is_cup("cup", "rectangular closed lid"))
        self.assertTrue(is_cup("porcelain teacup", "round open top"))

    def test_two_independent_handle_holes_survive_on_the_same_cup(self):
        left = np.roll(self.handle[:, ::-1], -18, axis=1)
        result = fit_cup_asset("soup cup", self.rgb, self.body | left | self.handle, None)
        self.assertEqual(result.handle_side, "both")
        self.assertEqual(result.mesh.euler_number, -2)
        self.assertTrue(result.mesh.is_volume)
        self.assertEqual(result.mesh.body_count, 1)

    def test_cropped_aperture_and_dark_aperture_included_by_the_mask(self):
        source = self.body | self.handle
        cropped = source[58:]
        result = fit_cup_asset("tea mug", self.rgb[58:], cropped, None)
        self.assertEqual(result.handle_side, "right")
        from scipy.ndimage import binary_fill_holes

        filled = binary_fill_holes(source)
        rgb = self.rgb.copy()
        rgb[filled & ~source] = (49, 47, 43)
        result = fit_cup_asset("tea mug", rgb, filled, None)
        self.assertEqual(result.handle_side, "right")

    def test_visible_rim_arc_places_camera_above_the_open_cup(self):
        intrinsics = np.array([[160., 0., 77.], [0., 160., 60.], [0., 0., 1.]])
        cosine, sine = np.cos(.14), np.sin(.14)
        preliminary = np.array([[1., 0., 0.], [0., cosine, sine], [0., -sine, cosine]])
        rotation = cup_rim_rotation(self.body, intrinsics, preliminary)
        ray = np.array([(68.-77)/160, (60.-32)/160, -1.])
        ray /= np.linalg.norm(ray)
        self.assertGreater(-rotation[1] @ ray, .3)
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-10)
        rectangle = np.zeros_like(self.body)
        rectangle[24:106, 42:95] = True
        np.testing.assert_array_equal(cup_rim_rotation(rectangle, intrinsics, np.eye(3)), np.eye(3))

    def test_cropped_rim_uses_visible_foot_for_support_plane_placement(self):
        from scipy.spatial.transform import Rotation

        from pipeline.depth import DepthMap
        from pipeline.scene_plan import SceneObject
        from pipeline.world import Camera, _place_asset, _projected_box

        cup = fit_cup_asset("mug", self.rgb, self.body | self.handle, None)
        k = np.array([[175., 0., 77.], [0., 175., 59.], [0., 0., 1.]])
        frame = DepthMap(self.rgb, np.ones(self.body.shape), self.body, k)
        camera = Camera(frame, Rotation.from_euler("x", -.55).as_matrix())
        reference = cup.mesh.copy()
        reference.apply_scale(.55)
        reference.apply_translation((.03, -.78, -1.8))
        target = np.clip(_projected_box(camera, reference.vertices), 0., 1.)
        self.assertEqual(target[1], 0.)
        obj = SceneObject(id="cup", label="mug", source="observed", bbox_uv=tuple(target), support_id="table")
        # A partial, occluded vessel has a biased median depth.
        measurement = (np.array([.2, -.25, -2.6]), 1.2, .6)
        bounds = (np.array([-3., -1., -5.]), np.array([3., 1., .2]))
        fitted = _place_asset(cup.mesh, camera, measurement, -.78, 0., 1., {}, obj, bounds, preserve_radius=True)
        self.assertAlmostEqual(fitted.bounds[0, 1], -.78)
        np.testing.assert_allclose(np.clip(_projected_box(camera, fitted.vertices), 0., 1.), target, atol=.015)


if __name__ == "__main__":
    unittest.main()
