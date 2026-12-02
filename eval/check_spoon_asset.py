"""Check spoon topology, scoop depth, projection, cropping and category guards."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image

from eval.mesh_projection import triangle_depth
from pipeline.depth import DepthMap, estimate_intrinsics
from pipeline.plate_asset import _dish_mesh, dish_clearance
from pipeline.run import Pipeline
from pipeline.vlm import Target
from pipeline.spoon_asset import fit_spoon_asset, is_spoon
from pipeline.scene_plan import SceneObject, ScenePlan
from pipeline.world import Camera, build_planned_world


class SpoonChecks(unittest.TestCase):
    def setUp(self):
        w, h = 192, 144
        self.mask = self.silhouette(w, h)
        self.k = estimate_intrinsics(w, h, None)
        frame = DepthMap(np.full((h, w, 3), 190, np.uint8), np.full((h, w), 1.3),
                         np.ones((h, w), bool), self.k)
        self.camera = Camera(frame, Rotation.from_euler('x', -40, degrees=True).as_matrix())

    @staticmethod
    def silhouette(w, h):
        mask = np.zeros((h, w), np.uint8)
        cv2.ellipse(mask, (45, 70), (30, 18), -6, 0, 360, 1, -1)
        cv2.fillPoly(mask, [np.asarray([(66, 63), (90, 64), (150, 67), (164, 69),
                                        (167, 73), (164, 76), (150, 77), (90, 71), (65, 74)])], 1)
        return mask.astype(bool)

    def projected(self, camera, mesh):
        xyz = mesh.vertices @ camera.rotation * [1., -1., -1.]
        return np.isfinite(triangle_depth(xyz, mesh.faces, camera.frame.intrinsics, self.mask.shape))

    def test_automatic_mask_retry_keeps_complete_selection_and_checks_both_ends(self):
        pipe = object.__new__(Pipeline)
        pipe.masker = Mock()
        frame = self.camera.frame
        target = Target("teaspoon", (.23,.49), (.07,.34,.90,.64))
        ends = ((.23,.49),(.81,.50))
        self.assertIsNone(pipe.refine_spoon_mask(None, frame, target, self.mask, ends))
        pipe.masker.mask.assert_not_called()
        fragment = self.mask.copy()
        fragment[:,75:] = False
        pipe.masker.mask.return_value = self.mask
        recovered = pipe.refine_spoon_mask(None, frame, target, fragment, ends)
        np.testing.assert_array_equal(recovered, self.mask)
        self.assertEqual(pipe.masker.mask.call_args.kwargs["points"], ((*ends[1],1),))
        self.assertIsNone(pipe.refine_spoon_mask(None, frame, target, fragment, (ends[0],(.85,.80))))

    def test_reversible_orientation_closed_bowl_neck_and_shaft(self):
        for angle in (0, 47, 179, -83):
            rot = cv2.getRotationMatrix2D((93, 71), angle, .82)
            mask = cv2.warpAffine(self.mask.astype(np.uint8), rot,
                                  self.mask.shape[::-1], flags=cv2.INTER_NEAREST).astype(bool)
            with self.subTest(angle=angle):
                asset = fit_spoon_asset("茶匙", self.camera, mask, -.81)
                self.assertIsNotNone(asset)
                self.assertFalse(asset.extended_handle)
                mesh = asset.mesh
                self.assertTrue(mesh.is_volume)
                self.assertEqual((mesh.body_count, mesh.euler_number), (1, 2))
                projected = self.projected(self.camera, mesh)
                self.assertGreater((mask & projected).sum()/(mask | projected).sum(), .82)
                # Along the entire strip the outer and inner surfaces stay separate.
                # Near the observed bowl centre both side walls rise above the floor.
                n = len(mesh.vertices)//2
                top = mesh.vertices[1:n-1].reshape(-1, 19, 3)
                heights = top @ asset.plane_normal
                depression = np.minimum(heights[:, 0], heights[:, -1])-heights[:, 9]
                width = np.linalg.norm(top[:, 0]-top[:, -1], axis=1)
                bowl = np.argmax(width[:len(width)//2])
                self.assertGreater(depression[bowl], .11*width[bowl])
                self.assertLess(np.max(abs(depression[int(len(width)*.68):])), .02*width[bowl])
                gauge = (mesh.vertices[:n]-mesh.vertices[n:]) @ asset.plane_normal
                self.assertTrue(np.all((gauge>.014*width[bowl]) & (gauge<.035*width[bowl])))

    def test_only_observed_border_triggers_handle_extension(self):
        # Shift the photographed spoon, including its broad head, toward the right image edge.
        mask = np.zeros_like(self.mask)
        mask[:, 48:] = self.mask[:, :-48]
        asset = fit_spoon_asset("teaspoon", self.camera, mask, -.81)
        self.assertTrue(asset.extended_handle)
        xmax = self.camera.project(asset.mesh.vertices)[:, 0].max()
        self.assertGreater(xmax, 1.01)
        self.assertLess(xmax, 1.18)
        bowl_clipped = np.zeros_like(mask)
        bowl_clipped[:, :-32] = self.mask[:, 32:]
        self.assertIsNone(fit_spoon_asset("spoon", self.camera, bowl_clipped, -.81))

    def test_incompatible_evidence_does_not_invent_a_scoop(self):
        for noun in ("fork", "spoon rest", "spork", "slotted spoon", "cup with a teaspoon", "勺架", "带勺子的碗"):
            self.assertFalse(is_spoon(noun), noun)
        for noun in ("汤匙", "餐勺", "silver teaspoon", "wooden spoon on the mat"):
            self.assertTrue(is_spoon(noun), noun)
        self.assertIsNone(fit_spoon_asset("茶匙", self.camera, self.mask,
                                         -.81, bowl_uv=(.78,.50), handle_uv=(.24,.49)))
        rectangle = np.zeros_like(self.mask)
        rectangle[45:65, 15:164] = True
        self.assertIsNone(fit_spoon_asset("spoon", self.camera, rectangle, -.81))

    def test_spoon_contacts_exported_saucer_without_crossing_its_rim(self):
        uv = np.asarray([[45.5/192, 70.5/144]])
        ray = self.camera.rays(uv)[0]
        center = (ray*(-.81/ray[1]))[[0, 2]] + [.13, .02]
        dish = SimpleNamespace(mesh=_dish_mesh(center, .22, -.81, np.array([240., 240., 239.])))
        asset = fit_spoon_asset("银勺", self.camera, self.mask, -.81, supporting_dishes=[dish])
        underside = asset.mesh.vertices[len(asset.mesh.vertices)//2:]
        gap = dish_clearance(dish, underside)
        self.assertLess(abs(gap), .0005)
        self.assertGreaterEqual(gap, -.00005)

    def test_scene_uses_photographed_landmarks_to_repair_a_fragment_before_meshing(self):
        frame = self.camera.frame
        part = np.zeros_like(self.mask)
        part[65:70, 73:99] = True
        item = SceneObject(id="cutlery", label="spoon", source="observed", bbox_uv=(.05,.31,.84,.64),
                           point_uv=(.24,.49), handle_uv=(.75,.50))
        scene = ScenePlan(scene_type="object", description="A spoon on a mat", objects=[item],
                          surfaces=[], openings=[], background=[], assumptions=[])
        pipe = SimpleNamespace(depth=SimpleNamespace(predict=lambda *_: frame),
                               _mask=Mock(return_value=(part, "sam2", 0.)),
                               refine_spoon_mask=Mock(return_value=self.mask))
        with TemporaryDirectory() as folder:
            _, metadata = build_planned_world(pipe, Image.fromarray(frame.rgb), None, scene, Path(folder))
        args = pipe.refine_spoon_mask.call_args.args
        self.assertEqual(args[2].point, item.point_uv)
        self.assertEqual(args[4], (item.point_uv, item.handle_uv))
        self.assertEqual(metadata["objects"][0]["geometry"], "spoon-profile")
        self.assertGreater(metadata["objects"][0]["box_uv"][2], .855)

    def test_level_camera_fallback_keeps_a_volumetric_scoop(self):
        camera = Camera(self.camera.frame, np.eye(3))
        asset = fit_spoon_asset("wooden spoon", camera, self.mask, None)
        self.assertTrue(asset.mesh.is_volume)
        np.testing.assert_allclose(asset.plane_normal, [0., 0., 1.])
        self.assertEqual(asset.mesh.visual.material.metallicFactor, 0.)


if __name__ == "__main__":
    unittest.main()
