"""Run the stage-one geometry and input acceptance fixtures with python -m eval.check_geometry."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from eval.mesh_projection import point_depth, triangle_depth

from pipeline.asset_model import AssetGenerationError
from pipeline.config import load_profile
from pipeline.depth import DepthMap
from pipeline.depth_edges import repair_depth_edges
from pipeline.multiview import fuse_views
from pipeline.pointcloud import PointCloud, backproject, build_cloud, export_cloud, preview_selection, target_region
from pipeline.run import Pipeline, read_image
from pipeline.scene import Layer, Scene, clean_scene, combine, photo_scene, read_scene, write_scene_bundle
from pipeline.scene_views import SLICE_AXES, SLICE_BANDS, VIEWS, orthographic_views, point_section
from pipeline.scene_detail import refine_local_scene
from pipeline.vlm import ClarificationNeeded, LocalizationError, NoTarget, Target, locate, parse_target, require_reference
from pipeline.scene_plan import PlanningError, ScenePlan, parse_scene_plan, plan_local_scene, request_scene_plan
from pipeline.segmentation import isolated_subject_mask
from pipeline.world import Camera, build_planned_world, selected_object_plan
from pipeline.world_occlusion import align_occlusion, align_visible_depth, complete_tree_occlusions
from pipeline.tree_asset import fit_tree_asset


class GeometryChecks(unittest.TestCase):
    def test_isolated_subject_recovery_needs_contrasting_single_foreground(self):
        y, x = np.indices((100, 120))
        fruit = ((x-60)/40)**2 + ((y-51)/42)**2 < 1
        rgb = np.full((100, 120, 3), 248, np.uint8)
        rgb[fruit] = [159, 55, 17]
        target = Target("fruit", (.5, .5), (0., 0., 1., 1.))
        missed = np.zeros_like(fruit)
        missed[10, 20] = True
        np.testing.assert_array_equal(isolated_subject_mask(rgb, target, missed), fruit)
        self.assertIsNone(isolated_subject_mask(rgb, target, fruit))
        self.assertIsNone(isolated_subject_mask(rgb, target, fruit & (x < 60)))
        self.assertIsNone(isolated_subject_mask(rgb, Target("fruit", (.5, .5), (.3, .3, .7, .7)), missed))
        two = rgb.copy()
        two[35:65, 2:15] = [23, 90, 142]
        self.assertIsNone(isolated_subject_mask(two, target, missed))
        white = rgb.copy()
        white[fruit] = [225, 229, 221]
        self.assertIsNone(isolated_subject_mask(white, target, missed))
        background = rgb.copy()
        background[:10, :10] = [120, 110, 20]
        self.assertIsNone(isolated_subject_mask(background, target, missed))

    def test_local_planner_checks_fruit_crop_and_preserves_other_objects(self):
        layout = {"type": "tabletop", "base": True,
                  "items": [["apple", 100, 250, 480, 750], ["phone", 550, 200, 890, 680]]}
        detail = {"fruit": "apple", "form": "bitten"}
        with patch("pipeline.scene_plan.query_image", side_effect=[layout, detail]) as query:
            plan = plan_local_scene(Image.new("RGB", (200, 100)), load_profile("gpu16"))
        self.assertEqual([o.label for o in plan.objects], ["bitten apple", "phone"])
        self.assertEqual(query.call_args_list[1].args[0].size, (76, 50))
        layout["items"] = [["fruit", 0, 0, 1000, 1000]]
        for observation, expected in (({"fruit": "pear", "form": "whole"}, "pear"),
                                      ({"fruit": "unknown", "form": "unknown"}, "fruit")):
            with patch("pipeline.scene_plan.query_image", side_effect=[layout, observation]):
                plan = plan_local_scene(Image.new("RGB", (200, 100)), load_profile("gpu16"))
            self.assertEqual(plan.objects[0].label, expected)

    def test_mesh_projection_uses_perspective_depth_and_nearest_surface(self):
        vertices = np.array([[0., 0., 2.], [4., 0., 2.], [0., 8., 4.],
                             [0., 0., 8.], [16., 0., 8.], [0., 16., 8.]])
        K = np.eye(3)
        points = point_depth(vertices, K, (4, 4))
        mesh = triangle_depth(vertices, np.array([[0, 1, 2], [3, 4, 5]]), K, (4, 4))
        self.assertAlmostEqual(points[0, 0], 2.)
        self.assertTrue(np.isinf(points[1, 1]))
        self.assertAlmostEqual(mesh[0, 0], 2.)
        self.assertAlmostEqual(mesh[1, 1], 8. / 3.)
        self.assertTrue(np.isinf(mesh[3, 3]))

    def test_visible_depth_alignment_preserves_image_projection(self):
        import trimesh

        shape = (80, 80)
        intrinsics = np.array([[60., 0., 39.5], [0., 60., 39.5], [0., 0., 1.]])
        frame = DepthMap(np.zeros((*shape, 3), np.uint8), np.full(shape, 3.6), np.ones(shape, bool), intrinsics)
        camera = Camera(frame, np.eye(3))
        mask = np.zeros(shape, bool)
        mask[29:51, 29:51] = True
        mesh = trimesh.creation.box(extents=[2., 2., 1.])
        mesh.apply_translation([0., 0., -3.5])
        projected = camera.project(mesh.vertices)
        result = align_visible_depth(camera, mesh, mask)
        self.assertAlmostEqual(result["scale"], 1.2)
        self.assertAlmostEqual(result["median_log_error_after"], 0.)
        np.testing.assert_allclose(camera.project(mesh.vertices), projected)
        mask.fill(False)
        mask[40, 39] = True
        self.assertIsNone(align_visible_depth(camera, mesh, mask))

    def test_round_apple_completion_without_limiting_other_categories(self):
        import trimesh

        y, x = np.indices((80, 100))
        region = ((x - 49.5) / 16) ** 2 + ((y - 40) / 16) ** 2 < 1
        frame = DepthMap(np.full((80, 100, 3), 120, dtype=np.uint8), np.where(region, 2.5, 5.),
                         np.ones_like(region), np.array([[90., 0., 49.5], [0., 90., 39.5], [0., 0., 1.]]))
        result = SimpleNamespace(image=Image.new("RGB", (100, 80)), depth_frame=frame, target_mask=region)
        generator = SimpleNamespace(generate=lambda *_: trimesh.creation.box(extents=(.5, .55, 1.25)))
        with TemporaryDirectory() as directory:
            for label in ("红苹果", "apple watch"):
                result.target = Target(label, (.5, .5), (.33, .30, .67, .70))
                _, metadata = build_planned_world(None, result.image, None, selected_object_plan(result),
                                                   Path(directory), selected=result, generator=generator)
                item, = metadata["objects"]
                span = np.ptp(np.asarray(item["bounds"]), axis=0)
                if label == "红苹果":
                    self.assertEqual(item["geometry"], "fruit-profile")
                    self.assertEqual(item["fruit_kind"], "apple")
                    self.assertLessEqual(span[2] / span[0], 1.15 + 1e-6)
                else:
                    self.assertNotIn("shape_prior", item)
                    self.assertGreater(span[2] / span[0], 1.5)

    def test_flat_tool_preserves_photographed_hole_and_lands_on_its_support(self):
        import trimesh
        from scipy.spatial.transform import Rotation

        y, x = np.indices((96, 120))
        mask = (((x-47)/21)**2 + ((y-55)/17)**2 < 1) | ((x > 45) & (x < 95) & (abs(y-55) < 4))
        mask &= ((x-45)/10)**2 + ((y-55)/8)**2 > 1
        k = np.array([[110., 0., 59.5], [0., 110., 47.5], [0., 0., 1.]])
        frame = DepthMap(np.full((96, 120, 3), 170, np.uint8), np.full((96, 120), 1.4), np.ones_like(mask), k)
        target = Target("scissors", (.55, .57), (.2, .38, .8, .77))
        result = SimpleNamespace(depth_frame=frame, target_mask=mask, target=target)
        image = Image.fromarray(frame.rgb)
        with (TemporaryDirectory() as folder, patch("pipeline.world._estimate_floor",
              return_value=(Rotation.from_euler("x", -.55).as_matrix(), -.7))):
            path, metadata = build_planned_world(None, image, None, selected_object_plan(result),
                                                 Path(folder), selected=result)
            mesh = trimesh.load_scene(path, process=False).geometry["object target"]
        self.assertEqual(metadata["objects"][0]["geometry"], "flat-tool")
        self.assertTrue(mesh.is_watertight)
        self.assertEqual(mesh.euler_number, 0)
        self.assertLess(mesh.extents[1], .06*mesh.extents[0])
        rotation = np.asarray(metadata["camera"]["rotation"])
        image_xyz = (mesh.vertices @ rotation)*[1., -1., -1.]
        projected = np.isfinite(triangle_depth(image_xyz, mesh.faces, k, mask.shape))
        self.assertFalse(projected[55, 45])
        self.assertGreater((projected & mask).sum()/(projected | mask).sum(), .90)

    def test_depth_edge_repair_keeps_valid_surfaces_and_thin_parts(self):
        y, x = np.indices((100, 120))
        body = (x >= 25) & (x < 90) & (y >= 20) & (y < 70)
        thin = (x >= 55) & (x < 58) & (y >= 70) & (y < 95)
        region = body | thin
        reference = np.where(body, 2. + .002 * x, np.where(thin, 2.4, 4.))
        corrupted = reference.copy()
        corrupt = body & (x == 25) & (y >= 24) & (y < 64)
        corrupted[corrupt] = 3.5
        frame = DepthMap(np.zeros((*region.shape, 3), np.uint8), corrupted, np.ones_like(region), np.eye(3))
        repaired = repair_depth_edges(frame, region)
        np.testing.assert_allclose(repaired.depth[corrupt], reference[corrupt], atol=.007)
        self.assertTrue(np.array_equal(repaired.depth[~corrupt], reference[~corrupt]))
        self.assertIs(repaired.rgb, frame.rgb)
        self.assertIs(repaired.valid, frame.valid)
        self.assertIs(repair_depth_edges(frame, thin), frame)

    def test_asset_failure_falls_back_to_visible_mesh(self):
        y, x = np.indices((70, 90))
        region = (x > 18) & (x < 66) & (y > 12) & (y < 55)
        depth = np.where(region, 2.5, 4.)
        frame = DepthMap(np.full((70, 90, 3), 120, np.uint8), depth, np.ones_like(region),
                         np.array([[75., 0., 44.5], [0., 75., 34.5], [0., 0., 1.]]))
        pipeline = SimpleNamespace(depth=SimpleNamespace(predict=lambda *_: frame),
                                   _mask=lambda *args: (region, "fixture", 0))
        plan = ScenePlan(scene_type="object", description="一个陶瓷摆件。", surfaces=[], openings=[],
                         objects=[{"id":"pottery","label":"陶瓷摆件","source":"observed","bbox_uv":[.18,.16,.77,.81]}],
                         background=[], assumptions=[])
        generator = SimpleNamespace(generate=lambda *args: self.fail("No model requested"))
        with TemporaryDirectory() as directory, patch.object(generator, "generate", side_effect=AssetGenerationError("测试")):
            output, metadata = build_planned_world(pipeline, Image.new("RGB", (90,70)), None, plan,
                                                   Path(directory), generator=generator)
            self.assertGreater(output.stat().st_size, 0)
            self.assertEqual(metadata["objects"][0]["geometry"], "silhouette")
            self.assertIn("已尝试", metadata["warnings"][0])

    def test_completed_tree_keeps_observed_pixels_and_uses_nearer_occluder(self):
        y, x = np.indices((128, 180))
        rear_full = ((x-58)/29)**2+((y-56)/31)**2 < 1
        rear_full |= (abs(x-58) <= 4) & (y >= 80) & (y <= 113)
        front = ((x-91)/25)**2+((y-68)/26)**2 < 1
        front |= (abs(x-91) <= 4) & (y >= 91) & (y <= 118)
        rear = rear_full & ~front
        depth = np.where(front, 1.0, 1.2)
        rgb = np.empty((*depth.shape, 3), dtype=np.uint8)
        rgb[:] = np.where(front[..., None], [100, 190, 80], [21, 92, 32])
        frame = DepthMap(rgb, depth, np.ones_like(front), np.eye(3))
        plan = ScenePlan(scene_type="outdoor", description="前后两棵树", surfaces=[], openings=[], background=[],
                         assumptions=[], objects=[{"id": "rear", "label": "tree", "source": "observed"},
                                                   {"id": "front", "label": "小树", "source": "observed"}])
        completed = complete_tree_occlusions(frame, plan.objects, {"rear": rear, "front": front})
        self.assertEqual(list(completed), ["rear"])
        tree = completed["rear"]
        self.assertEqual(tree.occluders, ("front",))
        self.assertGreater(np.count_nonzero(tree.added & front), 100)
        self.assertFalse(np.any(tree.added & rear))
        self.assertTrue(np.all(tree.mask[rear]))
        self.assertTrue(np.all(tree.rgb[tree.added & front] == [21, 92, 32]))

    def test_occlusion_fit_checks_first_surface_and_preserves_ground_contact(self):
        import trimesh

        depth = np.ones((80, 80))
        frame = DepthMap(np.zeros((80, 80, 3), dtype=np.uint8), depth, depth > 0,
                         np.array([[80., 0., 39.5], [0., 80., 39.5], [0., 0., 1.]]))
        camera = Camera(frame, np.eye(3))
        rear = trimesh.creation.box(extents=(.9, .9, .5))
        rear.apply_translation([0, 0, -2.9])
        front = rear.copy()
        front.apply_translation([0, 0, -.1])
        overlap = np.zeros_like(frame.valid)
        overlap[32:48, 33:47] = True
        foot = front.bounds[0, 1]
        result = align_occlusion(camera, rear, front, overlap, 3.)
        self.assertEqual(result["shared_rays"], result["correct_front_rays"])
        self.assertGreater(result["shared_rays"], 40)
        self.assertAlmostEqual(rear.bounds[0, 1], foot)
        self.assertAlmostEqual(front.bounds[0, 1], foot)

    def test_local_detail_keeps_original_labels_and_flags_conflicts(self):
        from unittest.mock import patch

        plan = ScenePlan(scene_type="indoor", description="客厅",
                         surfaces=[{"id": "base", "kind": "floor", "source": "observed"}],
                         openings=[], background=[], assumptions=[],
                         objects=[{"id": "chair", "label": "chair", "source": "observed",
                                   "bbox_uv": [.12, .3, .4, .9], "support_id": "base"},
                                  {"id": "bed", "label": "bed", "source": "observed",
                                   "bbox_uv": [.6, .4, .9, .85], "support_id": "base"}])
        response = [[1, "armchair", "beige", "fabric", "rounded arms"],
                    [2, "sofa", "red", "leather", "low back"], [3, "window", "", "glass", ""]]
        with patch("pipeline.scene_detail.query_image", return_value=response):
            detail = refine_local_scene(Image.new("RGB", (64, 64)), load_profile("gpu16"), plan)
        self.assertEqual([item.label for item in detail.objects], ["chair", "bed"])
        self.assertEqual(detail.objects[0].visible_color, "beige")
        self.assertIsNone(detail.objects[0].color)
        self.assertIsNone(detail.objects[1].visible_shape)
        self.assertEqual(detail.assumptions[-1].target_id, "bed")
        self.assertIn("归一化投影框", detail.description)

    def test_six_directions_and_exclusive_spatial_sections(self):
        xyz = np.array([[0., 0., -2.], [0., 0., -1.], [2., 2., 0.], [-2., -2., -3.]])
        rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 4, 255], [120, 60, 0]], dtype=np.uint8)
        bounds = np.stack((xyz.min(axis=0), xyz.max(axis=0)))
        views = orthographic_views(xyz, rgb, bounds, size=(60, 60))
        self.assertEqual(len(views), len(VIEWS))
        self.assertEqual(tuple(np.asarray(views[0])[30, 30]), (0, 255, 0))
        self.assertEqual(tuple(np.asarray(views[1])[30, 30]), (255, 0, 0))
        for _, axis in SLICE_AXES:
            sections = [point_section(xyz, rgb, axis, band)[0] for band in range(1, SLICE_BANDS+1)]
            self.assertCountEqual(map(tuple, np.concatenate(sections)), map(tuple, xyz))

    def test_planned_world_assembles_walls_openings_and_supported_furniture(self):
        import trimesh

        y, x = np.indices((80, 96))
        depth = np.minimum(4., 1.2 / np.maximum((y-39.5)/85, .02))
        observed = (x > 27) & (x < 54) & (y > 39) & (y < 75)
        depth[observed] = 2.8
        frame = DepthMap(np.full((80, 96, 3), 145, dtype=np.uint8), depth, depth > 0,
                         np.array([[85., 0., 47.5], [0., 85., 39.5], [0., 0., 1.]]))
        pipeline = SimpleNamespace(depth=SimpleNamespace(predict=lambda image, focal: frame),
                                   _mask=lambda *args: (observed, "fixture", 0))
        plan = ScenePlan(scene_type="indoor", description="同一坐标系中的房间、地板与床。",
                         surfaces=[{"id":"floor","kind":"floor","source":"observed"},
                                   {"id":"wall","kind":"wall","relative_side":"far","source":"observed"}],
                         openings=[{"id":"door","kind":"door","wall_id":"wall","source":"user"}],
                         objects=[{"id":"bed","label":"床","source":"observed","support_id":"floor",
                                   "facing":"camera","bbox_uv":[.28,.49,.56,.94]}],
                         background=[], assumptions=[])
        image = Image.new("RGB", (96, 80), "peru")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output, metadata = build_planned_world(pipeline, image, None, plan, root/"front")
            scene = trimesh.load_scene(output)
            self.assertEqual(scene.metadata["world"]["scene_type"], "indoor")
            self.assertIn("floor", scene.geometry)
            self.assertAlmostEqual(scene.geometry["floor"].bounds[1, 1], scene.geometry["object bed"].bounds[0, 1])
            self.assertGreater(metadata["mesh_faces"], 0)
            door = metadata["openings"][0]["wall_bounds"]
            hole = (np.array(door[:2]) + door[2:])/2
            self.assertFalse(any(np.all(mesh.bounds[0, :2] < hole) and np.all(mesh.bounds[1, :2] > hole)
                                 for name, mesh in scene.geometry.items() if name.startswith("wall wall ")))
            turned = plan.model_copy(deep=True)
            turned.objects[0].facing = "left"
            _, changed = build_planned_world(pipeline, image, None, turned, root/"left")
            self.assertEqual(changed["objects"][0]["yaw_degrees"], -90)
            self.assertNotEqual(metadata["objects"][0]["bounds"], changed["objects"][0]["bounds"])

    def test_tree_mesh_preserves_photo_silhouette_and_color(self):
        import trimesh

        y, x = np.indices((60, 64))
        crown = (x-33)**2 + (y-22)**2 < 13**2
        trunk = (abs(x-33) <= 2) & (y >= 26) & (y < 49)
        mask = crown | trunk
        depth = np.full(mask.shape, 2., dtype=np.float32)
        rgb = np.full((*mask.shape, 3), (14, 19, 35), dtype=np.uint8)
        rgb[crown] = (36, 145, 40)
        rgb[trunk] = (102, 63, 33)
        frame = DepthMap(rgb, depth, depth > 0, np.array([[58., 0., 31.5], [0., 58., 29.5], [0., 0., 1.]]))
        pipeline = SimpleNamespace(depth=SimpleNamespace(predict=lambda *_: frame),
                                   _mask=lambda *_: (mask, "fixture", 0))
        plan = ScenePlan(scene_type="outdoor", description="有树冠和树干的树。",
                         surfaces=[{"id": "ground", "kind": "ground", "source": "observed"}],
                         openings=[], background=[], assumptions=[],
                         objects=[{"id": "tree", "label": "tree", "source": "observed",
                                   "bbox_uv": [.25, .12, .75, .88], "support_id": "ground"}])
        with TemporaryDirectory() as directory:
            path, metadata = build_planned_world(pipeline, Image.fromarray(rgb), None, plan, Path(directory))
            mesh = trimesh.load_scene(path).geometry["object tree"]
        self.assertEqual(metadata["objects"][0]["geometry"], "tree-profile")
        self.assertEqual(metadata["objects"][0]["crown_form"], "rounded")
        self.assertAlmostEqual(mesh.extents[2]/mesh.extents[0], .82, places=5)
        self.assertGreater(len(mesh.faces), 100)
        self.assertTrue(mesh.is_watertight)
        self.assertEqual(len(mesh.split()), 1)
        colors = mesh.visual.vertex_attributes["color"]
        self.assertTrue(np.any(colors[:, 1] > colors[:, 0]))
        self.assertTrue(np.any(colors[:, 0] > colors[:, 1]))

    def test_tapered_tree_has_a_broad_lower_crown_and_an_upright_stem(self):
        y, x = np.indices((125, 127))
        mask = ((y >= 16) & (y < 94) & (abs(x-63) <= .54*(y-16)))
        mask |= ((y >= 89) & (y < 117) & (abs(x-63) <= 4))
        rgb = np.repeat(np.array([[[52, 110, 35]]], dtype=np.uint8), 125, axis=0).repeat(127, axis=1)
        tree = fit_tree_asset("pine tree", rgb, mask)
        self.assertIsNotNone(tree)
        self.assertEqual(tree.crown_form, "conical")
        self.assertTrue(tree.mesh.is_volume)
        vertices = tree.mesh.vertices
        broad = vertices[(vertices[:, 1] > .25) & (vertices[:, 1] < .4)]
        tip = vertices[vertices[:, 1] > .8]
        stem = vertices[vertices[:, 1] < .1]
        self.assertGreater(np.ptp(broad[:, 2]), 2*np.ptp(tip[:, 2]))
        self.assertLess(np.ptp(stem[:, 2]), .30*np.ptp(broad[:, 2]))

    def test_scene_plan_rejects_invalid_graphs_and_bounding_boxes(self):
        valid = parse_scene_plan('{"scene_type":"object","description":"杯子","surfaces":[],"openings":[],'
                                 '"objects":[{"id":"cup","label":"杯子","source":"observed","bbox_uv":[0.2,0.3,0.8,0.9]}],'
                                 '"background":[],"assumptions":[]}')
        incomplete = valid.model_copy(deep=True)
        incomplete.objects[0].support_id = "missing"
        with self.assertRaisesRegex(PlanningError, "引用"):
            parse_scene_plan(incomplete.model_dump_json())
        incomplete = valid.model_copy(deep=True)
        incomplete.objects[0].bbox_uv = (.8, .3, .2, .9)
        with self.assertRaisesRegex(PlanningError, "边框"):
            parse_scene_plan(incomplete.model_dump_json())

    def test_tableware_uses_category_shapes_and_the_dish_center_as_support(self):
        import trimesh
        from scipy.spatial.transform import Rotation

        y, x = np.indices((80, 100))
        masks = {"茶杯": (abs(x-50) < 11) & (y >= 20) & (y < 55),
                 "white saucer": ((x-50)/25)**2 + ((y-60)/11)**2 < 1.}
        intrinsics = np.array([[90., 0., 49.5], [0., 90., 39.5], [0., 0., 1.]])
        rgb = np.full((80, 100, 3), 220, dtype=np.uint8)
        frame = DepthMap(rgb, np.full((80, 100), 2.), np.ones((80, 100), bool), intrinsics)
        pipeline = SimpleNamespace(depth=SimpleNamespace(predict=lambda *_: frame),
                                   _mask=lambda _image, _frame, target: (masks[target.label], "fixture", 0.))
        plan = ScenePlan(scene_type="tabletop", description="杯和浅盘", background=[], openings=[], assumptions=[],
                         surfaces=[{"id": "table", "kind": "tabletop", "source": "observed"}],
                         objects=[{"id": "cup", "label": "茶杯", "source": "observed", "support_id": "dish",
                                   "bbox_uv": [.36, .23, .64, .71]},
                                  {"id": "dish", "label": "white saucer", "source": "observed", "support_id": "table",
                                   "bbox_uv": [.24, .60, .76, .91]}])
        generator = SimpleNamespace(generate=lambda *_: self.fail("Tableware reached the generic model"))
        pitch = Rotation.from_euler("x", .38).as_matrix()
        narrow_table = np.array([[-.15, -.75, -2.2], [.15, .35, -1.8]])
        with (TemporaryDirectory() as directory,
              patch("pipeline.world._estimate_floor", return_value=(pitch, -.75)),
              patch("pipeline.world._room_bounds", return_value=narrow_table)):
            path, metadata = build_planned_world(pipeline, Image.fromarray(rgb), None, plan, Path(directory),
                                                 generator=generator)
            scene = trimesh.load_scene(path, process=False)
        record = {item["id"]: item for item in metadata["objects"]}
        dish, cup = scene.geometry["object dish"], scene.geometry["object cup"]
        self.assertEqual(record["dish"]["geometry"], "plate-profile")
        self.assertEqual(record["cup"]["geometry"], "cup-profile")
        self.assertIsNone(record["cup"]["handle_side"])
        self.assertAlmostEqual(dish.bounds[0, 1], -.75)
        self.assertAlmostEqual(dish.extents[0], dish.extents[2])
        self.assertLess(dish.extents[1], .09*dish.extents[0])
        table = scene.geometry["floor"].bounds[:, [0, 2]]
        self.assertTrue((table[0] < dish.bounds[0, [0, 2]]).all())
        self.assertTrue((table[1] > dish.bounds[1, [0, 2]]).all())
        self.assertAlmostEqual(cup.bounds[0, 1], record["dish"]["dish_center_height"])
        self.assertLess(cup.bounds[0, 1], dish.bounds[1, 1])

    def test_deepseek_request_sends_photo_and_validates_structured_output(self):
        from unittest.mock import Mock

        response = Mock(status_code=200)
        response.json.return_value = {"choices": [{"finish_reason": "stop", "message": {
            "content": '{"scene_type":"uncertain","description":"空间线索不足","surfaces":[],"openings":[],'
                       '"objects":[],"background":[],"assumptions":[]}'}}]}
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-only"}), patch(
            "pipeline.scene_plan.requests.post", return_value=response,
        ) as post:
            plan = request_scene_plan(Image.new("RGB", (32, 24)), "补充线索")
            self.assertEqual(plan.scene_type, "uncertain")
            sent = post.call_args.kwargs["json"]
            self.assertEqual(sent["model"], "deepseek-flash")
            self.assertTrue(sent["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
            self.assertEqual(sent["response_format"]["type"], "json_object")

    def test_scene_camera_roundtrips_original_image_coordinates(self):
        frame = DepthMap(np.zeros((25, 50, 3), dtype=np.uint8), np.ones((25, 50)),
                         np.ones((25, 50), dtype=bool), np.array([[35., 0., 23.], [0., 37., 12.], [0., 0., 1.]]))
        points = np.array([[.23,.67],[.73,.42]])
        camera = Camera(frame, np.eye(3))
        np.testing.assert_allclose(camera.project(camera.rays(points)*3.5), points)

    def test_projection_preserves_expected_geometry_and_color(self):
        depth = np.array([[2, 4], [0, np.nan]], dtype=np.float32)
        rgb = np.array([[[4, 7, 12], [30, 40, 50]], [[5, 1, 2], [0, 0, 0]]], dtype=np.uint8)
        intrinsics = np.array([[2, 0, 0], [0, 4, 0], [0, 0, 1]], dtype=np.float32)
        frame = DepthMap(rgb, depth, np.isfinite(depth) & (depth > 0), intrinsics)
        points, colors = backproject(frame, np.ones_like(frame.valid))
        np.testing.assert_allclose(points, [[0, 0, 2], [2, 0, 4]])
        np.testing.assert_array_equal(colors, [[4, 7, 12], [30, 40, 50]])

    def test_scene_photo_masks_share_coordinates_without_duplicate_pixels(self):
        values = np.full((4, 4), 2, dtype=np.float32)
        rgb = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
        frame = DepthMap(rgb, values, values > 0, np.eye(3))
        a, b = np.indices(values.shape)
        scene = photo_scene(frame, [("右边", b >= 2), ("上部", a < 2)], estimated_metric=True)
        self.assertEqual([layer.name for layer in scene.layers], ["背景", "右边", "上部"])
        pixels = np.concatenate([layer.pixels for layer in scene.layers])
        np.testing.assert_array_equal(np.sort(pixels), np.arange(16))
        xyz, color = combine(scene)
        np.testing.assert_allclose(xyz[:, :2] / -xyz[:, 2, None], np.column_stack((b.ravel(), -a.ravel()))[pixels])
        np.testing.assert_array_equal(color, rgb.reshape(-1, 3)[pixels])
        self.assertEqual(scene.units, "m")
        with self.assertRaisesRegex(ValueError, "高度重叠"):
            photo_scene(frame, [("右边", b >= 2), ("同一个对象", b >= 2)], estimated_metric=True)

    def test_scene_bundle_preserves_units_colors_and_placement(self):
        matrix = np.eye(4)
        matrix[0, 3] = 100
        xyz = np.array([[50, 25, 2], [100, 50, 0]], dtype=np.float32)
        rgb = np.array([[12, 34, 56], [78, 90, 123]], dtype=np.uint8)
        scene = Scene((Layer("一号", xyz, rgb), Layer("二号", xyz, rgb, matrix)), "cm", "test", "measured")
        with TemporaryDirectory() as folder:
            path = write_scene_bundle(scene, Path(folder))
            restored = read_scene(path)
            positions, colors = combine(restored)
        self.assertEqual((restored.axes, restored.units, restored.scale_source), ("test", "cm", "measured"))
        self.assertEqual([layer.name for layer in restored.layers], ["一号", "二号"])
        np.testing.assert_allclose(positions[:, 0], [0.5, 1, 1.5, 2])
        np.testing.assert_array_equal(colors, np.tile(rgb, (2, 1)))

    def test_scene_external_ply_and_invalid_input(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "cloud.ply"
            header = "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
            path.write_text(header + "1 2 3\n")
            scene = read_scene(path)
            self.assertEqual(scene.units, "relative")
            np.testing.assert_allclose(scene.layers[0].xyz, [[1, 2, 3]])
            self.assertEqual(scene.layers[0].rgb.shape, (1, 3))
            for blob in ("", header + "nan 0 0\n", header + "0 0\n"):
                path.write_text(blob)
                with self.assertRaises(ValueError):
                    read_scene(path)

    def test_scene_cleaning_keeps_a_thin_connected_layer(self):
        line = np.column_stack((np.linspace(0, 1, 100), np.zeros((100, 2))))
        xyz = np.vstack([line, [2, 2, 2]])
        rgb = np.full((101, 3), [53, 91, 106], dtype=np.uint8)
        scene = Scene((Layer("细杆", xyz, rgb),))
        clean = clean_scene(scene)
        np.testing.assert_allclose(clean.layers[0].xyz, line)
        self.assertEqual(len(scene.layers[0].xyz), 101)

    def test_multiview_fusion_aligns_known_planes_and_reports_overlap(self):
        z = np.full((40, 48), 2, dtype=np.float32)
        intrinsics = np.array([[40, 0, 24], [0, 40, 20], [0, 0, 1]])
        frame = DepthMap(np.full((40, 48, 3), 158, dtype=np.uint8), z, z > 0, intrinsics)
        poses = np.stack((np.eye(4), np.eye(4)))
        poses[1, 0, 3] = -0.4
        fused = fuse_views([frame, frame], poses, scale=2)
        cloud, _ = combine(fused.scene)
        self.assertEqual(fused.scene.units, "m")
        np.testing.assert_allclose(cloud[:, 2], -4)
        self.assertGreater(np.ptp(cloud[:, 0]), 4.9)
        self.assertGreater((fused.support >= 2).mean(), 0.7)
        np.testing.assert_allclose([row["overlap"] for row in fused.views], [0.8333, 0.8333], atol=.001)
        poses[1, 0, 3] = -40
        with self.assertRaisesRegex(ValueError, "可配准"):
            fuse_views([frame, frame], poses)

    def test_connected_region_and_vertex_only_ply(self):
        depth = np.full((12, 12), 5, dtype=np.float32)
        depth[4:8, 4:8] = 2
        depth[2, 2] = 2
        frame = DepthMap(np.full((12, 12, 3), 110, dtype=np.uint8), depth, depth > 0, np.eye(3))
        region = target_region(frame, Target("object", (0.5, 0.5), (0.1, 0.1, 0.9, 0.9)))
        self.assertEqual(int(region.sum()), 16)
        self.assertFalse(region[2, 2])
        cloud = build_cloud(frame, region, max_points=60)
        self.assertEqual(len(cloud.xyz), 60)
        self.assertEqual(int(cloud.target.sum()), 16)
        focused = build_cloud(frame, region, max_points=60, context_depth_ratio=2.0)
        self.assertEqual(len(focused.xyz), 17)
        np.testing.assert_array_equal(focused.xyz[focused.target], cloud.xyz[cloud.target])
        np.testing.assert_array_equal(focused.rgb[focused.target], cloud.rgb[cloud.target])
        with TemporaryDirectory() as folder:
            scene, target = export_cloud(cloud, Path(folder))
            for path, count in ((scene, 60), (target, 16)):
                header, data = path.read_bytes().split(b"end_header\n", 1)
                self.assertIn(f"element vertex {count}".encode(), header)
                self.assertIn(b"property uchar blue", header)
                self.assertEqual(len(data), count * 15)

    def test_box_validation_and_no_target(self):
        result = parse_target('```json\n{"bbox_2d":[200,300,600,700],"label":"杯子"}\n```')
        self.assertEqual(result.point, (0.4, 0.5))
        with self.assertRaises(NoTarget):
            parse_target('{"status":"not_found"}')
        with self.assertRaises(LocalizationError):
            parse_target('{"point_2d":[NaN,500]}')

    def test_unanchored_instructions_and_explicit_references(self):
        for text in ("那个东西", "把那个椅子选出来", "我说的是那只狗。"):
            with self.subTest(text=text), self.assertRaises(ClarificationNeeded):
                require_reference(text)
        for text in ("找桌子左边的杯子", "选那个红色杯子", "选画面中最左边的椅子"):
            with self.subTest(text=text):
                require_reference(text)
        with self.assertRaises(ClarificationNeeded):
            parse_target('{"status":"ambiguous"}')

    def test_preview_modes_leave_the_target_export_intact(self):
        depth = np.ones(102, dtype=np.float32)
        depth[99:101] = 10
        xyz = np.column_stack((np.linspace(0, .3, len(depth)), np.zeros(len(depth)), depth))
        cloud = PointCloud(xyz, np.full(xyz.shape, 100, dtype=np.uint8), np.arange(102) < 100)
        self.assertEqual(int(preview_selection(cloud, "trim").sum()), 101)
        with TemporaryDirectory() as folder:
            paths = [Path(folder) / mode for mode in ("scene", "focus", "trim")]
            for path in paths:
                path.mkdir()
                export_cloud(cloud, path, path.name)
            reference = (paths[0] / "target.ply").read_bytes()
            self.assertTrue(all((path / "target.ply").read_bytes() == reference for path in paths[1:]))
        depth[80:99] = 10
        spread = PointCloud(np.column_stack((xyz[:, :2], depth)), cloud.rgb, cloud.target)
        self.assertTrue(preview_selection(spread, "trim").all())

    def test_nested_boxes_for_one_target_and_distinct_candidates(self):
        nested = parse_target('```json\n[{"label":"苹果","bbox_2d":[169,34,780,839]},'
                              '{"label":"苹果","bbox_2d":[169,340,487,783]}]\n```')
        self.assertEqual(nested.box, (0.169, 0.34, 0.487, 0.783))
        with self.assertRaises(NoTarget):
            parse_target('[{"label":"杯子","bbox_2d":[50,0,200,400]},'
                         '{"label":"杯子","bbox_2d":[500,0,850,400]}]')

    def test_lateral_ranking_and_single_target_fallback(self):
        image = Image.new("RGB", (48, 32))
        profile = load_profile("lab96")
        rank = '[{"label":"右杯","bbox_2d":[700,300,900,700]},{"label":"左杯","bbox_2d":[100,300,300,700]}]'
        with patch("pipeline.vlm._request_target", return_value=rank):
            self.assertEqual(locate(image, "找最左边的杯子", profile).label, "左杯")
            self.assertEqual(locate(image, "找最右边的杯子", profile).label, "右杯")
        with patch("pipeline.vlm._request_target", side_effect=["无效输出", '{"label":"杯子","point_2d":[100,200]}']):
            self.assertEqual(locate(image, "找最左边的杯子", profile).point, (0.1, 0.2))

    def test_high_resolution_phone_photo_keeps_orientation_and_focal_length(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "phone.jpg"
            with Image.new("RGB", (8000, 6000), "white") as sensor:
                sensor.paste("red", (0, 0, 4000, 3000))
                exif = Image.Exif()
                exif[274], exif[41989] = 6, 26
                sensor.save(path, exif=exif)
            image, focal = read_image(path)
            self.assertEqual((image.size, focal), ((3072, 4096), 26))
            self.assertLess(image.getpixel((2500, 100))[1], 8)
            self.assertGreater(image.getpixel((100, 100))[1], 245)

    def test_missing_input_and_bad_image_do_not_poison_next_request(self):
        pipeline = Pipeline(load_profile("lab96"))
        with TemporaryDirectory() as folder:
            root = Path(folder)
            bad_path = root / "bad.jpg"
            bad_path.write_bytes(b"invalid image")
            with self.assertRaisesRegex(ValueError, "请输入"):
                pipeline.run(bad_path, " ", root)
            with self.assertRaisesRegex(ValueError, "无法读取"):
                pipeline.run(bad_path, "杯子", root)

            path = root / "photo.jpg"
            image = Image.new("RGB", (48, 32), (61, 75, 90))
            exif = image.getexif()
            exif[274] = 6
            image.save(path, exif=exif)
            self.assertEqual(read_image(path)[0].size, (32, 48))
            frame = DepthMap(np.asarray(image), np.ones((32, 48)), np.ones((32, 48), dtype=bool), np.eye(3))
            with patch("pipeline.run.locate", side_effect=NoTarget("无法定位")):
                with self.assertRaisesRegex(NoTarget, "无法定位"):
                    pipeline.run(path, "杯子", root)
            with patch("pipeline.run.locate", return_value=Target("杯子", (0.5, 0.5))), patch.object(
                pipeline.depth, "predict", return_value=frame,
            ):
                self.assertTrue(pipeline.run(path, "杯子", root).target_path.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
