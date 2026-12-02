"""Local scene inventory, crop coordinates, and supported-object regression checks."""
import json
import unittest
from unittest.mock import patch

from PIL import Image

from pipeline.config import load_profile
from pipeline.scene_detail import refine_local_scene
from pipeline.scene_plan import PlanningError, SceneObject, ScenePlan, parse_scene_plan, plan_local_scene, spoon_landmarks
from pipeline.vlm import LocalizationError


class SceneInstances(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (1280, 853))
        self.profile = load_profile("gpu16")

    def test_spoon_points_require_two_different_inside_parts(self):
        box = (.25, .25, .75, .75)
        correct = {"kind": "spoon", "bowl_box": [0, 400, 400, 800], "handle_end_box": [600, 0, 1000, 400]}
        with patch("pipeline.scene_plan.query_image", return_value=correct) as query:
            bowl, handle = spoon_landmarks(self.image, box, self.profile)
        self.assertEqual(query.call_args.args[0].size, (640, 427))
        self.assertAlmostEqual(bowl[0], .35)
        self.assertAlmostEqual(handle[0], .65)
        for result in (dict(correct, kind="fork"), dict(correct, handle_end_box=None),
                       dict(correct, handle_end_box=correct["bowl_box"]), dict(correct, bowl_box=[4, 8, 1, 2])):
            with patch("pipeline.scene_plan.query_image", return_value=result):
                self.assertIsNone(spoon_landmarks(self.image, box, self.profile))

    def test_supported_objects_require_two_crop_observations(self):
        layout = {"type": "tabletop", "base": True, "items": [
            ["mug", 517, 56, 999, 712], ["plate", 0, 668, 852, 999],
            ["spoon", 535, 648, 999, 930], ["plate", 0, 48, 520, 550]]}
        landmarks = {"kind": "spoon", "bowl_box": [0, 288, 437, 996], "handle_end_box": [437, 0, 999, 525]}
        dish_crop = {"contents": [[1, "spoon", 628, 81, 1000, 210], [2, "pastry", 58, 558, 910, 958],
                                 [2, "fork", 0, 0, 450, 150]]}
        confirmed = {"items": [["pastry", 253, 100, 900, 875]]}
        for confirmation, count in ((confirmed, 5), ({"items": []}, 4)):
            with patch("pipeline.scene_plan.query_image", side_effect=[layout, landmarks, dish_crop, confirmation]):
                plan = plan_local_scene(self.image, self.profile)
            self.assertEqual(len(plan.objects), count)
            self.assertEqual(plan.objects[2].support_id, plan.objects[1].id)
            self.assertEqual(plan.objects[0].support_id, "base")
            if count == 5:
                self.assertEqual(plan.objects[4].support_id, plan.objects[3].id)
                self.assertAlmostEqual(plan.objects[4].bbox_uv[0], .13156)
                self.assertEqual(parse_scene_plan(plan.model_dump_json()), plan)

    def test_repeated_detection_is_one_instance_even_when_recheck_fails(self):
        hit = ["plate", 120, 140, 880, 870]
        layout = {"type": "tabletop", "base": True, "items": [hit]*4}
        with patch("pipeline.scene_plan.query_image", side_effect=[layout, LocalizationError(), {"contents": []}]):
            plan = plan_local_scene(self.image, self.profile)
        self.assertEqual(len(plan.objects), 1)
        old = plan.model_dump()
        del old["objects"][0]["point_uv"], old["objects"][0]["handle_uv"]
        self.assertNotIn("point_uv", old["objects"][0])
        self.assertEqual(ScenePlan.model_validate(old), plan)
        old["objects"][0]["point_uv"] = (0., 0.)
        with self.assertRaises(PlanningError):
            parse_scene_plan(json.dumps(old))

    def test_every_reviewed_object_receives_its_own_crop_beyond_four(self):
        labels = ("chair", "lamp", "sofa", "desk", "plant", "vase")
        plan = ScenePlan(scene_type="indoor", description="room", surfaces=[], openings=[], assumptions=[], background=[],
                         objects=[SceneObject(id=str(i), label=name, source="observed", bbox_uv=(0,0,.8,.8))
                                  for i, name in enumerate(labels)])
        first, second = ([[i+1, name, "red", "", ""] for i, name in enumerate(batch)]
                         for batch in (labels[:2], labels[2:4]))
        rest = [[1, "plant", "green", "", ""], [2, "vase", "blue", "", ""], [3, "fake", "bad", "", ""]]
        with patch("pipeline.scene_detail.query_image", side_effect=[first, second, rest]) as query:
            detailed = refine_local_scene(self.image, self.profile, plan)
        self.assertEqual(query.call_count, 3)
        self.assertTrue(all(call.args[0].width == 960 for call in query.call_args_list))
        self.assertEqual([o.visible_color for o in detailed.objects], ["red"]*4+["green", "blue"])

    def test_twenty_imported_objects_survive_partial_and_absent_reviews(self):
        objects = [SceneObject(id=f"n{i}", label=f"lamp-{i}", source="observed", bbox_uv=(0, 0, .8, .8))
                   for i in range(20)]
        source = ScenePlan(scene_type="indoor", description="room", surfaces=[], openings=[],
                           assumptions=[], background=[], objects=objects)
        plan = parse_scene_plan(source.model_dump_json())
        responses = [[[1, "lamp-0", "green", "glass", "globe"]], LocalizationError()]
        with patch("pipeline.scene_detail.query_image", side_effect=responses) as query:
            detailed = refine_local_scene(self.image, self.profile, plan)
        self.assertEqual(query.call_count, 2)
        self.assertEqual(detailed.objects[0].visible_color, "green")
        self.assertEqual(detailed.objects[1:], plan.objects[1:])
        self.assertIn("lamp-19", detailed.description)
        self.assertEqual(parse_scene_plan(detailed.model_dump_json()), detailed)
        with patch("pipeline.scene_detail.query_image", side_effect=LocalizationError()) as query:
            with self.assertRaises(PlanningError):
                refine_local_scene(self.image, self.profile, plan)
        self.assertEqual(query.call_count, 1)
        self.assertEqual(plan, source)


if __name__ == "__main__":
    unittest.main()
