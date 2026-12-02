"""Local scene inventory, crop coordinates, and supported-object regression checks."""
import json
import unittest
from unittest.mock import patch

from PIL import Image

from pipeline.config import load_profile
from pipeline.scene_detail import refine_local_scene
from pipeline.scene_plan import _nested_spoons, PlanningError, SceneObject, ScenePlan, parse_scene_plan, plan_local_scene, spoon_landmarks, utensil_instances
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
            with patch("pipeline.scene_plan.query_image", side_effect=[layout, landmarks, dish_crop, confirmation, {"utensils":[]}, {"items":[]}]):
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

    def test_handles_can_identify_two_instances_with_a_shared_head(self):
        head = [600, 50, 960, 430]
        left = {"handle_tip_box": [0, 810, 190, 970], "bowl_box": head}
        right = {"handle_tip_box": [310, 860, 475, 995], "bowl_box": head}
        with patch("pipeline.scene_plan.query_image", return_value={"items": [left, right, left]}):
            models = utensil_instances(self.image, (.1, .2, .6, .8), self.profile)
        self.assertEqual(len(models), 2)
        self.assertEqual(models[0].point_uv, models[1].point_uv)
        self.assertAlmostEqual(models[0].handle_uv[0], .1475)
        self.assertGreater(models[1].handle_uv[0], models[0].handle_uv[0]+.1)

    def test_nested_spoons_need_distinct_material_in_a_supported_crop(self):
        image = self.image.copy()
        image.paste("white", (400, 300, 680, 580))
        seed = SceneObject(id="original", label="spoon", source="observed", bbox_uv=(.1,.2,.9,.9))
        first = {"whole_box":[100,100,950,700], "scoop_x":300, "scoop_y":300, "handle_x":910, "handle_y":590}
        second = dict(first, scoop_y=480, handle_y=675)
        for rows, count in (([first],1), ([first,first],1), ([first,second],2)):
            objects = [seed.model_copy()]
            with patch("pipeline.scene_plan.query_image",return_value={"items":rows}):
                _nested_spoons(image,objects,self.profile)
            self.assertEqual(len(objects), count)
            if count == 2:
                self.assertEqual(objects[0].id, "original")
                self.assertLess(objects[0].handle_uv[1], objects[1].handle_uv[1])
        # An ordinary bowl without visible utensils or another dining cue doesn't trigger a local list.
        only_bowl = [seed.model_copy(update={"label":"bowl"})]
        with patch("pipeline.scene_plan.query_image") as query:
            _nested_spoons(image, only_bowl, self.profile)
        query.assert_not_called()

    def test_unlisted_utensil_needs_a_confirmed_local_head_and_handle(self):
        inventory = {"type": "tabletop", "items": [["jug", 0, 0, 200, 390], ["napkin", 750, 300, 980, 800],
                                                    ["tray", 50, 430, 650, 880]]}
        proposed = {"utensils": [["spoon", 500, 600, 990, 970]]}
        for evidence, count in (({"items": []}, 3), ({"items": [{"handle_tip_box": [735, 30, 990, 280],
                                                               "bowl_box": [20, 540, 420, 960]}]}, 4)):
            with patch("pipeline.scene_plan.query_image", side_effect=[inventory, proposed, evidence]):
                plan = plan_local_scene(self.image, self.profile)
            self.assertEqual(len(plan.objects), count)
            if count == 4:
                self.assertEqual(plan.objects[-1].label, "spoon")
                self.assertGreater(plan.objects[-1].handle_uv[0], plan.objects[-1].point_uv[0])

    def test_auto_closeup_keeps_both_objects_and_honors_explicit_single_mode(self):
        layout = {"type": "object", "items": [["bottle", 0, 20, 680, 990], ["bottle", 510, 40, 910, 800]]}
        points = [{"box": row[1:], "point": point} for row, point in zip(
            layout["items"], ([280, 390], [810, 500]))]
        with patch("pipeline.scene_plan.query_image", side_effect=[layout, points]):
            closeup = plan_local_scene(self.image, self.profile)
        self.assertEqual([i.point_uv for i in closeup.objects], [(.28,.39),(.81,.5)])
        with patch("pipeline.scene_plan.query_image", return_value=layout):
            single = plan_local_scene(self.image, self.profile, scene_type="object")
        self.assertEqual(len(single.objects), 1)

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
