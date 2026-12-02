"""Object-specific mask prompts and handling of shared or crossing utensil parts."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from pipeline.run import Pipeline
from pipeline.spoon_asset import complete_shared_bowl, is_spoon, supports_spoon_mask, trace_spoon_handle
from pipeline.vlm import Target, _part_choice, instance_selection_prompt


class InstanceMaskChecks(unittest.TestCase):
    def setUp(self):
        self.shape = (140, 215)
        self.head = (.25, .48)
        self.left_tip = (.86, .29)
        self.right_tip = (.87, .69)
        self.front = self.spoon(self.left_tip)
        self.behind = self.spoon(self.right_tip)

    def spoon(self, tip):
        mask = np.zeros(self.shape, np.uint8)
        size = np.array(mask.shape[::-1])-1
        center = tuple(np.rint(self.head*size).astype(int))
        end = tuple(np.rint(tip*size).astype(int))
        cv2.ellipse(mask, center, (26,17), 0, 0, 360, 1, -1)
        cv2.line(mask, center, end, 1, 7)
        return mask.astype(bool)

    def test_direction_uses_the_part_named_in_the_request(self):
        objs = [SimpleNamespace(point_uv=(.7,.42), handle_uv=(.38,.78), bbox_uv=(.32,.30,.80,.82)),
                SimpleNamespace(point_uv=(.69,.45), handle_uv=(.55,.80), bbox_uv=(.48,.33,.82,.86))]
        target = Target("银勺", (.66,.53), (.3,.3,.82,.86))
        self.assertTrue(instance_selection_prompt("找叠放的勺子中勺柄向左下的那一把"))
        self.assertIs(_part_choice(objs,"选择勺柄斜向左下方的银勺", target,(640,480)), objs[0])
        self.assertTrue(is_spoon("勺碗在右边、勺柄斜向左下方的银勺"))
        self.assertTrue(is_spoon("叉子旁的勺子"))
        self.assertFalse(is_spoon("勺子旁的杯子"))
        self.assertFalse(is_spoon("长柄量勺"))

    def test_trace_retains_the_chosen_handle_without_its_neighbor(self):
        union = self.front | self.behind
        clean = trace_spoon_handle(union,self.head,self.left_tip,(self.right_tip,))
        self.assertTrue(supports_spoon_mask(clean,self.head,self.left_tip))
        self.assertGreater(np.count_nonzero(clean & self.front)/self.front.sum(), .94)
        other = self.behind & ~self.front
        self.assertLess(np.count_nonzero(clean & other)/other.sum(), .28)

    def test_hidden_bowl_can_use_nearby_rim_without_copying_the_other_handle(self):
        rear = self.behind & ~self.front
        repaired = complete_shared_bowl(rear,self.head,self.right_tip,self.front,self.head,self.left_tip)
        self.assertIsNotNone(repaired)
        self.assertTrue(supports_spoon_mask(repaired,self.head,self.right_tip))
        self.assertFalse(repaired[40,182])
        self.assertIsNone(complete_shared_bowl(rear,self.head,self.right_tip,self.front,(.65,.05),self.left_tip))

    def test_signed_inference_checks_seeds_and_leaves_separate_instances_alone(self):
        pipe = object.__new__(Pipeline)
        pipe.masker = Mock()
        depth = SimpleNamespace(valid=np.ones(self.shape,bool))
        own, other = (.39,.50), (.68,.50)
        target = Target("cup",own,(.12,.15,.87,.85))
        yy,xx = np.indices(self.shape)
        left = (xx-83)**2+(yy-70)**2<36**2
        right = (xx-145)**2+(yy-70)**2<34**2
        pipe.masker.instance_candidates.return_value = [(left|right,.99),(left,.81)]
        self.assertIsNone(pipe.separate_instance_mask(None,depth,target,left,(own,),(other,)))
        pipe.masker.instance_candidates.assert_not_called()
        chosen=pipe.separate_instance_mask(None,depth,target,left|right,(own,),(other,))
        np.testing.assert_array_equal(chosen,left)


class IndependentDetectorChecks(unittest.TestCase):
    def test_distinct_votes_and_provenance(self):
        from unittest.mock import patch
        from pipeline.instance_detector import _combine, _refine

        top = np.zeros((36,60), bool)
        top[4:12,6:53] = True
        bottom = np.roll(top, 8, axis=0)
        separate = _combine([[("spoon",.93,top),("spoon",.88,bottom)],[("spoon",.89,top),("spoon",.86,bottom)]])
        self.assertEqual(len(separate), 2)
        self.assertTrue(all(p.independent for p in separate))
        self.assertEqual(_combine([[("spoon",.96,top)]]), [])

        merged = top | bottom
        views = [[("spoon",.93,merged),("spoon",.61,top)],[("spoon",.9,merged)]]
        with patch("pipeline.instance_detector._local_parts",return_value=[(top,.9),(bottom,.9)]), \
                patch("pipeline.instance_detector._partition",return_value=(top,bottom)):
            split = _refine(None,_combine(views),views,object())
        self.assertEqual(len(split), 2)
        self.assertTrue(all(not candidate.independent for candidate in split))

    def test_large_image_has_bounded_support_and_cuda_oom_retries_on_cpu(self):
        import torch
        from PIL import Image
        from unittest.mock import patch
        from pipeline import instance_detector

        image = Image.new("RGB",(2300,1700))
        with patch("pathlib.Path.is_file",return_value=True), patch.object(torch.cuda,"is_available",return_value=True), \
                patch.object(torch.cuda,"mem_get_info",return_value=(8*1024**3,8*1024**3)), \
                patch.object(torch.cuda,"get_per_process_memory_fraction",return_value=1.), \
                patch.object(torch.cuda,"memory_allocated",return_value=0), patch.object(torch.cuda,"empty_cache"), \
                patch.object(instance_detector,"_detect", side_effect=[torch.cuda.OutOfMemoryError(),[]]) as invoke:
            self.assertEqual(instance_detector.detect(image),[])
        self.assertEqual([c.args[1] for c in invoke.call_args_list],["cuda","cpu"])
        self.assertEqual(invoke.call_args.args[0].size,(1024,757))
