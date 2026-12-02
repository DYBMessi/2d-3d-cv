"""Check source-view identity constraints and the assembly of separately fitted utensils."""
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from pipeline.depth import DepthMap, estimate_intrinsics
from pipeline.instance_detector import Detection
from pipeline.scene_instances import associate_tools, selected_tool_outline
from pipeline.scene_plan import SceneObject, ScenePlan
from pipeline.vlm import Target
from pipeline.spoon_asset import fit_spoon_asset
from pipeline.world import Camera, _sibling_points, _fork_outline, _silhouette_mesh
from pipeline.world_occlusion import nest_spoon_pair


def spoon(identifier, tip, front=()):
    return SceneObject(id=identifier, label="spoon", source="observed", bbox_uv=(0.07,.14,.91,.85),
                       point_uv=(.25,.50), handle_uv=tip, in_front_of=list(front))


class InstanceLayoutChecks(unittest.TestCase):
    def test_independent_masks_keep_existing_ids_and_restore_one_missing_tool(self):
        a = spoon("one",(.70,.50)).model_copy(update={"bbox_uv": (.1,.15,.80,.46),
                                                      "point_uv": (.23,.3),"handle_uv": (.74,.3)})
        plan = ScenePlan(scene_type="object",description="utensils",objects=[a],
                         surfaces=[],openings=[],background=[],assumptions=[])
        upper,lower = np.zeros((80,100),bool),np.zeros((80,100),bool)
        upper[20:30,12:76]=True
        lower[33:46,19:81]=True
        candidates=[Detection("spoon",.91,(.12,.25,.76,.375),upper),
                    Detection("spoon",.89,(.19,.4125,.81,.575),lower)]
        revised,masks=associate_tools(plan,candidates,allow_add=True)
        self.assertEqual(len(revised.objects),2)
        self.assertEqual(revised.objects[0].id,"one")
        np.testing.assert_array_equal(masks["one"],upper)
        np.testing.assert_array_equal(masks[revised.objects[1].id],lower)
        self.assertEqual(len(plan.objects),1)
        self.assertEqual(associate_tools(plan,candidates[:1],allow_add=True),(plan,{}))
        query=Target("spoon",(.4,.31),(.1,.2,.8,.38))
        chosen=selected_tool_outline(candidates,query,upper|lower,((.4,.31),),((.4,.5),))
        np.testing.assert_array_equal(chosen,upper)
    def test_shared_bowl_does_not_become_negative_prompt(self):
        first = spoon("left", (.73,.24))
        second = spoon("right", (.82,.66))
        cup = second.model_copy(update={"id": "mug", "label":"mug"})
        positive, negative = _sibling_points(first, [first, second, cup], (144,192))
        self.assertEqual(positive, (first.point_uv, first.handle_uv))
        self.assertEqual(negative, (second.handle_uv,))

    def test_fork_handle_cannot_create_a_second_spoon_with_the_same_bowl(self):
        first=spoon("spoon",(.74,.68))
        fork=first.model_copy(update={"id":"fork","label":"fork","handle_uv":(.62,.78)})
        plan=ScenePlan(scene_type="tabletop",description="one spoon and one fork",
                       objects=[first,fork],surfaces=[],openings=[],background=[],assumptions=[])
        mask=np.ones((40,50),bool)
        detections=[Detection("spoon",.99,first.bbox_uv,mask),Detection("spoon",.96,fork.bbox_uv,mask),
                    Detection("fork",.95,fork.bbox_uv,mask)]
        revised,overrides=associate_tools(plan,detections,allow_add=True)
        self.assertIs(revised,plan)
        self.assertEqual(overrides,{})

    def test_scoop_separation_keeps_both_camera_outlines_and_handle_tips(self):
        h,w = 144,192
        frame = DepthMap(np.full((h,w,3),180,np.uint8),np.ones((h,w)),np.ones((h,w),bool),
                         estimate_intrinsics(w,h,None))
        camera = Camera(frame, Rotation.from_euler("x",-44,degrees=True).as_matrix())
        items = [spoon("left",(.81,.42),front=("right",)), spoon("right",(.82,.63))]
        masks, meshes = [], []
        for item in items:
            mask = np.zeros((h,w),np.uint8)
            head = tuple(np.int32(np.asarray(item.point_uv)*[w,h]))
            tip = tuple(np.int32(np.asarray(item.handle_uv)*[w,h]))
            angle = np.rad2deg(np.arctan2(tip[1]-head[1],tip[0]-head[0]))
            cv2.ellipse(mask,head,(26,15),angle,0,360,1,-1)
            cv2.line(mask,head,tip,1,6)
            masks.append(mask.astype(bool))
            meshes.append(fit_spoon_asset("spoon",camera,masks[-1],-.8).mesh)
        projected = camera.project(meshes[0].vertices)
        vertices = meshes[0].vertices.copy()
        result = nest_spoon_pair(camera,meshes,items,masks)
        self.assertEqual(result["front"], "left")
        self.assertGreaterEqual(result["shared_rays"],12)
        self.assertEqual(result["separated_after"],result["shared_rays"])
        np.testing.assert_allclose(camera.project(meshes[0].vertices),projected,atol=1e-6)
        near_tip = np.linalg.norm((projected-items[0].handle_uv)*[w,h],axis=1)<4
        self.assertTrue(near_tip.any())
        np.testing.assert_allclose(meshes[0].vertices[near_tip],vertices[near_tip],atol=1e-7)
        self.assertTrue(meshes[0].is_watertight)

    def test_fork_routing_requires_the_tool_and_a_slender_mask(self):
        mask = np.zeros((100,80),bool)
        mask[12:89,34:42] = True
        self.assertIsNotNone(_fork_outline("silver fork",mask))
        self.assertIsNone(_fork_outline("fork holder",mask))
        self.assertIsNone(_fork_outline("fork",np.ones((80,80),bool)))

    def test_irregular_spoon_keeps_visible_hole_and_has_recessed_interior(self):
        h,w=80,120
        frame=DepthMap(np.full((h,w,3),127,np.uint8),np.ones((h,w)),np.ones((h,w),bool),
                       estimate_intrinsics(w,h,None))
        camera=Camera(frame,np.eye(3))
        mask=np.zeros((h,w),np.uint8)
        cv2.ellipse(mask,(38,40),(24,17),0,0,360,1,-1)
        cv2.line(mask,(51,40),(105,53),1,5)
        cv2.circle(mask,(32,35),3,0,-1)
        mesh=_silhouette_mesh(camera,mask.astype(bool),utensil_relief=True)
        self.assertTrue(mesh.is_watertight)
        xy=np.rint(camera.project(mesh.vertices)*[w,h]-.5).astype(int)
        self.assertTrue(mask[xy[:,1],xy[:,0]].all())
        self.assertGreater(np.ptp(mesh.vertices[:,2]),.005)
