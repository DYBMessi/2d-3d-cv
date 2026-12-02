"""Geometry checks for whole-fruit fitting independent of the example photographs."""
import unittest

import numpy as np

from pipeline.depth import DepthMap, estimate_intrinsics
from pipeline.fruit_asset import fit_fruit_asset, fruit_kind
from pipeline.world import Camera


def camera(mask, rgb=None):
    h, w = mask.shape
    if rgb is None:
        rgb = np.broadcast_to(np.array([184, 42, 22], dtype=np.uint8), (h, w, 3))
    frame = DepthMap(rgb, np.ones(mask.shape), np.ones_like(mask), estimate_intrinsics(w,h))
    return Camera(frame, np.eye(3))


class FruitChecks(unittest.TestCase):
    def test_whole_fruit_and_related_names(self):
        for label, kind in [('whole red apple','apple'), ('pear on the plate','pear'), ('果盘上的青苹果','apple')]:
            self.assertEqual(fruit_kind(label), kind)
        for label in ('Apple watch', 'bitten apple', 'apple pie', 'pear juice', '半个苹果',
                      '果盘', '苹果旁的马克杯', '鳄梨', '果核', '红苹果手机', '被啃食的苹果'):
            self.assertIsNone(fruit_kind(label), label)
        self.assertIsNone(fruit_kind('apple','halved, pale interior clearly visible'))

    def test_hidden_flank_closed_and_supported(self):
        y,x = np.indices((158, 184))
        mask = ((x-95)/44)**2 + ((y-88)/44)**2 < 1
        mask &= ~((x>121) & (abs(y-89)<12))
        a = fit_fruit_asset('apple', camera(mask), mask, -.24)
        self.assertIsNotNone(a)
        self.assertFalse(a.stem)
        self.assertTrue(a.mesh.is_volume)
        self.assertEqual((a.mesh.body_count,a.mesh.euler_number),(1,2))
        width, _, depth = a.mesh.extents
        self.assertTrue(.8 < depth/width < 1.2)
        self.assertGreater(a.mesh.volume/a.mesh.convex_hull.volume,.94)
        self.assertAlmostEqual(a.mesh.bounds[0,1],-.24,places=6)

    def test_visibly_bitten_fruit_keeps_generic_route_even_when_labeled_apple(self):
        y,x = np.indices((145,145))
        fruit = (x-74)**2+(y-78)**2 < 45**2
        bite = (x-107)**2+(y-63)**2
        mask = fruit & (bite > 19**2)
        rgb = np.zeros((*mask.shape,3),dtype=np.uint8)
        rgb[mask] = (178,42,22)
        rgb[mask & (bite < 30**2)] = (228,202,155)
        self.assertIsNone(fit_fruit_asset('apple', camera(mask,rgb), mask))

    def test_pear_shoulders_follow_the_observed_form_and_orientation(self):
        y,x = np.indices((170,180))
        h = (145-y)/124
        radius = 45*np.sqrt(np.maximum(0,1-(2*h-1)**2))*(1.-.64*h)
        narrow = (abs(x-86)<radius) & (h>0) & (h<1)
        round_pear = ((x-90)/37)**2 + ((y-83)/38)**2 < 1
        for mask in (narrow, np.rot90(narrow), round_pear):
            fruit = fit_fruit_asset('pear',camera(mask),mask)
            self.assertTrue(fruit.mesh.is_volume)
            xy = camera(mask).project(fruit.mesh.vertices)*np.array(mask.shape[::-1])-.5
            u, v = (xy[:,1],xy[:,0]) if mask.shape == (180,170) else xy.T
            f = (v-v.min())/np.ptp(v)
            shoulders = np.ptp(u[(f>.17)&(f<.28)]) / np.ptp(u[(f>.45)&(f<.76)])
            if mask is round_pear:
                self.assertGreater(shoulders,.83)
            else:
                self.assertLess(shoulders,.81)

    def test_visible_stalk_welds_to_pear_and_deep_crop_falls_back(self):
        y,x=np.indices((155,150))
        body=((x-80)/41)**2+((y-98)/48)**2 < 1
        stem=(abs(x-79)<3)&(y>=30)&(y<=53)
        mask=body|stem
        rgb=np.zeros((*mask.shape,3),dtype=np.uint8)
        rgb[body]=[190,175,40]
        rgb[stem]=[132,91,48]
        fruit=fit_fruit_asset('pear',camera(mask,rgb),mask)
        self.assertTrue(fruit.stem)
        self.assertTrue(fruit.mesh.is_volume)
        self.assertEqual(fruit.mesh.euler_number,2)
        self.assertIsNone(fit_fruit_asset('pear',camera(mask[:,85:]),mask[:,85:]))


if __name__ == '__main__':
    unittest.main()
