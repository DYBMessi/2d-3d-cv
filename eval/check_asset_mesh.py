"""Check TripoSR fragment cleanup with known meshes on CPU."""
import unittest

import numpy as np
import trimesh

from pipeline.asset_model import AssetGenerator, _prune_isolated_fragments


def box(extents, position, rgb):
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(position)
    mesh.visual.vertex_colors = np.tile([*rgb, 255], (len(mesh.vertices), 1))
    return mesh


class AssetMeshChecks(unittest.TestCase):
    def test_removes_only_small_isolated_fragments(self):
        main = box([1, 1, 1], [0, 0, 0], [255, 0, 0])
        small_near = box([.015, .015, .015], [.520, 0, 0], [0, 255, 0])
        thin = box([.2, .003, .003], [.9, .3, 0], [0, 0, 255])
        separate_part = box([.12, .12, .12], [.9, -.3, 0], [255, 255, 0])
        isolated = box([.015, .015, .015], [1.1, 0, 0], [255, 255, 255])
        cluster = (
            box([.012, .012, .012], [-.9, 0, 0], [0, 255, 255]),
            box([.012, .012, .012], [-.932, 0, 0], [255, 0, 255]),
        )
        retained = (main, small_near, thin, separate_part, *cluster)
        expected = trimesh.util.concatenate(retained)
        mesh = trimesh.util.concatenate((*retained, isolated))
        self.assertEqual(_prune_isolated_fragments(mesh), 1)
        self.assertEqual(_prune_isolated_fragments(mesh), 0)
        np.testing.assert_array_equal(mesh.vertices, expected.vertices)
        np.testing.assert_array_equal(mesh.faces, expected.faces)
        np.testing.assert_array_equal(mesh.visual.vertex_colors, expected.visual.vertex_colors)

    def test_asset_generator_prunes_before_converting_vertex_colors(self):
        body = trimesh.creation.icosphere(subdivisions=1)
        body.visual.vertex_colors = np.tile([255, 0, 0, 255], (len(body.vertices), 1))
        fragment = box([.015] * 3, [1.4, 0, 0], [0, 0, 255])
        raw = trimesh.util.concatenate((body, fragment))

        class FixtureModel:
            def __call__(self, images, device):
                return None

            def extract_mesh(self, latent, with_color, resolution):
                return [raw]

        generator = AssetGenerator("cpu", 80)
        generator.model = FixtureModel()
        color = np.zeros((8, 8, 3), dtype=np.uint8)
        result = generator.generate(color, np.ones(color.shape[:2], dtype=bool))
        self.assertTrue(result.is_watertight)
        np.testing.assert_array_equal(result.faces, body.faces)
        np.testing.assert_array_equal(result.vertices, body.vertices[:, [1, 2, 0]])
        np.testing.assert_array_equal(result.visual.vertex_attributes["color"], body.visual.vertex_colors)


if __name__ == "__main__":
    unittest.main()
