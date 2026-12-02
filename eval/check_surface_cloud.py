"""Check surface sampling and GLB-to-PLY alignment with synthetic geometry."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from plyfile import PlyData
import trimesh

from pipeline.surface_cloud import write_surface_cloud
from pipeline.world_assets import paint


def _points(path: Path) -> tuple[np.ndarray, np.ndarray]:
    vertices = PlyData.read(path)["vertex"]
    xyz = np.column_stack([vertices[axis] for axis in ("x", "y", "z")])
    rgb = np.column_stack([vertices[color] for color in ("red", "green", "blue")])
    return xyz, rgb


def _export(scene: trimesh.Scene, path: Path, rotation=None) -> Path:
    scene.metadata["world"] = {"camera": {"rotation": rotation}}
    path.write_bytes(scene.export(file_type="glb"))
    return path


class SurfaceCloudChecks(unittest.TestCase):
    def test_closed_asset_samples_all_sides_and_keeps_transforms(self):
        rotation = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
        transform = np.diag([2.0, 1.5, 1.0, 1.0])
        translation = np.array([3., 2., -6.])
        transform[:3, 3] = translation
        scene = trimesh.Scene()
        box = paint(trimesh.creation.box(extents=(1, 1, 1)), (215, 107, 60))
        scene.add_geometry(box, node_name="object goal", transform=transform)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            glb = _export(scene, root / "box.glb", rotation)
            world, camera, repeat = (root / (name + ".ply") for name in ("world", "camera", "repeat"))
            self.assertEqual(write_surface_cloud(glb, world, max_points=12_000, object_only=True), 12_000)
            write_surface_cloud(glb, repeat, max_points=12_000, object_only=True)
            self.assertEqual(world.read_bytes(), repeat.read_bytes())
            write_surface_cloud(glb, camera, max_points=12_000, object_only=True, camera_aligned=True)
            xyz, rgb = _points(world)
            local_xyz = (xyz - translation) / np.diag(transform)[:3]
            for axis in range(3):
                for side in (-.5, .5):
                    self.assertGreater(np.isclose(local_xyz[:, axis], side).sum(), 500)
            np.testing.assert_allclose(np.abs(local_xyz).max(axis=1), .5)
            np.testing.assert_allclose(rgb[0], [215, 107, 60], atol=3)
            np.testing.assert_array_equal(rgb, np.broadcast_to(rgb[0], rgb.shape))
            aligned, aligned_rgb = _points(camera)
            np.testing.assert_allclose(aligned, xyz @ rotation)
            np.testing.assert_array_equal(aligned_rgb, rgb)

    def test_vertex_colors_are_barycentrically_interpolated_in_linear_rgb(self):
        triangle = trimesh.Trimesh(vertices=[[0, 0, -2], [1, 0, -2], [0, 1, -2]], faces=[[0, 1, 2]])
        paint(triangle, [(0, 0, 0), (255, 0, 0), (0, 255, 0)], vertices=True)
        scene = trimesh.Scene()
        scene.add_geometry(triangle, node_name="object color")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            glb = _export(scene, root / "triangle.glb")
            output = root / "triangle.ply"
            write_surface_cloud(glb, output, max_points=100)
            xyz, rgb = _points(output)
            linear = xyz[:, :2]
            expected = np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - .055)
            np.testing.assert_allclose(rgb[:, :2], np.rint(255 * expected), atol=1)
            np.testing.assert_array_equal(rgb[:, 2], 0)

    def test_scene_budget_preserves_small_objects_and_target_only_ignores_floor(self):
        scene = trimesh.Scene()
        for name, box, translation in (
            ("floor", (100, .1, 100), (0, -4, 0)),
            ("object couch", (2, 1, 1), (0, 0, -5)),
            ("object cup", (.1, .1, .1), (0, 0, -3)),
        ):
            box = trimesh.creation.box(extents=box)
            box.apply_translation(translation)
            scene.add_geometry(box, node_name=name)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            glb = _export(scene, root / "room.glb")
            output = root / "room.ply"
            write_surface_cloud(glb, output, max_points=4000)
            xyz, _ = _points(output)
            self.assertEqual((xyz[:, 1] < -3).sum(), 2000)
            cup = (xyz[:, 2] > -3.06) & (xyz[:, 1] > -1)
            self.assertGreaterEqual(cup.sum(), 100)
            write_surface_cloud(glb, output, max_points=500, object_only=True)
            xyz, _ = _points(output)
            self.assertTrue((xyz[:, 1] > -1).all())
            with self.assertRaisesRegex(ValueError, "原相机"):
                write_surface_cloud(glb, output, max_points=500, camera_aligned=True)

    def test_malformed_or_unlabelled_glb_reports_user_facing_error(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            malformed = root / "malformed.glb"
            malformed.write_bytes(b"glTF" + b"\x00" * 15)
            with self.assertRaisesRegex(ValueError, "无法读取"):
                write_surface_cloud(malformed, root / "unused.ply", max_points=100)
            foreign = root / "foreign.glb"
            foreign.write_bytes(trimesh.creation.box().export(file_type="glb"))
            with self.assertRaisesRegex(ValueError, "本项目"):
                write_surface_cloud(foreign, root / "unused.ply", max_points=100)


if __name__ == "__main__":
    unittest.main()
