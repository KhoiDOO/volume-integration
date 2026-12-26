import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import open3d as o3d
import open3d.core as o3c
from PIL import Image

from metrics.align import ALIGNMENT_FILENAME
from metrics.render import (
    RENDERS_DIRNAME,
    build_raycasting_scene,
    load_icp_transform,
    render_run_dir,
    render_view,
)
from pipeline.io_utils import write_poses_to_log


def _colored_box(rgb=(0.2, 0.6, 0.8)) -> o3d.geometry.TriangleMesh:
    mesh = o3d.geometry.TriangleMesh.create_box(width=1.0, height=1.0, depth=1.0)
    mesh.translate((-0.5, -0.5, 2.0))
    mesh.paint_uniform_color(rgb)
    return mesh


class TestRender(unittest.TestCase):
    def test_load_icp_transform_strict_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                load_icp_transform(run_dir)

            (run_dir / ALIGNMENT_FILENAME).write_text(
                json.dumps({"transforms": {"umeyama": {"matrix": np.eye(4).tolist()}}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_icp_transform(run_dir)

            mat = np.eye(4)
            mat[0, 3] = 0.25
            (run_dir / ALIGNMENT_FILENAME).write_text(
                json.dumps({"transforms": {"icp": {"matrix": mat.tolist()}}}),
                encoding="utf-8",
            )
            loaded = load_icp_transform(run_dir)
            self.assertTrue(np.allclose(loaded, mat))

    def test_render_view_exact_unlit_color_and_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            mesh_path = Path(tmp) / "mesh.ply"
            o3d.io.write_triangle_mesh(str(mesh_path), _colored_box((0.2, 0.6, 0.8)))
            scene, tris, colors = build_raycasting_scene(mesh_path, np.eye(4))
            intr_t = o3c.Tensor(
                [[525.0, 0.0, 319.5], [0.0, 525.0, 239.5], [0.0, 0.0, 1.0]], dtype=o3c.float64
            )
            rgb, mask, depth = render_view(scene, tris, colors, intr_t, np.eye(4), 640, 480, bg_color=(10, 20, 30))
            self.assertEqual(rgb.shape, (480, 640, 3))
            self.assertEqual(rgb.dtype, np.uint8)
            self.assertEqual(mask.shape, (480, 640))
            self.assertGreater(int(np.sum(mask > 0)), 1000)
            # Center pixel hits front face at z = 2.0 with exact unlit color (51, 153, 204).
            self.assertEqual(tuple(int(x) for x in rgb[240, 320]), (51, 153, 204))
            self.assertAlmostEqual(float(depth[240, 320]), 2.0, delta=0.01)
            # Corner pixel misses box -> exact background color.
            self.assertEqual(tuple(int(x) for x in rgb[0, 0]), (10, 20, 30))
            self.assertEqual(int(mask[0, 0]), 0)

    def test_render_run_dir_stride_cache_and_depth(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run1"
            run_dir.mkdir()
            o3d.io.write_triangle_mesh(str(run_dir / "mesh.ply"), _colored_box())
            (run_dir / ALIGNMENT_FILENAME).write_text(
                json.dumps({"transforms": {"icp": {"matrix": np.eye(4).tolist()}}}),
                encoding="utf-8",
            )
            ref_traj = root / "ref.log"
            write_poses_to_log(str(ref_traj), [np.eye(4) for _ in range(10)])

            res1 = render_run_dir(run_dir, ref_traj, stride=4, width=640, height=480, save_depth=True)
            self.assertEqual(res1["status"], "built")
            self.assertEqual(res1["frame_indices"], [0, 4, 8])
            renders_dir = run_dir / RENDERS_DIRNAME
            for idx in (0, 4, 8):
                self.assertTrue((renders_dir / "color" / f"{idx:05d}.png").is_file())
                self.assertTrue((renders_dir / "mask" / f"{idx:05d}.png").is_file())
                dp = renders_dir / "depth" / f"{idx:05d}.png"
                self.assertTrue(dp.is_file())
                d_arr = np.asarray(Image.open(dp))
                self.assertEqual(d_arr.dtype, np.uint16)
                self.assertAlmostEqual(float(d_arr[240, 320]), 2000.0, delta=20.0)

            res2 = render_run_dir(run_dir, ref_traj, stride=4, width=640, height=480, save_depth=True)
            self.assertEqual(res2["status"], "cached")

            res3 = render_run_dir(
                run_dir, ref_traj, stride=4, width=640, height=480, save_depth=True, force=True
            )
            self.assertEqual(res3["status"], "built")


if __name__ == "__main__":
    unittest.main()
