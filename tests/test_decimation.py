import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from decimation.decimate import (
    DECIMATED_FILENAME,
    META_FILENAME,
    apply_quadric_decimation,
    decimate_run_dir,
)
from decimation.solver import find_optimal_target_perc, solve_target_perc_for_mesh


def _colored_subdivided_box() -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=(1.0, 0.8, 0.6)).subdivide().subdivide()
    mesh.visual.vertex_colors = np.tile(
        np.array([180, 120, 60, 255], dtype=np.uint8), (len(mesh.vertices), 1)
    )
    return mesh


class TestDecimation(unittest.TestCase):
    def test_log_space_binary_search_converges(self):
        # Monotonic error curve: err(p) = 0.001 / p (crosses 0.02 at p = 0.05)
        def eval_fn(p: float):
            return 0.001 / p, int(round(1000 * p))

        res = find_optimal_target_perc(
            eval_fn, p_min=0.005, p_max=0.50, max_error=0.02, max_iters=6
        )
        self.assertEqual(res["status"], "converged")
        self.assertLessEqual(res["achieved_error_m"], 0.02)
        self.assertGreaterEqual(res["target_perc"], 0.05)
        self.assertLess(res["target_perc"], 0.06)
        self.assertLessEqual(len(res["trace"]), 8)

    def test_log_space_binary_search_clamps_min_and_max(self):
        res_min = find_optimal_target_perc(
            lambda p: (0.0001, 10), p_min=0.01, p_max=0.5, max_error=0.002, max_iters=4
        )
        self.assertEqual(res_min["status"], "clamped_min")
        self.assertEqual(res_min["target_perc"], 0.01)

        res_max = find_optimal_target_perc(
            lambda p: (0.1, 100), p_min=0.01, p_max=0.5, max_error=0.002, max_iters=4
        )
        self.assertEqual(res_max["status"], "clamped_max")
        self.assertEqual(res_max["target_perc"], 0.5)

    def test_log_space_binary_search_validates_bounds(self):
        with self.assertRaises(ValueError):
            find_optimal_target_perc(lambda p: (0.0, 1), p_min=0.5, p_max=0.1)
        with self.assertRaises(ValueError):
            find_optimal_target_perc(lambda p: (0.0, 1), max_error=-0.01)
        with self.assertRaises(ValueError):
            find_optimal_target_perc(lambda p: (0.0, 1), max_iters=0)

    def test_apply_quadric_decimation_preserves_colors(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "mesh.ply"
            dst = Path(tmp) / "decimated.ply"
            _colored_subdivided_box().export(str(src))

            stats = apply_quadric_decimation(src, dst, target_perc=0.5)
            self.assertTrue(dst.is_file())
            self.assertLess(stats["decimated_faces"], stats["raw_faces"])
            self.assertTrue(stats["has_vertex_color"])

    def test_solver_for_mesh_standalone(self):
        with tempfile.TemporaryDirectory() as tmp:
            mesh_path = Path(tmp) / "mesh.ply"
            _colored_subdivided_box().export(str(mesh_path))
            res = solve_target_perc_for_mesh(
                mesh_path, p_min=0.1, p_max=0.8, max_error=0.01, max_iters=3, num_points=500
            )
            self.assertIn(res["status"], ("converged", "clamped_min", "clamped_max"))
            self.assertGreater(res["achieved_faces"], 0)
            self.assertGreaterEqual(len(res["trace"]), 1)

    def test_decimate_run_dir_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_dec"
            run_dir.mkdir()
            _colored_subdivided_box().export(str(run_dir / "mesh.ply"))

            res1 = decimate_run_dir(run_dir, target_perc=0.5)
            self.assertEqual(res1["status"], "built")
            self.assertTrue((run_dir / DECIMATED_FILENAME).is_file())
            self.assertTrue((run_dir / META_FILENAME).is_file())

            res2 = decimate_run_dir(run_dir, target_perc=0.5, force=False)
            self.assertEqual(res2["status"], "cached")

            res3 = decimate_run_dir(run_dir, target_perc=0.25, force=True)
            self.assertEqual(res3["status"], "built")
            saved = json.loads((run_dir / META_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(saved["target_perc"], 0.25)


if __name__ == "__main__":
    unittest.main()
