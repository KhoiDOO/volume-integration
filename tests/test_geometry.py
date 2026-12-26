import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from metrics.align import ALIGNMENT_FILENAME
from metrics.geometry import (
    MAX_SINKHORN_POINTS,
    chamfer_distance,
    evaluate_run_dir,
    hausdorff_distance,
    main as geometry_main,
    sample_mesh_points,
    sinkhorn_distance,
)


def _box_mesh(translation=None) -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=(1.0, 0.8, 0.6))
    if translation is not None:
        mesh.apply_translation(translation)
    return mesh


def _se3_translation(xyz) -> np.ndarray:
    mat = np.identity(4, dtype=np.float64)
    mat[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return mat


class TestGeometry(unittest.TestCase):
    def test_sample_mesh_points_deterministic_and_validated(self):
        mesh = _box_mesh()
        pts_a = sample_mesh_points(mesh, num_points=500, seed=42)
        pts_b = sample_mesh_points(mesh, num_points=500, seed=42)
        self.assertEqual(pts_a.shape, (500, 3))
        self.assertTrue(np.allclose(pts_a, pts_b))
        with self.assertRaises(ValueError):
            sample_mesh_points(mesh, num_points=0)
        with self.assertRaises(ValueError):
            sample_mesh_points(trimesh.Trimesh(), num_points=10)

    def test_chamfer_and_hausdorff_identical_and_shifted(self):
        ref = _box_mesh()
        shifted = _box_mesh((0.5, 0.0, 0.0))

        self.assertAlmostEqual(chamfer_distance(ref, ref, num_points=2_000, seed=7), 0.0, places=6)
        self.assertAlmostEqual(hausdorff_distance(ref, ref, num_points=2_000, seed=7), 0.0, places=6)
        self.assertGreater(chamfer_distance(shifted, ref, num_points=2_000, seed=7), 0.05)
        self.assertAlmostEqual(hausdorff_distance(shifted, ref, num_points=5_000, seed=7), 0.5, delta=0.05)

    def test_sinkhorn_distance_behavior_and_guard(self):
        ref = _box_mesh()
        shifted = _box_mesh((0.5, 0.0, 0.0))
        d_same = sinkhorn_distance(ref, ref, num_points=128, eps=0.05, seed=3)
        d_shift = sinkhorn_distance(shifted, ref, num_points=128, eps=0.05, seed=3)
        self.assertTrue(np.isfinite(d_same) and np.isfinite(d_shift))
        self.assertGreater(d_shift, d_same)
        with self.assertRaises(ValueError):
            sinkhorn_distance(ref, ref, num_points=MAX_SINKHORN_POINTS + 1)

    def test_evaluate_run_dir_writes_per_alignment_txt_and_caches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_path = root / "ref.ply"
            _box_mesh().export(str(ref_path))

            run_dir = root / "run1"
            run_dir.mkdir()
            # Reconstructed mesh is shifted +0.5 on x; alignment brings it back by -0.5.
            _box_mesh((0.5, 0.0, 0.0)).export(str(run_dir / "mesh.ply"))

            # Missing alignment.json fails unless --align none
            with self.assertRaises(FileNotFoundError):
                evaluate_run_dir(run_dir, ref_path, metrics=("chamfer",), align="all", num_points=1_000)

            rows_none = evaluate_run_dir(run_dir, ref_path, metrics=("chamfer",), align="none", num_points=1_000)
            self.assertEqual(rows_none[0]["align"], "none")
            self.assertTrue((run_dir / "chamfer_none.txt").is_file())
            self.assertGreater(float((run_dir / "chamfer_none.txt").read_text()), 0.05)

            align_payload = {
                "transforms": {
                    "umeyama": {"matrix": _se3_translation((-0.4, 0.0, 0.0)).tolist()},
                    "icp": {"matrix": _se3_translation((-0.5, 0.0, 0.0)).tolist()},
                }
            }
            (run_dir / ALIGNMENT_FILENAME).write_text(json.dumps(align_payload), encoding="utf-8")

            # Chamfer only -> writes chamfer_umeyama.txt & chamfer_icp.txt only
            rows1 = evaluate_run_dir(run_dir, ref_path, metrics=("chamfer",), align="all", num_points=2_000)
            self.assertEqual({r["align"] for r in rows1}, {"umeyama", "icp"})
            self.assertTrue((run_dir / "chamfer_umeyama.txt").is_file())
            self.assertTrue((run_dir / "chamfer_icp.txt").is_file())
            self.assertFalse((run_dir / "hausdorff_umeyama.txt").exists())
            self.assertFalse((run_dir / "sinkhorn_icp.txt").exists())
            self.assertAlmostEqual(float((run_dir / "chamfer_icp.txt").read_text()), 0.0, places=5)
            self.assertGreater(float((run_dir / "chamfer_umeyama.txt").read_text()), 0.01)

            # Adding Hausdorff computes only Hausdorff (status built for new metric), chamfer reused
            rows2 = evaluate_run_dir(run_dir, ref_path, metrics=("chamfer", "hausdorff"), align="all", num_points=2_000)
            self.assertTrue((run_dir / "hausdorff_umeyama.txt").is_file())
            self.assertTrue((run_dir / "hausdorff_icp.txt").is_file())
            self.assertEqual(rows2[0]["status"], "built")

            # Immediate rerun -> cached
            rows3 = evaluate_run_dir(run_dir, ref_path, metrics=("chamfer", "hausdorff"), align="all", num_points=2_000)
            self.assertTrue(all(r["status"] == "cached" for r in rows3))

            # Force rerun -> rebuilt
            rows4 = evaluate_run_dir(
                run_dir, ref_path, metrics=("chamfer",), align="icp", num_points=2_000, force=True
            )
            self.assertEqual(len(rows4), 1)
            self.assertEqual(rows4[0]["status"], "built")

    def test_cli_requires_at_least_one_metric(self):
        with self.assertRaises(SystemExit):
            geometry_main(["--output-dir", "output/lounge", "--ref-mesh", "ref.ply"])


if __name__ == "__main__":
    unittest.main()
