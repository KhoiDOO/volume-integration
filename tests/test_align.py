import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import open3d as o3d
from omegaconf import OmegaConf

from metrics.align import (
    ALIGNMENT_FILENAME,
    align_run_dir,
    compute_umeyama_se3,
    discover_run_dirs,
)
from pipeline.io_utils import write_poses_to_log


def _make_box_mesh(transform: np.ndarray = None) -> o3d.geometry.TriangleMesh:
    mesh = o3d.geometry.TriangleMesh.create_box(width=1.0, height=0.8, depth=0.6)
    mesh.compute_vertex_normals()
    if transform is not None:
        mesh.transform(transform)
    return mesh


def _make_se3(angles_rad, translation) -> np.ndarray:
    rx, ry, rz = angles_rad
    rot = o3d.geometry.get_rotation_matrix_from_xyz((rx, ry, rz))
    mat = np.identity(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = np.asarray(translation, dtype=np.float64)
    return mat


def _write_sample_run(run_dir: Path, pred_mesh, pred_poses, write_config: bool = True) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(run_dir / "mesh.ply"), pred_mesh)
    write_poses_to_log(str(run_dir / "log.log"), pred_poses)
    if write_config:
        cfg = {
            "data": {"dataset": "synth", "max_frames": len(pred_poses)},
            "stages": {"global_reg": True, "global_pose_opt": False},
            "tsdf": {
                "volume_type": "scalable",
                "tsdf_cubic_size": 3.0,
                "sdf_trunc": 0.04,
                "resolution": 512,
            },
        }
        (run_dir / "config.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create(cfg)), encoding="utf-8")


class TestAlign(unittest.TestCase):
    def test_umeyama_recovers_exact_se3(self):
        rng = np.random.default_rng(7)
        est = rng.normal(size=(25, 3))
        true_t = _make_se3((0.2, -0.35, 0.5), (1.5, -0.8, 2.2))
        ref = est @ true_t[:3, :3].T + true_t[:3, 3]

        mat, stats = compute_umeyama_se3(est, ref)
        self.assertTrue(np.allclose(mat, true_t, atol=1e-6))
        self.assertAlmostEqual(float(np.linalg.det(mat[:3, :3])), 1.0, places=6)
        self.assertLess(stats["ate_rmse_m"], 1e-6)
        self.assertEqual(stats["n_poses"], 25)

    def test_umeyama_handles_reflection_guard(self):
        est = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, 0.0, 0.1],
            ],
            dtype=np.float64,
        )
        # Mirror across z-axis so unconstrained orthogonal fit would have det=-1.
        ref = est.copy()
        ref[:, 2] *= -1.0
        mat, _ = compute_umeyama_se3(est, ref)
        self.assertAlmostEqual(float(np.linalg.det(mat[:3, :3])), 1.0, places=6)

    def test_umeyama_slices_shorter_predicted_traj(self):
        rng = np.random.default_rng(11)
        est_full = rng.normal(size=(30, 3))
        true_t = _make_se3((0.1, 0.2, -0.1), (0.5, 1.0, -0.2))
        ref_full = est_full @ true_t[:3, :3].T + true_t[:3, 3]

        mat, stats = compute_umeyama_se3(est_full[:12], ref_full)
        self.assertEqual(stats["n_poses"], 12)
        self.assertTrue(np.allclose(mat, true_t, atol=1e-6))

    def test_umeyama_rejects_too_few_poses(self):
        with self.assertRaises(ValueError):
            compute_umeyama_se3(np.zeros((2, 3)), np.zeros((2, 3)))

    def test_discover_run_dirs_single_and_scene(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "lounge"
            run_a = scene / "aaaa"
            run_b = scene / "bbbb"
            run_a.mkdir(parents=True)
            run_b.mkdir(parents=True)
            o3d.io.write_triangle_mesh(str(run_a / "mesh.ply"), _make_box_mesh())
            o3d.io.write_triangle_mesh(str(run_b / "mesh.ply"), _make_box_mesh())
            (scene / "ignored_dir").mkdir()

            self.assertEqual(discover_run_dirs(run_a), [run_a.resolve()])
            self.assertEqual(discover_run_dirs(scene), [run_a.resolve(), run_b.resolve()])

    def test_align_run_dir_parses_config_yaml_and_incremental_icp_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gt_to_pred = _make_se3((0.05, -0.08, 0.12), (0.4, -0.2, 0.3))
            pred_to_gt = np.linalg.inv(gt_to_pred)

            ref_mesh_path = root / "ref.ply"
            o3d.io.write_triangle_mesh(str(ref_mesh_path), _make_box_mesh())

            rng = np.random.default_rng(3)
            gt_poses = [_make_se3(rng.uniform(-0.1, 0.1, 3), rng.uniform(-1, 1, 3)) for _ in range(10)]
            pred_poses = [gt_to_pred @ p for p in gt_poses]
            ref_traj_path = root / "ref.log"
            write_poses_to_log(str(ref_traj_path), gt_poses)

            run_dir = root / "abc123"
            _write_sample_run(run_dir, _make_box_mesh(gt_to_pred), pred_poses, write_config=True)

            # First pass: Umeyama only
            res1 = align_run_dir(run_dir, ref_mesh_path, ref_traj_path, use_icp=False)
            self.assertFalse(res1["cached"])
            self.assertIn("umeyama", res1["transforms"])
            self.assertNotIn("icp", res1["transforms"])
            self.assertEqual(res1["config"]["dataset"], "synth")
            self.assertEqual(res1["config"]["stages_enabled"], ["global_reg"])
            self.assertTrue(np.allclose(res1["transforms"]["umeyama"]["matrix"], pred_to_gt, atol=1e-5))

            # Second pass: same args -> cached
            res2 = align_run_dir(run_dir, ref_mesh_path, ref_traj_path, use_icp=False)
            self.assertTrue(res2["cached"])

            # Third pass: add --icp -> incrementally adds transforms.icp
            res3 = align_run_dir(
                run_dir, ref_mesh_path, ref_traj_path, use_icp=True, voxel_size=0.05, icp_dist=0.1
            )
            self.assertFalse(res3["cached"])
            self.assertIn("umeyama", res3["transforms"])
            self.assertIn("icp", res3["transforms"])
            self.assertEqual(res3["transforms"]["icp"]["init_from"], "umeyama")
            self.assertGreater(res3["transforms"]["icp"]["fitness"], 0.9)

            saved = json.loads((run_dir / ALIGNMENT_FILENAME).read_text(encoding="utf-8"))
            self.assertIn("icp", saved["transforms"])

    def test_align_run_dir_without_ref_traj_and_without_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_mesh_path = root / "ref.ply"
            o3d.io.write_triangle_mesh(str(ref_mesh_path), _make_box_mesh())
            run_dir = root / "no_traj"
            _write_sample_run(run_dir, _make_box_mesh(), [_make_se3((0, 0, 0), (0, 0, 0))], write_config=False)

            with self.assertRaises(ValueError):
                align_run_dir(run_dir, ref_mesh_path, ref_traj_path=None, use_icp=False)

            res = align_run_dir(
                run_dir, ref_mesh_path, ref_traj_path=None, use_icp=True, voxel_size=0.05, icp_dist=0.1
            )
            self.assertIsNone(res["config"])
            self.assertNotIn("umeyama", res["transforms"])
            self.assertEqual(res["transforms"]["icp"]["init_from"], "identity")

    def test_align_run_dir_export_mesh(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_mesh_path = root / "ref.ply"
            o3d.io.write_triangle_mesh(str(ref_mesh_path), _make_box_mesh())
            run_dir = root / "exp"
            _write_sample_run(run_dir, _make_box_mesh(), [_make_se3((0, 0, 0), (0, 0, 0))], write_config=False)

            align_run_dir(
                run_dir, ref_mesh_path, ref_traj_path=None, use_icp=True,
                voxel_size=0.05, icp_dist=0.1, export_mesh=False,
            )
            self.assertFalse((run_dir / "aligned_icp.ply").exists())

            align_run_dir(
                run_dir, ref_mesh_path, ref_traj_path=None, use_icp=True,
                voxel_size=0.05, icp_dist=0.1, export_mesh=True,
            )
            self.assertTrue((run_dir / "aligned_icp.ply").is_file())


if __name__ == "__main__":
    unittest.main()
