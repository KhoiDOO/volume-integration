import hashlib
import os
import tempfile
import unittest

import cv2
import numpy as np
import open3d as o3d

from cache.precompute import precompute_stages
from cache.store import read_stage_manifest
from pipeline import color_map, integrate_scene, make_fragments, slac
from pipeline.config import get_run_output_paths, load_config
from pipeline.io_utils import get_rgbd_file_lists


def _create_synthetic_scene(root_dir: str, n_frames: int = 5, width: int = 160, height: int = 120):
    color_dir = os.path.join(root_dir, "color")
    depth_dir = os.path.join(root_dir, "depth")
    os.makedirs(color_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)

    rng = np.random.default_rng(42)
    base_color = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    for _ in range(15):
        cx, cy = int(rng.integers(15, width - 15)), int(rng.integers(15, height - 15))
        rad = int(rng.integers(5, 14))
        col = tuple(int(c) for c in rng.integers(0, 255, size=3))
        cv2.circle(base_color, (cx, cy), rad, col, -1)
        cv2.rectangle(base_color, (cx - 4, cy - 4), (cx + 4, cy + 4), (255, 255, 255), 1)

    xs = np.linspace(-0.5, 0.5, width, dtype=np.float32)
    ys = np.linspace(-0.5, 0.5, height, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    base_depth_m = 1.4 + 0.3 * xx + 0.2 * yy

    for i in range(n_frames):
        M = np.float32([[1, 0, i * 2], [0, 1, 0]])
        c_i = cv2.warpAffine(base_color, M, (width, height), borderMode=cv2.BORDER_REFLECT)
        d_i = cv2.warpAffine(base_depth_m, M, (width, height), borderMode=cv2.BORDER_REFLECT)
        d_mm = np.clip(d_i * 1000.0, 100, 3000).astype(np.uint16)
        cv2.imwrite(os.path.join(color_dir, f"{i:05d}.jpg"), c_i)
        cv2.imwrite(os.path.join(depth_dir, f"{i:05d}.png"), d_mm)

    intr_path = os.path.join(root_dir, "intrinsic.json")
    intr = o3d.camera.PinholeCameraIntrinsic(width, height, 150.0, 150.0, width / 2.0, height / 2.0)
    o3d.io.write_pinhole_camera_intrinsic(intr_path, intr)
    return root_dir, intr_path


class TestPipelineAndCache(unittest.TestCase):
    def test_appledouble_ignored_and_mixed_extensions_sorted(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "color"))
            os.makedirs(os.path.join(tmp, "depth"))
            for name in ("00001.jpg", "00002.png", "00010.jpg", "._00001.jpg"):
                open(os.path.join(tmp, "color", name), "wb").close()
            for name in ("00001.png", "00002.png", "00010.png", "._00002.png"):
                open(os.path.join(tmp, "depth", name), "wb").close()
            c_files, d_files = get_rgbd_file_lists(tmp)
            self.assertEqual([os.path.basename(p) for p in c_files], ["00001.jpg", "00002.png", "00010.jpg"])
            self.assertEqual([os.path.basename(p) for p in d_files], ["00001.png", "00002.png", "00010.png"])

    def test_precompute_reuse_and_strict_3file_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene_dir, intr_path = _create_synthetic_scene(os.path.join(tmp, "scene"), n_frames=5)
            cache_root = os.path.join(tmp, "cache")
            out_root = os.path.join(tmp, "output")
            cfg = load_config(
                cli_dotlist=[
                    "data.dataset=",
                    f"data.path_dataset={scene_dir}",
                    f"data.path_intrinsic={intr_path}",
                    f"paths.cache_root={cache_root}",
                    f"paths.output_root={out_root}",
                    "data.max_frames=5",
                    "odometry.n_frames_per_fragment=2",
                    "stages.global_reg=true",
                    "stages.refine_reg=true",
                    "stages.pose_opt=true",
                ]
            )
            res1 = precompute_stages(cfg, "synth", scene_dir)
            self.assertFalse(res1["stats"]["make_fragments"]["cached"])
            self.assertFalse(res1["stats"]["register_fragments"]["cached"])
            self.assertFalse(res1["stats"]["refine_registration"]["cached"])

            res2 = precompute_stages(cfg, "synth", scene_dir)
            self.assertTrue(res2["stats"]["make_fragments"]["cached"])
            self.assertTrue(res2["stats"]["register_fragments"]["cached"])
            self.assertTrue(res2["stats"]["refine_registration"]["cached"])

            paths = get_run_output_paths("synth", cfg)
            os.makedirs(paths["run_dir"], exist_ok=True)
            integrate_scene.run(
                cfg, scene_dir, res2["cache_dirs"]["make"], res2["cache_dirs"]["refine"],
                paths["mesh_path"], paths["traj_path"],
            )
            with open(paths["config_path"], "w", encoding="utf-8") as f:
                f.write(paths["canonical_json"])

            self.assertEqual(sorted(os.listdir(paths["run_dir"])), ["config.json", "log.log", "mesh.ply"])
            with open(paths["config_path"], "rb") as f:
                stored = f.read()
            self.assertEqual(hashlib.sha256(stored).hexdigest()[:12], paths["config_hash"])

    def test_corrupted_cache_triggers_recompute(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene_dir, intr_path = _create_synthetic_scene(os.path.join(tmp, "scene"), n_frames=3)
            make_dir = os.path.join(tmp, "make")
            cfg = load_config(
                cli_dotlist=[
                    "data.dataset=",
                    f"data.path_dataset={scene_dir}",
                    f"data.path_intrinsic={intr_path}",
                    "data.max_frames=3",
                    "odometry.n_frames_per_fragment=3",
                ]
            )
            self.assertFalse(make_fragments.run(cfg, scene_dir, make_dir)["cached"])
            self.assertTrue(make_fragments.run(cfg, scene_dir, make_dir)["cached"])
            open(os.path.join(make_dir, "fragment_000.ply"), "wb").close()
            self.assertFalse(make_fragments.run(cfg, scene_dir, make_dir)["cached"])
            os.remove(os.path.join(make_dir, "manifest.json"))
            self.assertFalse(make_fragments.run(cfg, scene_dir, make_dir)["cached"])

    def test_structural_edge_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene_dir, intr_path = _create_synthetic_scene(os.path.join(tmp, "scene"), n_frames=5)
            cases = [
                ("single_frame", ["data.max_frames=1", "odometry.n_frames_per_fragment=5"]),
                ("trailing_one", ["data.max_frames=5", "odometry.n_frames_per_fragment=4", "stages.global_reg=true", "stages.refine_reg=true"]),
                ("slac_single_frag", ["data.max_frames=5", "odometry.n_frames_per_fragment=5", "stages.slac=true"]),
                ("slac_no_color", ["data.max_frames=5", "odometry.n_frames_per_fragment=2", "stages.global_reg=true", "stages.slac=true", "tsdf.use_color=false"]),
                ("slac_small_tsdf", ["data.max_frames=5", "odometry.n_frames_per_fragment=2", "stages.global_reg=true", "stages.slac=true", "tsdf.tsdf_cubic_size=0.75"]),
                ("color_opt_no_color", ["data.max_frames=5", "odometry.n_frames_per_fragment=5", "stages.color_opt=true", "tsdf.use_color=false"]),
                ("multiprocess_spawn", ["data.max_frames=5", "odometry.n_frames_per_fragment=2", "stages.global_reg=true", "runtime.python_multi_threading=true"]),
            ]
            for label, extra in cases:
                with self.subTest(case=label):
                    cache_root = os.path.join(tmp, f"cache_{label}")
                    out_dir = os.path.join(tmp, f"out_{label}")
                    os.makedirs(out_dir, exist_ok=True)
                    cfg = load_config(
                        cli_dotlist=[
                            "data.dataset=",
                            f"data.path_dataset={scene_dir}",
                            f"data.path_intrinsic={intr_path}",
                            f"paths.cache_root={cache_root}",
                            "runtime.device=CPU:0",
                        ] + extra
                    )
                    res = precompute_stages(cfg, label, scene_dir)
                    self.assertIsNotNone(read_stage_manifest(res["cache_dirs"]["make"]))
                    mesh_p = os.path.join(out_dir, "mesh.ply")
                    traj_p = os.path.join(out_dir, "log.log")
                    if cfg.stages.slac:
                        st = slac.run(
                            cfg, scene_dir, res["cache_dirs"]["make"],
                            res["cache_dirs"]["refine"], res["cache_dirs"]["slac"], mesh_p, traj_p,
                        )
                        if res["stats"]["make_fragments"]["n_fragments"] < 2:
                            self.assertTrue(st["slac_fallback"])
                    else:
                        st = integrate_scene.run(
                            cfg, scene_dir, res["cache_dirs"]["make"],
                            res["cache_dirs"]["refine"], mesh_p, traj_p,
                        )
                    self.assertTrue(os.path.isfile(mesh_p))
                    self.assertEqual(st["num_frames"], cfg.data.max_frames)
                    if cfg.stages.color_opt:
                        self.assertTrue(color_map.run(cfg, scene_dir, mesh_p, traj_p)["skipped"])


if __name__ == "__main__":
    unittest.main()
