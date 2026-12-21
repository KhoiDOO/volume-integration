import argparse
import json
import os
import tempfile
import unittest

import cv2
import numpy as np
import open3d as o3d
import yaml

from pipeline import (
    color_map,
    integrate_scene,
    make_fragments,
    refine_registration,
    register_fragments,
    slac,
)
from pipeline.config import (
    build_output_stem,
    load_config,
    load_defaults,
    stage_cache_key,
)
from pipeline.utils import (
    get_rgbd_file_lists,
    pose_estimation_5pt,
    read_stage_manifest,
)
from run import _str_to_bool, build_parser


def _create_synthetic_rgbd_scene(root_dir: str, n_frames: int = 5, width: int = 160, height: int = 120):
    """Create a tiny synthetic textured RGB-D scene with valid depth and camera intrinsic."""
    color_dir = os.path.join(root_dir, "color")
    depth_dir = os.path.join(root_dir, "depth")
    os.makedirs(color_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)

    rng = np.random.default_rng(42)
    base_color = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    # Add high-contrast shapes for ORB features
    for k in range(15):
        cx = int(rng.integers(15, width - 15))
        cy = int(rng.integers(15, height - 15))
        rad = int(rng.integers(5, 14))
        col = tuple(int(c) for c in rng.integers(0, 255, size=3))
        cv2.circle(base_color, (cx, cy), rad, col, -1)
        cv2.rectangle(base_color, (cx - 4, cy - 4), (cx + 4, cy + 4), (255, 255, 255), 1)

    # Slanted plane depth between 1.0m and 2.0m (in mm uint16)
    xs = np.linspace(-0.5, 0.5, width, dtype=np.float32)
    ys = np.linspace(-0.5, 0.5, height, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    base_depth_m = 1.4 + 0.3 * xx + 0.2 * yy

    for i in range(n_frames):
        shift = i * 2
        M = np.float32([[1, 0, shift], [0, 1, 0]])
        c_i = cv2.warpAffine(base_color, M, (width, height), borderMode=cv2.BORDER_REFLECT)
        d_i = cv2.warpAffine(base_depth_m, M, (width, height), borderMode=cv2.BORDER_REFLECT)
        d_mm = np.clip(d_i * 1000.0, 100, 3000).astype(np.uint16)
        cv2.imwrite(os.path.join(color_dir, f"{i:05d}.jpg"), c_i)
        cv2.imwrite(os.path.join(depth_dir, f"{i:05d}.png"), d_mm)

    intr_path = os.path.join(root_dir, "intrinsic.json")
    intrinsic = o3d.camera.PinholeCameraIntrinsic(width, height, 150.0, 150.0, width / 2.0, height / 2.0)
    o3d.io.write_pinhole_camera_intrinsic(intr_path, intrinsic)
    return root_dir, intr_path, intrinsic


def _make_textured_rgbd_pair(width: int = 320, height: int = 240):
    """Synthesize an RGB-D pair observing a textured 3D surface under a known metric rigid motion."""
    rng = np.random.default_rng(123)
    img_src = np.zeros((height, width), dtype=np.uint8)
    for _ in range(180):
        x = int(rng.integers(10, width - 10))
        y = int(rng.integers(10, height - 10))
        cv2.circle(img_src, (x, y), int(rng.integers(3, 9)), int(rng.integers(80, 255)), -1)
        cv2.rectangle(img_src, (x - 3, y - 3), (x + 3, y + 3), int(rng.integers(0, 60)), 1)

    fx, fy, cx, cy = 300.0, 300.0, width / 2.0, height / 2.0
    intr = o3d.camera.PinholeCameraIntrinsic(width, height, fx, fy, cx, cy)

    # Non-coplanar 3D surface (gentle wave)
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    z_src = 1.6 + 0.15 * np.sin(u / 45.0) + 0.12 * np.cos(v / 40.0)
    x_src = (u - cx) / fx * z_src
    y_src = (v - cy) / fy * z_src

    # Known small rigid transform T_src_to_tgt (metric translation: 0.18m in X, -0.05m in Y, 0.12m in Z)
    angle = np.deg2rad(6.0)
    R_gt = np.array([
        [np.cos(angle), 0.0, np.sin(angle)],
        [0.0, 1.0, 0.0],
        [-np.sin(angle), 0.0, np.cos(angle)],
    ])
    t_gt = np.array([0.18, -0.05, 0.12])
    T_gt = np.eye(4)
    T_gt[:3, :3] = R_gt
    T_gt[:3, 3] = t_gt

    # Forward splat src -> tgt (using z-buffer)
    pts_src = np.stack([x_src, y_src, z_src], axis=-1).reshape(-1, 3)
    colors_src = img_src.reshape(-1)
    pts_tgt = (R_gt @ pts_src.T).T + t_gt
    z_t = pts_tgt[:, 2]
    u_t = np.rint(pts_tgt[:, 0] * fx / z_t + cx).astype(np.int32)
    v_t = np.rint(pts_tgt[:, 1] * fy / z_t + cy).astype(np.int32)

    valid = (z_t > 0.2) & (u_t >= 0) & (u_t < width) & (v_t >= 0) & (v_t < height)
    img_tgt = np.zeros((height, width), dtype=np.uint8)
    zbuf = np.full((height, width), np.inf, dtype=np.float64)
    for px, py, pz, col in zip(u_t[valid], v_t[valid], z_t[valid], colors_src[valid]):
        if pz < zbuf[py, px]:
            zbuf[py, px] = pz
            img_tgt[py, px] = col
    zbuf[~np.isfinite(zbuf)] = 0.0

    # Fill tiny 1px holes from forward splatting
    kernel = np.ones((3, 3), np.uint8)
    img_tgt = cv2.dilate(img_tgt, kernel, iterations=1)
    zbuf_f = zbuf.astype(np.float32)
    mask_zero = zbuf_f == 0
    zbuf_dil = cv2.dilate(zbuf_f, kernel, iterations=1)
    zbuf_f[mask_zero] = zbuf_dil[mask_zero]

    rgbd_s = o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(img_src),
        o3d.geometry.Image((z_src * 1000.0).astype(np.uint16)),
        depth_scale=1000.0,
        depth_trunc=4.0,
        convert_rgb_to_intensity=True,
    )
    rgbd_t = o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(img_tgt),
        o3d.geometry.Image((zbuf_f * 1000.0).astype(np.uint16)),
        depth_scale=1000.0,
        depth_trunc=4.0,
        convert_rgb_to_intensity=True,
    )
    return rgbd_s, rgbd_t, intr, T_gt


class TestConfigAndCLIEdgeCases(unittest.TestCase):
    def test_bool_parser_variants(self):
        for truthy in ("true", "True", "1", "yes", "Y", "on"):
            self.assertTrue(_str_to_bool(truthy))
        for falsy in ("false", "False", "0", "no", "N", "off"):
            self.assertFalse(_str_to_bool(falsy))
        with self.assertRaises(argparse.ArgumentTypeError):
            _str_to_bool("maybe")

        parser = build_parser()
        args = parser.parse_args(["--pose_opt", "False", "--slac", "--color_opt", "0"])
        self.assertIs(args.pose_opt, False)
        self.assertIs(args.slac, True)
        self.assertIs(args.color_opt, False)

    def test_validation_rejects_bad_params(self):
        bad_cases = [
            {"volume_type": "octree"},
            {"icp_method": "magic"},
            {"global_registration": "orb"},
            {"slac_method": "elastic"},
            {"max_frames": 0},
            {"max_frames": -5},
            {"n_frames_per_fragment": 0},
            {"voxel_size": -0.01},
            {"sdf_trunc": 0.0},
            {"tsdf_cubic_size": -3.0},
            {"depth_min": 4.0, "depth_max": 3.0},
            {"depth_min": -0.1},
            {"depth_diff_max": 0.0},
            {"slac_max_iterations": 0},
            {"slac_fitness_threshold": 1.5},
            {"color_opt_sample_rate": 0},
            {"color_opt_max_iter": -1},
            {"device": "TPU:0"},
        ]
        for overrides in bad_cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    load_config(cli_overrides=overrides)

    def test_int_vs_float_canonicalization(self):
        defaults = load_defaults()
        cfg_int = load_config(cli_overrides={"depth_scale": 1000, "tsdf_cubic_size": 3})
        cfg_flt = load_config(cli_overrides={"depth_scale": 1000.0, "tsdf_cubic_size": 3.0})
        self.assertEqual(build_output_stem(cfg_int, defaults), build_output_stem(cfg_flt, defaults))
        self.assertEqual(stage_cache_key("make", cfg_int), stage_cache_key("make", cfg_flt))
        self.assertNotIn("dscale", build_output_stem(cfg_int, defaults))

    def test_use_color_invalidates_make_cache_key(self):
        cfg_c = load_config(cli_overrides={"use_color": True})
        cfg_nc = load_config(cli_overrides={"use_color": False})
        self.assertNotEqual(stage_cache_key("make", cfg_c), stage_cache_key("make", cfg_nc))
        self.assertNotEqual(stage_cache_key("register", cfg_c), stage_cache_key("register", cfg_nc))

    def test_json_config_override_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cfg.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"pose_opt": False, "sdf_trunc": 0.07, "depth_max": 2.5}, f)
            cfg = load_config(config_path=path, cli_overrides={"depth_max": 4.0})
            self.assertFalse(cfg["frag_pose_opt"])
            self.assertAlmostEqual(cfg["sdf_trunc"], 0.07)
            self.assertAlmostEqual(cfg["depth_max"], 4.0)


class TestOpenCV5PtEdgeCases(unittest.TestCase):
    def test_metric_scale_recovery(self):
        rgbd_s, rgbd_t, intr, T_gt = _make_textured_rgbd_pair()
        ok, T_est = pose_estimation_5pt(rgbd_s, rgbd_t, intr, depth_max=4.0, seed=0)
        self.assertTrue(ok, "Expected metric 5pt+3D RANSAC to succeed on textured pair")
        trans_err = float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]))
        rot_err_cos = np.clip((np.trace(T_est[:3, :3].T @ T_gt[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
        rot_err_deg = float(np.rad2deg(np.arccos(rot_err_cos)))
        self.assertLess(trans_err, 0.06, f"Metric translation error too large: {trans_err:.4f}m")
        self.assertLess(rot_err_deg, 5.0, f"Rotation error too large: {rot_err_deg:.2f} deg")

    def test_blank_and_zero_depth_images(self):
        intr = o3d.camera.PinholeCameraIntrinsic(160, 120, 150.0, 150.0, 80.0, 60.0)
        blank = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.zeros((120, 160), dtype=np.uint8)),
            o3d.geometry.Image(np.zeros((120, 160), dtype=np.uint16)),
            depth_scale=1000.0,
            depth_trunc=3.0,
            convert_rgb_to_intensity=True,
        )
        ok, T = pose_estimation_5pt(blank, blank, intr)
        self.assertFalse(ok)
        np.testing.assert_array_equal(T, np.identity(4))


class TestPipelineEdgeCases(unittest.TestCase):
    def test_appledouble_ignored_and_mixed_extensions_sorted(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "color"))
            os.makedirs(os.path.join(tmp, "depth"))
            for name in ("00001.jpg", "00002.png", "00010.jpg", "._00001.jpg"):
                open(os.path.join(tmp, "color", name), "wb").close()
            for name in ("00001.png", "00002.png", "00010.png", "._00002.png"):
                open(os.path.join(tmp, "depth", name), "wb").close()
            c_files, d_files = get_rgbd_file_lists(tmp)
            self.assertEqual(
                [os.path.basename(p) for p in c_files],
                ["00001.jpg", "00002.png", "00010.jpg"],
            )
            self.assertEqual(
                [os.path.basename(p) for p in d_files],
                ["00001.png", "00002.png", "00010.png"],
            )

    def test_synthetic_structural_edge_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene_dir, intr_path, _ = _create_synthetic_rgbd_scene(
                os.path.join(tmp, "scene"), n_frames=5
            )
            out_dir = os.path.join(tmp, "out")

            cases = [
                ("single_frame", {"max_frames": 1, "n_frames_per_fragment": 5}),
                ("single_frag", {"max_frames": 5, "n_frames_per_fragment": 5}),
                ("trailing_one", {"max_frames": 5, "n_frames_per_fragment": 4}),
                ("three_frags_221", {"max_frames": 5, "n_frames_per_fragment": 2}),
                ("slac_single_frag", {"max_frames": 5, "n_frames_per_fragment": 5, "slac": True}),
                (
                    "slac_no_color",
                    {"max_frames": 5, "n_frames_per_fragment": 2, "slac": True, "use_color": False},
                ),
                (
                    "slac_small_tsdf_cubic",
                    {"max_frames": 5, "n_frames_per_fragment": 2, "slac": True, "tsdf_cubic_size": 0.75},
                ),
                (
                    "color_opt_no_color",
                    {"max_frames": 5, "n_frames_per_fragment": 5, "color_opt": True, "use_color": False},
                ),
                (
                    "multiprocess_spawn",
                    {"max_frames": 5, "n_frames_per_fragment": 2, "python_multi_threading": True},
                ),
            ]
            for label, overrides in cases:
                with self.subTest(case=label):
                    base_overrides = {
                        "path_dataset": scene_dir,
                        "path_intrinsic": intr_path,
                        "output_root": out_dir,
                        "device": "CPU:0",
                    }
                    base_overrides.update(overrides)
                    cfg = load_config(cli_overrides=base_overrides)
                    work = os.path.join(out_dir, label)
                    make_dir = os.path.join(work, "make")
                    reg_dir = os.path.join(work, "reg")
                    ref_dir = os.path.join(work, "ref")
                    slac_dir = os.path.join(work, "slac")
                    mesh_path = os.path.join(work, "mesh.ply")
                    traj_path = os.path.join(work, "traj.log")

                    st_make = make_fragments.run(cfg, make_dir)
                    self.assertIsNotNone(read_stage_manifest(make_dir))
                    st_reg = register_fragments.run(cfg, make_dir, reg_dir)
                    self.assertEqual(st_reg["n_fragments"], st_make["n_fragments"])
                    st_ref = refine_registration.run(cfg, make_dir, reg_dir, ref_dir)
                    self.assertEqual(st_ref["n_fragments"], st_make["n_fragments"])

                    if cfg["slac"]:
                        st_int = slac.run(cfg, make_dir, ref_dir, slac_dir, mesh_path, traj_path)
                        if st_make["n_fragments"] < 2:
                            self.assertTrue(st_int["slac_fallback"])
                    else:
                        st_int = integrate_scene.run(cfg, make_dir, ref_dir, mesh_path, traj_path)
                    self.assertTrue(os.path.isfile(mesh_path))
                    self.assertEqual(st_int["num_frames"], cfg["max_frames"])

                    if cfg["color_opt"]:
                        st_cm = color_map.run(cfg, mesh_path, traj_path)
                        if not cfg["use_color"]:
                            self.assertTrue(st_cm["skipped"])

    def test_corrupted_cache_triggers_recompute(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene_dir, intr_path, _ = _create_synthetic_rgbd_scene(
                os.path.join(tmp, "scene"), n_frames=3
            )
            make_dir = os.path.join(tmp, "make")
            cfg = load_config(
                cli_overrides={
                    "path_dataset": scene_dir,
                    "path_intrinsic": intr_path,
                    "max_frames": 3,
                    "n_frames_per_fragment": 3,
                }
            )
            st1 = make_fragments.run(cfg, make_dir)
            self.assertFalse(st1["cached"])
            st2 = make_fragments.run(cfg, make_dir)
            self.assertTrue(st2["cached"])

            # Corrupt fragment ply to 0 bytes -> must recompute
            with open(os.path.join(make_dir, "fragment_000.ply"), "wb") as f:
                pass
            st3 = make_fragments.run(cfg, make_dir)
            self.assertFalse(st3["cached"])

            # Delete manifest.json -> must recompute
            os.remove(os.path.join(make_dir, "manifest.json"))
            st4 = make_fragments.run(cfg, make_dir)
            self.assertFalse(st4["cached"])


if __name__ == "__main__":
    unittest.main()
