import os
import tempfile
import unittest

import yaml

from pipeline.config import (
    build_output_stem,
    load_config,
    load_defaults,
    stage_cache_key,
)
from pipeline.data import resolve_dataset


class TestConfigAndNaming(unittest.TestCase):
    def test_defaults_and_pose_opt_convenience_switch(self):
        cfg_on = load_config(cli_overrides={"pose_opt": True})
        self.assertTrue(cfg_on["frag_pose_opt"])
        self.assertTrue(cfg_on["global_pose_opt"])
        self.assertTrue(cfg_on["refine_pose_opt"])

        cfg_off = load_config(cli_overrides={"pose_opt": False})
        self.assertFalse(cfg_off["frag_pose_opt"])
        self.assertFalse(cfg_off["global_pose_opt"])
        self.assertFalse(cfg_off["refine_pose_opt"])

        # Explicit per-stage override wins over pose_opt shortcut
        cfg_mixed = load_config(
            cli_overrides={"pose_opt": False, "frag_pose_opt": True}
        )
        self.assertTrue(cfg_mixed["frag_pose_opt"])
        self.assertFalse(cfg_mixed["global_pose_opt"])
        self.assertFalse(cfg_mixed["refine_pose_opt"])

    def test_yaml_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = os.path.join(tmp, "exp.yaml")
            with open(cfg_file, "w", encoding="utf-8") as f:
                yaml.safe_dump({"pose_opt": False, "sdf_trunc": 0.06}, f)
            cfg = load_config(config_path=cfg_file, cli_overrides={"tsdf_cubic_size": 4.0})
            self.assertFalse(cfg["frag_pose_opt"])
            self.assertFalse(cfg["global_pose_opt"])
            self.assertFalse(cfg["refine_pose_opt"])
            self.assertAlmostEqual(cfg["sdf_trunc"], 0.06)
            self.assertAlmostEqual(cfg["tsdf_cubic_size"], 4.0)

    def test_build_output_stem_distinct_and_non_default_appended(self):
        defaults = load_defaults()
        cfg_on = load_config(cli_overrides={"pose_opt": True})
        cfg_off = load_config(cli_overrides={"pose_opt": False})

        stem_on = build_output_stem(cfg_on, defaults)
        stem_off = build_output_stem(cfg_off, defaults)

        self.assertNotEqual(stem_on, stem_off)
        self.assertTrue(stem_on.startswith("output_"))
        self.assertIn("fragOptTrue", stem_on)
        self.assertIn("globalOptTrue", stem_on)
        self.assertIn("refineOptTrue", stem_on)
        self.assertIn("fragOptFalse", stem_off)
        self.assertIn("globalOptFalse", stem_off)
        self.assertIn("refineOptFalse", stem_off)
        self.assertIn("volScalable", stem_on)
        self.assertIn("colorTrue", stem_on)

        cfg_extra = load_config(
            cli_overrides={
                "pose_opt": True,
                "n_frames_per_fragment": 50,
                "max_frames": 30,
                "icp_method": "point_to_plane",
            }
        )
        stem_extra = build_output_stem(cfg_extra, defaults)
        self.assertNotEqual(stem_on, stem_extra)
        self.assertIn("framesPerFrag50", stem_extra)
        self.assertIn("maxFrames30", stem_extra)
        self.assertIn("icpPointToPlane", stem_extra)

    def test_stage_cache_keys(self):
        base = load_config()
        diff_vol = load_config(cli_overrides={"volume_type": "uniform", "color_opt": True})
        diff_trunc = load_config(cli_overrides={"sdf_trunc": 0.08})
        diff_refine = load_config(cli_overrides={"refine_pose_opt": False})

        # volume_type and color_opt do not affect make/register/refine caches
        for stage in ("make", "register", "refine"):
            self.assertEqual(
                stage_cache_key(stage, base),
                stage_cache_key(stage, diff_vol),
            )

        # sdf_trunc affects fragment integration in make (and downstream)
        self.assertNotEqual(
            stage_cache_key("make", base),
            stage_cache_key("make", diff_trunc),
        )
        self.assertNotEqual(
            stage_cache_key("register", base),
            stage_cache_key("register", diff_trunc),
        )

        # refine_pose_opt only affects refine (and slac), not make or register
        self.assertEqual(
            stage_cache_key("make", base),
            stage_cache_key("make", diff_refine),
        )
        self.assertEqual(
            stage_cache_key("register", base),
            stage_cache_key("register", diff_refine),
        )
        self.assertNotEqual(
            stage_cache_key("refine", base),
            stage_cache_key("refine", diff_refine),
        )

    def test_resolve_dataset_missing_custom_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config(
                cli_overrides={"dataset": "nonexistent_scene", "data_root": tmp}
            )
            with self.assertRaises(FileNotFoundError):
                resolve_dataset(cfg, download=False)


if __name__ == "__main__":
    unittest.main()
