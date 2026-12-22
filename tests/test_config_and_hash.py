import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from omegaconf.errors import ConfigKeyError

from cache.keys import resolve_cache_dirs, stage_cache_key
from pipeline.config import (
    compute_config_hash,
    get_run_output_paths,
    load_config,
    load_yaml_with_base,
)
from pipeline.data import resolve_dataset


class TestConfigAndHash(unittest.TestCase):
    def test_base_defaults_are_minimal(self):
        cfg = load_config()
        for stage in (
            "frag_loop_closure",
            "frag_pose_opt",
            "global_reg",
            "global_pose_opt",
            "refine_reg",
            "refine_pose_opt",
            "slac",
            "color_opt",
        ):
            self.assertFalse(cfg.stages[stage], f"Expected stages.{stage} default False")
        self.assertTrue(cfg.tsdf.use_color)
        self.assertEqual(cfg.tsdf.resolution, 512)
        self.assertEqual(cfg.slac.block_resolution, 16)
        self.assertAlmostEqual(cfg.posegraph.edge_prune_threshold, 0.25)
        self.assertEqual(list(cfg.registration.refine_scale_divisors), [1.0, 2.0, 4.0])
        self.assertEqual(list(cfg.registration.refine_max_iters), [50, 30, 14])
        self.assertEqual(cfg.odometry.orb_nfeatures, 500)

    def test_base_inheritance_and_cli_override(self):
        cfg = load_config(
            config_path="configs/datasets/jack_jack.yaml",
            cli_dotlist=[
                "tsdf.sdf_trunc=0.03",
                "data.max_frames=120",
                "registration.refine_max_iters=[40,20,10]",
            ],
        )
        self.assertEqual(cfg.data.dataset, "jack_jack")
        self.assertAlmostEqual(cfg.odometry.depth_max, 0.85)
        self.assertAlmostEqual(cfg.tsdf.tsdf_cubic_size, 0.75)
        self.assertAlmostEqual(cfg.tsdf.sdf_trunc, 0.03)
        self.assertEqual(cfg.data.max_frames, 120)
        self.assertEqual(list(cfg.registration.refine_max_iters), [40, 20, 10])

    def test_unknown_cli_key_raises(self):
        with self.assertRaises(ConfigKeyError):
            load_config(cli_dotlist=["tsdf.sdf_trun=0.05"])

    def test_cycle_detection_in_base_inheritance(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.yaml"
            b = Path(tmp) / "b.yaml"
            a.write_text("_base_: b.yaml\n", encoding="utf-8")
            b.write_text("_base_: a.yaml\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_yaml_with_base(a)

    def test_pose_opt_expansion_and_hash_equivalence(self):
        cfg_shortcut = load_config(cli_dotlist=["stages.pose_opt=true"])
        cfg_explicit = load_config(
            cli_dotlist=[
                "stages.frag_pose_opt=true",
                "stages.global_pose_opt=true",
                "stages.refine_pose_opt=true",
            ]
        )
        self.assertEqual(compute_config_hash(cfg_shortcut), compute_config_hash(cfg_explicit))

        cfg_override = load_config(
            cli_dotlist=["stages.pose_opt=true", "stages.frag_pose_opt=false"]
        )
        self.assertFalse(cfg_override.stages.frag_pose_opt)
        self.assertTrue(cfg_override.stages.global_pose_opt)
        self.assertTrue(cfg_override.stages.refine_pose_opt)

    def test_runtime_and_paths_excluded_from_hash(self):
        cfg_a = load_config(
            cli_dotlist=[
                "runtime.force=false",
                "runtime.debug_mode=false",
                "runtime.python_multi_threading=false",
                "runtime.device=CPU:0",
                "paths.data_root=/Volumes/koidata/data/redwood",
                "paths.cache_root=/Volumes/koidata/data/redwood/_cache",
            ]
        )
        cfg_b = load_config(
            cli_dotlist=[
                "runtime.force=true",
                "runtime.debug_mode=true",
                "runtime.python_multi_threading=true",
                "runtime.device=CUDA:0",
                "paths.data_root=/home/koi/data",
                "paths.cache_root=/tmp/cache",
            ]
        )
        hash_a, canon_a = compute_config_hash(cfg_a)
        hash_b, canon_b = compute_config_hash(cfg_b)
        self.assertEqual(hash_a, hash_b)
        self.assertEqual(canon_a, canon_b)
        self.assertEqual(len(hash_a), 12)
        self.assertEqual(hashlib.sha256(canon_a.encode("utf-8")).hexdigest()[:12], hash_a)

        paths = get_run_output_paths("bedroom", cfg_a)
        self.assertEqual(os.path.basename(paths["run_dir"]), hash_a)
        self.assertEqual(os.path.basename(paths["mesh_path"]), "mesh.ply")
        self.assertEqual(os.path.basename(paths["traj_path"]), "log.log")
        self.assertEqual(os.path.basename(paths["config_path"]), "config.json")
        self.assertEqual(os.path.basename(paths["config_yaml_path"]), "config.yaml")
        self.assertNotIn("paths:", paths["canonical_yaml"])
        self.assertNotIn("runtime:", paths["canonical_yaml"])

    def test_validation_rejects_bad_values(self):
        bad_lists = [
            ["tsdf.volume_type=octree"],
            ["registration.icp_method=magic"],
            ["registration.global_registration=orb"],
            ["slac.method=elastic"],
            ["data.max_frames=0"],
            ["odometry.n_frames_per_fragment=0"],
            ["odometry.depth_min=4.0", "odometry.depth_max=3.0"],
            ["odometry.depth_min=-0.1"],
            ["registration.voxel_size=-0.01"],
            ["tsdf.sdf_trunc=0"],
            ["slac.fitness_threshold=1.5"],
            ["color_opt.sample_rate=0"],
            ["runtime.device=TPU:0"],
            ["tsdf.resolution=0"],
            ["slac.block_resolution=0"],
            ["posegraph.edge_prune_threshold=1.5"],
            ["registration.ransac_n=2"],
            ["registration.ransac_confidence=0.0"],
            ["registration.overlap_threshold=1.2"],
            ["registration.refine_max_iters=[50,30]"],
            ["registration.refine_scale_divisors=[1.0,0.0,4.0]"],
            ["odometry.orb_nfeatures=4"],
            ["odometry.essential_prob=1.0"],
        ]
        for dotlist in bad_lists:
            with self.subTest(dotlist=dotlist):
                with self.assertRaises(ValueError):
                    load_config(cli_dotlist=dotlist)

    def test_cache_keys_and_paths(self):
        cfg_color = load_config(cli_dotlist=["tsdf.use_color=true"])
        cfg_nocolor = load_config(cli_dotlist=["tsdf.use_color=false"])
        cfg_refine = load_config(cli_dotlist=["stages.refine_pose_opt=true"])

        self.assertNotEqual(
            stage_cache_key("make", cfg_color), stage_cache_key("make", cfg_nocolor)
        )
        self.assertEqual(
            stage_cache_key("make", cfg_color), stage_cache_key("make", cfg_refine)
        )
        self.assertNotEqual(
            stage_cache_key("refine", cfg_color), stage_cache_key("refine", cfg_refine)
        )
        dirs = resolve_cache_dirs("bedroom", cfg_color)
        self.assertTrue(dirs["make"].startswith("/Volumes/koidata/data/redwood/_cache/bedroom/make_"))

    def test_stage_key_isolation_for_new_hyperparams(self):
        base = load_config()
        base_hash = compute_config_hash(base)[0]

        res = load_config(cli_dotlist=["tsdf.resolution=256"])
        for stage in ("make", "register", "refine", "slac"):
            self.assertNotEqual(stage_cache_key(stage, base), stage_cache_key(stage, res))
        self.assertNotEqual(base_hash, compute_config_hash(res)[0])

        ransac = load_config(cli_dotlist=["registration.ransac_n=5"])
        self.assertEqual(stage_cache_key("make", base), stage_cache_key("make", ransac))
        for stage in ("register", "refine", "slac"):
            self.assertNotEqual(stage_cache_key(stage, base), stage_cache_key(stage, ransac))
        self.assertNotEqual(base_hash, compute_config_hash(ransac)[0])

        ref_iters = load_config(cli_dotlist=["registration.refine_max_iters=[40,20,10]"])
        for stage in ("make", "register"):
            self.assertEqual(stage_cache_key(stage, base), stage_cache_key(stage, ref_iters))
        for stage in ("refine", "slac"):
            self.assertNotEqual(stage_cache_key(stage, base), stage_cache_key(stage, ref_iters))
        self.assertNotEqual(base_hash, compute_config_hash(ref_iters)[0])

        slac_blk = load_config(cli_dotlist=["slac.block_resolution=8"])
        for stage in ("make", "register", "refine"):
            self.assertEqual(stage_cache_key(stage, base), stage_cache_key(stage, slac_blk))
        self.assertNotEqual(stage_cache_key("slac", base), stage_cache_key("slac", slac_blk))
        self.assertNotEqual(base_hash, compute_config_hash(slac_blk)[0])

    def test_resolve_missing_custom_dataset_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config(
                cli_dotlist=["data.dataset=nonexistent_scene", f"paths.data_root={tmp}"]
            )
            with self.assertRaises(FileNotFoundError):
                resolve_dataset(cfg, download=False)


if __name__ == "__main__":
    unittest.main()
