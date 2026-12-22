#!/usr/bin/env python3
"""Unified OmegaConf entrypoint for Open3D reconstruction_system experiments."""

import argparse
import datetime
import os
import sys
import time
from typing import Dict

from cache.precompute import precompute_stages
from pipeline import color_map, integrate_scene, slac
from pipeline.config import get_run_output_paths, load_config
from pipeline.data import resolve_dataset


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run Open3D volume integration using OmegaConf dot-list overrides "
            "(e.g. stages.pose_opt=true tsdf.sdf_trunc=0.06)."
        )
    )
    parser.add_argument("--config", type=str, default=None, help="YAML config path.")
    parser.add_argument("--download", action="store_true", help="Download dataset if missing.")
    parser.add_argument("--force", action="store_true", help="Ignore existing stage caches.")
    args, dotlist = parser.parse_known_args()

    if args.force:
        dotlist.append("runtime.force=true")

    cfg = load_config(config_path=args.config, cli_dotlist=dotlist)
    scene_name, path_dataset = resolve_dataset(cfg, download=args.download)

    paths = get_run_output_paths(scene_name, cfg)
    os.makedirs(paths["run_dir"], exist_ok=True)

    print("=" * 68)
    print(f"Scene        : {scene_name} ({path_dataset})")
    print(f"Device       : {cfg.runtime.device}")
    print(f"Config hash  : {paths['config_hash']}")
    print(f"Output dir   : {paths['run_dir']}")
    print(
        f"Stages       : fragLoop={cfg.stages.frag_loop_closure} "
        f"fragOpt={cfg.stages.frag_pose_opt} globalReg={cfg.stages.global_reg} "
        f"globalOpt={cfg.stages.global_pose_opt} refine={cfg.stages.refine_reg} "
        f"refineOpt={cfg.stages.refine_pose_opt} slac={cfg.stages.slac} "
        f"colorOpt={cfg.stages.color_opt} color={cfg.tsdf.use_color}"
    )
    print("=" * 68)

    total_start = time.time()
    cache_result = precompute_stages(cfg, scene_name, path_dataset)
    timings: Dict[str, float] = dict(cache_result["timings_sec"])
    stage_stats: Dict[str, Dict] = dict(cache_result["stats"])
    cache_dirs = cache_result["cache_dirs"]

    if cfg.stages.slac:
        t0 = time.time()
        stage_stats["slac"] = slac.run(
            cfg,
            path_dataset,
            cache_dirs["make"],
            cache_dirs["refine"],
            cache_dirs["slac"],
            paths["mesh_path"],
            paths["traj_path"],
        )
        timings["slac"] = time.time() - t0
    else:
        t0 = time.time()
        stage_stats["integrate_scene"] = integrate_scene.run(
            cfg,
            path_dataset,
            cache_dirs["make"],
            cache_dirs["refine"],
            paths["mesh_path"],
            paths["traj_path"],
        )
        timings["integrate_scene"] = time.time() - t0

    if cfg.stages.color_opt:
        t0 = time.time()
        stage_stats["color_map"] = color_map.run(
            cfg, path_dataset, paths["mesh_path"], paths["traj_path"]
        )
        timings["color_map"] = time.time() - t0

    with open(paths["config_path"], "w", encoding="utf-8") as f:
        f.write(paths["canonical_json"])
    with open(paths["config_yaml_path"], "w", encoding="utf-8") as f:
        f.write(paths["canonical_yaml"])

    timings["total"] = time.time() - total_start
    print("=" * 68)
    print("Run Summary")
    print("=" * 68)
    for k, v in timings.items():
        print(f"  {k:<22}: {datetime.timedelta(seconds=v)} ({v:.2f}s)")
    final_stats = (
        stage_stats.get("color_map")
        or stage_stats.get("slac")
        or stage_stats.get("integrate_scene")
        or {}
    )
    if "num_vertices" in final_stats:
        print(
            f"  {'mesh':<22}: {final_stats['num_vertices']} vertices, "
            f"{final_stats['num_triangles']} triangles"
        )
    print(f"  {'output dir':<22}: {paths['run_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
