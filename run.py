#!/usr/bin/env python3
"""Unified CLI entrypoint for Open3D classic reconstruction_system ablations."""

import argparse
import datetime
import json
import os
import sys
import time
from typing import Dict

from pipeline import (
    color_map,
    integrate_scene,
    make_fragments,
    refine_registration,
    register_fragments,
    slac,
)
from pipeline.config import (
    VALID_ENUMS,
    config_for_json,
    get_output_paths,
    load_config,
    load_defaults,
    stage_cache_key,
)
from pipeline.data import resolve_dataset


def _str_to_bool(value: str) -> bool:
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in ("true", "1", "yes", "y", "on"):
        return True
    if lowered in ("false", "0", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(
        f"Expected boolean value (True/False), got: {value!r}"
    )


def _add_bool_flag(parser: argparse.ArgumentParser, name: str, help_text: str) -> None:
    parser.add_argument(
        f"--{name}",
        type=_str_to_bool,
        nargs="?",
        const=True,
        default=None,
        metavar="True|False",
        help=help_text,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Unified Open3D reconstruction_system volume integration pipeline. "
            "Boolean flags accept explicit True/False (e.g. --pose_opt False) "
            "or bare flag to enable (e.g. --slac)."
        )
    )
    parser.add_argument("--config", type=str, default=None, help="Optional YAML/JSON config file.")

    # Dataset & I/O
    parser.add_argument("--dataset", type=str, default=None, help="bedroom | lounge | jack_jack | custom folder.")
    parser.add_argument("--data_root", type=str, default=None, help="Dataset root (default: /Volumes/koidata/data/redwood).")
    parser.add_argument("--output_root", type=str, default=None, help="Output root (default: ./output).")
    parser.add_argument("--path_dataset", type=str, default=None, help="Explicit scene directory or .bag override.")
    parser.add_argument("--path_intrinsic", type=str, default=None, help="Camera intrinsic JSON path.")
    parser.add_argument("--max_frames", type=int, default=None, help="Optional cap on number of frames.")
    parser.add_argument("--download", action="store_true", help="Download built-in dataset if missing.")

    # Device & Execution
    parser.add_argument("--device", type=str, default=None, help="auto | CPU:0 | CUDA:0.")
    _add_bool_flag(parser, "python_multi_threading", "Enable multiprocessing across fragments/pairs.")
    _add_bool_flag(parser, "debug_mode", "Enable verbose Open3D output and visualization windows.")
    _add_bool_flag(parser, "force", "Ignore stage caches and recompute all stages.")

    # Stage & optimization toggles
    _add_bool_flag(
        parser,
        "pose_opt",
        "Convenience switch: sets frag_pose_opt, global_pose_opt, refine_pose_opt together.",
    )
    _add_bool_flag(parser, "frag_loop_closure", "Enable keyframe loop closures inside make_fragments.")
    _add_bool_flag(parser, "frag_pose_opt", "Enable pose-graph optimization inside each fragment.")
    _add_bool_flag(parser, "global_reg", "Enable global fragment registration (else chain odometry).")
    _add_bool_flag(parser, "global_pose_opt", "Enable global pose-graph optimization.")
    _add_bool_flag(parser, "refine_reg", "Enable multi-scale ICP refinement.")
    _add_bool_flag(parser, "refine_pose_opt", "Enable pose-graph optimization after refinement.")
    _add_bool_flag(parser, "slac", "Run SLAC optimization + integration instead of standard TSDF.")
    _add_bool_flag(parser, "color_opt", "Run post-integration color map optimization.")
    _add_bool_flag(parser, "use_color", "Integrate RGB color into TSDF volume.")

    # Hyperparameters
    parser.add_argument("--n_frames_per_fragment", type=int, default=None)
    parser.add_argument("--n_keyframes_per_n_frame", type=int, default=None)
    parser.add_argument("--depth_min", type=float, default=None)
    parser.add_argument("--depth_max", type=float, default=None)
    parser.add_argument("--depth_scale", type=float, default=None)
    parser.add_argument("--depth_diff_max", type=float, default=None)
    parser.add_argument("--voxel_size", type=float, default=None)
    parser.add_argument("--preference_loop_closure_odometry", type=float, default=None)
    parser.add_argument("--preference_loop_closure_registration", type=float, default=None)
    parser.add_argument("--volume_type", type=str, choices=VALID_ENUMS["volume_type"], default=None)
    parser.add_argument("--tsdf_cubic_size", type=float, default=None)
    parser.add_argument("--sdf_trunc", type=float, default=None)
    parser.add_argument("--icp_method", type=str, choices=VALID_ENUMS["icp_method"], default=None)
    parser.add_argument(
        "--global_registration",
        type=str,
        choices=VALID_ENUMS["global_registration"],
        default=None,
    )

    # SLAC & color-map params
    parser.add_argument("--slac_max_iterations", type=int, default=None)
    parser.add_argument("--slac_block_count", type=int, default=None)
    parser.add_argument("--slac_distance_threshold", type=float, default=None)
    parser.add_argument("--slac_fitness_threshold", type=float, default=None)
    parser.add_argument("--slac_regularizer_weight", type=float, default=None)
    parser.add_argument("--slac_method", type=str, choices=VALID_ENUMS["slac_method"], default=None)
    parser.add_argument("--color_opt_max_iter", type=int, default=None)
    _add_bool_flag(parser, "color_opt_non_rigid", "Use non-rigid optimizer for color_opt.")
    parser.add_argument("--color_opt_sample_rate", type=int, default=None)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    raw_args = vars(args).copy()
    config_path = raw_args.pop("config")
    do_download = raw_args.pop("download")

    defaults = load_defaults()
    config = load_config(config_path=config_path, cli_overrides=raw_args)

    scene_name, path_dataset = resolve_dataset(config, download=do_download)
    config["path_dataset"] = path_dataset

    paths = get_output_paths(scene_name, config, defaults=defaults)
    os.makedirs(paths["scene_dir"], exist_ok=True)
    os.makedirs(paths["cache_root"], exist_ok=True)

    cache_keys = {
        stage: stage_cache_key(stage, config)
        for stage in ("make", "register", "refine", "slac")
    }
    cache_dirs = {
        stage: os.path.join(paths["cache_root"], key)
        for stage, key in cache_keys.items()
    }

    print("=" * 68)
    print(f"Scene        : {scene_name} ({path_dataset})")
    print(f"Device       : {config['device']} (requested: {config['device_requested']})")
    print(f"Output mesh  : {paths['mesh_path']}")
    print(
        f"Toggles      : fragLoop={config['frag_loop_closure']} "
        f"fragOpt={config['frag_pose_opt']} globalReg={config['global_reg']} "
        f"globalOpt={config['global_pose_opt']} refine={config['refine_reg']} "
        f"refineOpt={config['refine_pose_opt']} slac={config['slac']} "
        f"colorOpt={config['color_opt']} color={config['use_color']}"
    )
    print("=" * 68)

    timings: Dict[str, float] = {}
    stage_stats: Dict[str, Dict] = {}
    total_start = time.time()

    t0 = time.time()
    stage_stats["make_fragments"] = make_fragments.run(config, cache_dirs["make"])
    timings["make_fragments"] = time.time() - t0

    t0 = time.time()
    stage_stats["register_fragments"] = register_fragments.run(
        config, cache_dirs["make"], cache_dirs["register"]
    )
    timings["register_fragments"] = time.time() - t0

    t0 = time.time()
    stage_stats["refine_registration"] = refine_registration.run(
        config, cache_dirs["make"], cache_dirs["register"], cache_dirs["refine"]
    )
    timings["refine_registration"] = time.time() - t0

    if config["slac"]:
        t0 = time.time()
        stage_stats["slac"] = slac.run(
            config,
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
            config,
            cache_dirs["make"],
            cache_dirs["refine"],
            paths["mesh_path"],
            paths["traj_path"],
        )
        timings["integrate_scene"] = time.time() - t0

    if config["color_opt"]:
        t0 = time.time()
        stage_stats["color_map"] = color_map.run(
            config, paths["mesh_path"], paths["traj_path"]
        )
        timings["color_map"] = time.time() - t0

    timings["total"] = time.time() - total_start

    metadata = {
        "scene": scene_name,
        "cli_args": sys.argv,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "config": config_for_json(config),
        "cache_keys": cache_keys,
        "outputs": {
            "mesh": paths["mesh_path"],
            "trajectory": paths["traj_path"],
            "metadata": paths["meta_path"],
        },
        "timings_sec": {k: round(v, 3) for k, v in timings.items()},
        "stats": stage_stats,
    }
    with open(paths["meta_path"], "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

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
    print(f"  {'saved mesh':<22}: {paths['mesh_path']}")
    print(f"  {'saved metadata':<22}: {paths['meta_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
