#!/usr/bin/env python3
"""Precompute reusable fragment, registration, and SLAC caches."""

import argparse
import datetime
import sys

from cache.precompute import VALID_STAGES, precompute_stages
from pipeline.config import load_config
from pipeline.data import resolve_dataset


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Precompute intermediate caches using OmegaConf dot-list overrides."
    )
    parser.add_argument("--config", type=str, default=None, help="YAML config path.")
    parser.add_argument(
        "--stages",
        type=str,
        default="make,register,refine",
        help=f"Comma-separated stages from {VALID_STAGES} or 'all'.",
    )
    parser.add_argument("--download", action="store_true", help="Download dataset if missing.")
    parser.add_argument("--force", action="store_true", help="Ignore existing caches.")
    args, dotlist = parser.parse_known_args()

    if args.force:
        dotlist.append("runtime.force=true")

    cfg = load_config(config_path=args.config, cli_dotlist=dotlist)
    scene_name, path_dataset = resolve_dataset(cfg, download=args.download)

    if args.stages.strip().lower() == "all":
        stages = VALID_STAGES
    else:
        stages = tuple(s.strip() for s in args.stages.split(",") if s.strip())

    print("=" * 68)
    print(f"Precompute   : {scene_name} ({path_dataset})")
    print(f"Cache root   : {cfg.paths.cache_root}/{scene_name}")
    print(f"Stages       : {', '.join(stages)}")
    print("=" * 68)

    result = precompute_stages(cfg, scene_name, path_dataset, stages=stages)

    print("=" * 68)
    print("Precompute Summary")
    print("=" * 68)
    for name, sec in result["timings_sec"].items():
        cached = result["stats"].get(name, {}).get("cached", False)
        tag = "cached" if cached else "built"
        print(f"  {name:<22}: {datetime.timedelta(seconds=sec)} ({sec:.2f}s) [{tag}]")
    for stage in stages:
        print(f"  dir[{stage:<8}]       : {result['cache_dirs'][stage]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
