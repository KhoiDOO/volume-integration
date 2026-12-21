#!/usr/bin/env python3
"""Download Open3D built-in Redwood/RGB-D datasets into a chosen data root."""

import argparse
import os
import sys

from pipeline.data import BUILTIN_DATASETS, download_builtin_dataset
from pipeline.utils import get_rgbd_file_lists


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download RGB-D datasets for volume-integration."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="bedroom",
        choices=list(BUILTIN_DATASETS.keys()) + ["all"],
        help="Dataset to download (default: bedroom).",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="/Volumes/koidata/data/redwood",
        help="Root directory for dataset archives and extracted files.",
    )
    args = parser.parse_args()

    data_root = os.path.abspath(os.path.expanduser(args.data_root))
    targets = (
        list(BUILTIN_DATASETS.keys()) if args.dataset == "all" else [args.dataset]
    )

    for name in targets:
        print(f"Downloading '{name}' into {data_root} ...")
        extracted = download_builtin_dataset(name, data_root)
        print(f"  -> {extracted}")
        if os.path.isdir(extracted):
            color_files, depth_files = get_rgbd_file_lists(extracted)
            print(f"  -> Frames: {len(color_files)} color, {len(depth_files)} depth")
    return 0


if __name__ == "__main__":
    sys.exit(main())
