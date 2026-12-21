import json
import os
from os.path import abspath, basename, dirname, exists, isfile, join, splitext
from typing import Dict, Tuple

import open3d as o3d

from pipeline.utils import get_rgbd_folders

BUILTIN_DATASETS = {
    "bedroom": ("BedroomRGBDImages", o3d.data.BedroomRGBDImages),
    "lounge": ("LoungeRGBDImages", o3d.data.LoungeRGBDImages),
    "jack_jack": ("JackJackL515Bag", o3d.data.JackJackL515Bag),
    "sample_redwood": ("SampleRedwoodRGBDImages", o3d.data.SampleRedwoodRGBDImages),
    "redwood_livingroom1": (
        "RedwoodIndoorLivingRoom1",
        o3d.data.RedwoodIndoorLivingRoom1,
    ),
}


def _extract_bag_frames(rgbd_video_file: str) -> Tuple[str, str, float]:
    frames_folder = join(
        dirname(rgbd_video_file), basename(splitext(rgbd_video_file)[0])
    )
    path_intrinsic = join(frames_folder, "intrinsic.json")
    if not isfile(path_intrinsic):
        rgbd_video = o3d.t.io.RGBDVideoReader.create(rgbd_video_file)
        rgbd_video.save_frames(frames_folder)
    with open(path_intrinsic, "r", encoding="utf-8") as f:
        intr = json.load(f)
    return frames_folder, path_intrinsic, float(intr["depth_scale"])


def _find_existing_builtin(dataset_name: str, data_root: str) -> str:
    folder_name, _ = BUILTIN_DATASETS[dataset_name]
    candidates = [
        join(data_root, "extract", folder_name),
        join(data_root, folder_name),
        join(data_root, dataset_name),
    ]
    for path in candidates:
        if exists(path):
            if dataset_name == "jack_jack":
                bag = join(path, "JackJackL515Bag.bag")
                if isfile(bag):
                    return bag
            else:
                try:
                    get_rgbd_folders(path)
                    return path
                except FileNotFoundError:
                    continue
    return ""


def download_builtin_dataset(dataset_name: str, data_root: str) -> str:
    if dataset_name not in BUILTIN_DATASETS:
        raise ValueError(
            f"Unknown built-in dataset '{dataset_name}'. "
            f"Supported: {list(BUILTIN_DATASETS.keys())}"
        )
    os.makedirs(data_root, exist_ok=True)
    _, cls = BUILTIN_DATASETS[dataset_name]
    ds = cls(data_root=data_root)
    if dataset_name == "jack_jack":
        return ds.path
    return ds.extract_dir


def resolve_dataset(config: Dict, download: bool = False) -> Tuple[str, str]:
    """Return (scene_name, path_dataset) without mutating existing datasets."""
    explicit_path = config.get("path_dataset") or ""
    if explicit_path:
        resolved = abspath(os.path.expanduser(explicit_path))
        if not exists(resolved):
            raise FileNotFoundError(f"Explicit path_dataset not found: {resolved}")
        if isfile(resolved) and resolved.endswith(".bag"):
            frames_dir, intr_path, depth_scale = _extract_bag_frames(resolved)
            config["path_intrinsic"] = intr_path
            config["depth_scale"] = depth_scale
            return basename(frames_dir), frames_dir
        get_rgbd_folders(resolved)
        return basename(resolved), resolved

    dataset_name = str(config["dataset"]).strip()
    data_root = abspath(os.path.expanduser(str(config["data_root"])))

    if dataset_name in BUILTIN_DATASETS:
        existing = _find_existing_builtin(dataset_name, data_root)
        if existing and not download:
            dataset_path = existing
        elif download:
            dataset_path = existing or download_builtin_dataset(dataset_name, data_root)
        else:
            raise FileNotFoundError(
                f"Dataset '{dataset_name}' not found under {data_root}. "
                f"Run 'python download_data.py --dataset {dataset_name} "
                f"--data_root {data_root}' or pass --download."
            )
        if dataset_path.endswith(".bag"):
            frames_dir, intr_path, depth_scale = _extract_bag_frames(dataset_path)
            config["path_intrinsic"] = intr_path
            config["depth_scale"] = depth_scale
            return dataset_name, frames_dir
        get_rgbd_folders(dataset_path)
        return dataset_name, dataset_path

    # Custom scene directory under data_root
    custom_path = join(data_root, dataset_name)
    if not exists(custom_path):
        raise FileNotFoundError(
            f"Custom dataset '{dataset_name}' not found at {custom_path}. "
            f"Expected RGB-D folders ('color/' or 'image/', and 'depth/')."
        )
    get_rgbd_folders(custom_path)
    return dataset_name, custom_path
