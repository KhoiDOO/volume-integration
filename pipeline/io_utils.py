import os
import re
from os import listdir
from os.path import exists, isfile, join, splitext
from typing import List, Optional, Tuple

import numpy as np
import open3d as o3d
from omegaconf import DictConfig


def limit_open3d_threads(num_threads: int = 1) -> None:
    """Restrict Open3D CPU threads inside multiprocessing workers."""
    n = str(max(1, int(num_threads)))
    os.environ["OMP_NUM_THREADS"] = n
    os.environ["OPENBLAS_NUM_THREADS"] = n
    os.environ["MKL_NUM_THREADS"] = n
    if hasattr(o3d.utility, "set_max_threads"):
        o3d.utility.set_max_threads(int(n))


def sorted_alphanum(file_list_ordered: List[str]) -> List[str]:
    def convert(text: str):
        return int(text) if text.isdigit() else text

    def alphanum_key(key: str):
        return [convert(c) for c in re.split("([0-9]+)", key)]

    return sorted(file_list_ordered, key=alphanum_key)


def get_file_list(path: str, extension: Optional[str] = None) -> List[str]:
    if not exists(path):
        return []
    if extension is None:
        file_list = [
            join(path, f)
            for f in listdir(path)
            if isfile(join(path, f)) and not f.startswith("._")
        ]
    else:
        file_list = [
            join(path, f)
            for f in listdir(path)
            if isfile(join(path, f))
            and not f.startswith("._")
            and splitext(f)[1].lower() == extension.lower()
        ]
    return sorted_alphanum(file_list)


def get_rgbd_folders(path_dataset: str) -> Tuple[str, str]:
    path_color = None
    for candidate in ("image", "rgb", "color"):
        p = join(path_dataset, candidate)
        if exists(p):
            path_color = p
            break
    if path_color is None:
        raise FileNotFoundError(
            f"None of ['image', 'rgb', 'color'] found in {path_dataset}"
        )
    path_depth = join(path_dataset, "depth")
    if not exists(path_depth):
        raise FileNotFoundError(f"Depth folder not found: {path_depth}")
    return path_color, path_depth


def get_rgbd_file_lists(
    path_dataset: str, max_frames: Optional[int] = None
) -> Tuple[List[str], List[str]]:
    path_color, path_depth = get_rgbd_folders(path_dataset)
    color_files = sorted_alphanum(
        get_file_list(path_color, ".jpg") + get_file_list(path_color, ".png")
    )
    depth_files = get_file_list(path_depth, ".png")
    if len(color_files) == 0 or len(depth_files) == 0:
        raise FileNotFoundError(
            f"No RGB-D frames found in {path_dataset} "
            f"(color={len(color_files)}, depth={len(depth_files)})"
        )
    if len(color_files) != len(depth_files):
        raise ValueError(
            f"Color/depth count mismatch in {path_dataset}: "
            f"{len(color_files)} color vs {len(depth_files)} depth"
        )
    if max_frames is not None:
        color_files = color_files[: int(max_frames)]
        depth_files = depth_files[: int(max_frames)]
    return color_files, depth_files


def read_rgbd_image(
    color_file: str,
    depth_file: str,
    convert_rgb_to_intensity: bool,
    cfg: DictConfig,
) -> o3d.geometry.RGBDImage:
    color = o3d.io.read_image(color_file)
    depth = o3d.io.read_image(depth_file)
    return o3d.geometry.RGBDImage.create_from_color_and_depth(
        color,
        depth,
        depth_scale=float(cfg.odometry.depth_scale),
        depth_trunc=float(cfg.odometry.depth_max),
        convert_rgb_to_intensity=convert_rgb_to_intensity,
    )


def load_intrinsic(cfg: DictConfig) -> o3d.camera.PinholeCameraIntrinsic:
    path_intrinsic = str(cfg.data.path_intrinsic or "")
    if path_intrinsic:
        return o3d.io.read_pinhole_camera_intrinsic(path_intrinsic)
    return o3d.camera.PinholeCameraIntrinsic(
        o3d.camera.PinholeCameraIntrinsicParameters.PrimeSenseDefault
    )


def write_poses_to_log(filename: str, poses: List[np.ndarray]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
    with open(filename, "w", encoding="utf-8") as f:
        for i, pose in enumerate(poses):
            f.write(f"{i} {i} {i + 1}\n")
            for row in range(4):
                f.write(
                    f"{pose[row, 0]:.8f} {pose[row, 1]:.8f} "
                    f"{pose[row, 2]:.8f} {pose[row, 3]:.8f}\n"
                )


class CameraPose:
    def __init__(self, meta: List[int], mat: np.ndarray):
        self.metadata = meta
        self.pose = mat


def read_trajectory(filename: str) -> List[CameraPose]:
    traj: List[CameraPose] = []
    with open(filename, "r", encoding="utf-8") as f:
        metastr = f.readline()
        while metastr:
            metadata = list(map(int, metastr.split()))
            mat = np.zeros((4, 4), dtype=np.float64)
            for i in range(4):
                mat[i, :] = np.fromstring(f.readline(), dtype=float, sep=" \t")
            traj.append(CameraPose(metadata, mat))
            metastr = f.readline()
    return traj
