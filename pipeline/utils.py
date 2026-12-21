import json
import os
import re
import shutil
from os import listdir, makedirs
from os.path import exists, isfile, join, splitext
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d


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
    config: Dict,
) -> o3d.geometry.RGBDImage:
    color = o3d.io.read_image(color_file)
    depth = o3d.io.read_image(depth_file)
    return o3d.geometry.RGBDImage.create_from_color_and_depth(
        color,
        depth,
        depth_scale=float(config["depth_scale"]),
        depth_trunc=float(config["depth_max"]),
        convert_rgb_to_intensity=convert_rgb_to_intensity,
    )


def load_intrinsic(config: Dict) -> o3d.camera.PinholeCameraIntrinsic:
    path_intrinsic = config.get("path_intrinsic") or ""
    if path_intrinsic:
        return o3d.io.read_pinhole_camera_intrinsic(path_intrinsic)
    return o3d.camera.PinholeCameraIntrinsic(
        o3d.camera.PinholeCameraIntrinsicParameters.PrimeSenseDefault
    )


def make_clean_folder(path_folder: str) -> None:
    if exists(path_folder):
        shutil.rmtree(path_folder)
    makedirs(path_folder, exist_ok=True)


def is_non_empty_file(path: str) -> bool:
    return exists(path) and isfile(path) and os.path.getsize(path) > 0


def write_stage_manifest(work_dir: str, data: Dict) -> None:
    os.makedirs(work_dir, exist_ok=True)
    final_path = join(work_dir, "manifest.json")
    tmp_path = join(work_dir, ".manifest.json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, final_path)


def read_stage_manifest(work_dir: str) -> Optional[Dict]:
    manifest_path = join(work_dir, "manifest.json")
    if not is_non_empty_file(manifest_path):
        return None
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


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


def run_posegraph_optimization(
    pose_graph: o3d.pipelines.registration.PoseGraph,
    max_correspondence_distance: float,
    preference_loop_closure: float,
    verbose: bool = False,
) -> o3d.pipelines.registration.PoseGraph:
    prev_level = o3d.utility.get_verbosity_level()
    if verbose:
        o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Debug)
    else:
        o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    try:
        method = o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt()
        criteria = (
            o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria()
        )
        option = o3d.pipelines.registration.GlobalOptimizationOption(
            max_correspondence_distance=float(max_correspondence_distance),
            edge_prune_threshold=0.25,
            preference_loop_closure=float(preference_loop_closure),
            reference_node=0,
        )
        o3d.pipelines.registration.global_optimization(
            pose_graph, method, criteria, option
        )
    finally:
        o3d.utility.set_verbosity_level(prev_level)
    return pose_graph


_OPENCV_AVAILABLE: Optional[bool] = None


def initialize_opencv() -> bool:
    global _OPENCV_AVAILABLE
    if _OPENCV_AVAILABLE is not None:
        return _OPENCV_AVAILABLE
    try:
        import cv2  # noqa: F401

        print("OpenCV detected: ORB + 5pt initialization enabled for fragment loop closures.")
        _OPENCV_AVAILABLE = True
    except ImportError:
        print(
            "OpenCV (cv2) not installed: skipping 5pt RANSAC keyframe loop-closure "
            "initialization inside make_fragments."
        )
        _OPENCV_AVAILABLE = False
    return _OPENCV_AVAILABLE


def _to_uint8_image(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    return np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)


def _bilinear_unproject(
    u: float,
    v: float,
    depth: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    depth_max: Optional[float] = None,
) -> Optional[np.ndarray]:
    height, width = depth.shape[:2]
    u0 = int(np.floor(u))
    v0 = int(np.floor(v))
    if u0 < 0 or u0 >= width - 1 or v0 < 0 or v0 >= height - 1:
        return None
    d0 = float(depth[v0, u0])
    d1 = float(depth[v0, u0 + 1])
    d2 = float(depth[v0 + 1, u0])
    d3 = float(depth[v0 + 1, u0 + 1])
    if d0 <= 0.0 or d1 <= 0.0 or d2 <= 0.0 or d3 <= 0.0:
        return None
    up = u - u0
    vp = v - v0
    d = (1.0 - vp) * (d1 * up + d0 * (1.0 - up)) + vp * (
        d3 * up + d2 * (1.0 - up)
    )
    if d <= 0.0 or not np.isfinite(d):
        return None
    if depth_max is not None and d > depth_max:
        return None
    if fx == 0.0 or fy == 0.0:
        return None
    return np.array([(u - cx) / fx * d, (v - cy) / fy * d, d], dtype=np.float64)


def _estimate_rigid_3d(
    xyz_s: np.ndarray, xyz_t: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Kabsch SVD rigid transform R, t such that R @ xyz_s + t ~= xyz_t.

    Inputs have shape (3, N).
    """
    mean_s = np.mean(xyz_s, axis=1, keepdims=True)
    mean_t = np.mean(xyz_t, axis=1, keepdims=True)
    diff_s = xyz_s - mean_s
    diff_t = xyz_t - mean_t
    H = diff_s @ diff_t.T
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt_fix = Vt.copy()
        Vt_fix[-1, :] *= -1.0
        R = Vt_fix.T @ U.T
    t = mean_t - R @ mean_s
    return R, t


def _estimate_3d_transform_ransac(
    pts_xyz_s: np.ndarray,
    pts_xyz_t: np.ndarray,
    max_iter: int = 1000,
    max_distance: float = 0.05,
    n_sample: int = 5,
    seed: int = 0,
) -> Tuple[bool, np.ndarray]:
    n_points = pts_xyz_s.shape[1]
    if n_points < n_sample:
        return False, np.identity(4, dtype=np.float64)

    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(n_points, dtype=bool)
    max_inlier_count = n_sample
    found = False

    for _ in range(max_iter):
        idx = rng.choice(n_points, size=n_sample, replace=False)
        R_approx, t_approx = _estimate_rigid_3d(pts_xyz_s[:, idx], pts_xyz_t[:, idx])
        if np.linalg.det(R_approx) <= 0.0:
            continue
        if not (R_approx[0, 0] > 0.0 and R_approx[1, 1] > 0.0 and R_approx[2, 2] > 0.0):
            continue
        residuals = np.linalg.norm(
            pts_xyz_t - (R_approx @ pts_xyz_s + t_approx), axis=0
        )
        inliers = residuals < max_distance
        n_inlier = int(np.count_nonzero(inliers))
        if n_inlier > max_inlier_count:
            max_inlier_count = n_inlier
            best_inliers = inliers
            found = True

    if not found:
        return False, np.identity(4, dtype=np.float64)

    R_refined, t_refined = _estimate_rigid_3d(
        pts_xyz_s[:, best_inliers], pts_xyz_t[:, best_inliers]
    )
    transform = np.identity(4, dtype=np.float64)
    transform[:3, :3] = R_refined
    transform[:3, 3] = t_refined.reshape(3)
    return True, transform


def pose_estimation_5pt(
    source_rgbd_image: o3d.geometry.RGBDImage,
    target_rgbd_image: o3d.geometry.RGBDImage,
    pinhole_camera_intrinsic: o3d.camera.PinholeCameraIntrinsic,
    depth_max: Optional[float] = None,
    seed: int = 0,
) -> Tuple[bool, np.ndarray]:
    """Metric ORB + 5-point Essential Matrix + 3D-3D Kabsch RANSAC initializer.

    Returns (success, T_src_to_tgt) in metric units when cv2 is installed.
    """
    import cv2

    img_src = _to_uint8_image(np.asarray(source_rgbd_image.color))
    img_tgt = _to_uint8_image(np.asarray(target_rgbd_image.color))
    depth_src = np.asarray(source_rgbd_image.depth, dtype=np.float64)
    depth_tgt = np.asarray(target_rgbd_image.depth, dtype=np.float64)

    try:
        orb = cv2.ORB_create(nfeatures=500)
        kp_src, des_src = orb.detectAndCompute(img_src, None)
        kp_tgt, des_tgt = orb.detectAndCompute(img_tgt, None)
        if des_src is None or des_tgt is None or len(kp_src) < 8 or len(kp_tgt) < 8:
            return False, np.identity(4, dtype=np.float64)

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = sorted(matcher.match(des_src, des_tgt), key=lambda m: m.distance)
        if len(matches) < 8:
            return False, np.identity(4, dtype=np.float64)

        pts_src = np.array(
            [kp_src[m.queryIdx].pt for m in matches], dtype=np.float64
        )
        pts_tgt = np.array(
            [kp_tgt[m.trainIdx].pt for m in matches], dtype=np.float64
        )

        K = np.asarray(pinhole_camera_intrinsic.intrinsic_matrix, dtype=np.float64)
        E, mask = cv2.findEssentialMat(
            pts_src, pts_tgt, K, method=cv2.RANSAC, prob=0.999, threshold=1.0
        )
    except cv2.error:
        return False, np.identity(4, dtype=np.float64)

    if E is None or mask is None:
        return False, np.identity(4, dtype=np.float64)

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    inlier_mask = mask.ravel().astype(bool)

    xyz_s_list: List[np.ndarray] = []
    xyz_t_list: List[np.ndarray] = []
    for i, is_inlier in enumerate(inlier_mask):
        if not is_inlier:
            continue
        p_s = _bilinear_unproject(
            pts_src[i, 0], pts_src[i, 1], depth_src, fx, fy, cx, cy, depth_max
        )
        if p_s is None:
            continue
        p_t = _bilinear_unproject(
            pts_tgt[i, 0], pts_tgt[i, 1], depth_tgt, fx, fy, cx, cy, depth_max
        )
        if p_t is None:
            continue
        xyz_s_list.append(p_s)
        xyz_t_list.append(p_t)

    if len(xyz_s_list) < 5:
        return False, np.identity(4, dtype=np.float64)

    pts_xyz_s = np.stack(xyz_s_list, axis=1)
    pts_xyz_t = np.stack(xyz_t_list, axis=1)
    return _estimate_3d_transform_ransac(pts_xyz_s, pts_xyz_t, seed=seed)
