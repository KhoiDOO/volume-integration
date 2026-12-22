from typing import List, Optional, Tuple

import numpy as np
import open3d as o3d

_OPENCV_AVAILABLE: Optional[bool] = None


def initialize_opencv() -> bool:
    """Check whether cv2 is available for ORB + 5-pt loop-closure initialization."""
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
    """Kabsch SVD rigid transform R, t such that R @ xyz_s + t ~= xyz_t."""
    mean_s = np.mean(xyz_s, axis=1, keepdims=True)
    mean_t = np.mean(xyz_t, axis=1, keepdims=True)
    H = (xyz_s - mean_s) @ (xyz_t - mean_t).T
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
    nfeatures: int = 500,
    essential_prob: float = 0.999,
    essential_threshold: float = 1.0,
    ransac_max_iter: int = 1000,
    ransac_max_distance: float = 0.05,
    ransac_n_sample: int = 5,
    seed: int = 0,
) -> Tuple[bool, np.ndarray]:
    """Metric ORB + 5-pt Essential Matrix + 3D-3D Kabsch RANSAC initializer."""
    import cv2

    img_src = _to_uint8_image(np.asarray(source_rgbd_image.color))
    img_tgt = _to_uint8_image(np.asarray(target_rgbd_image.color))
    depth_src = np.asarray(source_rgbd_image.depth, dtype=np.float64)
    depth_tgt = np.asarray(target_rgbd_image.depth, dtype=np.float64)

    try:
        orb = cv2.ORB_create(nfeatures=int(nfeatures))
        kp_src, des_src = orb.detectAndCompute(img_src, None)
        kp_tgt, des_tgt = orb.detectAndCompute(img_tgt, None)
        if des_src is None or des_tgt is None or len(kp_src) < 8 or len(kp_tgt) < 8:
            return False, np.identity(4, dtype=np.float64)

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = sorted(matcher.match(des_src, des_tgt), key=lambda m: m.distance)
        if len(matches) < 8:
            return False, np.identity(4, dtype=np.float64)

        pts_src = np.array([kp_src[m.queryIdx].pt for m in matches], dtype=np.float64)
        pts_tgt = np.array([kp_tgt[m.trainIdx].pt for m in matches], dtype=np.float64)
        K = np.asarray(pinhole_camera_intrinsic.intrinsic_matrix, dtype=np.float64)
        E, mask = cv2.findEssentialMat(
            pts_src,
            pts_tgt,
            K,
            method=cv2.RANSAC,
            prob=float(essential_prob),
            threshold=float(essential_threshold),
        )
    except cv2.error:
        return False, np.identity(4, dtype=np.float64)

    if E is None or mask is None:
        return False, np.identity(4, dtype=np.float64)

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    xyz_s_list: List[np.ndarray] = []
    xyz_t_list: List[np.ndarray] = []
    for i, is_inlier in enumerate(mask.ravel().astype(bool)):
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
        if p_t is not None:
            xyz_s_list.append(p_s)
            xyz_t_list.append(p_t)

    if len(xyz_s_list) < int(ransac_n_sample):
        return False, np.identity(4, dtype=np.float64)

    return _estimate_3d_transform_ransac(
        np.stack(xyz_s_list, axis=1),
        np.stack(xyz_t_list, axis=1),
        max_iter=int(ransac_max_iter),
        max_distance=float(ransac_max_distance),
        n_sample=int(ransac_n_sample),
        seed=int(seed),
    )
