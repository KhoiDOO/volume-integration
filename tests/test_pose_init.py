import unittest

import cv2
import numpy as np
import open3d as o3d

from pipeline.pose_init import pose_estimation_5pt


def _make_textured_rgbd_pair(width: int = 320, height: int = 240):
    """Synthesize a textured 3D RGB-D pair under a known metric rigid motion."""
    rng = np.random.default_rng(123)
    img_src = np.zeros((height, width), dtype=np.uint8)
    for _ in range(180):
        x = int(rng.integers(10, width - 10))
        y = int(rng.integers(10, height - 10))
        cv2.circle(img_src, (x, y), int(rng.integers(3, 9)), int(rng.integers(80, 255)), -1)
        cv2.rectangle(img_src, (x - 3, y - 3), (x + 3, y + 3), int(rng.integers(0, 60)), 1)

    fx, fy, cx, cy = 300.0, 300.0, width / 2.0, height / 2.0
    intr = o3d.camera.PinholeCameraIntrinsic(width, height, fx, fy, cx, cy)

    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    z_src = 1.6 + 0.15 * np.sin(u / 45.0) + 0.12 * np.cos(v / 40.0)
    x_src = (u - cx) / fx * z_src
    y_src = (v - cy) / fy * z_src

    angle = np.deg2rad(6.0)
    R_gt = np.array([
        [np.cos(angle), 0.0, np.sin(angle)],
        [0.0, 1.0, 0.0],
        [-np.sin(angle), 0.0, np.cos(angle)],
    ])
    t_gt = np.array([0.18, -0.05, 0.12])
    T_gt = np.eye(4)
    T_gt[:3, :3] = R_gt
    T_gt[:3, 3] = t_gt

    pts_src = np.stack([x_src, y_src, z_src], axis=-1).reshape(-1, 3)
    colors_src = img_src.reshape(-1)
    pts_tgt = (R_gt @ pts_src.T).T + t_gt
    z_t = pts_tgt[:, 2]
    u_t = np.rint(pts_tgt[:, 0] * fx / z_t + cx).astype(np.int32)
    v_t = np.rint(pts_tgt[:, 1] * fy / z_t + cy).astype(np.int32)

    valid = (z_t > 0.2) & (u_t >= 0) & (u_t < width) & (v_t >= 0) & (v_t < height)
    img_tgt = np.zeros((height, width), dtype=np.uint8)
    zbuf = np.full((height, width), np.inf, dtype=np.float64)
    for px, py, pz, col in zip(u_t[valid], v_t[valid], z_t[valid], colors_src[valid]):
        if pz < zbuf[py, px]:
            zbuf[py, px] = pz
            img_tgt[py, px] = col
    zbuf[~np.isfinite(zbuf)] = 0.0

    kernel = np.ones((3, 3), np.uint8)
    img_tgt = cv2.dilate(img_tgt, kernel, iterations=1)
    zbuf_f = zbuf.astype(np.float32)
    mask_zero = zbuf_f == 0
    zbuf_f[mask_zero] = cv2.dilate(zbuf_f, kernel, iterations=1)[mask_zero]

    rgbd_s = o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(img_src),
        o3d.geometry.Image((z_src * 1000.0).astype(np.uint16)),
        depth_scale=1000.0,
        depth_trunc=4.0,
        convert_rgb_to_intensity=True,
    )
    rgbd_t = o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(img_tgt),
        o3d.geometry.Image((zbuf_f * 1000.0).astype(np.uint16)),
        depth_scale=1000.0,
        depth_trunc=4.0,
        convert_rgb_to_intensity=True,
    )
    return rgbd_s, rgbd_t, intr, T_gt


class TestPoseInit(unittest.TestCase):
    def test_metric_scale_recovery(self):
        rgbd_s, rgbd_t, intr, T_gt = _make_textured_rgbd_pair()
        ok, T_est = pose_estimation_5pt(rgbd_s, rgbd_t, intr, depth_max=4.0, seed=0)
        self.assertTrue(ok)
        trans_err = float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]))
        cos_a = np.clip((np.trace(T_est[:3, :3].T @ T_gt[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
        rot_err_deg = float(np.rad2deg(np.arccos(cos_a)))
        self.assertLess(trans_err, 0.06)
        self.assertLess(rot_err_deg, 5.0)

    def test_blank_and_zero_depth_images(self):
        intr = o3d.camera.PinholeCameraIntrinsic(160, 120, 150.0, 150.0, 80.0, 60.0)
        blank = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.zeros((120, 160), dtype=np.uint8)),
            o3d.geometry.Image(np.zeros((120, 160), dtype=np.uint16)),
            depth_scale=1000.0,
            depth_trunc=3.0,
            convert_rgb_to_intensity=True,
        )
        ok, T = pose_estimation_5pt(blank, blank, intr)
        self.assertFalse(ok)
        np.testing.assert_array_equal(T, np.identity(4))


if __name__ == "__main__":
    unittest.main()
