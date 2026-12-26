import json
import threading
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from PIL import Image

from viewer.data import load_scene_manifest
from viewer.server import create_server


def _make_fake_scene(root: Path):
    gt_dir = root / "gt_color"
    gt_dir.mkdir(parents=True)
    Image.fromarray(np.full((16, 16, 3), 100, dtype=np.uint8)).save(gt_dir / "00000.png")
    Image.fromarray(np.full((16, 16, 3), 120, dtype=np.uint8)).save(gt_dir / "00001.png")

    out_dir = root / "output" / "lounge"
    run_dir = out_dir / "run1"
    (run_dir / "renders" / "color").mkdir(parents=True)
    (run_dir / "renders" / "mask").mkdir(parents=True)
    Image.fromarray(np.full((16, 16, 3), 105, dtype=np.uint8)).save(
        run_dir / "renders" / "color" / "00000.png"
    )
    Image.fromarray(np.full((16, 16), 255, dtype=np.uint8)).save(
        run_dir / "renders" / "mask" / "00000.png"
    )
    (run_dir / "renders" / "meta.json").write_text(
        json.dumps({"align": "icp", "frame_indices": [0], "mean_coverage": 0.99}),
        encoding="utf-8",
    )
    (run_dir / "config.yaml").write_text(
        OmegaConf.to_yaml(OmegaConf.create({"stages": {"global_reg": True}})),
        encoding="utf-8",
    )
    (run_dir / "alignment.json").write_text(
        json.dumps({"transforms": {"umeyama": {"ate_rmse_m": 0.05}, "icp": {"fitness": 0.8, "inlier_rmse_m": 0.02}}}),
        encoding="utf-8",
    )
    (run_dir / "chamfer_icp.txt").write_text("0.28\n", encoding="utf-8")
    (run_dir / "hausdorff_icp.txt").write_text("1.95\n", encoding="utf-8")
    (run_dir / "psnr_icp.txt").write_text("21.5\n", encoding="utf-8")
    (run_dir / "ssim_icp.txt").write_text("0.75\n", encoding="utf-8")
    (run_dir / "psnr_icp_per_view.json").write_text(json.dumps({"00000.png": 21.5}), encoding="utf-8")
    (run_dir / "ssim_icp_per_view.json").write_text(json.dumps({"00000.png": 0.75}), encoding="utf-8")
    return out_dir, gt_dir


class TestViewer(unittest.TestCase):
    def test_load_scene_manifest_reads_all_metrics_and_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, gt_dir = _make_fake_scene(Path(tmp))
            manifest, path_index = load_scene_manifest(out_dir, gt_dir)
            self.assertEqual(manifest["scene"], "lounge")
            self.assertEqual(manifest["frames"], ["00000.png"])
            self.assertEqual(len(manifest["runs"]), 1)
            run = manifest["runs"][0]
            self.assertEqual(run["run_hash"], "run1")
            self.assertEqual(run["label"], "global_reg (1/8)")
            self.assertAlmostEqual(run["metrics"]["psnr"], 21.5)
            self.assertAlmostEqual(run["metrics"]["ssim"], 0.75)
            self.assertAlmostEqual(run["metrics"]["chamfer_icp"], 0.28)
            self.assertAlmostEqual(run["metrics"]["ate_rmse"], 0.05)
            self.assertIn("00000.png", path_index["gt"])
            self.assertIn("00000.png", path_index["runs"]["run1"]["color"])

    def test_server_endpoints_and_path_traversal_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, gt_dir = _make_fake_scene(Path(tmp))
            server, _ = create_server(out_dir, gt_dir, host="127.0.0.1", port=0)
            host, port = server.server_address[:2]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://{host}:{port}"
                with urllib.request.urlopen(f"{base}/") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn(b"Volume Integration Viewer", resp.read())
                with urllib.request.urlopen(f"{base}/api/manifest") as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(data["runs"][0]["run_hash"], "run1")
                for ok_path in (
                    "/img/gt/00000.png",
                    "/img/run/run1/color/00000.png",
                    "/img/run/run1/mask/00000.png",
                ):
                    with urllib.request.urlopen(f"{base}{ok_path}") as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertTrue(len(resp.read()) > 20)
                for bad_path in (
                    "/img/gt/../../etc/passwd",
                    "/img/run/unknown/color/00000.png",
                    "/img/run/run1/depth/00000.png",
                ):
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(f"{base}{bad_path}")
                    self.assertEqual(ctx.exception.code, 404)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
