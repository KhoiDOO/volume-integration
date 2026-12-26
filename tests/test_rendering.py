import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from metrics.render import META_FILENAME, RENDERS_DIRNAME
from metrics.rendering import (
    evaluate_run_dir,
    main as rendering_main,
    psnr_score,
    ssim_score,
)


def _write_rgb(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8)).save(path)


class TestRendering(unittest.TestCase):
    def test_psnr_exact_values_and_mask(self):
        rng = np.random.default_rng(1)
        gt = rng.uniform(0.2, 0.8, size=(64, 64, 3))
        self.assertEqual(psnr_score(gt, gt), float("inf"))

        pred = gt + 0.1
        self.assertAlmostEqual(psnr_score(pred, gt), 20.0, places=6)

        mask = np.ones((64, 64), dtype=bool)
        mask[:16, :] = False
        pred_bad = pred.copy()
        pred_bad[:16, :] = 0.0
        self.assertAlmostEqual(psnr_score(pred_bad, gt, mask=mask), 20.0, places=6)

    def test_ssim_exact_values_and_mask(self):
        rng = np.random.default_rng(2)
        gt = rng.uniform(0.1, 0.9, size=(64, 64, 3))
        self.assertAlmostEqual(ssim_score(gt, gt), 1.0, places=6)

        noisy_low = np.clip(gt + rng.normal(0.0, 0.03, size=gt.shape), 0.0, 1.0)
        noisy_high = np.clip(gt + rng.normal(0.0, 0.15, size=gt.shape), 0.0, 1.0)
        s_low = ssim_score(noisy_low, gt)
        s_high = ssim_score(noisy_high, gt)
        self.assertGreater(s_low, s_high)
        self.assertGreater(s_high, 0.0)

        # Mask out top band with margin > window_size//2 so window never touches corrupted region.
        mask = np.zeros((64, 64), dtype=bool)
        mask[24:, :] = True
        pred_bad = noisy_low.copy()
        pred_bad[:16, :] = 0.0
        self.assertAlmostEqual(
            ssim_score(noisy_low, gt, mask=mask),
            ssim_score(pred_bad, gt, mask=mask),
            places=6,
        )

    def test_evaluate_run_dir_writes_txt_per_view_caches_and_unmasked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gt_dir = root / "gt_color"
            run_dir = root / "run1"
            renders = run_dir / RENDERS_DIRNAME
            renders.mkdir(parents=True)

            gt0 = np.full((64, 64, 3), 128, dtype=np.uint8)
            gt1 = np.full((64, 64, 3), 160, dtype=np.uint8)
            _write_rgb(gt_dir / "00000.png", gt0)
            _write_rgb(gt_dir / "00001.png", gt1)
            _write_rgb(gt_dir / "00002.png", gt1)

            ren0 = np.full((64, 64, 3), 153, dtype=np.uint8)
            ren0[:16, :] = 0
            ren2 = np.full((64, 64, 3), 165, dtype=np.uint8)
            mask0 = np.full((64, 64), 255, dtype=np.uint8)
            mask0[:16, :] = 0
            mask2 = np.full((64, 64), 255, dtype=np.uint8)

            _write_rgb(renders / "color" / "00000.png", ren0)
            _write_rgb(renders / "color" / "00002.png", ren2)
            Image.fromarray(mask0).save(renders / "mask" / "00000.png") if (renders / "mask").mkdir(parents=True, exist_ok=True) or True else None
            Image.fromarray(mask2).save(renders / "mask" / "00002.png")
            (renders / META_FILENAME).write_text(
                json.dumps({"align": "icp", "frame_indices": [0, 2]}), encoding="utf-8"
            )

            # PSNR only
            r1 = evaluate_run_dir(run_dir, gt_dir, metrics=("psnr",), masked=True)
            self.assertEqual(r1["status"], "built")
            self.assertTrue((run_dir / "psnr_icp.txt").is_file())
            self.assertTrue((run_dir / "psnr_icp_per_view.json").is_file())
            self.assertFalse((run_dir / "ssim_icp.txt").exists())
            pv = json.loads((run_dir / "psnr_icp_per_view.json").read_text(encoding="utf-8"))
            self.assertEqual(list(pv.keys()), ["00000.png", "00002.png"])
            self.assertAlmostEqual(
                float((run_dir / "psnr_icp.txt").read_text(encoding="utf-8")),
                float(np.mean(list(pv.values()))),
                places=6,
            )

            # Add SSIM -> built for new metric
            r2 = evaluate_run_dir(run_dir, gt_dir, metrics=("psnr", "ssim"), masked=True)
            self.assertEqual(r2["status"], "built")
            self.assertTrue((run_dir / "ssim_icp.txt").is_file())
            self.assertTrue((run_dir / "ssim_icp_per_view.json").is_file())

            # Immediate rerun -> cached
            r3 = evaluate_run_dir(run_dir, gt_dir, metrics=("psnr", "ssim"), masked=True)
            self.assertEqual(r3["status"], "cached")

            # Unmasked -> separate files
            r4 = evaluate_run_dir(run_dir, gt_dir, metrics=("psnr",), masked=False)
            self.assertEqual(r4["mode"], "unmasked")
            self.assertTrue((run_dir / "psnr_icp_unmasked.txt").is_file())
            self.assertTrue((run_dir / "psnr_icp_unmasked_per_view.json").is_file())
            self.assertLess(r4["values"]["psnr"], r1["values"]["psnr"])

    def test_cli_requires_at_least_one_metric(self):
        with self.assertRaises(SystemExit):
            rendering_main(["--output-dir", "output/lounge", "--gt-color-dir", "gt"])


if __name__ == "__main__":
    unittest.main()
