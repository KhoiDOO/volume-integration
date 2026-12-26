#!/usr/bin/env python3
"""Rendering metrics (PSNR, SSIM) ported from GaussianWrapping to pure NumPy + OpenCV."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from metrics.align import discover_run_dirs  # noqa: E402
from metrics.render import META_FILENAME, RENDERS_DIRNAME  # noqa: E402
from pipeline.io_utils import get_file_list, sorted_alphanum  # noqa: E402

METRIC_NAMES = ("psnr", "ssim")
SSIM_C1 = 0.01 ** 2
SSIM_C2 = 0.03 ** 2


def _to_float01(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {arr.shape}")
    arr = arr[:, :, :3]
    if arr.dtype == np.uint8:
        return arr.astype(np.float64) / 255.0
    return arr.astype(np.float64)


def _gaussian_kernel_2d(window_size: int = 11, sigma: float = 1.5) -> np.ndarray:
    """Normalized 2D Gaussian kernel matching GaussianWrapping/utils/loss_utils.py."""
    coords = np.arange(window_size, dtype=np.float64) - (window_size // 2)
    gauss_1d = np.exp(-(coords ** 2) / (2.0 * (sigma ** 2)))
    gauss_1d /= gauss_1d.sum()
    return np.outer(gauss_1d, gauss_1d)


def psnr_score(
    img_pred: np.ndarray,
    img_gt: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> float:
    """Exact GaussianWrapping PSNR on [0, 1] float images (optional boolean mask)."""
    pred = _to_float01(img_pred)
    gt = _to_float01(img_gt)
    if pred.shape != gt.shape:
        raise ValueError(f"Image shape mismatch: pred={pred.shape}, gt={gt.shape}")
    if mask is not None:
        valid = np.asarray(mask, dtype=bool)
        if valid.shape != pred.shape[:2]:
            raise ValueError(f"Mask shape mismatch: mask={valid.shape}, img={pred.shape[:2]}")
        if not np.any(valid):
            raise ValueError("Cannot compute masked PSNR with empty mask")
        mse = float(np.mean((pred[valid] - gt[valid]) ** 2))
    else:
        mse = float(np.mean((pred - gt) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(20.0 * np.log10(1.0 / np.sqrt(mse)))


def ssim_score(
    img_pred: np.ndarray,
    img_gt: np.ndarray,
    mask: Optional[np.ndarray] = None,
    window_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """Exact GaussianWrapping SSIM via zero-padded cv2.filter2D (optional boolean mask)."""
    pred = _to_float01(img_pred)
    gt = _to_float01(img_gt)
    if pred.shape != gt.shape:
        raise ValueError(f"Image shape mismatch: pred={pred.shape}, gt={gt.shape}")
    valid = None
    if mask is not None:
        valid = np.asarray(mask, dtype=bool)
        if valid.shape != pred.shape[:2]:
            raise ValueError(f"Mask shape mismatch: mask={valid.shape}, img={pred.shape[:2]}")
        if not np.any(valid):
            raise ValueError("Cannot compute masked SSIM with empty mask")

    kernel = _gaussian_kernel_2d(window_size=window_size, sigma=sigma)
    channel_maps: List[np.ndarray] = []
    for ch in range(3):
        x = pred[:, :, ch]
        y = gt[:, :, ch]
        mu1 = cv2.filter2D(x, cv2.CV_64F, kernel, borderType=cv2.BORDER_CONSTANT)
        mu2 = cv2.filter2D(y, cv2.CV_64F, kernel, borderType=cv2.BORDER_CONSTANT)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = cv2.filter2D(x * x, cv2.CV_64F, kernel, borderType=cv2.BORDER_CONSTANT) - mu1_sq
        sigma2_sq = cv2.filter2D(y * y, cv2.CV_64F, kernel, borderType=cv2.BORDER_CONSTANT) - mu2_sq
        sigma12 = cv2.filter2D(x * y, cv2.CV_64F, kernel, borderType=cv2.BORDER_CONSTANT) - mu1_mu2
        num = (2.0 * mu1_mu2 + SSIM_C1) * (2.0 * sigma12 + SSIM_C2)
        den = (mu1_sq + mu2_sq + SSIM_C1) * (sigma1_sq + sigma2_sq + SSIM_C2)
        channel_maps.append(num / den)

    ssim_map = np.mean(channel_maps, axis=0)
    if valid is not None:
        return float(np.mean(ssim_map[valid]))
    return float(np.mean(ssim_map))


def _write_scalar_txt(path: Path, value: float) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(f"{value:.8f}\n")
    os.replace(tmp, path)


def _write_json_atomic(path: Path, payload: Dict[str, float]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def _list_gt_color_files(gt_color_dir: Path) -> List[str]:
    resolved = gt_color_dir.expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"GT color directory not found: {resolved}")
    files = sorted_alphanum(
        get_file_list(str(resolved), ".png") + get_file_list(str(resolved), ".jpg")
    )
    if not files:
        raise FileNotFoundError(f"No .png/.jpg images found in {resolved}")
    return files


def evaluate_run_dir(
    run_dir: Path,
    gt_color_dir: Path,
    metrics: Sequence[str],
    masked: bool = True,
    force: bool = False,
    gt_files: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute PSNR and/or SSIM (mean .txt + _per_view.json) for rendered views."""
    if not metrics:
        raise ValueError("Select at least one metric (--psnr, --ssim, or --all).")
    run_dir = run_dir.expanduser().resolve()
    renders_dir = run_dir / RENDERS_DIRNAME
    meta_path = renders_dir / META_FILENAME
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Missing {meta_path}. Run `python -m metrics.render` first."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    align_name = str(meta.get("align", "icp"))
    suffix = "" if masked else "_unmasked"
    frame_indices = [int(i) for i in meta["frame_indices"]]

    def _paths(m: str) -> Tuple[Path, Path]:
        base = f"{m}_{align_name}{suffix}"
        return run_dir / f"{base}.txt", run_dir / f"{base}_per_view.json"

    pending = [
        m for m in metrics
        if force or not (_paths(m)[0].is_file() and _paths(m)[1].is_file())
    ]
    values: Dict[str, float] = {}
    for m in metrics:
        if m not in pending:
            values[m] = float(_paths(m)[0].read_text(encoding="utf-8").strip())

    status = "cached"
    if pending:
        gt_list = gt_files if gt_files is not None else _list_gt_color_files(gt_color_dir)
        per_view: Dict[str, Dict[str, float]] = {m: {} for m in pending}
        for idx in frame_indices:
            if idx >= len(gt_list):
                raise IndexError(f"Frame index {idx} out of range for GT dir ({len(gt_list)} images)")
            fname = f"{idx:05d}.png"
            ren_path = renders_dir / "color" / fname
            if not ren_path.is_file():
                raise FileNotFoundError(f"Missing rendered image: {ren_path}")
            pred = np.asarray(Image.open(ren_path))
            gt = np.asarray(Image.open(gt_list[idx]))
            mask = None
            if masked:
                mask_path = renders_dir / "mask" / fname
                if not mask_path.is_file():
                    raise FileNotFoundError(f"Missing render mask: {mask_path}")
                mask = np.asarray(Image.open(mask_path)) > 0
                if not np.any(mask):
                    print(f"  [warning] {run_dir.name}: skipping empty-mask frame {fname}")
                    continue
            for m in pending:
                if m == "psnr":
                    per_view[m][fname] = psnr_score(pred, gt, mask=mask)
                elif m == "ssim":
                    per_view[m][fname] = ssim_score(pred, gt, mask=mask)
                else:
                    raise ValueError(f"Unsupported metric: {m}")

        for m in pending:
            scores = list(per_view[m].values())
            if not scores:
                raise ValueError(f"No valid views scored for metric '{m}' in {run_dir}")
            mean_val = float(np.mean(scores))
            txt_path, json_path = _paths(m)
            _write_scalar_txt(txt_path, mean_val)
            _write_json_atomic(json_path, per_view[m])
            values[m] = mean_val
        status = "built"

    return {
        "run_hash": run_dir.name,
        "align": align_name,
        "mode": "masked" if masked else "unmasked",
        "status": status,
        "views": len(frame_indices),
        "values": values,
    }


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute GaussianWrapping-parity PSNR/SSIM (mean .txt + per-view JSON)."
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="Run dir or scene dir of runs.")
    parser.add_argument("--gt-color-dir", required=True, type=Path, help="Ground-truth RGB image folder.")
    parser.add_argument("--psnr", action="store_true", help="Compute psnr_<align>[_unmasked].{txt,_per_view.json}.")
    parser.add_argument("--ssim", action="store_true", help="Compute ssim_<align>[_unmasked].{txt,_per_view.json}.")
    parser.add_argument("--all", action="store_true", help="Enable both PSNR and SSIM.")
    parser.add_argument("--unmasked", action="store_true", help="Evaluate full frames without hit mask.")
    parser.add_argument("--force", action="store_true", help="Recompute existing metric files.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    metrics = list(METRIC_NAMES) if args.all else [m for m in METRIC_NAMES if getattr(args, m)]
    if not metrics:
        raise SystemExit("Error: pass at least one metric flag (--psnr, --ssim, or --all).")
    run_dirs = discover_run_dirs(args.output_dir)
    gt_files = _list_gt_color_files(args.gt_color_dir)
    mode = "unmasked" if args.unmasked else "masked"
    print(f"Evaluating {len(run_dirs)} run(s) | metrics={','.join(metrics)} | mode={mode}")
    print(f"{'run_hash':<14} {'align':<8} {'mode':<10} {'status':<8} {'views':>6} {'psnr':>10} {'ssim':>10}")
    print("-" * 74)
    for run_dir in run_dirs:
        row = evaluate_run_dir(
            run_dir=run_dir,
            gt_color_dir=args.gt_color_dir,
            metrics=metrics,
            masked=not args.unmasked,
            force=args.force,
            gt_files=gt_files,
        )
        vals = row["values"]
        p_str = f"{vals['psnr']:.4f}dB" if "psnr" in vals else "-"
        s_str = f"{vals['ssim']:.5f}" if "ssim" in vals else "-"
        print(
            f"{row['run_hash']:<14} {row['align']:<8} {row['mode']:<10} "
            f"{row['status']:<8} {row['views']:>6} {p_str:>10} {s_str:>10}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
