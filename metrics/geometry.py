#!/usr/bin/env python3
"""Geometry metrics (Chamfer, Hausdorff, Sinkhorn) using point-cloud-utils and trimesh."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import point_cloud_utils as pcu
import trimesh

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from metrics.align import ALIGNMENT_FILENAME, discover_run_dirs  # noqa: E402

MAX_SINKHORN_POINTS = 8_192
METRIC_NAMES = ("chamfer", "hausdorff", "sinkhorn")


def sample_mesh_points(
    mesh: trimesh.Trimesh,
    num_points: int = 100_000,
    seed: int = 42,
) -> np.ndarray:
    """Sample num_points uniformly across mesh surface weighted by triangle area."""
    if num_points <= 0:
        raise ValueError(f"num_points must be positive, got {num_points}")
    if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        raise ValueError("Cannot sample points from an empty mesh")
    pts, _ = trimesh.sample.sample_surface(mesh, int(num_points), seed=int(seed))
    return np.asarray(pts, dtype=np.float64)


def chamfer_distance(
    recon_mesh: trimesh.Trimesh,
    gt_mesh: trimesh.Trimesh,
    num_points: int = 100_000,
    seed: int = 42,
    p_norm: int = 2,
) -> float:
    """Symmetric Chamfer distance between area-weighted uniform samples of two meshes."""
    recon_pts = sample_mesh_points(recon_mesh, num_points=num_points, seed=seed)
    gt_pts = sample_mesh_points(gt_mesh, num_points=num_points, seed=seed)
    return float(pcu.chamfer_distance(recon_pts, gt_pts, p_norm=p_norm))


def hausdorff_distance(
    recon_mesh: trimesh.Trimesh,
    gt_mesh: trimesh.Trimesh,
    num_points: int = 100_000,
    seed: int = 42,
) -> float:
    """Symmetric Hausdorff distance between area-weighted uniform samples of two meshes."""
    recon_pts = sample_mesh_points(recon_mesh, num_points=num_points, seed=seed)
    gt_pts = sample_mesh_points(gt_mesh, num_points=num_points, seed=seed)
    return float(pcu.hausdorff_distance(recon_pts, gt_pts))


def sinkhorn_distance(
    recon_mesh: trimesh.Trimesh,
    gt_mesh: trimesh.Trimesh,
    num_points: int = 2_048,
    eps: float = 0.05,
    max_iters: int = 100,
    stop_thresh: float = 1e-3,
    seed: int = 42,
) -> float:
    """Entropic Sinkhorn optimal-transport distance (kernel exp(-M/eps); smaller eps = sharper OT)."""
    if num_points > MAX_SINKHORN_POINTS:
        raise ValueError(
            f"sinkhorn num_points={num_points} exceeds safe limit {MAX_SINKHORN_POINTS} "
            f"(dense N x N float32 matrix would exceed {(MAX_SINKHORN_POINTS**2 * 4) / 1e6:.0f} MB)."
        )
    recon_pts = sample_mesh_points(recon_mesh, num_points=num_points, seed=seed).astype(np.float32)
    gt_pts = sample_mesh_points(gt_mesh, num_points=num_points, seed=seed).astype(np.float32)
    cost = np.linalg.norm(recon_pts[:, None, :] - gt_pts[None, :, :], axis=-1).astype(np.float32)
    a = np.full(len(recon_pts), 1.0 / len(recon_pts), dtype=np.float32)
    b = np.full(len(gt_pts), 1.0 / len(gt_pts), dtype=np.float32)
    plan = pcu.sinkhorn(a, b, cost, eps=float(eps), max_iters=int(max_iters), stop_thresh=float(stop_thresh))
    return float(np.sum(plan * cost))


def _load_trimesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path), force="mesh", process=False)
    if not isinstance(loaded, trimesh.Trimesh):
        raise ValueError(f"Expected triangle mesh in {path}, got {type(loaded).__name__}")
    return loaded


def _write_scalar_txt(path: Path, value: float) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(f"{value:.8f}\n")
    os.replace(tmp, path)


def _resolve_transforms(run_dir: Path, align: str) -> List[Tuple[str, np.ndarray]]:
    if align == "none":
        return [("none", np.identity(4, dtype=np.float64))]
    align_path = run_dir / ALIGNMENT_FILENAME
    if not align_path.is_file():
        raise FileNotFoundError(
            f"Missing {align_path}. Run `python -m metrics.align` first or pass --align none."
        )
    data = json.loads(align_path.read_text(encoding="utf-8"))
    transforms = data.get("transforms", {})
    if not isinstance(transforms, dict) or not transforms:
        raise ValueError(f"No transforms found in {align_path}")
    if align == "all":
        return [(k, np.asarray(v["matrix"], dtype=np.float64)) for k, v in transforms.items()]
    if align not in transforms:
        raise ValueError(
            f"Alignment '{align}' not found in {align_path}. Available: {sorted(transforms)}"
        )
    return [(align, np.asarray(transforms[align]["matrix"], dtype=np.float64))]


def evaluate_run_dir(
    run_dir: Path,
    ref_mesh_path: Path,
    metrics: Sequence[str],
    align: str = "all",
    num_points: int = 100_000,
    sinkhorn_points: int = 2_048,
    sinkhorn_eps: float = 0.05,
    seed: int = 42,
    force: bool = False,
    gt_mesh: Optional[trimesh.Trimesh] = None,
) -> List[Dict[str, Any]]:
    """Compute requested geometry metrics per alignment and save <metric>_<align>.txt files."""
    if not metrics:
        raise ValueError("Select at least one metric (--chamfer, --hausdorff, --sinkhorn, or --all).")
    run_dir = run_dir.expanduser().resolve()
    mesh_path = run_dir / "mesh.ply"
    if not mesh_path.is_file():
        raise FileNotFoundError(f"Reconstructed mesh not found: {mesh_path}")

    transform_list = _resolve_transforms(run_dir, align)
    gt_loaded = gt_mesh if gt_mesh is not None else _load_trimesh(ref_mesh_path.expanduser().resolve())
    recon_raw: Optional[trimesh.Trimesh] = None
    rows: List[Dict[str, Any]] = []

    for align_name, matrix in transform_list:
        row: Dict[str, Any] = {"run_hash": run_dir.name, "align": align_name, "values": {}, "status": "cached"}
        pending = [m for m in metrics if force or not (run_dir / f"{m}_{align_name}.txt").is_file()]
        for m in metrics:
            out_file = run_dir / f"{m}_{align_name}.txt"
            if m not in pending:
                row["values"][m] = float(out_file.read_text(encoding="utf-8").strip())
        if pending:
            if recon_raw is None:
                recon_raw = _load_trimesh(mesh_path)
            recon_aligned = recon_raw.copy()
            if align_name != "none":
                recon_aligned.apply_transform(matrix)
            for m in pending:
                if m == "chamfer":
                    val = chamfer_distance(recon_aligned, gt_loaded, num_points=num_points, seed=seed)
                elif m == "hausdorff":
                    val = hausdorff_distance(recon_aligned, gt_loaded, num_points=num_points, seed=seed)
                elif m == "sinkhorn":
                    val = sinkhorn_distance(
                        recon_aligned, gt_loaded, num_points=sinkhorn_points, eps=sinkhorn_eps, seed=seed
                    )
                else:
                    raise ValueError(f"Unsupported metric: {m}")
                _write_scalar_txt(run_dir / f"{m}_{align_name}.txt", val)
                row["values"][m] = val
            row["status"] = "built"
        rows.append(row)
    return rows


def _selected_metrics(args: argparse.Namespace) -> List[str]:
    if args.all:
        return list(METRIC_NAMES)
    return [m for m in METRIC_NAMES if getattr(args, m)]


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute geometry metrics (Chamfer, Hausdorff, Sinkhorn) into <metric>_<align>.txt."
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="Run dir or scene dir of runs.")
    parser.add_argument("--ref-mesh", required=True, type=Path, help="Ground-truth / reference mesh path.")
    parser.add_argument("--chamfer", action="store_true", help="Compute chamfer_<align>.txt.")
    parser.add_argument("--hausdorff", action="store_true", help="Compute hausdorff_<align>.txt.")
    parser.add_argument("--sinkhorn", action="store_true", help="Compute sinkhorn_<align>.txt.")
    parser.add_argument("--all", action="store_true", help="Enable all geometry metrics.")
    parser.add_argument("--align", choices=("all", "umeyama", "icp", "none"), default="all", help="Alignment(s) to evaluate.")
    parser.add_argument("--num-points", type=int, default=100_000, help="Uniform surface samples for Chamfer/Hausdorff.")
    parser.add_argument("--sinkhorn-points", type=int, default=2_048, help=f"Uniform surface samples for Sinkhorn (max {MAX_SINKHORN_POINTS}).")
    parser.add_argument("--sinkhorn-eps", type=float, default=0.05, help="Sinkhorn entropic temperature (smaller = sharper OT).")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed for reproducibility.")
    parser.add_argument("--force", action="store_true", help="Recompute existing <metric>_<align>.txt files.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    metrics = _selected_metrics(args)
    if not metrics:
        raise SystemExit("Error: pass at least one metric flag (--chamfer, --hausdorff, --sinkhorn, or --all).")

    run_dirs = discover_run_dirs(args.output_dir)
    gt_mesh = _load_trimesh(args.ref_mesh.expanduser().resolve())
    print(f"Evaluating {len(run_dirs)} run(s) | metrics={','.join(metrics)} | align={args.align} | n={args.num_points}")
    print(f"{'run_hash':<14} {'align':<10} {'status':<8} {'chamfer':>12} {'hausdorff':>12} {'sinkhorn':>12}")
    print("-" * 74)
    for run_dir in run_dirs:
        rows = evaluate_run_dir(
            run_dir=run_dir,
            ref_mesh_path=args.ref_mesh,
            metrics=metrics,
            align=args.align,
            num_points=args.num_points,
            sinkhorn_points=args.sinkhorn_points,
            sinkhorn_eps=args.sinkhorn_eps,
            seed=args.seed,
            force=args.force,
            gt_mesh=gt_mesh,
        )
        for row in rows:
            vals = row["values"]
            ch = f"{vals['chamfer']:.6f}m" if "chamfer" in vals else "-"
            hd = f"{vals['hausdorff']:.6f}m" if "hausdorff" in vals else "-"
            sk = f"{vals['sinkhorn']:.6f}m" if "sinkhorn" in vals else "-"
            print(f"{row['run_hash']:<14} {row['align']:<10} {row['status']:<8} {ch:>12} {hd:>12} {sk:>12}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
