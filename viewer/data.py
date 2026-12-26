"""Manifest loader and strict path allowlist index for the comparison viewer."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from omegaconf import OmegaConf

from metrics.align import ALIGNMENT_FILENAME
from metrics.render import META_FILENAME, RENDERS_DIRNAME
from pipeline.io_utils import get_file_list, sorted_alphanum


def _read_float_txt(path: Path) -> Optional[float]:
    if not path.is_file():
        return None
    try:
        return float(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _format_stage_label(stages: List[str]) -> str:
    if not stages:
        return "minimal (0/8)"
    if len(stages) == 8:
        return "8/8 ALL ON"
    s = set(stages)
    if s == {"global_reg"}:
        return "global_reg (1/8)"
    if s == {"global_reg", "global_pose_opt"}:
        return "global + opt (2/8)"
    if s == {"global_reg", "global_pose_opt", "refine_reg"}:
        return "4a: +refine_reg (3/8)"
    if s == {"global_reg", "global_pose_opt", "refine_reg", "refine_pose_opt"}:
        return "4b: +refine+opt (4/8)"
    if s == {"global_reg", "global_pose_opt", "refine_reg", "refine_pose_opt", "slac"}:
        return "6a: 4b+slac (5/8)"
    if s == {"global_reg", "global_pose_opt", "refine_reg", "refine_pose_opt", "color_opt"}:
        return "6b: 4b+color_opt (5/8)"
    if s == {
        "frag_loop_closure", "frag_pose_opt",
        "global_reg", "global_pose_opt",
        "refine_reg", "refine_pose_opt",
    }:
        return "Step 5: Open3D (6/8)"
    return f"{len(stages)}/8: {','.join(stages)}"


def _load_stages(run_dir: Path) -> List[str]:
    cfg_path = run_dir / "config.yaml"
    if not cfg_path.is_file():
        return []
    try:
        cfg = OmegaConf.load(cfg_path)
        stages = OmegaConf.to_container(cfg.get("stages", {}), resolve=True) or {}
        return sorted(k for k, v in stages.items() if bool(v))
    except Exception:
        return []


def _list_gt_images(gt_color_dir: Path) -> List[Path]:
    resolved = gt_color_dir.expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"GT color directory not found: {resolved}")
    files = sorted_alphanum(
        get_file_list(str(resolved), ".png") + get_file_list(str(resolved), ".jpg")
    )
    if not files:
        raise FileNotFoundError(f"No .png/.jpg images found in {resolved}")
    return [Path(p).resolve() for p in files]


def load_scene_manifest(
    output_dir: Path, gt_color_dir: Path
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Scan output_dir for rendered runs and build (public_manifest, path_index)."""
    out_root = output_dir.expanduser().resolve()
    if not out_root.is_dir():
        raise FileNotFoundError(f"Output directory not found: {out_root}")
    gt_files = _list_gt_images(gt_color_dir)

    candidates = [out_root] if (out_root / RENDERS_DIRNAME / META_FILENAME).is_file() else sorted(
        d for d in out_root.iterdir() if d.is_dir() and (d / RENDERS_DIRNAME / META_FILENAME).is_file()
    )
    if not candidates:
        raise FileNotFoundError(
            f"No rendered runs ({RENDERS_DIRNAME}/{META_FILENAME}) found in {out_root}"
        )

    runs_out: List[Dict[str, Any]] = []
    run_paths: Dict[str, Dict[str, Dict[str, Path]]] = {}
    all_frame_indices = set()

    for run_dir in candidates:
        run_hash = run_dir.name
        renders_dir = run_dir / RENDERS_DIRNAME
        meta = _read_json(renders_dir / META_FILENAME) or {}
        align_name = str(meta.get("align", "icp"))
        frame_indices = [int(i) for i in meta.get("frame_indices", [])]
        all_frame_indices.update(frame_indices)

        idx_map: Dict[str, Dict[str, Path]] = {"color": {}, "mask": {}}
        for idx in frame_indices:
            fname = f"{idx:05d}.png"
            cp = renders_dir / "color" / fname
            mp = renders_dir / "mask" / fname
            if cp.is_file():
                idx_map["color"][fname] = cp.resolve()
            if mp.is_file():
                idx_map["mask"][fname] = mp.resolve()
        run_paths[run_hash] = idx_map

        stages = _load_stages(run_dir)
        align_data = _read_json(run_dir / ALIGNMENT_FILENAME) or {}
        tr = align_data.get("transforms") or {}
        um = tr.get("umeyama") or {}
        icp = tr.get("icp") or {}

        psnr_pv = _read_json(run_dir / f"psnr_{align_name}_per_view.json") or {}
        ssim_pv = _read_json(run_dir / f"ssim_{align_name}_per_view.json") or {}

        runs_out.append({
            "run_hash": run_hash,
            "stages_enabled": stages,
            "label": _format_stage_label(stages),
            "align": align_name,
            "num_views": len(frame_indices),
            "mean_coverage": meta.get("mean_coverage"),
            "metrics": {
                "ate_rmse": um.get("ate_rmse_m"),
                "icp_fitness": icp.get("fitness"),
                "icp_rmse": icp.get("inlier_rmse_m"),
                "chamfer_icp": _read_float_txt(run_dir / "chamfer_icp.txt"),
                "hausdorff_icp": _read_float_txt(run_dir / "hausdorff_icp.txt"),
                "sinkhorn_icp": _read_float_txt(run_dir / "sinkhorn_icp.txt"),
                "chamfer_umeyama": _read_float_txt(run_dir / "chamfer_umeyama.txt"),
                "psnr": _read_float_txt(run_dir / f"psnr_{align_name}.txt"),
                "ssim": _read_float_txt(run_dir / f"ssim_{align_name}.txt"),
            },
            "per_view": {"psnr": psnr_pv, "ssim": ssim_pv},
            "has_masks": bool(idx_map["mask"]),
        })

    sorted_indices = sorted(all_frame_indices)
    frames: List[str] = []
    gt_paths: Dict[str, Path] = {}
    for idx in sorted_indices:
        fname = f"{idx:05d}.png"
        if idx < len(gt_files):
            frames.append(fname)
            gt_paths[fname] = gt_files[idx]

    runs_out.sort(key=lambda r: (r["metrics"]["psnr"] is None, -(r["metrics"]["psnr"] or 0.0)))
    manifest: Dict[str, Any] = {
        "scene": out_root.name,
        "frames": frames,
        "runs": runs_out,
    }
    path_index: Dict[str, Any] = {"gt": gt_paths, "runs": run_paths}
    return manifest, path_index
