#!/usr/bin/env python3
"""Compute and save rigid SE(3) alignment transforms into output/<scene>/<hash>/alignment.json."""

import argparse
import datetime
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d
from omegaconf import OmegaConf

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.io_utils import read_trajectory  # noqa: E402

SCHEMA_VERSION = 1
ALIGNMENT_FILENAME = "alignment.json"


def discover_run_dirs(output_dir: Path) -> List[Path]:
    """Return [output_dir] for a single run dir, or sorted child run dirs containing mesh.ply."""
    resolved = output_dir.expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Output directory not found: {resolved}")
    if (resolved / "mesh.ply").is_file():
        return [resolved]
    runs = sorted(
        entry for entry in resolved.iterdir() if entry.is_dir() and (entry / "mesh.ply").is_file()
    )
    if not runs:
        raise FileNotFoundError(f"No run directories with mesh.ply found in: {resolved}")
    return runs


def load_run_config_summary(run_dir: Path) -> Optional[Dict[str, Any]]:
    """Extract compact metadata from <run_dir>/config.yaml if present."""
    cfg_path = run_dir / "config.yaml"
    if not cfg_path.is_file():
        return None
    cfg = OmegaConf.load(cfg_path)
    stages_map = OmegaConf.to_container(cfg.get("stages", {}), resolve=True) or {}
    tsdf_map = OmegaConf.to_container(cfg.get("tsdf", {}), resolve=True) or {}
    data_map = OmegaConf.to_container(cfg.get("data", {}), resolve=True) or {}
    return {
        "dataset": data_map.get("dataset"),
        "max_frames": data_map.get("max_frames"),
        "stages_enabled": sorted(k for k, v in stages_map.items() if bool(v)),
        "tsdf": {
            "volume_type": tsdf_map.get("volume_type"),
            "tsdf_cubic_size": tsdf_map.get("tsdf_cubic_size"),
            "sdf_trunc": tsdf_map.get("sdf_trunc"),
            "resolution": tsdf_map.get("resolution"),
        },
    }


def compute_umeyama_se3(est_pts: np.ndarray, ref_pts: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Closed-form rigid SE(3) Umeyama/Kabsch alignment via Open3D (with_scaling=False)."""
    est, ref = np.asarray(est_pts, dtype=np.float64), np.asarray(ref_pts, dtype=np.float64)
    n = min(len(est), len(ref))
    if n < 3:
        raise ValueError(f"Umeyama SE(3) alignment requires >= 3 poses, got {n}")
    est, ref = est[:n], ref[:n]
    src_pcd = o3d.geometry.PointCloud()
    src_pcd.points = o3d.utility.Vector3dVector(est)
    tgt_pcd = o3d.geometry.PointCloud()
    tgt_pcd.points = o3d.utility.Vector3dVector(ref)
    idx = np.arange(n, dtype=np.int32)
    corres = o3d.utility.Vector2iVector(np.column_stack((idx, idx)))
    estimator = o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=False)
    transform = np.asarray(estimator.compute_transformation(src_pcd, tgt_pcd, corres), dtype=np.float64)
    r_mat, t_vec = transform[:3, :3], transform[:3, 3]
    err = np.linalg.norm((est @ r_mat.T + t_vec) - ref, axis=1)
    return transform, {
        "matrix": transform.tolist(),
        "n_poses": int(n),
        "ate_rmse_m": float(np.sqrt(np.mean(err ** 2))),
        "ate_median_m": float(np.median(err)),
        "ate_max_m": float(np.max(err)),
    }


def prepare_icp_cloud(mesh_path: Path, voxel_size: float) -> o3d.geometry.PointCloud:
    """Load mesh vertices as a voxel-downsampled point cloud with estimated normals."""
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    pcd = o3d.geometry.PointCloud()
    pcd.points = mesh.vertices
    if len(pcd.points) == 0:
        raise ValueError(f"Mesh has no vertices: {mesh_path}")
    pcd_down = pcd.voxel_down_sample(float(voxel_size))
    if len(pcd_down.points) >= 3:
        pcd_down.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=float(voxel_size) * 2.5, max_nn=30)
        )
    return pcd_down


def compute_icp_alignment(
    pred_pcd: o3d.geometry.PointCloud,
    ref_pcd: o3d.geometry.PointCloud,
    init_transform: np.ndarray,
    voxel_size: float,
    max_corr_dist: float,
    max_iter: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Refine rigid alignment with point-to-plane ICP (fallback: point-to-point)."""
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=int(max_iter))
    use_p2l = len(pred_pcd.points) >= 3 and len(ref_pcd.points) >= 3 and pred_pcd.has_normals() and ref_pcd.has_normals()
    est_cls = (
        o3d.pipelines.registration.TransformationEstimationPointToPlane
        if use_p2l else o3d.pipelines.registration.TransformationEstimationPointToPoint
    )
    result = o3d.pipelines.registration.registration_icp(
        pred_pcd, ref_pcd, float(max_corr_dist), np.asarray(init_transform, dtype=np.float64), est_cls(), criteria
    )
    transform = np.asarray(result.transformation, dtype=np.float64)
    return transform, {
        "matrix": transform.tolist(),
        "method": "point_to_plane" if use_p2l else "point_to_point",
        "voxel_size": float(voxel_size),
        "max_correspondence_distance": float(max_corr_dist),
        "max_iteration": int(max_iter),
        "fitness": float(result.fitness),
        "inlier_rmse_m": float(result.inlier_rmse),
    }


def _read_existing_alignment(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    os.replace(tmp_path, path)


def _export_aligned_mesh(run_dir: Path, method_key: str, matrix: np.ndarray) -> None:
    mesh = o3d.io.read_triangle_mesh(str(run_dir / "mesh.ply"))
    mesh.transform(matrix)
    out_path = run_dir / f"aligned_{method_key}.ply"
    o3d.io.write_triangle_mesh(str(out_path), mesh, False, True)


def align_run_dir(
    run_dir: Path,
    ref_mesh_path: Path,
    ref_traj_path: Optional[Path] = None,
    use_icp: bool = False,
    voxel_size: float = 0.02,
    icp_dist: float = 0.05,
    icp_max_iter: int = 50,
    export_mesh: bool = False,
    force: bool = False,
    ref_pcd: Optional[o3d.geometry.PointCloud] = None,
) -> Dict[str, Any]:
    """Compute requested alignment(s) for a single run directory and save alignment.json."""
    if ref_traj_path is None and not use_icp:
        raise ValueError("Provide --ref-traj for Umeyama alignment, --icp for ICP, or both.")

    run_dir = run_dir.expanduser().resolve()
    ref_mesh_path = ref_mesh_path.expanduser().resolve()
    ref_traj_resolved = ref_traj_path.expanduser().resolve() if ref_traj_path else None
    mesh_path = run_dir / "mesh.ply"
    traj_path = run_dir / "log.log"
    out_path = run_dir / ALIGNMENT_FILENAME

    if not mesh_path.is_file():
        raise FileNotFoundError(f"Predicted mesh not found: {mesh_path}")
    if not ref_mesh_path.is_file():
        raise FileNotFoundError(f"Reference mesh not found: {ref_mesh_path}")
    if ref_traj_resolved is not None:
        if not ref_traj_resolved.is_file():
            raise FileNotFoundError(f"Reference trajectory not found: {ref_traj_resolved}")
        if not traj_path.is_file():
            raise FileNotFoundError(f"Predicted trajectory not found: {traj_path}")

    existing = None if force else _read_existing_alignment(out_path)
    transforms: Dict[str, Any] = dict(existing.get("transforms", {})) if existing else {}
    need_umeyama = ref_traj_resolved is not None and (force or "umeyama" not in transforms)
    need_icp = use_icp and (force or "icp" not in transforms)

    if not need_umeyama and not need_icp and existing is not None:
        if export_mesh:
            for key, entry in transforms.items():
                if not (run_dir / f"aligned_{key}.ply").is_file():
                    _export_aligned_mesh(run_dir, key, np.asarray(entry["matrix"], dtype=np.float64))
        return {**existing, "cached": True}

    config_summary = load_run_config_summary(run_dir)
    if need_umeyama:
        gt_poses = read_trajectory(str(ref_traj_resolved))
        pr_poses = read_trajectory(str(traj_path))
        max_f = config_summary.get("max_frames") if config_summary else None
        if max_f is not None and len(pr_poses) != min(len(gt_poses), int(max_f)):
            print(
                f"  [warning] {run_dir.name}: pred poses ({len(pr_poses)}) != "
                f"min(ref={len(gt_poses)}, max_frames={max_f})"
            )
        est_pts = np.array([p.pose[:3, 3] for p in pr_poses], dtype=np.float64)
        ref_pts = np.array([p.pose[:3, 3] for p in gt_poses], dtype=np.float64)
        t_umeyama, umeyama_stats = compute_umeyama_se3(est_pts, ref_pts)
        transforms["umeyama"] = umeyama_stats
        if export_mesh:
            _export_aligned_mesh(run_dir, "umeyama", t_umeyama)

    if need_icp:
        if "umeyama" in transforms:
            init_t = np.asarray(transforms["umeyama"]["matrix"], dtype=np.float64)
            init_from = "umeyama"
        else:
            init_t = np.identity(4, dtype=np.float64)
            init_from = "identity"
        ref_cloud = ref_pcd if ref_pcd is not None else prepare_icp_cloud(ref_mesh_path, voxel_size)
        pred_cloud = prepare_icp_cloud(mesh_path, voxel_size)
        t_icp, icp_stats = compute_icp_alignment(pred_cloud, ref_cloud, init_t, voxel_size, icp_dist, icp_max_iter)
        icp_stats["init_from"] = init_from
        transforms["icp"] = icp_stats
        if export_mesh:
            _export_aligned_mesh(run_dir, "icp", t_icp)

    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "run_hash": run_dir.name,
        "created_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pred_mesh": str(mesh_path), "pred_traj": str(traj_path) if traj_path.is_file() else None,
        "ref_mesh": str(ref_mesh_path), "ref_traj": str(ref_traj_resolved) if ref_traj_resolved else None,
        "config": config_summary, "transforms": transforms,
    }
    _write_json_atomic(out_path, payload)
    return {**payload, "cached": False}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute Umeyama SE(3) and optional ICP alignment into <run_dir>/alignment.json."
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="Run dir or scene dir of runs.")
    parser.add_argument("--ref-mesh", required=True, type=Path, help="Reference/GT mesh path.")
    parser.add_argument("--ref-traj", default=None, type=Path, help="Reference/GT trajectory log path.")
    parser.add_argument("--icp", action="store_true", help="Run ICP after Umeyama (or from I4 if no --ref-traj).")
    parser.add_argument("--voxel-size", type=float, default=0.02, help="ICP voxel downsample size (m).")
    parser.add_argument("--icp-dist", type=float, default=0.05, help="ICP max correspondence distance (m).")
    parser.add_argument("--icp-max-iter", type=int, default=50, help="ICP max iterations.")
    parser.add_argument("--export-mesh", action="store_true", help="Also write aligned_*.ply files.")
    parser.add_argument("--force", action="store_true", help="Recompute existing alignment.json entries.")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.ref_traj is None and not args.icp:
        raise SystemExit("Error: pass --ref-traj for Umeyama alignment, --icp for ICP, or both.")
    run_dirs = discover_run_dirs(args.output_dir)
    ref_pcd = prepare_icp_cloud(args.ref_mesh.expanduser().resolve(), args.voxel_size) if args.icp else None

    print(f"Aligning {len(run_dirs)} run(s) -> {args.ref_mesh}")
    print(f"{'run_hash':<14} {'status':<8} {'ate_rmse':>10} {'icp_fit':>9} {'icp_rmse':>10}  stages")
    print("-" * 80)
    for run_dir in run_dirs:
        res = align_run_dir(
            run_dir=run_dir,
            ref_mesh_path=args.ref_mesh,
            ref_traj_path=args.ref_traj,
            use_icp=args.icp,
            voxel_size=args.voxel_size,
            icp_dist=args.icp_dist,
            icp_max_iter=args.icp_max_iter,
            export_mesh=args.export_mesh,
            force=args.force,
            ref_pcd=ref_pcd,
        )
        tr = res.get("transforms", {})
        ate = f"{tr['umeyama']['ate_rmse_m']:.4f}m" if "umeyama" in tr else "-"
        fit = f"{tr['icp']['fitness']:.4f}" if "icp" in tr else "-"
        icp_rmse = f"{tr['icp']['inlier_rmse_m']:.4f}m" if "icp" in tr else "-"
        stages = (res.get("config") or {}).get("stages_enabled") or ["minimal"]
        tag = "cached" if res.get("cached") else "built"
        print(f"{res['run_hash']:<14} {tag:<8} {ate:>10} {fit:>9} {icp_rmse:>10}  {','.join(stages)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
