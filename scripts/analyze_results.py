#!/usr/bin/env python3
"""Quantitative geometry, trajectory (ATE/RPE), and runtime analyzer for overnight runs."""

import argparse
import json
import os
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from pipeline.utils import read_trajectory

DEFAULT_REPORT_DIR = os.path.join(REPO_ROOT, "output", "_overnight_report")
DATA_ROOT = "/Volumes/koidata/data/redwood"


def _load_latest_results(results_path: str) -> List[Dict]:
    by_id: Dict[str, Dict] = {}
    order: List[str] = []
    if not os.path.isfile(results_path):
        return []
    with open(results_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = rec["id"]
            if cid not in by_id:
                order.append(cid)
            by_id[cid] = rec
    return [by_id[cid] for cid in order]


def _align_se3_first_frame(
    est_poses: List[np.ndarray], ref_poses: List[np.ndarray]
) -> List[np.ndarray]:
    T_align = ref_poses[0] @ np.linalg.inv(est_poses[0])
    return [T_align @ p for p in est_poses]


def _umeyama_se3(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Find rigid R, t minimizing ||R @ src + t - dst||_2 (inputs shape 3xN)."""
    mean_s = np.mean(src, axis=1, keepdims=True)
    mean_d = np.mean(dst, axis=1, keepdims=True)
    H = (src - mean_s) @ (dst - mean_d).T
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt_fix = Vt.copy()
        Vt_fix[-1, :] *= -1.0
        R = Vt_fix.T @ U.T
    t = mean_d - R @ mean_s
    return R, t


def compute_trajectory_metrics(
    est_log: str, ref_log: str
) -> Optional[Dict[str, float]]:
    if not (os.path.isfile(est_log) and os.path.isfile(ref_log)):
        return None
    est_traj = read_trajectory(est_log)
    ref_traj = read_trajectory(ref_log)
    n = min(len(est_traj), len(ref_traj))
    if n < 2:
        return None

    est_poses = [p.pose for p in est_traj[:n]]
    ref_poses = [p.pose for p in ref_traj[:n]]

    # 1) ATE after Umeyama SE(3) alignment on camera centers
    p_est = np.stack([T[:3, 3] for T in est_poses], axis=1)
    p_ref = np.stack([T[:3, 3] for T in ref_poses], axis=1)
    R_u, t_u = _umeyama_se3(p_est, p_ref)
    p_est_aligned = R_u @ p_est + t_u
    errs = np.linalg.norm(p_est_aligned - p_ref, axis=0)
    ate_rmse = float(np.sqrt(np.mean(errs ** 2)))
    ate_max = float(np.max(errs))

    # 2) RPE (1-frame step)
    rpe_trans = []
    rpe_rot_deg = []
    for i in range(n - 1):
        d_est = np.linalg.inv(est_poses[i]) @ est_poses[i + 1]
        d_ref = np.linalg.inv(ref_poses[i]) @ ref_poses[i + 1]
        err_T = np.linalg.inv(d_ref) @ d_est
        rpe_trans.append(float(np.linalg.norm(err_T[:3, 3])))
        c = np.clip((np.trace(err_T[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
        rpe_rot_deg.append(float(np.rad2deg(np.arccos(c))))

    traj_len = float(
        sum(
            np.linalg.norm(est_poses[i + 1][:3, 3] - est_poses[i][:3, 3])
            for i in range(n - 1)
        )
    )
    return {
        "n_frames_compared": n,
        "ate_rmse_m": round(ate_rmse, 5),
        "ate_max_m": round(ate_max, 5),
        "rpe_trans_rmse_m": round(float(np.sqrt(np.mean(np.square(rpe_trans)))), 5),
        "rpe_rot_rmse_deg": round(float(np.sqrt(np.mean(np.square(rpe_rot_deg)))), 4),
        "est_traj_len_m": round(traj_len, 4),
    }


def _find_reference_assets(scene_name: str) -> Tuple[Optional[str], Optional[str]]:
    """Return (ref_traj_log, ref_mesh_or_pcd_ply) if available under DATA_ROOT."""
    mapping = {
        "bedroom": (
            os.path.join(DATA_ROOT, "extract", "BedroomRGBDImages", "bedroom.log"),
            os.path.join(DATA_ROOT, "extract", "BedroomRGBDImages", "bedroom.ply"),
        ),
        "lounge": (
            os.path.join(DATA_ROOT, "extract", "LoungeRGBDImages", "lounge_trajectory.log"),
            os.path.join(DATA_ROOT, "extract", "LoungeRGBDImages", "lounge.ply"),
        ),
        "sample_redwood": (
            os.path.join(DATA_ROOT, "extract", "SampleRedwoodRGBDImages", "trajectory.log"),
            os.path.join(DATA_ROOT, "extract", "SampleRedwoodRGBDImages", "example_tsdf_pcd.ply"),
        ),
        "redwood_livingroom1": (
            os.path.join(DATA_ROOT, "extract", "RedwoodIndoorLivingRoom1", "livingroom1-traj.txt"),
            os.path.join(DATA_ROOT, "extract", "RedwoodIndoorLivingRoom1", "livingroom.ply"),
        ),
    }
    pair = mapping.get(scene_name)
    if not pair:
        return None, None
    traj_p = pair[0] if os.path.isfile(pair[0]) else None
    geo_p = pair[1] if os.path.isfile(pair[1]) else None
    return traj_p, geo_p


def _load_ref_pcd(geo_path: str, n_samples: int = 50000) -> Optional[o3d.geometry.PointCloud]:
    if not geo_path or not os.path.isfile(geo_path):
        return None
    mesh = o3d.io.read_triangle_mesh(geo_path)
    if len(mesh.triangles) > 0:
        return mesh.sample_points_uniformly(number_of_points=min(n_samples, max(5000, len(mesh.vertices))))
    pcd = o3d.io.read_point_cloud(geo_path)
    if len(pcd.points) == 0:
        return None
    if len(pcd.points) > n_samples:
        idx = np.random.default_rng(0).choice(len(pcd.points), size=n_samples, replace=False)
        pcd = pcd.select_by_index(idx.tolist())
    return pcd


def compute_mesh_metrics(
    mesh_path: str,
    est_log: Optional[str],
    ref_log: Optional[str],
    ref_pcd: Optional[o3d.geometry.PointCloud],
    bidirectional: bool = False,
    n_samples: int = 40000,
) -> Dict:
    if not mesh_path or not os.path.isfile(mesh_path):
        return {"missing": True}
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    n_v = len(mesh.vertices)
    n_t = len(mesh.triangles)
    if n_v == 0 or n_t == 0:
        return {
            "num_vertices": n_v,
            "num_triangles": n_t,
            "is_empty": True,
            "file_size_mb": round(os.path.getsize(mesh_path) / (1024 * 1024), 2),
        }

    area = float(mesh.get_surface_area())
    bmin = mesh.get_min_bound()
    bmax = mesh.get_max_bound()
    ext = bmax - bmin
    non_manifold_edges = len(mesh.get_non_manifold_edges(allow_boundary_edges=True))

    out = {
        "num_vertices": n_v,
        "num_triangles": n_t,
        "is_empty": False,
        "has_colors": bool(mesh.has_vertex_colors()),
        "has_normals": bool(mesh.has_vertex_normals()),
        "surface_area_m2": round(area, 3),
        "bbox_extents_m": [round(float(x), 3) for x in ext],
        "non_manifold_edges": int(non_manifold_edges),
        "file_size_mb": round(os.path.getsize(mesh_path) / (1024 * 1024), 2),
    }

    if ref_pcd is not None and est_log and ref_log and os.path.isfile(est_log) and os.path.isfile(ref_log):
        est_traj = read_trajectory(est_log)
        ref_traj = read_trajectory(ref_log)
        if len(est_traj) > 0 and len(ref_traj) > 0:
            T_align = ref_traj[0].pose @ np.linalg.inv(est_traj[0].pose)
            est_pcd = mesh.sample_points_uniformly(number_of_points=min(n_samples, max(5000, n_v)))
            est_pcd.transform(T_align)
            d_est_to_ref = np.asarray(est_pcd.compute_point_cloud_distance(ref_pcd))
            out["dist_to_ref_median_m"] = round(float(np.median(d_est_to_ref)), 4)
            out["dist_to_ref_p95_m"] = round(float(np.percentile(d_est_to_ref, 95)), 4)
            out["dist_to_ref_mean_m"] = round(float(np.mean(d_est_to_ref)), 4)
            if bidirectional:
                d_ref_to_est = np.asarray(ref_pcd.compute_point_cloud_distance(est_pcd))
                out["dist_ref_to_est_median_m"] = round(float(np.median(d_ref_to_est)), 4)
                out["chamfer_m"] = round(
                    float(np.mean(d_est_to_ref) + np.mean(d_ref_to_est)) / 2.0, 4
                )
    return out


def _get_disk_usage(path: str) -> str:
    try:
        out = subprocess.check_output(["du", "-sh", path], text=True).strip()
        return out.split()[0]
    except Exception:
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze overnight benchmark results.")
    parser.add_argument("--report_dir", type=str, default=DEFAULT_REPORT_DIR)
    args = parser.parse_args()

    results_path = os.path.join(args.report_dir, "results.jsonl")
    records = _load_latest_results(results_path)
    if not records:
        print(f"No records found in {results_path}")
        return 1

    # Cache reference assets per scene
    ref_cache: Dict[str, Tuple[Optional[str], Optional[o3d.geometry.PointCloud]]] = {}
    enriched: List[Dict] = []

    for rec in records:
        item = dict(rec)
        outputs = rec.get("outputs") or {}
        mesh_path = outputs.get("mesh")
        traj_path = outputs.get("trajectory")
        scene = None
        if mesh_path:
            # ./output/<scene>/<stem>.ply
            scene = os.path.basename(os.path.dirname(os.path.abspath(mesh_path)))
        item["scene"] = scene

        if scene and scene not in ref_cache:
            r_log, r_geo = _find_reference_assets(scene)
            r_pcd = _load_ref_pcd(r_geo) if r_geo else None
            ref_cache[scene] = (r_log, r_pcd)

        if rec.get("status") in ("ok", "warning") and scene:
            r_log, r_pcd = ref_cache[scene]
            is_full = "full" in rec["id"]
            item["traj_metrics"] = compute_trajectory_metrics(traj_path, r_log) if (traj_path and r_log) else None
            item["mesh_metrics"] = compute_mesh_metrics(
                mesh_path, traj_path, r_log, r_pcd, bidirectional=is_full
            )
        enriched.append(item)

    # Save enriched JSON
    enriched_path = os.path.join(args.report_dir, "analysis.json")
    with open(enriched_path, "w", encoding="utf-8") as f:
        json.dump(enriched, f, indent=2)

    # Compute pairwise pose_opt True vs False trajectory divergence
    pairs = [
        ("bedroom_300", "bedroom_baseline", "bedroom_poseOptFalse"),
        ("bedroom_600", "bedroom_600_poseOptTrue", "bedroom_600_poseOptFalse"),
        ("lounge_500", "lounge_500_poseOptTrue", "lounge_500_poseOptFalse"),
        ("lounge_full", "lounge_full_poseOptTrue", "lounge_full_poseOptFalse"),
        ("jack_jack", "jack_jack_poseOptTrue", "jack_jack_poseOptFalse"),
        ("sample_redwood", "sample_poseOptTrue", "sample_poseOptFalse"),
        ("livingroom1_500", "livingroom1_500_poseOptTrue", "livingroom1_500_poseOptFalse"),
    ]
    by_id = {r["id"]: r for r in enriched}
    pairwise_rows = []
    for label, id_a, id_b in pairs:
        if id_a in by_id and id_b in by_id:
            ta = (by_id[id_a].get("outputs") or {}).get("trajectory")
            tb = (by_id[id_b].get("outputs") or {}).get("trajectory")
            if ta and tb:
                m = compute_trajectory_metrics(tb, ta)
                if m:
                    pairwise_rows.append((label, m))

    # Build Markdown summary
    status_counts: Dict[str, int] = {}
    for r in enriched:
        s = r.get("status", "unknown")
        status_counts[s] = status_counts.get(s, 0) + 1

    output_du = _get_disk_usage(os.path.join(REPO_ROOT, "output"))
    lines = [
        "# Overnight Volume-Integration Analysis Report",
        "",
        f"- **Total unique cases:** {len(enriched)}",
        f"- **Statuses:** {json.dumps(status_counts)}",
        f"- **Total `./output/` disk usage:** `{output_du}`",
        "",
        "## Case-by-Case Results",
        "",
        "| Case ID | Group | Status | Time (s) | Verts | Tris | Area (m^2) | ATE RMSE (m) | RPE (m / deg) | Med->Ref (m) | P95->Ref (m) | Cache (M/R/F) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    for r in enriched:
        mm = r.get("mesh_metrics") or {}
        tm = r.get("traj_metrics") or {}
        st = r.get("stats") or {}
        c_m = "C" if (st.get("make_fragments") or {}).get("cached") else "-"
        c_r = "C" if (st.get("register_fragments") or {}).get("cached") else "-"
        c_f = "C" if (st.get("refine_registration") or {}).get("cached") else "-"
        rpe_str = (
            f"{tm['rpe_trans_rmse_m']:.4f} / {tm['rpe_rot_rmse_deg']:.2f}"
            if "rpe_trans_rmse_m" in tm
            else "—"
        )
        lines.append(
            f"| `{r['id']}` | {r['group']} | **{r['status']}** | {r['elapsed_sec']:.1f} | "
            f"{mm.get('num_vertices', '—')} | {mm.get('num_triangles', '—')} | "
            f"{mm.get('surface_area_m2', '—')} | "
            f"{tm.get('ate_rmse_m', '—')} | {rpe_str} | "
            f"{mm.get('dist_to_ref_median_m', '—')} | {mm.get('dist_to_ref_p95_m', '—')} | "
            f"{c_m}/{c_r}/{c_f} |"
        )

    if pairwise_rows:
        lines += [
            "",
            "## Pairwise Divergence: `pose_opt=False` vs `pose_opt=True`",
            "",
            "| Dataset Slice | Frames | ATE RMSE (m) | ATE Max (m) | RPE Trans (m) | RPE Rot (deg) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for label, m in pairwise_rows:
            lines.append(
                f"| `{label}` | {m['n_frames_compared']} | {m['ate_rmse_m']:.5f} | "
                f"{m['ate_max_m']:.5f} | {m['rpe_trans_rmse_m']:.5f} | {m['rpe_rot_rmse_deg']:.4f} |"
            )

    failures = [r for r in enriched if r.get("status") not in ("ok",)]
    if failures:
        lines += ["", "## Warnings & Failures", ""]
        for r in failures:
            lines.append(f"- **`{r['id']}` ({r['status']})**: `{r.get('error_summary', '').splitlines()[-1] if r.get('error_summary') else ''}`")

    summary_path = os.path.join(args.report_dir, "summary.md")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Wrote {summary_path} and {enriched_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
