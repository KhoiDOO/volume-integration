"""Log-space binary-search solver for Chamfer-constrained QEM target_perc."""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import point_cloud_utils as pcu
import pymeshlab
import trimesh

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from metrics.geometry import sample_mesh_points  # noqa: E402

DEFAULT_QEM_PARAMS: Dict[str, Any] = {
    "qualitythr": 0.3,
    "preserveboundary": True,
    "boundaryweight": 1.0,
    "preservenormal": True,
    "planarquadric": True,
    "planarweight": 0.001,
    "autoclean": True,
}


def find_optimal_target_perc(
    eval_fn: Callable[[float], Tuple[float, int]],
    p_min: float = 0.005,
    p_max: float = 0.50,
    max_error: float = 0.002,
    max_iters: int = 6,
) -> Dict[str, Any]:
    """Find smallest target_perc in [p_min, p_max] with eval_fn(p)[0] <= max_error."""
    if not (0.0 < p_min < p_max <= 1.0):
        raise ValueError(f"Expected 0 < p_min < p_max <= 1, got p_min={p_min}, p_max={p_max}")
    if max_error < 0.0:
        raise ValueError(f"max_error must be non-negative, got {max_error}")
    if max_iters < 1:
        raise ValueError(f"max_iters must be >= 1, got {max_iters}")

    trace: List[Dict[str, Any]] = []

    def _probe(p: float) -> Tuple[float, int]:
        err, n_faces = eval_fn(float(p))
        trace.append({"target_perc": float(p), "chamfer_error_m": float(err), "faces": int(n_faces)})
        return float(err), int(n_faces)

    err_min, faces_min = _probe(p_min)
    if err_min <= max_error:
        return {
            "target_perc": float(p_min),
            "achieved_error_m": err_min,
            "achieved_faces": faces_min,
            "status": "clamped_min",
            "max_error_m": float(max_error),
            "p_min": float(p_min),
            "p_max": float(p_max),
            "trace": trace,
        }

    err_max, faces_max = _probe(p_max)
    if err_max > max_error:
        return {
            "target_perc": float(p_max),
            "achieved_error_m": err_max,
            "achieved_faces": faces_max,
            "status": "clamped_max",
            "max_error_m": float(max_error),
            "p_min": float(p_min),
            "p_max": float(p_max),
            "trace": trace,
        }

    lo, hi = float(p_min), float(p_max)
    best_p, best_err, best_faces = float(p_max), err_max, faces_max

    for _ in range(int(max_iters)):
        p_mid = math.exp(0.5 * (math.log(lo) + math.log(hi)))
        err_mid, faces_mid = _probe(p_mid)
        if err_mid <= max_error:
            hi = p_mid
            best_p, best_err, best_faces = p_mid, err_mid, faces_mid
        else:
            lo = p_mid

    return {
        "target_perc": float(best_p),
        "achieved_error_m": float(best_err),
        "achieved_faces": int(best_faces),
        "status": "converged",
        "max_error_m": float(max_error),
        "p_min": float(p_min),
        "p_max": float(p_max),
        "trace": trace,
    }


def solve_target_perc_for_mesh(
    mesh_path: Path,
    p_min: float = 0.005,
    p_max: float = 0.50,
    max_error: float = 0.002,
    max_iters: int = 6,
    num_points: int = 50_000,
    seed: int = 42,
    qem_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Solve for optimal QEM target_perc keeping Chamfer(decimated, raw) <= max_error."""
    params = dict(DEFAULT_QEM_PARAMS)
    if qem_params:
        params.update(qem_params)

    raw_ms = pymeshlab.MeshSet()
    raw_ms.load_new_mesh(str(mesh_path))
    raw_mesh = raw_ms.current_mesh()
    raw_verts = np.ascontiguousarray(raw_mesh.vertex_matrix(), dtype=np.float64)
    raw_faces = np.ascontiguousarray(raw_mesh.face_matrix(), dtype=np.int32)
    del raw_ms

    if len(raw_verts) == 0 or len(raw_faces) == 0:
        raise ValueError(f"Cannot solve decimation for empty mesh: {mesh_path}")

    raw_trimesh = trimesh.Trimesh(vertices=raw_verts, faces=raw_faces, process=False)
    raw_pts = sample_mesh_points(raw_trimesh, num_points=num_points, seed=seed)

    def _eval_perc(p: float) -> Tuple[float, int]:
        work_ms = pymeshlab.MeshSet()
        work_ms.add_mesh(pymeshlab.Mesh(vertex_matrix=raw_verts, face_matrix=raw_faces))
        work_ms.meshing_decimation_quadric_edge_collapse(targetperc=float(p), **params)
        dec_m = work_ms.current_mesh()
        dec_verts = np.ascontiguousarray(dec_m.vertex_matrix(), dtype=np.float64)
        dec_faces = np.ascontiguousarray(dec_m.face_matrix(), dtype=np.int32)
        del work_ms
        if len(dec_verts) == 0 or len(dec_faces) == 0:
            return float("inf"), 0
        dec_trimesh = trimesh.Trimesh(vertices=dec_verts, faces=dec_faces, process=False)
        dec_pts = np.ascontiguousarray(sample_mesh_points(dec_trimesh, num_points=num_points, seed=seed), dtype=np.float64)
        # Symmetric point-to-mesh Chamfer avoids the ~3 cm Monte Carlo sampling floor
        # of point-to-point Chamfer on room-scale meshes.
        d_d2r, _, _ = pcu.closest_points_on_mesh(dec_pts, raw_verts, raw_faces)
        d_r2d, _, _ = pcu.closest_points_on_mesh(raw_pts, dec_verts, dec_faces)
        err = float(np.mean(d_d2r) + np.mean(d_r2d))
        return err, int(len(dec_faces))

    result = find_optimal_target_perc(
        eval_fn=_eval_perc,
        p_min=p_min,
        p_max=p_max,
        max_error=max_error,
        max_iters=max_iters,
    )
    result["num_points"] = int(num_points)
    result["raw_faces"] = int(len(raw_faces))
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Find optimal QEM target_perc keeping point-to-mesh Chamfer <= max_error."
    )
    parser.add_argument("--mesh", required=True, type=Path, help="Input mesh path (e.g. mesh.ply).")
    parser.add_argument("--max-error", type=float, default=0.002, help="Chamfer tolerance in m.")
    parser.add_argument("--p-min", type=float, default=0.005, help="Lower search bound.")
    parser.add_argument("--p-max", type=float, default=0.50, help="Upper search bound.")
    parser.add_argument("--max-iters", type=int, default=6, help="Max binary-search iterations.")
    parser.add_argument("--num-points", type=int, default=50_000, help="Uniform surface samples.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON path to save solver result.")
    args = parser.parse_args(argv)

    res = solve_target_perc_for_mesh(
        mesh_path=args.mesh.expanduser().resolve(),
        p_min=args.p_min,
        p_max=args.p_max,
        max_error=args.max_error,
        max_iters=args.max_iters,
        num_points=args.num_points,
        seed=args.seed,
    )
    if args.out is not None:
        args.out.expanduser().resolve().write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        f"status={res['status']} | target_perc={res['target_perc']:.6f} | "
        f"faces={res['raw_faces']:,}->{res['achieved_faces']:,} | "
        f"chamfer={res['achieved_error_m']:.6f}m (limit {res['max_error_m']:.6f}m)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
