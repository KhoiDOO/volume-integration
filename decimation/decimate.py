#!/usr/bin/env python3
"""Decimate reconstructed mesh.ply via pymeshlab planar-aware QEM -> decimated.ply."""

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import pymeshlab

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from metrics.align import discover_run_dirs  # noqa: E402

DECIMATED_FILENAME = "decimated.ply"
META_FILENAME = "decimation.json"
DEFAULT_QEM_PARAMS: Dict[str, Any] = {
    "qualitythr": 0.3,
    "preserveboundary": True,
    "boundaryweight": 1.0,
    "preservenormal": True,
    "planarquadric": True,
    "planarweight": 0.001,
    "autoclean": True,
}


def apply_quadric_decimation(
    mesh_path: Path,
    out_path: Path,
    target_perc: float,
    qem_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run pymeshlab quadric edge collapse and write binary PLY atomically."""
    if not (0.0 < target_perc <= 1.0):
        raise ValueError(f"target_perc must be in (0, 1], got {target_perc}")
    params = dict(DEFAULT_QEM_PARAMS)
    if qem_params:
        params.update(qem_params)

    t0 = time.time()
    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(str(mesh_path))
    raw_m = ms.current_mesh()
    raw_verts = int(raw_m.vertex_number())
    raw_faces = int(raw_m.face_number())
    has_color = bool(raw_m.has_vertex_color())

    ms.meshing_decimation_quadric_edge_collapse(targetperc=float(target_perc), **params)
    dec_m = ms.current_mesh()
    dec_verts = int(dec_m.vertex_number())
    dec_faces = int(dec_m.face_number())

    tmp_path = out_path.with_name(f".{out_path.stem}.tmp{out_path.suffix}")
    ms.save_current_mesh(
        str(tmp_path),
        binary=True,
        save_vertex_color=has_color,
        save_vertex_normal=True,
    )
    os.replace(tmp_path, out_path)
    elapsed = time.time() - t0

    return {
        "raw_vertices": raw_verts,
        "raw_faces": raw_faces,
        "decimated_vertices": dec_verts,
        "decimated_faces": dec_faces,
        "raw_bytes": int(mesh_path.stat().st_size),
        "decimated_bytes": int(out_path.stat().st_size),
        "has_vertex_color": bool(dec_m.has_vertex_color()),
        "elapsed_sec": float(elapsed),
    }


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def decimate_run_dir(
    run_dir: Path,
    target_perc: float,
    qem_params: Optional[Dict[str, Any]] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Decimate <run_dir>/mesh.ply -> decimated.ply and save decimation.json."""
    run_dir = run_dir.expanduser().resolve()
    mesh_path = run_dir / "mesh.ply"
    out_path = run_dir / DECIMATED_FILENAME
    meta_path = run_dir / META_FILENAME

    if not mesh_path.is_file():
        raise FileNotFoundError(f"Reconstructed mesh not found: {mesh_path}")

    if not force and out_path.is_file() and meta_path.is_file():
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        return {**cached, "status": "cached"}

    params = dict(DEFAULT_QEM_PARAMS)
    if qem_params:
        params.update(qem_params)

    chosen_p = float(target_perc)
    dec_stats = apply_quadric_decimation(mesh_path, out_path, chosen_p, qem_params=params)
    payload: Dict[str, Any] = {
        "schema_version": 1,
        "run_hash": run_dir.name,
        "created_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "input_mesh": str(mesh_path),
        "output_mesh": str(out_path),
        "target_perc": chosen_p,
        "qem_params": params,
        "stats": dec_stats,
    }
    _write_json_atomic(meta_path, payload)
    return {**payload, "status": "built"}


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fast planar-aware QEM decimation of mesh.ply into decimated.ply."
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="Run dir or scene dir of runs.")
    parser.add_argument("--target-perc", required=True, type=float, help="Fraction of faces to keep in (0, 1].")
    parser.add_argument("--planar-weight", type=float, default=0.001, help="Planar quadric weight.")
    parser.add_argument("--quality-thr", type=float, default=0.3, help="Minimum triangle quality threshold.")
    parser.add_argument("--no-planar", action="store_true", help="Disable planarquadric.")
    parser.add_argument("--no-preserve-normal", action="store_true", help="Disable preservenormal.")
    parser.add_argument("--no-preserve-boundary", action="store_true", help="Disable preserveboundary.")
    parser.add_argument("--force", action="store_true", help="Recompute existing decimated.ply.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    qem_params = {
        "qualitythr": float(args.quality_thr),
        "preserveboundary": not args.no_preserve_boundary,
        "boundaryweight": 1.0,
        "preservenormal": not args.no_preserve_normal,
        "planarquadric": not args.no_planar,
        "planarweight": float(args.planar_weight),
        "autoclean": True,
    }
    run_dirs = discover_run_dirs(args.output_dir)
    print(f"Decimating {len(run_dirs)} run(s) | target_perc={args.target_perc}")
    print(f"{'run_hash':<14} {'status':<8} {'perc':>8} {'faces':>19} {'size_mb':>15} {'time':>7}")
    print("-" * 76)
    for run_dir in run_dirs:
        res = decimate_run_dir(
            run_dir=run_dir,
            target_perc=args.target_perc,
            qem_params=qem_params,
            force=args.force,
        )
        st = res["stats"]
        faces_str = f"{st['raw_faces']:,}->{st['decimated_faces']:,}"
        mb_str = f"{st['raw_bytes']/1e6:.1f}->{st['decimated_bytes']/1e6:.1f}"
        print(
            f"{res['run_hash']:<14} {res['status']:<8} {res['target_perc']:>8.4f} "
            f"{faces_str:>19} {mb_str:>15} {st['elapsed_sec']:>6.1f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
