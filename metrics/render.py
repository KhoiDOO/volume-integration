#!/usr/bin/env python3
"""Render unlit views of ICP-aligned full-res mesh.ply along a reference trajectory."""

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import open3d as o3d
import open3d.core as o3c
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from metrics.align import ALIGNMENT_FILENAME, discover_run_dirs  # noqa: E402
from pipeline.io_utils import read_trajectory  # noqa: E402

RENDERS_DIRNAME = "renders"
META_FILENAME = "meta.json"


def load_icp_transform(run_dir: Path) -> np.ndarray:
    """Strictly load transforms.icp.matrix from <run_dir>/alignment.json."""
    align_path = run_dir / ALIGNMENT_FILENAME
    if not align_path.is_file():
        raise FileNotFoundError(
            f"Missing {align_path}. Run `python -m metrics.align --icp` first."
        )
    data = json.loads(align_path.read_text(encoding="utf-8"))
    icp_entry = (data.get("transforms") or {}).get("icp")
    if not isinstance(icp_entry, dict) or "matrix" not in icp_entry:
        raise ValueError(
            f"Missing transforms.icp in {align_path}. Run `python -m metrics.align --icp` first."
        )
    matrix = np.asarray(icp_entry["matrix"], dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"Expected 4x4 ICP matrix in {align_path}, got shape {matrix.shape}")
    return matrix


def load_pinhole_intrinsic(intrinsic_path: Optional[Path] = None) -> o3d.camera.PinholeCameraIntrinsic:
    """Load camera intrinsic JSON, or fall back to PrimeSenseDefault."""
    if intrinsic_path is not None:
        resolved = intrinsic_path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Intrinsic file not found: {resolved}")
        return o3d.io.read_pinhole_camera_intrinsic(str(resolved))
    return o3d.camera.PinholeCameraIntrinsic(
        o3d.camera.PinholeCameraIntrinsicParameters.PrimeSenseDefault
    )


def build_raycasting_scene(
    mesh_path: Path, transform: np.ndarray
) -> Tuple[o3d.t.geometry.RaycastingScene, np.ndarray, np.ndarray]:
    """Load full-resolution mesh.ply, apply SE(3) transform in memory, register in Embree scene."""
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        raise ValueError(f"Mesh is empty: {mesh_path}")
    if not mesh.has_vertex_colors():
        raise ValueError(f"Mesh has no vertex colors: {mesh_path}")

    mesh.transform(np.asarray(transform, dtype=np.float64))
    triangles = np.asarray(mesh.triangles, dtype=np.int32)
    vertex_colors = np.asarray(mesh.vertex_colors, dtype=np.float32)

    tmesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(tmesh)
    return scene, triangles, vertex_colors


def render_view(
    scene: o3d.t.geometry.RaycastingScene,
    triangles: np.ndarray,
    vertex_colors: np.ndarray,
    intrinsic_t: o3c.Tensor,
    c2w_pose: np.ndarray,
    width: int,
    height: int,
    bg_color: Tuple[int, int, int] = (0, 0, 0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cast pinhole rays and return (rgb_uint8, mask_uint8, depth_float32)."""
    extrinsic_t = o3c.Tensor(np.linalg.inv(np.asarray(c2w_pose, dtype=np.float64)), dtype=o3c.float64)
    rays = scene.create_rays_pinhole(
        intrinsic_matrix=intrinsic_t,
        extrinsic_matrix=extrinsic_t,
        width_px=int(width),
        height_px=int(height),
    )
    ans = scene.cast_rays(rays)
    pids = ans["primitive_ids"].numpy()
    uvs = ans["primitive_uvs"].numpy()
    t_hit = ans["t_hit"].numpy()

    hit = pids != scene.INVALID_ID
    rgb = np.empty((int(height), int(width), 3), dtype=np.uint8)
    rgb[:] = np.asarray(bg_color, dtype=np.uint8)
    mask = np.zeros((int(height), int(width)), dtype=np.uint8)
    depth = np.zeros((int(height), int(width)), dtype=np.float32)

    if np.any(hit):
        hit_tris = triangles[pids[hit]]
        u = uvs[hit, 0:1]
        v = uvs[hit, 1:2]
        w = 1.0 - u - v
        interp = (
            w * vertex_colors[hit_tris[:, 0]]
            + u * vertex_colors[hit_tris[:, 1]]
            + v * vertex_colors[hit_tris[:, 2]]
        )
        rgb[hit] = np.clip(np.rint(interp * 255.0), 0.0, 255.0).astype(np.uint8)
        mask[hit] = 255
        depth[hit] = t_hit[hit]
    return rgb, mask, depth


def _parse_bg_color(text: str) -> Tuple[int, int, int]:
    parts = [int(p.strip()) for p in text.split(",")]
    if len(parts) != 3 or any(p < 0 or p > 255 for p in parts):
        raise ValueError(f"Invalid --bg-color '{text}'. Expected R,G,B in 0..255.")
    return (parts[0], parts[1], parts[2])


def _cache_valid(
    out_dir: Path,
    frame_indices: List[int],
    stride: int,
    width: int,
    height: int,
    save_depth: bool,
    bg_color: Tuple[int, int, int],
) -> Optional[Dict[str, Any]]:
    meta_path = out_dir / META_FILENAME
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        meta.get("align") != "icp"
        or meta.get("stride") != int(stride)
        or meta.get("width") != int(width)
        or meta.get("height") != int(height)
        or meta.get("frame_indices") != frame_indices
        or list(meta.get("bg_color", [])) != list(bg_color)
        or (save_depth and not meta.get("save_depth", False))
    ):
        return None
    for idx in frame_indices:
        if not (out_dir / "color" / f"{idx:05d}.png").is_file():
            return None
        if not (out_dir / "mask" / f"{idx:05d}.png").is_file():
            return None
        if save_depth and not (out_dir / "depth" / f"{idx:05d}.png").is_file():
            return None
    return meta


def render_run_dir(
    run_dir: Path,
    ref_traj_path: Path,
    stride: int = 30,
    width: int = 640,
    height: int = 480,
    intrinsic_path: Optional[Path] = None,
    max_frames: Optional[int] = None,
    save_depth: bool = False,
    depth_scale: float = 1000.0,
    bg_color: Tuple[int, int, int] = (0, 0, 0),
    force: bool = False,
) -> Dict[str, Any]:
    """Render ICP-aligned full-res mesh.ply along ref_traj into <run_dir>/renders/."""
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    run_dir = run_dir.expanduser().resolve()
    ref_traj_resolved = ref_traj_path.expanduser().resolve()
    mesh_path = run_dir / "mesh.ply"
    if not mesh_path.is_file():
        raise FileNotFoundError(f"Reconstructed mesh not found: {mesh_path}")
    if not ref_traj_resolved.is_file():
        raise FileNotFoundError(f"Reference trajectory not found: {ref_traj_resolved}")

    icp_matrix = load_icp_transform(run_dir)
    gt_poses = read_trajectory(str(ref_traj_resolved))
    n_total = len(gt_poses) if max_frames is None else min(len(gt_poses), int(max_frames))
    frame_indices = list(range(0, n_total, int(stride)))
    if not frame_indices:
        raise ValueError("No frames selected for rendering.")

    out_dir = run_dir / RENDERS_DIRNAME
    if not force:
        cached = _cache_valid(out_dir, frame_indices, stride, width, height, save_depth, bg_color)
        if cached is not None:
            return {**cached, "status": "cached"}

    t0 = time.time()
    color_dir, mask_dir, depth_dir = out_dir / "color", out_dir / "mask", out_dir / "depth"
    color_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    if save_depth:
        depth_dir.mkdir(parents=True, exist_ok=True)

    intrinsic = load_pinhole_intrinsic(intrinsic_path)
    k_mat = np.asarray(intrinsic.intrinsic_matrix, dtype=np.float64)
    intrinsic_t = o3c.Tensor(k_mat, dtype=o3c.float64)
    scene, triangles, vertex_colors = build_raycasting_scene(mesh_path, icp_matrix)

    coverages: List[float] = []
    for idx in frame_indices:
        rgb, mask, depth = render_view(
            scene, triangles, vertex_colors, intrinsic_t, gt_poses[idx].pose, width, height, bg_color
        )
        Image.fromarray(rgb).save(color_dir / f"{idx:05d}.png")
        Image.fromarray(mask).save(mask_dir / f"{idx:05d}.png")
        if save_depth:
            depth_u16 = np.clip(np.rint(depth * float(depth_scale)), 0, 65535).astype(np.uint16)
            Image.fromarray(depth_u16).save(depth_dir / f"{idx:05d}.png")
        coverages.append(float(np.mean(mask > 0)))

    meta: Dict[str, Any] = {
        "schema_version": 1, "run_hash": run_dir.name,
        "created_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "align": "icp", "mesh_path": str(mesh_path), "ref_traj": str(ref_traj_resolved),
        "width": int(width), "height": int(height), "intrinsic_matrix": k_mat.tolist(),
        "stride": int(stride), "frame_indices": frame_indices, "num_views": len(frame_indices),
        "save_depth": bool(save_depth), "depth_scale": float(depth_scale),
        "bg_color": list(bg_color), "mean_coverage": float(np.mean(coverages)),
        "elapsed_sec": float(time.time() - t0),
    }
    tmp = out_dir / f"{META_FILENAME}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    os.replace(tmp, out_dir / META_FILENAME)
    return {**meta, "status": "built"}


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render unlit views of ICP-aligned full-res mesh.ply via RaycastingScene."
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="Run dir or scene dir of runs.")
    parser.add_argument("--ref-traj", required=True, type=Path, help="Reference/GT trajectory log path.")
    parser.add_argument("--stride", type=int, default=30, help="Frame sampling stride.")
    parser.add_argument("--width", type=int, default=640, help="Rendered image width.")
    parser.add_argument("--height", type=int, default=480, help="Rendered image height.")
    parser.add_argument("--intrinsic", type=Path, default=None, help="Optional intrinsic JSON path.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap.")
    parser.add_argument("--save-depth", action="store_true", help="Also save uint16 depth PNGs.")
    parser.add_argument("--depth-scale", type=float, default=1000.0, help="Scale for saved uint16 depth.")
    parser.add_argument("--bg-color", type=str, default="0,0,0", help="Background RGB (0..255).")
    parser.add_argument("--force", action="store_true", help="Re-render even if cached.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    bg_color = _parse_bg_color(args.bg_color)
    run_dirs = discover_run_dirs(args.output_dir)
    print(f"Rendering {len(run_dirs)} run(s) | align=icp | stride={args.stride} | {args.width}x{args.height}")
    print(f"{'run_hash':<14} {'status':<8} {'views':>6} {'coverage':>10} {'time':>8}")
    print("-" * 52)
    for run_dir in run_dirs:
        res = render_run_dir(
            run_dir=run_dir,
            ref_traj_path=args.ref_traj,
            stride=args.stride,
            width=args.width,
            height=args.height,
            intrinsic_path=args.intrinsic,
            max_frames=args.max_frames,
            save_depth=args.save_depth,
            depth_scale=args.depth_scale,
            bg_color=bg_color,
            force=args.force,
        )
        print(
            f"{res['run_hash']:<14} {res['status']:<8} {res['num_views']:>6} "
            f"{res['mean_coverage']*100:>9.2f}% {res['elapsed_sec']:>7.1f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
