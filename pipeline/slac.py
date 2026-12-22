import os
from os.path import join
from typing import Dict, Optional, Tuple

import numpy as np
import open3d as o3d
import open3d.core as o3c
from omegaconf import DictConfig

from cache.store import is_non_empty_file, read_stage_manifest, write_stage_manifest
from pipeline.io_utils import (
    get_file_list,
    get_rgbd_file_lists,
    load_intrinsic,
    write_poses_to_log,
)
from pipeline.make_fragments import TEMPLATE_FRAG_USED
from pipeline.refine_registration import REFINED_USED_NAME


def run_slac_optimization(
    cfg: DictConfig, make_dir: str, refine_dir: str, work_dir: str
) -> Dict:
    """Optimize fragment pose graph (and optional non-rigid control grid) into cache."""
    device = o3d.core.Device(str(cfg.runtime.device))
    ply_file_names = get_file_list(make_dir, ".ply")
    if not ply_file_names:
        raise FileNotFoundError(f"No fragment .ply files found in {make_dir}")

    pose_graph_fragment = o3d.io.read_pose_graph(join(refine_dir, REFINED_USED_NAME))
    os.makedirs(work_dir, exist_ok=True)
    n_fragments = len(ply_file_names)

    if n_fragments < 2 or len(pose_graph_fragment.edges) == 0:
        print(
            f"[slac] WARNING: need >=2 fragments with edges "
            f"(got {n_fragments}, {len(pose_graph_fragment.edges)}). Falling back."
        )
        summary = {
            "n_fragments": n_fragments,
            "slac_fallback": True,
            "has_ctrl_grid": False,
            "subfolder": "",
            "cached": False,
        }
        return summary

    slac_params = o3d.t.pipelines.slac.slac_optimizer_params(
        max_iterations=int(cfg.slac.max_iterations),
        voxel_size=float(cfg.registration.voxel_size),
        distance_threshold=float(cfg.slac.distance_threshold),
        fitness_threshold=float(cfg.slac.fitness_threshold),
        regularizer_weight=float(cfg.slac.regularizer_weight),
        device=device,
        slac_folder=work_dir,
    )
    subfolder = slac_params.get_subfolder_name()
    os.makedirs(subfolder, exist_ok=True)
    pg_out_path = join(subfolder, "optimized_posegraph_slac.json")
    keys_path = join(subfolder, "ctr_grid_keys.npy")
    values_path = join(subfolder, "ctr_grid_values.npy")
    use_ctrl_grid = cfg.slac.method == "slac"

    manifest = read_stage_manifest(subfolder)
    cache_ok = (
        not cfg.runtime.force
        and manifest is not None
        and is_non_empty_file(pg_out_path)
        and (
            not use_ctrl_grid
            or (is_non_empty_file(keys_path) and is_non_empty_file(values_path))
        )
    )
    if cache_ok:
        print(f"[slac] Reusing SLAC optimization cache: {subfolder}")
        return {**manifest, "subfolder": subfolder, "cached": True}

    debug_option = o3d.t.pipelines.slac.slac_debug_option(False, 0)
    slac_fallback = False
    if cfg.slac.method == "rigid":
        pose_graph_updated = o3d.t.pipelines.slac.run_rigid_optimizer_for_fragments(
            ply_file_names, pose_graph_fragment, slac_params, debug_option
        )
    elif cfg.slac.method == "slac":
        pose_graph_updated, ctrl_grid = o3d.t.pipelines.slac.run_slac_optimizer_for_fragments(
            ply_file_names, pose_graph_fragment, slac_params, debug_option
        )
        hashmap = ctrl_grid.get_hashmap()
        active_idx = hashmap.active_buf_indices().to(o3d.core.Dtype.Int64)
        if active_idx.shape[0] > 0:
            hashmap.key_tensor()[active_idx].save(keys_path)
            hashmap.value_tensor()[active_idx].save(values_path)
        else:
            use_ctrl_grid = False
            slac_fallback = True
    else:
        raise ValueError(f"Unsupported slac.method: {cfg.slac.method}")

    o3d.io.write_pose_graph(pg_out_path, pose_graph_updated)
    summary = {
        "n_fragments": n_fragments,
        "slac_method": str(cfg.slac.method),
        "has_ctrl_grid": bool(use_ctrl_grid),
        "slac_fallback": bool(slac_fallback),
    }
    write_stage_manifest(subfolder, summary)
    return {**summary, "subfolder": subfolder, "cached": False}


def _create_slac_voxel_grid(cfg: DictConfig, device: o3d.core.Device) -> Tuple:
    voxel_size = float(cfg.tsdf.tsdf_cubic_size) / float(cfg.tsdf.resolution)
    trunc_mult = float(cfg.tsdf.sdf_trunc) / voxel_size
    block_res = int(cfg.slac.block_resolution)
    if cfg.tsdf.use_color:
        vbg = o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight", "color"),
            attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
            attr_channels=((1), (1), (3)),
            voxel_size=voxel_size,
            block_resolution=block_res,
            block_count=int(cfg.slac.block_count),
            device=device,
        )
    else:
        vbg = o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight"),
            attr_dtypes=(o3c.float32, o3c.float32),
            attr_channels=((1), (1)),
            voxel_size=voxel_size,
            block_resolution=block_res,
            block_count=int(cfg.slac.block_count),
            device=device,
        )
    return vbg, trunc_mult


def _integrate_slac_frames(
    cfg: DictConfig,
    path_dataset: str,
    make_dir: str,
    pose_graph_updated,
    ctr_grid: Optional[o3d.t.pipelines.slac.control_grid],
    voxel_grid: o3d.t.geometry.VoxelBlockGrid,
    trunc_mult: float,
    device: o3d.core.Device,
) -> Tuple[list, int]:
    color_files, depth_files = get_rgbd_file_lists(path_dataset, max_frames=cfg.data.max_frames)
    intrinsic = load_intrinsic(cfg)
    fx, fy = intrinsic.get_focal_length()
    cx, cy = intrinsic.get_principal_point()
    intrinsic_t = o3d.core.Tensor(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=o3c.float64
    )
    depth_scale = float(cfg.odometry.depth_scale)
    depth_max = float(cfg.odometry.depth_max)
    n_per_frag = int(cfg.odometry.n_frames_per_fragment)
    poses = []
    deform_fallbacks = 0
    warned = False

    for i, frag_node in enumerate(pose_graph_updated.nodes):
        frag_pg = o3d.io.read_pose_graph(join(make_dir, TEMPLATE_FRAG_USED % i))
        for frame_id, frame_node in enumerate(frag_pg.nodes):
            k = i * n_per_frag + frame_id
            if k >= len(color_files):
                break
            pose_local = frame_node.pose
            pose = np.dot(frag_node.pose, pose_local)
            ext_local_t = o3d.core.Tensor(np.linalg.inv(pose_local))
            ext_t = o3d.core.Tensor(np.linalg.inv(pose))
            depth = o3d.t.io.read_image(depth_files[k]).to(device)

            if cfg.tsdf.use_color:
                color = o3d.t.io.read_image(color_files[k]).to(device)
                depth_use, color_use = depth, color
                if ctr_grid is not None:
                    try:
                        proj = ctr_grid.deform(
                            o3d.t.geometry.RGBDImage(color, depth),
                            intrinsic_t, ext_local_t, depth_scale, depth_max,
                        )
                        depth_use, color_use = proj.depth, proj.color
                    except RuntimeError as exc:
                        deform_fallbacks += 1
                        if not warned:
                            print(f"[slac] WARNING: deform failed on frame {k} ({exc}); fallback active.")
                            warned = True
                coords = voxel_grid.compute_unique_block_coordinates(
                    depth_use, intrinsic_t, ext_t, depth_scale, depth_max
                )
                voxel_grid.integrate(
                    coords, depth_use, color_use, intrinsic_t, ext_t,
                    depth_scale, depth_max, trunc_mult,
                )
            else:
                depth_use = depth
                if ctr_grid is not None:
                    try:
                        depth_use = ctr_grid.deform(
                            depth, intrinsic_t, ext_local_t, depth_scale, depth_max
                        )
                    except RuntimeError as exc:
                        deform_fallbacks += 1
                        if not warned:
                            print(f"[slac] WARNING: deform failed on frame {k} ({exc}); fallback active.")
                            warned = True
                coords = voxel_grid.compute_unique_block_coordinates(
                    depth_use, intrinsic_t, ext_t, depth_scale, depth_max
                )
                voxel_grid.integrate(
                    coords, depth_use, intrinsic_t, ext_t,
                    depth_scale, depth_max, trunc_mult,
                )
            poses.append(pose)
    return poses, deform_fallbacks


def run(
    cfg: DictConfig,
    path_dataset: str,
    make_dir: str,
    refine_dir: str,
    work_dir: str,
    mesh_path: str,
    traj_path: str,
) -> Dict:
    device = o3d.core.Device(str(cfg.runtime.device))
    print(f"[slac] Running SLAC ({cfg.slac.method}) on device={device}")
    opt_info = run_slac_optimization(cfg, make_dir, refine_dir, work_dir)
    subfolder = opt_info.get("subfolder", "")

    if opt_info.get("slac_fallback") and not subfolder:
        pose_graph_updated = o3d.io.read_pose_graph(join(refine_dir, REFINED_USED_NAME))
    else:
        pose_graph_updated = o3d.io.read_pose_graph(join(subfolder, "optimized_posegraph_slac.json"))

    ctr_grid = None
    if opt_info.get("has_ctrl_grid") and subfolder:
        keys_path = join(subfolder, "ctr_grid_keys.npy")
        values_path = join(subfolder, "ctr_grid_values.npy")
        if is_non_empty_file(keys_path) and is_non_empty_file(values_path):
            # Open3D's run_slac_optimizer_for_fragments uses a fixed 3.0 / 8.0 control-grid cell size.
            ctr_grid = o3d.t.pipelines.slac.control_grid(
                3.0 / 8.0,
                o3d.core.Tensor.load(keys_path).to(device),
                o3d.core.Tensor.load(values_path).to(device),
                device,
            )

    voxel_grid, trunc_mult = _create_slac_voxel_grid(cfg, device)
    poses, deform_fallbacks = _integrate_slac_frames(
        cfg, path_dataset, make_dir, pose_graph_updated, ctr_grid, voxel_grid, trunc_mult, device
    )

    mesh_legacy = voxel_grid.extract_triangle_mesh().to(o3d.core.Device("CPU:0")).to_legacy()
    is_empty = len(mesh_legacy.vertices) == 0 or len(mesh_legacy.triangles) == 0
    if not is_empty:
        mesh_legacy.compute_vertex_normals()
    os.makedirs(os.path.dirname(os.path.abspath(mesh_path)), exist_ok=True)
    o3d.io.write_triangle_mesh(mesh_path, mesh_legacy, False, True)
    write_poses_to_log(traj_path, poses)

    return {
        "num_frames": len(poses),
        "num_vertices": len(mesh_legacy.vertices),
        "num_triangles": len(mesh_legacy.triangles),
        "is_empty": bool(is_empty),
        "slac_fallback": bool(opt_info.get("slac_fallback", False)),
        "deform_fallback_frames": int(deform_fallbacks),
    }
