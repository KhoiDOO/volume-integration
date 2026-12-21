import os
from os.path import join
from typing import Dict

import numpy as np
import open3d as o3d
import open3d.core as o3c

from pipeline.make_fragments import TEMPLATE_FRAG_USED
from pipeline.refine_registration import REFINED_USED_NAME
from pipeline.utils import (
    get_file_list,
    get_rgbd_file_lists,
    is_non_empty_file,
    load_intrinsic,
    read_stage_manifest,
    write_poses_to_log,
    write_stage_manifest,
)


def run(
    config: Dict,
    make_dir: str,
    refine_dir: str,
    work_dir: str,
    mesh_path: str,
    traj_path: str,
) -> Dict:
    device = o3d.core.Device(str(config["device"]))
    print(
        f"[slac] Running SLAC ({config['slac_method']}) optimization and integration "
        f"on device={device}"
    )

    ply_file_names = get_file_list(make_dir, ".ply")
    if not ply_file_names:
        raise FileNotFoundError(f"No fragment .ply files found in {make_dir}")

    pose_graph_fragment = o3d.io.read_pose_graph(join(refine_dir, REFINED_USED_NAME))
    os.makedirs(work_dir, exist_ok=True)

    n_fragments = len(ply_file_names)
    slac_fallback = False
    use_ctrl_grid = config["slac_method"] == "slac"
    keys_path = ""
    values_path = ""

    if n_fragments < 2 or len(pose_graph_fragment.edges) == 0:
        print(
            f"[slac] WARNING: SLAC optimizer requires >=2 fragments with edges "
            f"(got n_fragments={n_fragments}, n_edges={len(pose_graph_fragment.edges)}). "
            f"Falling back to direct tensor VoxelBlockGrid integration."
        )
        slac_fallback = True
        use_ctrl_grid = False
        pose_graph_updated = pose_graph_fragment
    else:
        slac_params = o3d.t.pipelines.slac.slac_optimizer_params(
            max_iterations=int(config["slac_max_iterations"]),
            voxel_size=float(config["voxel_size"]),
            distance_threshold=float(config["slac_distance_threshold"]),
            fitness_threshold=float(config["slac_fitness_threshold"]),
            regularizer_weight=float(config["slac_regularizer_weight"]),
            device=device,
            slac_folder=work_dir,
        )
        debug_option = o3d.t.pipelines.slac.slac_debug_option(False, 0)
        subfolder = slac_params.get_subfolder_name()
        os.makedirs(subfolder, exist_ok=True)
        pg_out_path = join(subfolder, "optimized_posegraph_slac.json")
        keys_path = join(subfolder, "ctr_grid_keys.npy")
        values_path = join(subfolder, "ctr_grid_values.npy")

        manifest = read_stage_manifest(subfolder)
        need_opt = (
            config["force"]
            or manifest is None
            or not is_non_empty_file(pg_out_path)
        )
        if use_ctrl_grid:
            need_opt = need_opt or not (
                is_non_empty_file(keys_path) and is_non_empty_file(values_path)
            )

        if need_opt:
            if config["slac_method"] == "rigid":
                pose_graph_updated = (
                    o3d.t.pipelines.slac.run_rigid_optimizer_for_fragments(
                        ply_file_names,
                        pose_graph_fragment,
                        slac_params,
                        debug_option,
                    )
                )
            elif config["slac_method"] == "slac":
                pose_graph_updated, ctrl_grid = (
                    o3d.t.pipelines.slac.run_slac_optimizer_for_fragments(
                        ply_file_names,
                        pose_graph_fragment,
                        slac_params,
                        debug_option,
                    )
                )
                hashmap = ctrl_grid.get_hashmap()
                active_buf_indices = hashmap.active_buf_indices().to(
                    o3d.core.Dtype.Int64
                )
                if active_buf_indices.shape[0] > 0:
                    hashmap.key_tensor()[active_buf_indices].save(keys_path)
                    hashmap.value_tensor()[active_buf_indices].save(values_path)
                else:
                    print(
                        "[slac] WARNING: control grid hashmap has 0 active entries; "
                        "skipping non-rigid deformation."
                    )
                    use_ctrl_grid = False
                    slac_fallback = True
            else:
                raise ValueError(f"Unsupported slac_method: {config['slac_method']}")
            o3d.io.write_pose_graph(pg_out_path, pose_graph_updated)
            write_stage_manifest(
                subfolder,
                {
                    "n_fragments": n_fragments,
                    "slac_method": config["slac_method"],
                    "has_ctrl_grid": bool(use_ctrl_grid),
                },
            )
        else:
            print(f"[slac] Reusing SLAC optimization cache: {subfolder}")
            pose_graph_updated = o3d.io.read_pose_graph(pg_out_path)
            use_ctrl_grid = bool(manifest.get("has_ctrl_grid", use_ctrl_grid))

    color_files, depth_files = get_rgbd_file_lists(
        config["path_dataset"], max_frames=config.get("max_frames")
    )
    intrinsic = load_intrinsic(config)
    fx, fy = intrinsic.get_focal_length()
    cx, cy = intrinsic.get_principal_point()
    intrinsic_t = o3d.core.Tensor(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=o3c.float64
    )

    voxel_size = float(config["tsdf_cubic_size"]) / 512.0
    trunc_voxel_multiplier = float(config["sdf_trunc"]) / voxel_size

    if config["use_color"]:
        voxel_grid = o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight", "color"),
            attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
            attr_channels=((1), (1), (3)),
            voxel_size=voxel_size,
            block_resolution=16,
            block_count=int(config["slac_block_count"]),
            device=device,
        )
    else:
        voxel_grid = o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight"),
            attr_dtypes=(o3c.float32, o3c.float32),
            attr_channels=((1), (1)),
            voxel_size=voxel_size,
            block_resolution=16,
            block_count=int(config["slac_block_count"]),
            device=device,
        )

    ctr_grid = None
    if use_ctrl_grid and is_non_empty_file(keys_path) and is_non_empty_file(values_path):
        ctr_grid_keys = o3d.core.Tensor.load(keys_path)
        ctr_grid_values = o3d.core.Tensor.load(values_path)
        # Open3D's run_slac_optimizer_for_fragments uses a fixed 3.0 / 8.0 control grid cell size.
        ctr_grid = o3d.t.pipelines.slac.control_grid(
            3.0 / 8.0,
            ctr_grid_keys.to(device),
            ctr_grid_values.to(device),
            device,
        )

    depth_scale = float(config["depth_scale"])
    depth_max = float(config["depth_max"])
    n_per_frag = int(config["n_frames_per_fragment"])
    poses = []
    deform_fallback_frames = 0
    warned_deform_fallback = False

    for i, frag_node in enumerate(pose_graph_updated.nodes):
        frag_pg = o3d.io.read_pose_graph(join(make_dir, TEMPLATE_FRAG_USED % i))
        for frame_id, frame_node in enumerate(frag_pg.nodes):
            k = i * n_per_frag + frame_id
            if k >= len(color_files):
                break
            pose_local = frame_node.pose
            pose = np.dot(frag_node.pose, pose_local)
            extrinsic_local_t = o3d.core.Tensor(np.linalg.inv(pose_local))
            extrinsic_t = o3d.core.Tensor(np.linalg.inv(pose))

            depth = o3d.t.io.read_image(depth_files[k]).to(device)
            if config["use_color"]:
                color = o3d.t.io.read_image(color_files[k]).to(device)
                if ctr_grid is not None:
                    try:
                        rgbd = o3d.t.geometry.RGBDImage(color, depth)
                        rgbd_proj = ctr_grid.deform(
                            rgbd, intrinsic_t, extrinsic_local_t, depth_scale, depth_max
                        )
                        depth_use = rgbd_proj.depth
                        color_use = rgbd_proj.color
                    except RuntimeError as exc:
                        deform_fallback_frames += 1
                        if not warned_deform_fallback:
                            print(
                                f"[slac] WARNING: control-grid deform failed on frame {k} "
                                f"({exc}); falling back to undeformed frames when empty."
                            )
                            warned_deform_fallback = True
                        depth_use, color_use = depth, color
                else:
                    depth_use, color_use = depth, color
                frustum_coords = voxel_grid.compute_unique_block_coordinates(
                    depth_use, intrinsic_t, extrinsic_t, depth_scale, depth_max
                )
                voxel_grid.integrate(
                    frustum_coords,
                    depth_use,
                    color_use,
                    intrinsic_t,
                    extrinsic_t,
                    depth_scale,
                    depth_max,
                    trunc_voxel_multiplier,
                )
            else:
                if ctr_grid is not None:
                    try:
                        depth_use = ctr_grid.deform(
                            depth, intrinsic_t, extrinsic_local_t, depth_scale, depth_max
                        )
                    except RuntimeError as exc:
                        deform_fallback_frames += 1
                        if not warned_deform_fallback:
                            print(
                                f"[slac] WARNING: control-grid deform failed on frame {k} "
                                f"({exc}); falling back to undeformed frames when empty."
                            )
                            warned_deform_fallback = True
                        depth_use = depth
                else:
                    depth_use = depth
                frustum_coords = voxel_grid.compute_unique_block_coordinates(
                    depth_use, intrinsic_t, extrinsic_t, depth_scale, depth_max
                )
                voxel_grid.integrate(
                    frustum_coords,
                    depth_use,
                    intrinsic_t,
                    extrinsic_t,
                    depth_scale,
                    depth_max,
                    trunc_voxel_multiplier,
                )
            poses.append(pose)

    mesh_legacy = (
        voxel_grid.extract_triangle_mesh()
        .to(o3d.core.Device("CPU:0"))
        .to_legacy()
    )
    is_empty = len(mesh_legacy.vertices) == 0 or len(mesh_legacy.triangles) == 0
    if is_empty:
        print("[slac] WARNING: extracted empty mesh.")
        bbox_min = None
        bbox_max = None
    else:
        mesh_legacy.compute_vertex_normals()
        bbox_min = [round(float(x), 4) for x in mesh_legacy.get_min_bound()]
        bbox_max = [round(float(x), 4) for x in mesh_legacy.get_max_bound()]

    os.makedirs(os.path.dirname(os.path.abspath(mesh_path)), exist_ok=True)
    o3d.io.write_triangle_mesh(mesh_path, mesh_legacy, False, True)
    write_poses_to_log(traj_path, poses)

    return {
        "num_frames": len(poses),
        "num_vertices": len(mesh_legacy.vertices),
        "num_triangles": len(mesh_legacy.triangles),
        "has_vertex_colors": bool(mesh_legacy.has_vertex_colors()),
        "has_vertex_normals": bool(mesh_legacy.has_vertex_normals()),
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "is_empty": bool(is_empty),
        "slac_fallback": bool(slac_fallback),
        "deform_fallback_frames": int(deform_fallback_frames),
        "trunc_voxel_multiplier": round(float(trunc_voxel_multiplier), 4),
    }
