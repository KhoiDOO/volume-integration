import os
from os.path import join
from typing import Dict

import numpy as np
import open3d as o3d
from omegaconf import DictConfig

from pipeline.io_utils import (
    get_rgbd_file_lists,
    load_intrinsic,
    read_rgbd_image,
    write_poses_to_log,
)
from pipeline.make_fragments import TEMPLATE_FRAG_USED
from pipeline.refine_registration import REFINED_USED_NAME


def _create_tsdf_volume(cfg: DictConfig):
    color_type = (
        o3d.pipelines.integration.TSDFVolumeColorType.RGB8
        if cfg.tsdf.use_color
        else o3d.pipelines.integration.TSDFVolumeColorType.NoColor
    )
    cubic_size = float(cfg.tsdf.tsdf_cubic_size)
    sdf_trunc = float(cfg.tsdf.sdf_trunc)
    resolution = int(cfg.tsdf.resolution)
    volume_type = str(cfg.tsdf.volume_type)

    if volume_type == "scalable":
        return o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=cubic_size / float(resolution),
            sdf_trunc=sdf_trunc,
            color_type=color_type,
        )
    if volume_type == "uniform":
        return o3d.pipelines.integration.UniformTSDFVolume(
            length=cubic_size,
            resolution=resolution,
            sdf_trunc=sdf_trunc,
            color_type=color_type,
        )
    raise ValueError(f"Unsupported tsdf.volume_type: {volume_type}")


def run(
    cfg: DictConfig,
    path_dataset: str,
    make_dir: str,
    refine_dir: str,
    mesh_path: str,
    traj_path: str,
) -> Dict:
    color_files, depth_files = get_rgbd_file_lists(path_dataset, max_frames=cfg.data.max_frames)
    intrinsic = load_intrinsic(cfg)
    volume = _create_tsdf_volume(cfg)

    pose_graph_fragment = o3d.io.read_pose_graph(join(refine_dir, REFINED_USED_NAME))
    n_per_frag = int(cfg.odometry.n_frames_per_fragment)
    poses = []

    print(
        f"[integrate_scene] Integrating {len(color_files)} frame(s) into "
        f"{cfg.tsdf.volume_type} TSDF (tsdf_cubic_size={cfg.tsdf.tsdf_cubic_size}, "
        f"sdf_trunc={cfg.tsdf.sdf_trunc}, use_color={cfg.tsdf.use_color})"
    )
    for fragment_id, frag_node in enumerate(pose_graph_fragment.nodes):
        pose_graph_rgbd = o3d.io.read_pose_graph(join(make_dir, TEMPLATE_FRAG_USED % fragment_id))
        for frame_id, frame_node in enumerate(pose_graph_rgbd.nodes):
            frame_id_abs = fragment_id * n_per_frag + frame_id
            if frame_id_abs >= len(color_files):
                break
            rgbd = read_rgbd_image(color_files[frame_id_abs], depth_files[frame_id_abs], False, cfg)
            pose = np.dot(frag_node.pose, frame_node.pose)
            volume.integrate(rgbd, intrinsic, np.linalg.inv(pose))
            poses.append(pose)

    mesh = volume.extract_triangle_mesh()
    is_empty = len(mesh.vertices) == 0 or len(mesh.triangles) == 0
    if is_empty:
        print(
            f"[integrate_scene] WARNING: extracted empty mesh "
            f"(volume_type={cfg.tsdf.volume_type}, tsdf_cubic_size={cfg.tsdf.tsdf_cubic_size})."
        )
        bbox_min = bbox_max = None
    else:
        mesh.compute_vertex_normals()
        bbox_min = [round(float(x), 4) for x in mesh.get_min_bound()]
        bbox_max = [round(float(x), 4) for x in mesh.get_max_bound()]

    os.makedirs(os.path.dirname(os.path.abspath(mesh_path)), exist_ok=True)
    o3d.io.write_triangle_mesh(mesh_path, mesh, False, True)
    write_poses_to_log(traj_path, poses)

    if cfg.runtime.debug_mode and not is_empty:
        o3d.visualization.draw_geometries([mesh])

    return {
        "num_frames": len(poses),
        "num_vertices": len(mesh.vertices),
        "num_triangles": len(mesh.triangles),
        "has_vertex_colors": bool(mesh.has_vertex_colors()),
        "has_vertex_normals": bool(mesh.has_vertex_normals()),
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "is_empty": bool(is_empty),
    }
