from typing import Dict

import numpy as np
import open3d as o3d

from pipeline.utils import (
    get_rgbd_file_lists,
    load_intrinsic,
    read_rgbd_image,
    read_trajectory,
)


def run(config: Dict, mesh_path: str, traj_path: str) -> Dict:
    if not config["use_color"]:
        print("[color_map] Skipping color_opt because use_color=False.")
        return {"skipped": True}

    color_files, depth_files = get_rgbd_file_lists(
        config["path_dataset"], max_frames=config.get("max_frames")
    )
    traj_poses = read_trajectory(traj_path)
    n_frames = min(len(color_files), len(traj_poses))
    sample_rate = max(1, int(config["color_opt_sample_rate"]))
    keys = list(range(0, n_frames, sample_rate))

    intrinsic = load_intrinsic(config)
    params = []
    rgbd_images = []
    for k in keys:
        rgbd_images.append(
            read_rgbd_image(color_files[k], depth_files[k], False, config)
        )
        p = o3d.camera.PinholeCameraParameters()
        p.intrinsic = intrinsic
        p.extrinsic = np.linalg.inv(traj_poses[k].pose)
        params.append(p)

    camera = o3d.camera.PinholeCameraTrajectory()
    camera.parameters = params

    mesh = o3d.io.read_triangle_mesh(mesh_path)
    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        print("[color_map] WARNING: Skipping color_opt because mesh is empty.")
        return {"skipped": True, "reason": "empty_mesh"}
    if len(keys) == 0:
        print("[color_map] WARNING: Skipping color_opt because no keyframes selected.")
        return {"skipped": True, "reason": "no_keyframes"}

    max_iter = int(config["color_opt_max_iter"])
    non_rigid = bool(config["color_opt_non_rigid"])
    if max_iter == 0:
        print("[color_map] color_opt_max_iter=0; projecting colors with 0 iterations.")

    print(
        f"[color_map] Running {'non-rigid' if non_rigid else 'rigid'} color map "
        f"optimization on {len(keys)} keyframe(s), max_iter={max_iter}"
    )
    if non_rigid:
        mesh, camera = o3d.pipelines.color_map.run_non_rigid_optimizer(
            mesh,
            rgbd_images,
            camera,
            o3d.pipelines.color_map.NonRigidOptimizerOption(
                maximum_iteration=max_iter,
                maximum_allowable_depth=float(config["depth_max"]),
            ),
        )
    else:
        mesh, camera = o3d.pipelines.color_map.run_rigid_optimizer(
            mesh,
            rgbd_images,
            camera,
            o3d.pipelines.color_map.RigidOptimizerOption(maximum_iteration=max_iter),
        )

    o3d.io.write_triangle_mesh(mesh_path, mesh, False, True)
    return {
        "num_keyframes": len(keys),
        "num_vertices": len(mesh.vertices),
        "num_triangles": len(mesh.triangles),
        "has_vertex_colors": bool(mesh.has_vertex_colors()),
    }
