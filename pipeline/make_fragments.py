import math
import multiprocessing
from os.path import join
from typing import Dict, List, Tuple

import numpy as np
import open3d as o3d
from omegaconf import DictConfig

from cache.store import (
    is_non_empty_file,
    make_clean_folder,
    read_stage_manifest,
    write_stage_manifest,
)
from pipeline.io_utils import (
    get_rgbd_file_lists,
    limit_open3d_threads,
    load_intrinsic,
    read_rgbd_image,
)
from pipeline.pose_init import initialize_opencv, pose_estimation_5pt
from pipeline.posegraph import run_posegraph_optimization

TEMPLATE_FRAG_RAW = "fragment_raw_%03d.json"
TEMPLATE_FRAG_USED = "fragment_used_%03d.json"
TEMPLATE_FRAG_PLY = "fragment_%03d.ply"


def _register_one_rgbd_pair(
    s: int,
    t: int,
    color_files: List[str],
    depth_files: List[str],
    intrinsic: o3d.camera.PinholeCameraIntrinsic,
    with_opencv: bool,
    cfg: DictConfig,
) -> Tuple[bool, np.ndarray, np.ndarray]:
    source_rgbd = read_rgbd_image(color_files[s], depth_files[s], True, cfg)
    target_rgbd = read_rgbd_image(color_files[t], depth_files[t], True, cfg)

    option = o3d.pipelines.odometry.OdometryOption()
    option.depth_diff_max = float(cfg.odometry.depth_diff_max)

    if abs(s - t) != 1:
        if with_opencv:
            success_5pt, odo_init = pose_estimation_5pt(
                source_rgbd,
                target_rgbd,
                intrinsic,
                depth_max=float(cfg.odometry.depth_max),
                nfeatures=int(cfg.odometry.orb_nfeatures),
                essential_prob=float(cfg.odometry.essential_prob),
                essential_threshold=float(cfg.odometry.essential_threshold),
                ransac_max_iter=int(cfg.odometry.ransac3d_max_iter),
                ransac_max_distance=float(cfg.odometry.ransac3d_max_distance),
                ransac_n_sample=int(cfg.odometry.ransac3d_n_sample),
                seed=int(cfg.odometry.ransac3d_seed),
            )
            if success_5pt:
                success, trans, info = o3d.pipelines.odometry.compute_rgbd_odometry(
                    source_rgbd,
                    target_rgbd,
                    intrinsic,
                    odo_init,
                    o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm(),
                    option,
                )
                return bool(success), trans, info
        return False, np.identity(4), np.identity(6)

    success, trans, info = o3d.pipelines.odometry.compute_rgbd_odometry(
        source_rgbd,
        target_rgbd,
        intrinsic,
        np.identity(4),
        o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm(),
        option,
    )
    return bool(success), trans, info


def _build_fragment_posegraph(
    sid: int,
    eid: int,
    color_files: List[str],
    depth_files: List[str],
    fragment_id: int,
    n_fragments: int,
    intrinsic: o3d.camera.PinholeCameraIntrinsic,
    with_opencv: bool,
    cfg: DictConfig,
) -> Tuple[o3d.pipelines.registration.PoseGraph, Dict[str, int]]:
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    pose_graph = o3d.pipelines.registration.PoseGraph()
    trans_odometry = np.identity(4)
    pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(trans_odometry))

    stats = {
        "n_odometry_edges": 0,
        "n_loop_closure_edges": 0,
        "failed_odometry_pairs": 0,
    }
    if eid - sid <= 1:
        print(f"Fragment {fragment_id:03d} / {n_fragments - 1:03d} :: single frame ({sid})")
        return pose_graph, stats

    use_loop = bool(cfg.stages.frag_loop_closure)
    keyframe_step = int(cfg.odometry.n_keyframes_per_n_frame)

    for s in range(sid, eid):
        for t in range(s + 1, eid):
            if t == s + 1:
                print(f"Fragment {fragment_id:03d} / {n_fragments - 1:03d} :: odometry {s} -> {t}")
                success, trans, info = _register_one_rgbd_pair(
                    s, t, color_files, depth_files, intrinsic, with_opencv, cfg
                )
                if not success:
                    print(f"  [warning] Odometry failed for {s} -> {t}; using identity.")
                    trans, info = np.identity(4), np.identity(6)
                    stats["failed_odometry_pairs"] += 1
                trans_odometry = np.dot(trans, trans_odometry)
                pose_graph.nodes.append(
                    o3d.pipelines.registration.PoseGraphNode(np.linalg.inv(trans_odometry))
                )
                pose_graph.edges.append(
                    o3d.pipelines.registration.PoseGraphEdge(
                        s - sid, t - sid, trans, info, uncertain=False
                    )
                )
                stats["n_odometry_edges"] += 1
            elif use_loop and with_opencv and (s % keyframe_step == 0) and (t % keyframe_step == 0):
                success, trans, info = _register_one_rgbd_pair(
                    s, t, color_files, depth_files, intrinsic, with_opencv, cfg
                )
                if success:
                    pose_graph.edges.append(
                        o3d.pipelines.registration.PoseGraphEdge(
                            s - sid, t - sid, trans, info, uncertain=True
                        )
                    )
                    stats["n_loop_closure_edges"] += 1
    return pose_graph, stats


def _integrate_fragment_pcd(
    color_files: List[str],
    depth_files: List[str],
    fragment_id: int,
    pose_graph: o3d.pipelines.registration.PoseGraph,
    intrinsic: o3d.camera.PinholeCameraIntrinsic,
    cfg: DictConfig,
) -> o3d.geometry.PointCloud:
    color_type = (
        o3d.pipelines.integration.TSDFVolumeColorType.RGB8
        if cfg.tsdf.use_color
        else o3d.pipelines.integration.TSDFVolumeColorType.NoColor
    )
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=float(cfg.tsdf.tsdf_cubic_size) / float(cfg.tsdf.resolution),
        sdf_trunc=float(cfg.tsdf.sdf_trunc),
        color_type=color_type,
    )
    n_per_frag = int(cfg.odometry.n_frames_per_fragment)
    for i, node in enumerate(pose_graph.nodes):
        i_abs = fragment_id * n_per_frag + i
        rgbd = read_rgbd_image(color_files[i_abs], depth_files[i_abs], False, cfg)
        volume.integrate(rgbd, intrinsic, np.linalg.inv(node.pose))

    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    pcd = o3d.geometry.PointCloud()
    pcd.points = mesh.vertices
    if cfg.tsdf.use_color and mesh.has_vertex_colors():
        pcd.colors = mesh.vertex_colors
    return pcd


def _process_single_fragment(
    fragment_id: int,
    color_files: List[str],
    depth_files: List[str],
    n_files: int,
    n_fragments: int,
    work_dir: str,
    with_opencv: bool,
    cfg: DictConfig,
) -> Dict[str, int]:
    intrinsic = load_intrinsic(cfg)
    n_per_frag = int(cfg.odometry.n_frames_per_fragment)
    sid = fragment_id * n_per_frag
    eid = min(sid + n_per_frag, n_files)

    pose_graph, stats = _build_fragment_posegraph(
        sid, eid, color_files, depth_files, fragment_id, n_fragments, intrinsic, with_opencv, cfg
    )
    o3d.io.write_pose_graph(join(work_dir, TEMPLATE_FRAG_RAW % fragment_id), pose_graph)

    if cfg.stages.frag_pose_opt and len(pose_graph.edges) > 0:
        pose_graph = run_posegraph_optimization(
            pose_graph,
            max_correspondence_distance=float(cfg.odometry.depth_diff_max),
            preference_loop_closure=float(cfg.odometry.preference_loop_closure_odometry),
            verbose=bool(cfg.runtime.debug_mode),
            edge_prune_threshold=float(cfg.posegraph.edge_prune_threshold),
        )
    o3d.io.write_pose_graph(join(work_dir, TEMPLATE_FRAG_USED % fragment_id), pose_graph)

    pcd = _integrate_fragment_pcd(color_files, depth_files, fragment_id, pose_graph, intrinsic, cfg)
    o3d.io.write_point_cloud(
        join(work_dir, TEMPLATE_FRAG_PLY % fragment_id),
        pcd,
        format="auto",
        write_ascii=False,
        compressed=True,
    )
    return stats


def _is_cached(work_dir: str, n_fragments: int) -> bool:
    manifest = read_stage_manifest(work_dir)
    if manifest is None or manifest.get("n_fragments") != n_fragments:
        return False
    return all(
        is_non_empty_file(join(work_dir, TEMPLATE_FRAG_USED % fid))
        and is_non_empty_file(join(work_dir, TEMPLATE_FRAG_PLY % fid))
        for fid in range(n_fragments)
    )


def run(cfg: DictConfig, path_dataset: str, work_dir: str) -> Dict:
    color_files, depth_files = get_rgbd_file_lists(path_dataset, max_frames=cfg.data.max_frames)
    n_files = len(color_files)
    n_fragments = int(math.ceil(float(n_files) / int(cfg.odometry.n_frames_per_fragment)))

    if not cfg.runtime.force and _is_cached(work_dir, n_fragments):
        manifest = read_stage_manifest(work_dir) or {}
        print(f"[make_fragments] Reusing cache: {work_dir} ({n_fragments} fragments)")
        return {**manifest, "n_files": n_files, "n_fragments": n_fragments, "cached": True}

    print(
        f"[make_fragments] Building {n_fragments} fragment(s) from {n_files} frame(s) "
        f"(frag_loop_closure={cfg.stages.frag_loop_closure}, "
        f"frag_pose_opt={cfg.stages.frag_pose_opt})"
    )
    make_clean_folder(work_dir)
    with_opencv = initialize_opencv() if cfg.stages.frag_loop_closure else False

    args = [
        (fid, color_files, depth_files, n_files, n_fragments, work_dir, with_opencv, cfg)
        for fid in range(n_fragments)
    ]
    if cfg.runtime.python_multi_threading and n_fragments > 1:
        max_workers = min(max(1, multiprocessing.cpu_count() - 1), n_fragments)
        mp_ctx = multiprocessing.get_context("spawn")
        with mp_ctx.Pool(processes=max_workers, initializer=limit_open3d_threads) as pool:
            frag_stats = pool.starmap(_process_single_fragment, args)
    else:
        frag_stats = [_process_single_fragment(*a) for a in args]

    summary = {
        "n_files": n_files,
        "n_fragments": n_fragments,
        "n_odometry_edges": sum(s["n_odometry_edges"] for s in frag_stats),
        "n_loop_closure_edges": sum(s["n_loop_closure_edges"] for s in frag_stats),
        "failed_odometry_pairs": sum(s["failed_odometry_pairs"] for s in frag_stats),
        "opencv_used": bool(with_opencv),
    }
    write_stage_manifest(work_dir, summary)
    return {**summary, "cached": False}
