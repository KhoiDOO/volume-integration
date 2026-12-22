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
from pipeline.io_utils import get_file_list, limit_open3d_threads
from pipeline.make_fragments import TEMPLATE_FRAG_PLY, TEMPLATE_FRAG_USED
from pipeline.posegraph import append_posegraph_edge, run_posegraph_optimization
from pipeline.refine_registration import multiscale_icp

GLOBAL_RAW_NAME = "global_raw.json"
GLOBAL_USED_NAME = "global_used.json"


def preprocess_point_cloud(
    pcd: o3d.geometry.PointCloud, cfg: DictConfig
) -> Tuple[o3d.geometry.PointCloud, o3d.pipelines.registration.Feature]:
    voxel_size = float(cfg.registration.voxel_size)
    pcd_down = pcd.voxel_down_sample(voxel_size)
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=voxel_size * float(cfg.registration.normal_radius_mult),
            max_nn=int(cfg.registration.normal_max_nn),
        )
    )
    pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=voxel_size * float(cfg.registration.fpfh_radius_mult),
            max_nn=int(cfg.registration.fpfh_max_nn),
        ),
    )
    return pcd_down, pcd_fpfh


def register_point_cloud_fpfh(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    source_fpfh: o3d.pipelines.registration.Feature,
    target_fpfh: o3d.pipelines.registration.Feature,
    cfg: DictConfig,
) -> Tuple[bool, np.ndarray, np.ndarray]:
    dist = float(cfg.registration.voxel_size) * float(cfg.registration.correspondence_dist_mult)
    if cfg.registration.global_registration == "fgr":
        result = o3d.pipelines.registration.registration_fgr_based_on_feature_matching(
            source,
            target,
            source_fpfh,
            target_fpfh,
            o3d.pipelines.registration.FastGlobalRegistrationOption(
                maximum_correspondence_distance=dist
            ),
        )
    else:
        result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            source,
            target,
            source_fpfh,
            target_fpfh,
            False,
            dist,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            int(cfg.registration.ransac_n),
            [
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(
                    float(cfg.registration.ransac_edge_length_threshold)
                ),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist),
            ],
            o3d.pipelines.registration.RANSACConvergenceCriteria(
                int(cfg.registration.ransac_max_iterations),
                float(cfg.registration.ransac_confidence),
            ),
        )

    if result.transformation.trace() == 4.0:
        return False, np.identity(4), np.zeros((6, 6))
    info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
        source, target, dist, result.transformation
    )
    denom = min(len(source.points), len(target.points))
    if denom == 0 or (info[5, 5] / denom) < float(cfg.registration.overlap_threshold):
        return False, np.identity(4), np.zeros((6, 6))
    return True, result.transformation, info


def _register_pair(
    ply_file_names: List[str],
    make_dir: str,
    s: int,
    t: int,
    cfg: DictConfig,
) -> Tuple[bool, np.ndarray, np.ndarray]:
    source = o3d.io.read_point_cloud(ply_file_names[s])
    target = o3d.io.read_point_cloud(ply_file_names[t])

    if t == s + 1:
        frag_pg = o3d.io.read_pose_graph(join(make_dir, TEMPLATE_FRAG_USED % s))
        init_t = np.linalg.inv(frag_pg.nodes[-1].pose)
        if len(source.points) < 4 or len(target.points) < 4:
            return True, init_t, np.identity(6)
        source_down, _ = preprocess_point_cloud(source, cfg)
        target_down, _ = preprocess_point_cloud(target, cfg)
        if len(source_down.points) < 4 or len(target_down.points) < 4:
            return True, init_t, np.identity(6)
        trans, info = multiscale_icp(
            source_down,
            target_down,
            [float(cfg.registration.voxel_size)],
            [int(cfg.registration.init_icp_max_iter)],
            cfg,
            init_t,
        )
        return True, trans, info

    if len(source.points) < 4 or len(target.points) < 4:
        return False, np.identity(4), np.zeros((6, 6))
    source_down, source_fpfh = preprocess_point_cloud(source, cfg)
    target_down, target_fpfh = preprocess_point_cloud(target, cfg)
    if len(source_down.points) < 4 or len(target_down.points) < 4:
        return False, np.identity(4), np.zeros((6, 6))
    return register_point_cloud_fpfh(source_down, target_down, source_fpfh, target_fpfh, cfg)


def _chain_fragments_sequentially(
    n_fragments: int, make_dir: str
) -> o3d.pipelines.registration.PoseGraph:
    pose_graph = o3d.pipelines.registration.PoseGraph()
    odometry = np.identity(4)
    pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(odometry))
    for s in range(n_fragments - 1):
        frag_pg = o3d.io.read_pose_graph(join(make_dir, TEMPLATE_FRAG_USED % s))
        trans = np.linalg.inv(frag_pg.nodes[-1].pose)
        odometry, pose_graph = append_posegraph_edge(
            s, s + 1, trans, np.identity(6), odometry, pose_graph
        )
    return pose_graph


def _write_summary(work_dir: str, n_fragments: int, pose_graph) -> Dict:
    summary = {
        "n_fragments": n_fragments,
        "n_odometry_edges": sum(1 for e in pose_graph.edges if not e.uncertain),
        "n_loop_edges": sum(1 for e in pose_graph.edges if e.uncertain),
    }
    write_stage_manifest(work_dir, summary)
    return {**summary, "cached": False}


def run(cfg: DictConfig, make_dir: str, work_dir: str) -> Dict:
    used_path = join(work_dir, GLOBAL_USED_NAME)
    manifest = read_stage_manifest(work_dir)
    if not cfg.runtime.force and manifest is not None and is_non_empty_file(used_path):
        print(f"[register_fragments] Reusing cache: {work_dir}")
        return {**manifest, "cached": True}

    ply_file_names = get_file_list(make_dir, ".ply")
    n_fragments = len(ply_file_names)
    if n_fragments == 0:
        raise FileNotFoundError(f"No fragment .ply files found in {make_dir}")

    make_clean_folder(work_dir)
    raw_path = join(work_dir, GLOBAL_RAW_NAME)

    if n_fragments == 1:
        print("[register_fragments] Single fragment; using identity pose graph.")
        pg = o3d.pipelines.registration.PoseGraph()
        pg.nodes.append(o3d.pipelines.registration.PoseGraphNode(np.identity(4)))
        o3d.io.write_pose_graph(raw_path, pg)
        o3d.io.write_pose_graph(used_path, pg)
        return _write_summary(work_dir, n_fragments, pg)

    if not cfg.stages.global_reg:
        print("[register_fragments] global_reg=False; chaining fragment odometry.")
        pg = _chain_fragments_sequentially(n_fragments, make_dir)
        o3d.io.write_pose_graph(raw_path, pg)
        o3d.io.write_pose_graph(used_path, pg)
        return _write_summary(work_dir, n_fragments, pg)

    print(
        f"[register_fragments] Registering {n_fragments} fragments "
        f"(method={cfg.registration.global_registration}, "
        f"global_pose_opt={cfg.stages.global_pose_opt})"
    )
    pairs = [(s, t) for s in range(n_fragments) for t in range(s + 1, n_fragments)]
    args = [(ply_file_names, make_dir, s, t, cfg) for (s, t) in pairs]
    if cfg.runtime.python_multi_threading and len(pairs) > 1:
        max_workers = max(1, min(multiprocessing.cpu_count() - 1, len(pairs)))
        mp_ctx = multiprocessing.get_context("spawn")
        with mp_ctx.Pool(processes=max_workers, initializer=limit_open3d_threads) as pool:
            results = pool.starmap(_register_pair, args)
    else:
        results = [_register_pair(*a) for a in args]

    pg = o3d.pipelines.registration.PoseGraph()
    odometry = np.identity(4)
    pg.nodes.append(o3d.pipelines.registration.PoseGraphNode(odometry))
    for (s, t), (success, trans, info) in zip(pairs, results):
        if success:
            odometry, pg = append_posegraph_edge(s, t, trans, info, odometry, pg)
    o3d.io.write_pose_graph(raw_path, pg)

    if cfg.stages.global_pose_opt and len(pg.edges) > 0:
        pg = run_posegraph_optimization(
            pg,
            max_correspondence_distance=(
                float(cfg.registration.voxel_size)
                * float(cfg.registration.correspondence_dist_mult)
            ),
            preference_loop_closure=float(cfg.registration.preference_loop_closure_registration),
            verbose=bool(cfg.runtime.debug_mode),
            edge_prune_threshold=float(cfg.posegraph.edge_prune_threshold),
        )
    o3d.io.write_pose_graph(used_path, pg)
    return _write_summary(work_dir, n_fragments, pg)
