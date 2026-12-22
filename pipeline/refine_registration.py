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
from pipeline.posegraph import append_posegraph_edge, run_posegraph_optimization

GLOBAL_USED_NAME = "global_used.json"
REFINED_RAW_NAME = "refined_raw.json"
REFINED_USED_NAME = "refined_used.json"


def multiscale_icp(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    voxel_sizes: List[float],
    max_iters: List[int],
    cfg: DictConfig,
    init_transformation: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray]:
    current = np.identity(4) if init_transformation is None else init_transformation
    icp_method = cfg.registration.icp_method
    dist_mult = float(cfg.registration.correspondence_dist_mult)
    base_dist = float(cfg.registration.voxel_size) * dist_mult
    info = np.identity(6)
    result_icp = None

    for i, max_iter in enumerate(max_iters):
        vs = float(voxel_sizes[i])
        src_down = source.voxel_down_sample(vs)
        tgt_down = target.voxel_down_sample(vs)
        if len(src_down.points) < 3 or len(tgt_down.points) < 3:
            break
        criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
            relative_fitness=float(cfg.registration.icp_relative_fitness),
            relative_rmse=float(cfg.registration.icp_relative_rmse),
            max_iteration=int(max_iter),
        )
        if icp_method == "point_to_point":
            result_icp = o3d.pipelines.registration.registration_icp(
                src_down, tgt_down, base_dist, current,
                o3d.pipelines.registration.TransformationEstimationPointToPoint(), criteria,
            )
        else:
            search = o3d.geometry.KDTreeSearchParamHybrid(
                radius=vs * float(cfg.registration.normal_radius_mult),
                max_nn=int(cfg.registration.normal_max_nn),
            )
            src_down.estimate_normals(search)
            tgt_down.estimate_normals(search)
            if icp_method == "point_to_plane" or (
                icp_method == "color" and (not src_down.has_colors() or not tgt_down.has_colors())
            ):
                result_icp = o3d.pipelines.registration.registration_icp(
                    src_down, tgt_down, base_dist, current,
                    o3d.pipelines.registration.TransformationEstimationPointToPlane(), criteria,
                )
            elif icp_method == "color":
                try:
                    result_icp = o3d.pipelines.registration.registration_colored_icp(
                        src_down, tgt_down, vs, current,
                        o3d.pipelines.registration.TransformationEstimationForColoredICP(), criteria,
                    )
                except RuntimeError as exc:
                    print(f"  [warning] Colored ICP failed ({exc}); keeping current transform.")
                    return current, np.identity(6)
            elif icp_method == "generalized":
                result_icp = o3d.pipelines.registration.registration_generalized_icp(
                    src_down, tgt_down, base_dist, current,
                    o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(), criteria,
                )
            else:
                raise ValueError(f"Unsupported registration.icp_method: {icp_method}")

        current = result_icp.transformation
        if i == len(max_iters) - 1:
            info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
                src_down, tgt_down, vs * dist_mult, current
            )
    return current, info


def _refine_pair(
    ply_file_names: List[str], s: int, t: int, init_trans: np.ndarray, cfg: DictConfig
) -> Tuple[np.ndarray, np.ndarray]:
    source = o3d.io.read_point_cloud(ply_file_names[s])
    target = o3d.io.read_point_cloud(ply_file_names[t])
    vs = float(cfg.registration.voxel_size)
    voxel_sizes = [vs / float(d) for d in cfg.registration.refine_scale_divisors]
    max_iters = [int(m) for m in cfg.registration.refine_max_iters]
    return multiscale_icp(source, target, voxel_sizes, max_iters, cfg, init_trans)


def _ordered_edges(global_pg, n_fragments: int) -> List[Tuple[int, int, np.ndarray]]:
    edge_map = {(e.source_node_id, e.target_node_id): e.transformation for e in global_pg.edges}
    consec = []
    for s in range(n_fragments - 1):
        if (s, s + 1) in edge_map:
            consec.append((s, s + 1, edge_map[(s, s + 1)]))
        elif len(global_pg.nodes) > s + 1:
            synth = np.linalg.inv(global_pg.nodes[s + 1].pose) @ global_pg.nodes[s].pose
            consec.append((s, s + 1, synth))
        else:
            consec.append((s, s + 1, np.identity(4)))
    loops = sorted((s, t, trans) for (s, t), trans in edge_map.items() if t != s + 1)
    return consec + loops


def run(cfg: DictConfig, make_dir: str, register_dir: str, work_dir: str) -> Dict:
    used_path = join(work_dir, REFINED_USED_NAME)
    manifest = read_stage_manifest(work_dir)
    if not cfg.runtime.force and manifest is not None and is_non_empty_file(used_path):
        print(f"[refine_registration] Reusing cache: {work_dir}")
        return {**manifest, "cached": True}

    global_pg = o3d.io.read_pose_graph(join(register_dir, GLOBAL_USED_NAME))
    ply_file_names = get_file_list(make_dir, ".ply")
    n_fragments = len(ply_file_names)

    make_clean_folder(work_dir)
    raw_path = join(work_dir, REFINED_RAW_NAME)

    if not cfg.stages.refine_reg or n_fragments <= 1 or len(global_pg.edges) == 0:
        print(
            f"[refine_registration] Bypassing refinement "
            f"(refine_reg={cfg.stages.refine_reg}, n_fragments={n_fragments})."
        )
        o3d.io.write_pose_graph(raw_path, global_pg)
        o3d.io.write_pose_graph(used_path, global_pg)
        summary = {
            "n_fragments": n_fragments,
            "n_odometry_edges": sum(1 for e in global_pg.edges if not e.uncertain),
            "n_loop_edges": sum(1 for e in global_pg.edges if e.uncertain),
            "bypassed": True,
        }
        write_stage_manifest(work_dir, summary)
        return {**summary, "cached": False}

    edges = _ordered_edges(global_pg, n_fragments)
    print(
        f"[refine_registration] Refining {len(edges)} edge(s) "
        f"(icp_method={cfg.registration.icp_method}, refine_pose_opt={cfg.stages.refine_pose_opt})"
    )
    args = [(ply_file_names, s, t, trans, cfg) for (s, t, trans) in edges]
    if cfg.runtime.python_multi_threading and len(edges) > 1:
        max_workers = max(1, min(multiprocessing.cpu_count() - 1, len(edges)))
        mp_ctx = multiprocessing.get_context("spawn")
        with mp_ctx.Pool(processes=max_workers, initializer=limit_open3d_threads) as pool:
            results = pool.starmap(_refine_pair, args)
    else:
        results = [_refine_pair(*a) for a in args]

    pg_new = o3d.pipelines.registration.PoseGraph()
    odometry = np.identity(4)
    pg_new.nodes.append(o3d.pipelines.registration.PoseGraphNode(odometry))
    for (s, t, _), (trans, info) in zip(edges, results):
        odometry, pg_new = append_posegraph_edge(s, t, trans, info, odometry, pg_new)

    if len(pg_new.nodes) != n_fragments:
        raise RuntimeError(f"Refined pose graph node mismatch: {len(pg_new.nodes)} != {n_fragments}")

    o3d.io.write_pose_graph(raw_path, pg_new)
    if cfg.stages.refine_pose_opt and len(pg_new.edges) > 0:
        pg_new = run_posegraph_optimization(
            pg_new,
            max_correspondence_distance=(
                float(cfg.registration.voxel_size)
                * float(cfg.registration.correspondence_dist_mult)
            ),
            preference_loop_closure=float(cfg.registration.preference_loop_closure_registration),
            verbose=bool(cfg.runtime.debug_mode),
            edge_prune_threshold=float(cfg.posegraph.edge_prune_threshold),
        )
    o3d.io.write_pose_graph(used_path, pg_new)
    summary = {
        "n_fragments": n_fragments,
        "n_odometry_edges": sum(1 for e in pg_new.edges if not e.uncertain),
        "n_loop_edges": sum(1 for e in pg_new.edges if e.uncertain),
    }
    write_stage_manifest(work_dir, summary)
    return {**summary, "cached": False}
