import multiprocessing
from os.path import exists, join
from typing import Dict, List, Tuple

import numpy as np
import open3d as o3d

from pipeline.utils import (
    get_file_list,
    is_non_empty_file,
    limit_open3d_threads,
    make_clean_folder,
    read_stage_manifest,
    run_posegraph_optimization,
    write_stage_manifest,
)

GLOBAL_USED_NAME = "global_used.json"
REFINED_RAW_NAME = "refined_raw.json"
REFINED_USED_NAME = "refined_used.json"


def multiscale_icp(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    voxel_sizes: List[float],
    max_iters: List[int],
    config: Dict,
    init_transformation: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if init_transformation is None:
        init_transformation = np.identity(4)
    current_transformation = init_transformation
    icp_method = config["icp_method"]
    base_dist = float(config["voxel_size"]) * 1.4
    information_matrix = np.identity(6)
    result_icp = None

    for i, max_iter in enumerate(max_iters):
        vs = float(voxel_sizes[i])
        source_down = source.voxel_down_sample(vs)
        target_down = target.voxel_down_sample(vs)
        if len(source_down.points) < 3 or len(target_down.points) < 3:
            break
        criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
            relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=int(max_iter)
        )

        if icp_method == "point_to_point":
            result_icp = o3d.pipelines.registration.registration_icp(
                source_down,
                target_down,
                base_dist,
                current_transformation,
                o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                criteria,
            )
        else:
            search = o3d.geometry.KDTreeSearchParamHybrid(radius=vs * 2.0, max_nn=30)
            source_down.estimate_normals(search)
            target_down.estimate_normals(search)
            if icp_method == "point_to_plane":
                result_icp = o3d.pipelines.registration.registration_icp(
                    source_down,
                    target_down,
                    base_dist,
                    current_transformation,
                    o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                    criteria,
                )
            elif icp_method == "color":
                if not source_down.has_colors() or not target_down.has_colors():
                    result_icp = o3d.pipelines.registration.registration_icp(
                        source_down,
                        target_down,
                        base_dist,
                        current_transformation,
                        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                        criteria,
                    )
                else:
                    result_icp = o3d.pipelines.registration.registration_colored_icp(
                        source_down,
                        target_down,
                        vs,
                        current_transformation,
                        o3d.pipelines.registration.TransformationEstimationForColoredICP(),
                        criteria,
                    )
            elif icp_method == "generalized":
                result_icp = o3d.pipelines.registration.registration_generalized_icp(
                    source_down,
                    target_down,
                    base_dist,
                    current_transformation,
                    o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
                    criteria,
                )
            else:
                raise ValueError(f"Unsupported icp_method: {icp_method}")

        current_transformation = result_icp.transformation
        if i == len(max_iters) - 1:
            information_matrix = (
                o3d.pipelines.registration.get_information_matrix_from_point_clouds(
                    source_down, target_down, vs * 1.4, result_icp.transformation
                )
            )

    return current_transformation, information_matrix


def _refine_pair(
    ply_file_names: List[str],
    s: int,
    t: int,
    init_trans: np.ndarray,
    config: Dict,
) -> Tuple[np.ndarray, np.ndarray]:
    source = o3d.io.read_point_cloud(ply_file_names[s])
    target = o3d.io.read_point_cloud(ply_file_names[t])
    vs = float(config["voxel_size"])
    return multiscale_icp(
        source, target, [vs, vs / 2.0, vs / 4.0], [50, 30, 14], config, init_trans
    )


def run(config: Dict, make_dir: str, register_dir: str, work_dir: str) -> Dict:
    used_path = join(work_dir, REFINED_USED_NAME)
    manifest = read_stage_manifest(work_dir)
    if (
        not config["force"]
        and manifest is not None
        and is_non_empty_file(used_path)
    ):
        print(f"[refine_registration] Reusing cache: {work_dir}")
        out = dict(manifest)
        out["cached"] = True
        return out

    global_pg = o3d.io.read_pose_graph(join(register_dir, GLOBAL_USED_NAME))
    ply_file_names = get_file_list(make_dir, ".ply")
    n_fragments = len(ply_file_names)

    make_clean_folder(work_dir)
    raw_path = join(work_dir, REFINED_RAW_NAME)

    if not config["refine_reg"] or n_fragments <= 1 or len(global_pg.edges) == 0:
        print(
            f"[refine_registration] Bypassing refinement "
            f"(refine_reg={config['refine_reg']}, n_fragments={n_fragments})."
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
        summary["cached"] = False
        return summary

    # Guarantee every consecutive edge (s, s+1) is present and sorted first
    edge_map = {
        (e.source_node_id, e.target_node_id): e.transformation
        for e in global_pg.edges
    }
    consec_edges = []
    for s in range(n_fragments - 1):
        if (s, s + 1) in edge_map:
            consec_edges.append((s, s + 1, edge_map[(s, s + 1)]))
        elif len(global_pg.nodes) > s + 1:
            # Synthesize from global_pg node poses: T_{s->s+1} = inv(T_{s+1->w}) @ T_{s->w}
            synth = np.linalg.inv(global_pg.nodes[s + 1].pose) @ global_pg.nodes[s].pose
            consec_edges.append((s, s + 1, synth))
        else:
            consec_edges.append((s, s + 1, np.identity(4)))

    loop_edges = sorted(
        (s, t, trans) for (s, t), trans in edge_map.items() if t != s + 1
    )
    edges = consec_edges + loop_edges

    print(
        f"[refine_registration] Refining {len(edges)} edge(s) "
        f"(icp_method={config['icp_method']}, "
        f"refine_pose_opt={config['refine_pose_opt']})"
    )

    if config["python_multi_threading"] and len(edges) > 1:
        max_workers = max(1, min(multiprocessing.cpu_count() - 1, len(edges)))
        mp_ctx = multiprocessing.get_context("spawn")
        with mp_ctx.Pool(
            processes=max_workers, initializer=limit_open3d_threads
        ) as pool:
            args = [(ply_file_names, s, t, trans, config) for (s, t, trans) in edges]
            results = pool.starmap(_refine_pair, args)
    else:
        results = [
            _refine_pair(ply_file_names, s, t, trans, config)
            for (s, t, trans) in edges
        ]

    pose_graph_new = o3d.pipelines.registration.PoseGraph()
    odometry = np.identity(4)
    pose_graph_new.nodes.append(o3d.pipelines.registration.PoseGraphNode(odometry))
    for (s, t, _), (trans, info) in zip(edges, results):
        if t == s + 1:
            odometry = np.dot(trans, odometry)
            pose_graph_new.nodes.append(
                o3d.pipelines.registration.PoseGraphNode(np.linalg.inv(odometry))
            )
            pose_graph_new.edges.append(
                o3d.pipelines.registration.PoseGraphEdge(
                    s, t, trans, info, uncertain=False
                )
            )
        else:
            pose_graph_new.edges.append(
                o3d.pipelines.registration.PoseGraphEdge(
                    s, t, trans, info, uncertain=True
                )
            )

    if len(pose_graph_new.nodes) != n_fragments:
        raise RuntimeError(
            f"Refined pose graph node count mismatch: "
            f"{len(pose_graph_new.nodes)} != {n_fragments}"
        )

    o3d.io.write_pose_graph(raw_path, pose_graph_new)

    if config["refine_pose_opt"] and len(pose_graph_new.edges) > 0:
        pose_graph_new = run_posegraph_optimization(
            pose_graph_new,
            max_correspondence_distance=float(config["voxel_size"]) * 1.4,
            preference_loop_closure=float(
                config["preference_loop_closure_registration"]
            ),
            verbose=bool(config["debug_mode"]),
        )
    o3d.io.write_pose_graph(used_path, pose_graph_new)
    summary = {
        "n_fragments": n_fragments,
        "n_odometry_edges": sum(1 for e in pose_graph_new.edges if not e.uncertain),
        "n_loop_edges": sum(1 for e in pose_graph_new.edges if e.uncertain),
    }
    write_stage_manifest(work_dir, summary)
    summary["cached"] = False
    return summary
