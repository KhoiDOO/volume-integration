import multiprocessing
from os.path import exists, join
from typing import Dict, List, Tuple

import numpy as np
import open3d as o3d

from pipeline.make_fragments import TEMPLATE_FRAG_PLY, TEMPLATE_FRAG_USED
from pipeline.refine_registration import multiscale_icp
from pipeline.utils import (
    get_file_list,
    is_non_empty_file,
    limit_open3d_threads,
    make_clean_folder,
    read_stage_manifest,
    run_posegraph_optimization,
    write_stage_manifest,
)

GLOBAL_RAW_NAME = "global_raw.json"
GLOBAL_USED_NAME = "global_used.json"


def preprocess_point_cloud(
    pcd: o3d.geometry.PointCloud, config: Dict
) -> Tuple[o3d.geometry.PointCloud, o3d.pipelines.registration.Feature]:
    voxel_size = float(config["voxel_size"])
    pcd_down = pcd.voxel_down_sample(voxel_size)
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2.0, max_nn=30)
    )
    pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5.0, max_nn=100),
    )
    return pcd_down, pcd_fpfh


def register_point_cloud_fpfh(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    source_fpfh: o3d.pipelines.registration.Feature,
    target_fpfh: o3d.pipelines.registration.Feature,
    config: Dict,
) -> Tuple[bool, np.ndarray, np.ndarray]:
    distance_threshold = float(config["voxel_size"]) * 1.4
    if config["global_registration"] == "fgr":
        result = (
            o3d.pipelines.registration.registration_fgr_based_on_feature_matching(
                source,
                target,
                source_fpfh,
                target_fpfh,
                o3d.pipelines.registration.FastGlobalRegistrationOption(
                    maximum_correspondence_distance=distance_threshold
                ),
            )
        )
    else:
        result = (
            o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
                source,
                target,
                source_fpfh,
                target_fpfh,
                False,
                distance_threshold,
                o3d.pipelines.registration.TransformationEstimationPointToPoint(
                    False
                ),
                4,
                [
                    o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(
                        0.9
                    ),
                    o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(
                        distance_threshold
                    ),
                ],
                o3d.pipelines.registration.RANSACConvergenceCriteria(1000000, 0.999),
            )
        )

    if result.transformation.trace() == 4.0:
        return False, np.identity(4), np.zeros((6, 6))
    information = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
        source, target, distance_threshold, result.transformation
    )
    denom = min(len(source.points), len(target.points))
    if denom == 0 or (information[5, 5] / denom) < 0.3:
        return False, np.identity(4), np.zeros((6, 6))
    return True, result.transformation, information


def _update_posegraph(
    s: int,
    t: int,
    transformation: np.ndarray,
    information: np.ndarray,
    odometry: np.ndarray,
    pose_graph: o3d.pipelines.registration.PoseGraph,
) -> Tuple[np.ndarray, o3d.pipelines.registration.PoseGraph]:
    if t == s + 1:
        odometry = np.dot(transformation, odometry)
        pose_graph.nodes.append(
            o3d.pipelines.registration.PoseGraphNode(np.linalg.inv(odometry))
        )
        pose_graph.edges.append(
            o3d.pipelines.registration.PoseGraphEdge(
                s, t, transformation, information, uncertain=False
            )
        )
    else:
        pose_graph.edges.append(
            o3d.pipelines.registration.PoseGraphEdge(
                s, t, transformation, information, uncertain=True
            )
        )
    return odometry, pose_graph


def _register_pair(
    ply_file_names: List[str],
    make_dir: str,
    s: int,
    t: int,
    config: Dict,
) -> Tuple[bool, np.ndarray, np.ndarray]:
    source = o3d.io.read_point_cloud(ply_file_names[s])
    target = o3d.io.read_point_cloud(ply_file_names[t])

    if t == s + 1:
        pose_graph_frag = o3d.io.read_pose_graph(
            join(make_dir, TEMPLATE_FRAG_USED % s)
        )
        transformation_init = np.linalg.inv(pose_graph_frag.nodes[-1].pose)
        if len(source.points) < 4 or len(target.points) < 4:
            print(
                f"  [warning] Sparse fragment cloud ({s} -> {t}: "
                f"{len(source.points)} / {len(target.points)} pts); "
                f"falling back to fragment odometry init."
            )
            return True, transformation_init, np.identity(6)
        source_down, _ = preprocess_point_cloud(source, config)
        target_down, _ = preprocess_point_cloud(target, config)
        if len(source_down.points) < 4 or len(target_down.points) < 4:
            print(
                f"  [warning] Sparse downsampled fragment cloud ({s} -> {t}); "
                f"falling back to fragment odometry init."
            )
            return True, transformation_init, np.identity(6)
        transformation, information = multiscale_icp(
            source_down,
            target_down,
            [float(config["voxel_size"])],
            [50],
            config,
            transformation_init,
        )
        return True, transformation, information

    if len(source.points) < 4 or len(target.points) < 4:
        return False, np.identity(4), np.zeros((6, 6))
    source_down, source_fpfh = preprocess_point_cloud(source, config)
    target_down, target_fpfh = preprocess_point_cloud(target, config)
    if len(source_down.points) < 4 or len(target_down.points) < 4:
        return False, np.identity(4), np.zeros((6, 6))

    success, transformation, information = register_point_cloud_fpfh(
        source_down, target_down, source_fpfh, target_fpfh, config
    )
    if not success:
        return False, np.identity(4), np.zeros((6, 6))
    return True, transformation, information


def _chain_fragments_sequentially(
    n_fragments: int, make_dir: str
) -> o3d.pipelines.registration.PoseGraph:
    pose_graph = o3d.pipelines.registration.PoseGraph()
    odometry = np.identity(4)
    pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(odometry))
    for s in range(n_fragments - 1):
        frag_pg = o3d.io.read_pose_graph(join(make_dir, TEMPLATE_FRAG_USED % s))
        trans = np.linalg.inv(frag_pg.nodes[-1].pose)
        odometry, pose_graph = _update_posegraph(
            s, s + 1, trans, np.identity(6), odometry, pose_graph
        )
    return pose_graph


def run(config: Dict, make_dir: str, work_dir: str) -> Dict:
    used_path = join(work_dir, GLOBAL_USED_NAME)
    manifest = read_stage_manifest(work_dir)
    if (
        not config["force"]
        and manifest is not None
        and is_non_empty_file(used_path)
    ):
        print(f"[register_fragments] Reusing cache: {work_dir}")
        out = dict(manifest)
        out["cached"] = True
        return out

    ply_file_names = get_file_list(make_dir, ".ply")
    n_fragments = len(ply_file_names)
    if n_fragments == 0:
        raise FileNotFoundError(f"No fragment .ply files found in {make_dir}")

    make_clean_folder(work_dir)
    raw_path = join(work_dir, GLOBAL_RAW_NAME)

    if n_fragments == 1:
        print("[register_fragments] Single fragment detected; using identity pose graph.")
        pose_graph = o3d.pipelines.registration.PoseGraph()
        pose_graph.nodes.append(
            o3d.pipelines.registration.PoseGraphNode(np.identity(4))
        )
        o3d.io.write_pose_graph(raw_path, pose_graph)
        o3d.io.write_pose_graph(used_path, pose_graph)
        summary = {
            "n_fragments": n_fragments,
            "n_odometry_edges": 0,
            "n_loop_edges": 0,
        }
        write_stage_manifest(work_dir, summary)
        summary["cached"] = False
        return summary

    if not config["global_reg"]:
        print(
            "[register_fragments] global_reg=False; chaining fragments sequentially "
            "from fragment odometry poses."
        )
        pose_graph = _chain_fragments_sequentially(n_fragments, make_dir)
        o3d.io.write_pose_graph(raw_path, pose_graph)
        o3d.io.write_pose_graph(used_path, pose_graph)
        summary = {
            "n_fragments": n_fragments,
            "n_odometry_edges": sum(1 for e in pose_graph.edges if not e.uncertain),
            "n_loop_edges": sum(1 for e in pose_graph.edges if e.uncertain),
        }
        write_stage_manifest(work_dir, summary)
        summary["cached"] = False
        return summary

    print(
        f"[register_fragments] Registering {n_fragments} fragments "
        f"(method={config['global_registration']}, "
        f"global_pose_opt={config['global_pose_opt']})"
    )
    pairs = [(s, t) for s in range(n_fragments) for t in range(s + 1, n_fragments)]
    if config["python_multi_threading"] and len(pairs) > 1:
        max_workers = max(1, min(multiprocessing.cpu_count() - 1, len(pairs)))
        mp_ctx = multiprocessing.get_context("spawn")
        with mp_ctx.Pool(
            processes=max_workers, initializer=limit_open3d_threads
        ) as pool:
            args = [(ply_file_names, make_dir, s, t, config) for (s, t) in pairs]
            results = pool.starmap(_register_pair, args)
    else:
        results = [
            _register_pair(ply_file_names, make_dir, s, t, config)
            for (s, t) in pairs
        ]

    pose_graph = o3d.pipelines.registration.PoseGraph()
    odometry = np.identity(4)
    pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(odometry))
    for (s, t), (success, trans, info) in zip(pairs, results):
        if success:
            odometry, pose_graph = _update_posegraph(
                s, t, trans, info, odometry, pose_graph
            )

    o3d.io.write_pose_graph(raw_path, pose_graph)

    if config["global_pose_opt"] and len(pose_graph.edges) > 0:
        pose_graph = run_posegraph_optimization(
            pose_graph,
            max_correspondence_distance=float(config["voxel_size"]) * 1.4,
            preference_loop_closure=float(
                config["preference_loop_closure_registration"]
            ),
            verbose=bool(config["debug_mode"]),
        )
    o3d.io.write_pose_graph(used_path, pose_graph)
    summary = {
        "n_fragments": n_fragments,
        "n_odometry_edges": sum(1 for e in pose_graph.edges if not e.uncertain),
        "n_loop_edges": sum(1 for e in pose_graph.edges if e.uncertain),
    }
    write_stage_manifest(work_dir, summary)
    summary["cached"] = False
    return summary
