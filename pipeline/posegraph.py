from typing import Tuple

import numpy as np
import open3d as o3d


def append_posegraph_edge(
    s: int,
    t: int,
    transformation: np.ndarray,
    information: np.ndarray,
    odometry: np.ndarray,
    pose_graph: o3d.pipelines.registration.PoseGraph,
) -> Tuple[np.ndarray, o3d.pipelines.registration.PoseGraph]:
    """Append a consecutive odometry edge (advancing node pose) or loop-closure edge."""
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


def run_posegraph_optimization(
    pose_graph: o3d.pipelines.registration.PoseGraph,
    max_correspondence_distance: float,
    preference_loop_closure: float,
    verbose: bool = False,
    edge_prune_threshold: float = 0.25,
) -> o3d.pipelines.registration.PoseGraph:
    prev_level = o3d.utility.get_verbosity_level()
    o3d.utility.set_verbosity_level(
        o3d.utility.VerbosityLevel.Debug if verbose else o3d.utility.VerbosityLevel.Error
    )
    try:
        method = o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt()
        criteria = o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria()
        option = o3d.pipelines.registration.GlobalOptimizationOption(
            max_correspondence_distance=float(max_correspondence_distance),
            edge_prune_threshold=float(edge_prune_threshold),
            preference_loop_closure=float(preference_loop_closure),
            reference_node=0,
        )
        o3d.pipelines.registration.global_optimization(
            pose_graph, method, criteria, option
        )
    finally:
        o3d.utility.set_verbosity_level(prev_level)
    return pose_graph
