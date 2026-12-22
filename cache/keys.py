import hashlib
import json
import os
from typing import Dict

from omegaconf import DictConfig, OmegaConf

_MAKE_KEYS = (
    "data.dataset",
    "data.path_intrinsic",
    "data.depth_map_type",
    "data.max_frames",
    "stages.frag_loop_closure",
    "stages.frag_pose_opt",
    "tsdf.use_color",
    "tsdf.tsdf_cubic_size",
    "tsdf.sdf_trunc",
    "tsdf.resolution",
    "posegraph.edge_prune_threshold",
    "odometry.n_frames_per_fragment",
    "odometry.n_keyframes_per_n_frame",
    "odometry.depth_min",
    "odometry.depth_max",
    "odometry.depth_scale",
    "odometry.depth_diff_max",
    "odometry.preference_loop_closure_odometry",
    "odometry.orb_nfeatures",
    "odometry.essential_prob",
    "odometry.essential_threshold",
    "odometry.ransac3d_max_iter",
    "odometry.ransac3d_max_distance",
    "odometry.ransac3d_n_sample",
    "odometry.ransac3d_seed",
)

_REGISTER_KEYS = _MAKE_KEYS + (
    "stages.global_reg",
    "stages.global_pose_opt",
    "registration.voxel_size",
    "registration.global_registration",
    "registration.icp_method",
    "registration.preference_loop_closure_registration",
    "registration.correspondence_dist_mult",
    "registration.normal_radius_mult",
    "registration.normal_max_nn",
    "registration.fpfh_radius_mult",
    "registration.fpfh_max_nn",
    "registration.ransac_n",
    "registration.ransac_edge_length_threshold",
    "registration.ransac_max_iterations",
    "registration.ransac_confidence",
    "registration.overlap_threshold",
    "registration.init_icp_max_iter",
    "registration.icp_relative_fitness",
    "registration.icp_relative_rmse",
)

_REFINE_KEYS = _REGISTER_KEYS + (
    "stages.refine_reg",
    "stages.refine_pose_opt",
    "registration.refine_scale_divisors",
    "registration.refine_max_iters",
)

_SLAC_KEYS = _REFINE_KEYS + (
    "slac.max_iterations",
    "slac.block_count",
    "slac.block_resolution",
    "slac.distance_threshold",
    "slac.fitness_threshold",
    "slac.regularizer_weight",
    "slac.method",
)

STAGE_KEY_MAP = {
    "make": _MAKE_KEYS,
    "register": _REGISTER_KEYS,
    "refine": _REFINE_KEYS,
    "slac": _SLAC_KEYS,
}


def _to_plain(val):
    return OmegaConf.to_container(val, resolve=True) if OmegaConf.is_config(val) else val


def stage_cache_key(stage_name: str, cfg: DictConfig) -> str:
    """Compute a deterministic 10-char SHA-256 key for a stage and its upstream deps."""
    if stage_name not in STAGE_KEY_MAP:
        raise ValueError(
            f"Unknown stage '{stage_name}'. Expected one of {tuple(STAGE_KEY_MAP)}"
        )
    payload = {key: _to_plain(OmegaConf.select(cfg, key)) for key in STAGE_KEY_MAP[stage_name]}
    if not payload.get("data.dataset"):
        payload["data.path_dataset"] = OmegaConf.select(cfg, "data.path_dataset")
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:10]
    return f"{stage_name}_{digest}"


def resolve_cache_dirs(scene_name: str, cfg: DictConfig) -> Dict[str, str]:
    """Map each cacheable stage to `<paths.cache_root>/<scene>/<stage_key>`."""
    scene_cache = os.path.join(str(cfg.paths.cache_root), scene_name)
    return {
        stage: os.path.join(scene_cache, stage_cache_key(stage, cfg))
        for stage in STAGE_KEY_MAP
    }
