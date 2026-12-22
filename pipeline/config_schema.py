import re

from omegaconf import DictConfig, OmegaConf

VALID_ENUMS = {
    "tsdf.volume_type": ("scalable", "uniform"),
    "registration.icp_method": ("color", "point_to_plane", "point_to_point", "generalized"),
    "registration.global_registration": ("ransac", "fgr"),
    "slac.method": ("slac", "rigid"),
}

_DEVICE_RE = re.compile(r"^(CPU|CUDA|SYCL):\d+$")

_INT_FIELDS = (
    ("odometry", "n_frames_per_fragment"),
    ("odometry", "n_keyframes_per_n_frame"),
    ("odometry", "orb_nfeatures"),
    ("odometry", "ransac3d_max_iter"),
    ("odometry", "ransac3d_n_sample"),
    ("odometry", "ransac3d_seed"),
    ("registration", "normal_max_nn"),
    ("registration", "fpfh_max_nn"),
    ("registration", "ransac_n"),
    ("registration", "ransac_max_iterations"),
    ("registration", "init_icp_max_iter"),
    ("tsdf", "resolution"),
    ("slac", "max_iterations"),
    ("slac", "block_count"),
    ("slac", "block_resolution"),
    ("color_opt", "max_iter"),
    ("color_opt", "sample_rate"),
)

_FLOAT_FIELDS = (
    ("odometry", "depth_min"),
    ("odometry", "depth_max"),
    ("odometry", "depth_scale"),
    ("odometry", "depth_diff_max"),
    ("odometry", "preference_loop_closure_odometry"),
    ("odometry", "essential_prob"),
    ("odometry", "essential_threshold"),
    ("odometry", "ransac3d_max_distance"),
    ("registration", "voxel_size"),
    ("registration", "preference_loop_closure_registration"),
    ("registration", "correspondence_dist_mult"),
    ("registration", "normal_radius_mult"),
    ("registration", "fpfh_radius_mult"),
    ("registration", "ransac_edge_length_threshold"),
    ("registration", "ransac_confidence"),
    ("registration", "overlap_threshold"),
    ("registration", "icp_relative_fitness"),
    ("registration", "icp_relative_rmse"),
    ("posegraph", "edge_prune_threshold"),
    ("tsdf", "tsdf_cubic_size"),
    ("tsdf", "sdf_trunc"),
    ("slac", "distance_threshold"),
    ("slac", "fitness_threshold"),
    ("slac", "regularizer_weight"),
)


def _validate_odometry(cfg: DictConfig) -> None:
    if cfg.odometry.n_frames_per_fragment <= 0:
        raise ValueError("odometry.n_frames_per_fragment must be positive")
    if cfg.odometry.n_keyframes_per_n_frame <= 0:
        raise ValueError("odometry.n_keyframes_per_n_frame must be positive")
    if cfg.odometry.depth_min < 0 or cfg.odometry.depth_max <= 0:
        raise ValueError("odometry.depth_min must be >= 0 and depth_max must be > 0")
    if cfg.odometry.depth_min >= cfg.odometry.depth_max:
        raise ValueError("odometry.depth_min must be less than odometry.depth_max")
    if cfg.odometry.depth_scale <= 0 or cfg.odometry.depth_diff_max <= 0:
        raise ValueError("odometry.depth_scale and depth_diff_max must be positive")
    if cfg.odometry.orb_nfeatures < 8:
        raise ValueError("odometry.orb_nfeatures must be >= 8")
    if not (0.0 < cfg.odometry.essential_prob < 1.0):
        raise ValueError("odometry.essential_prob must be in (0.0, 1.0)")
    if cfg.odometry.essential_threshold <= 0:
        raise ValueError("odometry.essential_threshold must be positive")
    if cfg.odometry.ransac3d_max_iter < 1:
        raise ValueError("odometry.ransac3d_max_iter must be >= 1")
    if cfg.odometry.ransac3d_max_distance <= 0:
        raise ValueError("odometry.ransac3d_max_distance must be positive")
    if cfg.odometry.ransac3d_n_sample < 3:
        raise ValueError("odometry.ransac3d_n_sample must be >= 3")
    if cfg.odometry.ransac3d_seed < 0:
        raise ValueError("odometry.ransac3d_seed must be >= 0")


def _validate_registration(cfg: DictConfig) -> None:
    reg = cfg.registration
    if reg.voxel_size <= 0:
        raise ValueError("registration.voxel_size must be positive")
    if reg.correspondence_dist_mult <= 0:
        raise ValueError("registration.correspondence_dist_mult must be positive")
    if reg.normal_radius_mult <= 0 or reg.normal_max_nn < 1:
        raise ValueError("registration.normal_radius_mult must be > 0 and normal_max_nn >= 1")
    if reg.fpfh_radius_mult <= 0 or reg.fpfh_max_nn < 1:
        raise ValueError("registration.fpfh_radius_mult must be > 0 and fpfh_max_nn >= 1")
    if reg.ransac_n < 3:
        raise ValueError("registration.ransac_n must be >= 3")
    if not (0.0 < reg.ransac_edge_length_threshold <= 1.0):
        raise ValueError("registration.ransac_edge_length_threshold must be in (0.0, 1.0]")
    if reg.ransac_max_iterations < 1:
        raise ValueError("registration.ransac_max_iterations must be >= 1")
    if not (0.0 < reg.ransac_confidence <= 1.0):
        raise ValueError("registration.ransac_confidence must be in (0.0, 1.0]")
    if not (0.0 <= reg.overlap_threshold <= 1.0):
        raise ValueError("registration.overlap_threshold must be in [0.0, 1.0]")
    if reg.init_icp_max_iter < 1:
        raise ValueError("registration.init_icp_max_iter must be >= 1")
    if reg.icp_relative_fitness <= 0 or reg.icp_relative_rmse <= 0:
        raise ValueError("registration.icp_relative_fitness and icp_relative_rmse must be > 0")
    divs = reg.refine_scale_divisors
    iters = reg.refine_max_iters
    if len(divs) < 1 or len(divs) != len(iters):
        raise ValueError(
            "registration.refine_scale_divisors and refine_max_iters must be non-empty and equal length"
        )
    if any(d <= 0 for d in divs):
        raise ValueError("registration.refine_scale_divisors entries must be positive")
    if any(m < 1 for m in iters):
        raise ValueError("registration.refine_max_iters entries must be >= 1")


def canonicalize_and_validate(cfg: DictConfig) -> None:
    if cfg.data.max_frames is not None:
        mf = int(cfg.data.max_frames)
        if mf <= 0:
            raise ValueError("data.max_frames must be a positive integer or null")
        cfg.data.max_frames = mf

    for section, key in _INT_FIELDS:
        cfg[section][key] = int(cfg[section][key])
    for section, key in _FLOAT_FIELDS:
        cfg[section][key] = float(cfg[section][key])

    cfg.registration.refine_scale_divisors = [
        float(x) for x in cfg.registration.refine_scale_divisors
    ]
    cfg.registration.refine_max_iters = [int(x) for x in cfg.registration.refine_max_iters]

    for dotted, allowed in VALID_ENUMS.items():
        val = OmegaConf.select(cfg, dotted)
        if val not in allowed:
            raise ValueError(f"Invalid value for '{dotted}': {val!r}. Allowed: {allowed}")

    _validate_odometry(cfg)
    _validate_registration(cfg)

    if not (0.0 <= cfg.posegraph.edge_prune_threshold <= 1.0):
        raise ValueError("posegraph.edge_prune_threshold must be in [0.0, 1.0]")
    if cfg.tsdf.tsdf_cubic_size <= 0 or cfg.tsdf.sdf_trunc <= 0:
        raise ValueError("tsdf.tsdf_cubic_size and tsdf.sdf_trunc must be positive")
    if cfg.tsdf.resolution < 1:
        raise ValueError("tsdf.resolution must be >= 1")
    if cfg.slac.max_iterations < 1 or cfg.slac.block_count < 1 or cfg.slac.block_resolution < 1:
        raise ValueError("slac.max_iterations, block_count, and block_resolution must be >= 1")
    if cfg.slac.distance_threshold <= 0:
        raise ValueError("slac.distance_threshold must be positive")
    if not (0.0 <= cfg.slac.fitness_threshold <= 1.0):
        raise ValueError("slac.fitness_threshold must be in [0.0, 1.0]")
    if cfg.slac.regularizer_weight < 0:
        raise ValueError("slac.regularizer_weight must be non-negative")
    if cfg.color_opt.max_iter < 0 or cfg.color_opt.sample_rate < 1:
        raise ValueError("color_opt.max_iter must be >= 0 and sample_rate >= 1")
    if not _DEVICE_RE.match(str(cfg.runtime.device)):
        raise ValueError(
            f"Invalid runtime.device '{cfg.runtime.device}'. Expected 'auto' or e.g. 'CPU:0', 'CUDA:0'."
        )
