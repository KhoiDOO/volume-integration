import copy
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"

VALID_ENUMS = {
    "volume_type": ("scalable", "uniform"),
    "icp_method": ("color", "point_to_plane", "point_to_point", "generalized"),
    "global_registration": ("ransac", "fgr"),
    "slac_method": ("slac", "rigid"),
}

POSE_OPT_KEYS = ("frag_pose_opt", "global_pose_opt", "refine_pose_opt")

# Core tokens always included in the output filename (in fixed canonical order)
CORE_BOOL_TOKENS = (
    ("frag_loop_closure", "fragLoop"),
    ("frag_pose_opt", "fragOpt"),
    ("global_reg", "globalReg"),
    ("global_pose_opt", "globalOpt"),
    ("refine_reg", "refine"),
    ("refine_pose_opt", "refineOpt"),
    ("slac", "slac"),
    ("color_opt", "colorOpt"),
)

CORE_VALUE_TOKENS = (
    ("volume_type", "vol"),
    ("tsdf_cubic_size", "tsdf"),
    ("sdf_trunc", "trunc"),
    ("depth_max", "dmax"),
    ("use_color", "color"),
)

# Secondary keys appended when changed from default so runs never collide
SECONDARY_TOKEN_MAP = (
    ("n_frames_per_fragment", "framesPerFrag"),
    ("n_keyframes_per_n_frame", "keyframes"),
    ("depth_min", "dmin"),
    ("depth_scale", "dscale"),
    ("depth_diff_max", "ddiff"),
    ("voxel_size", "voxel"),
    ("preference_loop_closure_odometry", "prefOdo"),
    ("preference_loop_closure_registration", "prefReg"),
    ("icp_method", "icp"),
    ("global_registration", "globalMethod"),
    ("max_frames", "maxFrames"),
    ("slac_max_iterations", "slacIter"),
    ("slac_block_count", "slacBlocks"),
    ("slac_distance_threshold", "slacDist"),
    ("slac_fitness_threshold", "slacFit"),
    ("slac_regularizer_weight", "slacReg"),
    ("slac_method", "slacMethod"),
    ("color_opt_max_iter", "colorIter"),
    ("color_opt_non_rigid", "colorNonRigid"),
    ("color_opt_sample_rate", "colorSample"),
)

# Exact subsets of config keys affecting each stage (and its upstream stages)
_MAKE_KEYS = (
    "dataset",
    "path_dataset",
    "path_intrinsic",
    "depth_map_type",
    "max_frames",
    "frag_loop_closure",
    "frag_pose_opt",
    "use_color",
    "n_frames_per_fragment",
    "n_keyframes_per_n_frame",
    "depth_min",
    "depth_max",
    "depth_scale",
    "depth_diff_max",
    "preference_loop_closure_odometry",
    "tsdf_cubic_size",
    "sdf_trunc",
)

_REGISTER_KEYS = _MAKE_KEYS + (
    "global_reg",
    "global_pose_opt",
    "voxel_size",
    "global_registration",
    "icp_method",
    "preference_loop_closure_registration",
)

_REFINE_KEYS = _REGISTER_KEYS + (
    "refine_reg",
    "refine_pose_opt",
)

_SLAC_KEYS = _REFINE_KEYS + (
    "slac_max_iterations",
    "slac_block_count",
    "slac_distance_threshold",
    "slac_fitness_threshold",
    "slac_regularizer_weight",
    "slac_method",
)

STAGE_KEY_MAP = {
    "make": _MAKE_KEYS,
    "register": _REGISTER_KEYS,
    "refine": _REFINE_KEYS,
    "slac": _SLAC_KEYS,
}


def load_defaults(default_path: Optional[Path] = None) -> Dict[str, Any]:
    path = Path(default_path) if default_path is not None else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return dict(data)


def _load_user_config(config_path: str) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(path, "r", encoding="utf-8") as f:
        if path.suffix.lower() == ".json":
            return dict(json.load(f) or {})
        return dict(yaml.safe_load(f) or {})


def resolve_device(device: str) -> str:
    if device is None or str(device).lower() == "auto":
        try:
            import open3d as o3d

            return "CUDA:0" if o3d.core.cuda.is_available() else "CPU:0"
        except Exception:
            return "CPU:0"
    return str(device).upper()


INT_KEYS = (
    "n_frames_per_fragment",
    "n_keyframes_per_n_frame",
    "slac_max_iterations",
    "slac_block_count",
    "color_opt_max_iter",
    "color_opt_sample_rate",
)

FLOAT_KEYS = (
    "depth_min",
    "depth_max",
    "depth_scale",
    "depth_diff_max",
    "voxel_size",
    "preference_loop_closure_odometry",
    "preference_loop_closure_registration",
    "tsdf_cubic_size",
    "sdf_trunc",
    "slac_distance_threshold",
    "slac_fitness_threshold",
    "slac_regularizer_weight",
)

_DEVICE_RE = re.compile(r"^(CPU|CUDA|SYCL):\d+$")


def validate_config(config: Dict[str, Any]) -> None:
    for key, allowed in VALID_ENUMS.items():
        val = config.get(key)
        if val not in allowed:
            raise ValueError(
                f"Invalid value for '{key}': {val!r}. Allowed: {allowed}"
            )
    if config.get("max_frames") is not None:
        if int(config["max_frames"]) <= 0:
            raise ValueError("max_frames must be a positive integer or null")
        config["max_frames"] = int(config["max_frames"])

    for key in INT_KEYS:
        config[key] = int(config[key])
    for key in FLOAT_KEYS:
        config[key] = float(config[key])

    if config["n_frames_per_fragment"] <= 0:
        raise ValueError("n_frames_per_fragment must be positive")
    if config["n_keyframes_per_n_frame"] <= 0:
        raise ValueError("n_keyframes_per_n_frame must be positive")
    if config["tsdf_cubic_size"] <= 0:
        raise ValueError("tsdf_cubic_size must be positive")
    if config["sdf_trunc"] <= 0:
        raise ValueError("sdf_trunc must be positive")
    if config["depth_min"] < 0:
        raise ValueError("depth_min must be non-negative")
    if config["depth_max"] <= 0:
        raise ValueError("depth_max must be positive")
    if config["depth_min"] >= config["depth_max"]:
        raise ValueError(
            f"depth_min ({config['depth_min']}) must be less than depth_max ({config['depth_max']})"
        )
    if config["depth_scale"] <= 0:
        raise ValueError("depth_scale must be positive")
    if config["depth_diff_max"] <= 0:
        raise ValueError("depth_diff_max must be positive")
    if config["voxel_size"] <= 0:
        raise ValueError("voxel_size must be positive")
    if config["slac_max_iterations"] < 1:
        raise ValueError("slac_max_iterations must be >= 1")
    if config["slac_block_count"] < 1:
        raise ValueError("slac_block_count must be >= 1")
    if config["slac_distance_threshold"] <= 0:
        raise ValueError("slac_distance_threshold must be positive")
    if not (0.0 <= config["slac_fitness_threshold"] <= 1.0):
        raise ValueError("slac_fitness_threshold must be in [0.0, 1.0]")
    if config["slac_regularizer_weight"] < 0:
        raise ValueError("slac_regularizer_weight must be non-negative")
    if config["color_opt_max_iter"] < 0:
        raise ValueError("color_opt_max_iter must be >= 0")
    if config["color_opt_sample_rate"] < 1:
        raise ValueError("color_opt_sample_rate must be >= 1")
    if not _DEVICE_RE.match(str(config["device"])):
        raise ValueError(
            f"Invalid device '{config['device']}'. Expected 'auto' or e.g. 'CPU:0', 'CUDA:0'."
        )


def load_config(
    config_path: Optional[str] = None,
    cli_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    config = load_defaults()
    if config_path:
        user_cfg = _load_user_config(config_path)
        for k, v in user_cfg.items():
            if k == "pose_opt" and v is not None:
                for opt_key in POSE_OPT_KEYS:
                    if opt_key not in user_cfg:
                        config[opt_key] = bool(v)
            else:
                config[k] = v

    if cli_overrides:
        # Apply convenience pose_opt switch first so explicit per-stage overrides win
        if "pose_opt" in cli_overrides and cli_overrides["pose_opt"] is not None:
            pose_opt_val = bool(cli_overrides["pose_opt"])
            for opt_key in POSE_OPT_KEYS:
                if cli_overrides.get(opt_key) is None:
                    config[opt_key] = pose_opt_val
        for k, v in cli_overrides.items():
            if k == "pose_opt" or v is None:
                continue
            config[k] = v

    # Normalize booleans for known boolean keys
    for key in (
        "frag_loop_closure",
        "frag_pose_opt",
        "global_reg",
        "global_pose_opt",
        "refine_reg",
        "refine_pose_opt",
        "slac",
        "color_opt",
        "use_color",
        "python_multi_threading",
        "debug_mode",
        "force",
        "color_opt_non_rigid",
    ):
        config[key] = bool(config[key])

    config["device_requested"] = str(config.get("device", "auto"))
    config["device"] = resolve_device(config.get("device", "auto"))
    validate_config(config)
    return config


def _to_pascal(val: str) -> str:
    parts = [p for p in str(val).replace("-", "_").replace("/", "_").split("_") if p]
    return "".join(p[:1].upper() + p[1:] for p in parts)


def _format_value(val: Any) -> str:
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        # Clean float formatting without trailing zeros beyond one decimal or scientific noise
        text = f"{val:g}"
        return text
    return _to_pascal(str(val)).replace(" ", "")


def build_output_stem(
    config: Dict[str, Any], defaults: Optional[Dict[str, Any]] = None
) -> str:
    base_defaults = defaults if defaults is not None else load_defaults()
    tokens = ["output"]

    for key, label in CORE_BOOL_TOKENS:
        tokens.append(f"{label}{_format_value(bool(config[key]))}")

    for key, label in CORE_VALUE_TOKENS:
        val = config[key]
        if key == "use_color":
            tokens.append(f"{label}{_format_value(bool(val))}")
        else:
            tokens.append(f"{label}{_format_value(val)}")

    for key, label in SECONDARY_TOKEN_MAP:
        cur_val = config.get(key)
        def_val = base_defaults.get(key)
        if cur_val is None:
            continue
        if key in FLOAT_KEYS and def_val is not None:
            if float(cur_val) == float(def_val):
                continue
        elif key in INT_KEYS and def_val is not None:
            if int(cur_val) == int(def_val):
                continue
        elif cur_val == def_val:
            continue
        tokens.append(f"{label}{_format_value(cur_val)}")

    return "_".join(tokens)


def stage_cache_key(stage_name: str, config: Dict[str, Any]) -> str:
    if stage_name not in STAGE_KEY_MAP:
        raise ValueError(
            f"Unknown stage '{stage_name}'. Expected one of {tuple(STAGE_KEY_MAP)}"
        )
    keys = STAGE_KEY_MAP[stage_name]
    payload = {k: config.get(k) for k in keys}
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:10]
    return f"{stage_name}_{digest}"


def get_output_paths(
    scene_name: str, config: Dict[str, Any], defaults: Optional[Dict[str, Any]] = None
) -> Dict[str, str]:
    scene_dir = os.path.join(config["output_root"], scene_name)
    stem = build_output_stem(config, defaults=defaults)
    cache_root = os.path.join(scene_dir, "_cache")
    return {
        "scene_dir": scene_dir,
        "cache_root": cache_root,
        "stem": stem,
        "mesh_path": os.path.join(scene_dir, f"{stem}.ply"),
        "traj_path": os.path.join(scene_dir, f"{stem}.log"),
        "meta_path": os.path.join(scene_dir, f"{stem}.json"),
    }


def config_for_json(config: Dict[str, Any]) -> Dict[str, Any]:
    return copy.deepcopy(config)
