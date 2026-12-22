import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from omegaconf import DictConfig, OmegaConf

from pipeline.config_schema import VALID_ENUMS, canonicalize_and_validate  # noqa: F401

BASE_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "base.yaml"

POSE_OPT_KEYS = ("frag_pose_opt", "global_pose_opt", "refine_pose_opt")


def load_yaml_with_base(path: Path, _seen: Optional[Set[Path]] = None) -> DictConfig:
    """Recursively load a YAML config honoring `_base_` relative inheritance."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Config file not found: {resolved}")
    seen = set() if _seen is None else set(_seen)
    if resolved in seen:
        raise ValueError(f"Cyclic _base_ config inheritance detected at: {resolved}")
    seen.add(resolved)

    cfg = OmegaConf.load(resolved)
    if not isinstance(cfg, DictConfig):
        raise ValueError(f"Expected mapping in config file: {resolved}")

    if "_base_" not in cfg or cfg.get("_base_") is None:
        return cfg

    base_ref = cfg.get("_base_")
    base_list = [base_ref] if isinstance(base_ref, str) else list(base_ref)
    child = OmegaConf.create(
        {k: v for k, v in OmegaConf.to_container(cfg, resolve=False).items() if k != "_base_"}
    )
    merged = OmegaConf.create({})
    for ref in base_list:
        parent_path = (resolved.parent / str(ref)).resolve()
        parent = load_yaml_with_base(parent_path, _seen=seen)
        merged = OmegaConf.merge(merged, parent)
    return OmegaConf.merge(merged, child)


def resolve_device(device: str) -> str:
    if device is None or str(device).lower() == "auto":
        try:
            import open3d as o3d

            return "CUDA:0" if o3d.core.cuda.is_available() else "CPU:0"
        except Exception:
            return "CPU:0"
    return str(device).upper()


def _explicit_cli_keys(cli_dotlist: Optional[List[str]]) -> Set[str]:
    if not cli_dotlist:
        return set()
    return {item.split("=", 1)[0].strip() for item in cli_dotlist if "=" in item}


def load_config(
    config_path: Optional[str] = None,
    cli_dotlist: Optional[List[str]] = None,
) -> DictConfig:
    """Load base.yaml <- optional child YAML (_base_) <- OmegaConf CLI dot-list."""
    cfg = load_yaml_with_base(BASE_CONFIG_PATH)
    OmegaConf.set_struct(cfg, True)

    if config_path:
        child = load_yaml_with_base(Path(config_path))
        cfg = OmegaConf.merge(cfg, child)

    if cli_dotlist:
        cli_cfg = OmegaConf.from_dotlist(cli_dotlist)
        cfg = OmegaConf.merge(cfg, cli_cfg)

    explicit = _explicit_cli_keys(cli_dotlist)
    if cfg.stages.pose_opt is not None:
        val = bool(cfg.stages.pose_opt)
        for key in POSE_OPT_KEYS:
            if f"stages.{key}" not in explicit:
                cfg.stages[key] = val
        cfg.stages.pose_opt = None

    for key in (
        "frag_loop_closure",
        "frag_pose_opt",
        "global_reg",
        "global_pose_opt",
        "refine_reg",
        "refine_pose_opt",
        "slac",
        "color_opt",
    ):
        cfg.stages[key] = bool(cfg.stages[key])

    cfg.tsdf.use_color = bool(cfg.tsdf.use_color)
    cfg.color_opt.non_rigid = bool(cfg.color_opt.non_rigid)
    cfg.runtime.python_multi_threading = bool(cfg.runtime.python_multi_threading)
    cfg.runtime.debug_mode = bool(cfg.runtime.debug_mode)
    cfg.runtime.force = bool(cfg.runtime.force)
    cfg.runtime.device = resolve_device(cfg.runtime.device)

    canonicalize_and_validate(cfg)
    return cfg


def _experimental_payload(cfg: DictConfig) -> Dict:
    payload = OmegaConf.to_container(cfg, resolve=True)
    payload.pop("paths", None)
    payload.pop("runtime", None)
    if isinstance(payload.get("stages"), dict):
        payload["stages"].pop("pose_opt", None)
    if isinstance(payload.get("data"), dict) and payload["data"].get("dataset"):
        payload["data"].pop("path_dataset", None)
    return payload


def canonical_config_json(cfg: DictConfig) -> str:
    """Serialize experimental config parameters to canonical JSON for hashing."""
    return json.dumps(_experimental_payload(cfg), sort_keys=True, separators=(",", ":"))


def canonical_config_yaml(cfg: DictConfig) -> str:
    """Serialize the same experimental payload as human-readable YAML."""
    return OmegaConf.to_yaml(OmegaConf.create(_experimental_payload(cfg)), sort_keys=True)


def compute_config_hash(cfg: DictConfig, length: int = 12) -> Tuple[str, str]:
    canon = canonical_config_json(cfg)
    digest = hashlib.sha256(canon.encode("utf-8")).hexdigest()[:length]
    return digest, canon


def get_run_output_paths(scene_name: str, cfg: DictConfig) -> Dict[str, str]:
    cfg_hash, canon_json = compute_config_hash(cfg)
    run_dir = os.path.join(str(cfg.paths.output_root), scene_name, cfg_hash)
    return {
        "run_dir": run_dir,
        "mesh_path": os.path.join(run_dir, "mesh.ply"),
        "traj_path": os.path.join(run_dir, "log.log"),
        "config_path": os.path.join(run_dir, "config.json"),
        "config_yaml_path": os.path.join(run_dir, "config.yaml"),
        "config_hash": cfg_hash,
        "canonical_json": canon_json,
        "canonical_yaml": canonical_config_yaml(cfg),
    }
