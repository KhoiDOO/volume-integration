import time
from typing import Dict, Optional, Sequence, Tuple

from omegaconf import DictConfig

from cache.keys import resolve_cache_dirs, stage_cache_key
from pipeline import make_fragments, refine_registration, register_fragments, slac

VALID_STAGES: Tuple[str, ...] = ("make", "register", "refine", "slac")


def normalize_stages(
    stages: Optional[Sequence[str]], include_slac: bool = False
) -> Tuple[str, ...]:
    if stages is None:
        return VALID_STAGES if include_slac else ("make", "register", "refine")
    requested = [s.strip().lower() for s in stages if s.strip()]
    for name in requested:
        if name not in VALID_STAGES:
            raise ValueError(
                f"Unknown cache stage '{name}'. Valid stages: {VALID_STAGES}"
            )
    return tuple(s for s in VALID_STAGES if s in requested)


def precompute_stages(
    cfg: DictConfig,
    scene_name: str,
    path_dataset: str,
    stages: Optional[Sequence[str]] = None,
) -> Dict:
    """Run requested cacheable stages in dependency order into `paths.cache_root`."""
    selected = normalize_stages(stages, include_slac=bool(cfg.stages.slac))
    cache_keys = {stage: stage_cache_key(stage, cfg) for stage in VALID_STAGES}
    cache_dirs = resolve_cache_dirs(scene_name, cfg)

    stats: Dict[str, Dict] = {}
    timings: Dict[str, float] = {}

    if "make" in selected:
        t0 = time.time()
        stats["make_fragments"] = make_fragments.run(cfg, path_dataset, cache_dirs["make"])
        timings["make_fragments"] = time.time() - t0

    if "register" in selected:
        t0 = time.time()
        stats["register_fragments"] = register_fragments.run(
            cfg, cache_dirs["make"], cache_dirs["register"]
        )
        timings["register_fragments"] = time.time() - t0

    if "refine" in selected:
        t0 = time.time()
        stats["refine_registration"] = refine_registration.run(
            cfg, cache_dirs["make"], cache_dirs["register"], cache_dirs["refine"]
        )
        timings["refine_registration"] = time.time() - t0

    if "slac" in selected:
        t0 = time.time()
        stats["slac_opt"] = slac.run_slac_optimization(
            cfg, cache_dirs["make"], cache_dirs["refine"], cache_dirs["slac"]
        )
        timings["slac_opt"] = time.time() - t0

    return {
        "cache_keys": cache_keys,
        "cache_dirs": cache_dirs,
        "stats": stats,
        "timings_sec": timings,
    }
