import json
import os
import shutil
from os.path import exists, isfile, join
from typing import Dict, Optional


def is_non_empty_file(path: str) -> bool:
    return exists(path) and isfile(path) and os.path.getsize(path) > 0


def make_clean_folder(path_folder: str) -> None:
    if exists(path_folder):
        shutil.rmtree(path_folder)
    os.makedirs(path_folder, exist_ok=True)


def write_stage_manifest(work_dir: str, data: Dict) -> None:
    """Atomically write `manifest.json` after all stage outputs succeed."""
    os.makedirs(work_dir, exist_ok=True)
    final_path = join(work_dir, "manifest.json")
    tmp_path = join(work_dir, ".manifest.json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, final_path)


def read_stage_manifest(work_dir: str) -> Optional[Dict]:
    manifest_path = join(work_dir, "manifest.json")
    if not is_non_empty_file(manifest_path):
        return None
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def inspect_cache(cache_dirs: Dict[str, str]) -> Dict[str, str]:
    """Return status ('cached' or 'missing') for each stage cache directory."""
    return {
        stage: ("cached" if read_stage_manifest(path) is not None else "missing")
        for stage, path in cache_dirs.items()
    }
