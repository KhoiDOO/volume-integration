#!/usr/bin/env python3
"""Resumable overnight benchmark runner for volume-integration ablations and edge cases."""

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional

PYTHON_BIN = "/Users/kohido/anaconda3/envs/vt/bin/python"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_PY = os.path.join(REPO_ROOT, "run.py")
DATA_ROOT = "/Volumes/koidata/data/redwood"
DEFAULT_REPORT_DIR = os.path.join(REPO_ROOT, "output", "_overnight_report")


def _bedroom_cases() -> List[Dict]:
    base = [
        "--dataset", "bedroom",
        "--data_root", DATA_ROOT,
        "--max_frames", "300",
        "--n_frames_per_fragment", "50",
    ]
    return [
        # Group A: Pose Optimization Ablations
        {"id": "bedroom_baseline", "group": "A_pose_opt", "args": base + ["--pose_opt", "True", "--frag_loop_closure", "True"]},
        {"id": "bedroom_poseOptFalse", "group": "A_pose_opt", "args": base + ["--pose_opt", "False"]},
        {"id": "bedroom_fragLoopFalse", "group": "A_pose_opt", "args": base + ["--frag_loop_closure", "False"]},
        {"id": "bedroom_fragOptFalse", "group": "A_pose_opt", "args": base + ["--frag_pose_opt", "False"]},
        {"id": "bedroom_globalRegFalse", "group": "A_pose_opt", "args": base + ["--global_reg", "False"]},
        {"id": "bedroom_globalOptFalse", "group": "A_pose_opt", "args": base + ["--global_pose_opt", "False"]},
        {"id": "bedroom_refineRegFalse", "group": "A_pose_opt", "args": base + ["--refine_reg", "False"]},
        {"id": "bedroom_refineOptFalse", "group": "A_pose_opt", "args": base + ["--refine_pose_opt", "False"]},
        {
            "id": "bedroom_allOptOff",
            "group": "A_pose_opt",
            "args": base + [
                "--frag_loop_closure", "False",
                "--frag_pose_opt", "False",
                "--global_reg", "False",
                "--refine_reg", "False",
            ],
        },
        # Group B: Registration & ICP Methods
        {"id": "bedroom_globalFgr", "group": "B_reg_icp", "args": base + ["--global_registration", "fgr"]},
        {"id": "bedroom_icpPointToPlane", "group": "B_reg_icp", "args": base + ["--icp_method", "point_to_plane"]},
        {"id": "bedroom_icpPointToPoint", "group": "B_reg_icp", "args": base + ["--icp_method", "point_to_point"]},
        {"id": "bedroom_icpGeneralized", "group": "B_reg_icp", "args": base + ["--icp_method", "generalized"]},
        # Group C: TSDF Volume & Hyperparameters
        {"id": "bedroom_volUniform", "group": "C_tsdf_params", "args": base + ["--volume_type", "uniform"]},
        {"id": "bedroom_tsdf2", "group": "C_tsdf_params", "args": base + ["--tsdf_cubic_size", "2.0"]},
        {"id": "bedroom_tsdf4", "group": "C_tsdf_params", "args": base + ["--tsdf_cubic_size", "4.0"]},
        {"id": "bedroom_trunc002", "group": "C_tsdf_params", "args": base + ["--sdf_trunc", "0.02"]},
        {"id": "bedroom_trunc008", "group": "C_tsdf_params", "args": base + ["--sdf_trunc", "0.08"]},
        {"id": "bedroom_dmax2", "group": "C_tsdf_params", "args": base + ["--depth_max", "2.0"]},
        {"id": "bedroom_dmax4", "group": "C_tsdf_params", "args": base + ["--depth_max", "4.0"]},
        {"id": "bedroom_noColor", "group": "C_tsdf_params", "args": base + ["--use_color", "False"]},
        # Group D: Advanced Stages
        {"id": "bedroom_slac", "group": "D_advanced", "args": base + ["--slac", "True", "--slac_method", "slac"]},
        {"id": "bedroom_slacRigid", "group": "D_advanced", "args": base + ["--slac", "True", "--slac_method", "rigid"]},
        {"id": "bedroom_slacNoColor", "group": "D_advanced", "args": base + ["--slac", "True", "--slac_method", "slac", "--use_color", "False"]},
        {"id": "bedroom_colorOptNonRigid", "group": "D_advanced", "args": base + ["--color_opt", "True", "--color_opt_max_iter", "30"]},
        {"id": "bedroom_colorOptRigid", "group": "D_advanced", "args": base + ["--color_opt", "True", "--color_opt_non_rigid", "False", "--color_opt_max_iter", "30"]},
        # Group E: Cache, Multiprocessing & Real-Data Edge Cases
        {"id": "bedroom_cacheHit", "group": "E_system_edge", "args": base + ["--pose_opt", "True", "--frag_loop_closure", "True"], "expect_cached": True},
        {
            "id": "bedroom_forceRecompute",
            "group": "E_system_edge",
            "args": ["--dataset", "bedroom", "--data_root", DATA_ROOT, "--max_frames", "60", "--n_frames_per_fragment", "30", "--force", "True"],
        },
        {
            "id": "bedroom_multithread",
            "group": "E_system_edge",
            "args": base + ["--python_multi_threading", "True", "--force", "True"],
        },
        {
            "id": "bedroom_edge_trailing1",
            "group": "E_system_edge",
            "args": ["--dataset", "bedroom", "--data_root", DATA_ROOT, "--max_frames", "51", "--n_frames_per_fragment", "50"],
        },
        {
            "id": "bedroom_edge_singleFrag",
            "group": "E_system_edge",
            "args": ["--dataset", "bedroom", "--data_root", DATA_ROOT, "--max_frames", "30", "--n_frames_per_fragment", "50"],
        },
        {
            "id": "bedroom_edge_singleFrame",
            "group": "E_system_edge",
            "args": ["--dataset", "bedroom", "--data_root", DATA_ROOT, "--max_frames", "1", "--n_frames_per_fragment", "50"],
        },
        {
            "id": "bedroom_600_poseOptTrue",
            "group": "E_scale",
            "args": ["--dataset", "bedroom", "--data_root", DATA_ROOT, "--max_frames", "600", "--n_frames_per_fragment", "100", "--pose_opt", "True"],
        },
        {
            "id": "bedroom_600_poseOptFalse",
            "group": "E_scale",
            "args": ["--dataset", "bedroom", "--data_root", DATA_ROOT, "--max_frames", "600", "--n_frames_per_fragment", "100", "--pose_opt", "False"],
        },
    ]


def _sample_redwood_cases() -> List[Dict]:
    base = ["--config", os.path.join(REPO_ROOT, "configs", "sample_redwood.yaml")]
    return [
        {"id": "sample_poseOptTrue", "group": "F_sample_redwood", "args": base + ["--pose_opt", "True"]},
        {"id": "sample_poseOptFalse", "group": "F_sample_redwood", "args": base + ["--pose_opt", "False"]},
        {"id": "sample_volUniform", "group": "F_sample_redwood", "args": base + ["--volume_type", "uniform"]},
        {"id": "sample_slac", "group": "F_sample_redwood", "args": base + ["--slac", "True"]},
        {"id": "sample_colorOpt", "group": "F_sample_redwood", "args": base + ["--color_opt", "True", "--color_opt_max_iter", "30", "--color_opt_sample_rate", "1"]},
        {"id": "sample_3frags", "group": "F_sample_redwood", "args": base + ["--n_frames_per_fragment", "2"]},
    ]


def _lounge_cases(use_mt: bool = True) -> List[Dict]:
    base500 = [
        "--config", os.path.join(REPO_ROOT, "configs", "lounge.yaml"),
        "--max_frames", "500",
        "--n_frames_per_fragment", "100",
    ]
    full_extra = ["--python_multi_threading", "True"] if use_mt else []
    base_full = ["--config", os.path.join(REPO_ROOT, "configs", "lounge.yaml")] + full_extra
    return [
        {"id": "lounge_500_poseOptTrue", "group": "G_lounge_500", "args": base500 + ["--pose_opt", "True"]},
        {"id": "lounge_500_poseOptFalse", "group": "G_lounge_500", "args": base500 + ["--pose_opt", "False"]},
        {"id": "lounge_500_globalRegFalse", "group": "G_lounge_500", "args": base500 + ["--global_reg", "False"]},
        {"id": "lounge_500_slac", "group": "G_lounge_500", "args": base500 + ["--slac", "True"]},
        {"id": "lounge_full_poseOptTrue", "group": "H_lounge_full", "args": base_full + ["--pose_opt", "True"]},
        {"id": "lounge_full_poseOptFalse", "group": "H_lounge_full", "args": base_full + ["--pose_opt", "False"]},
    ]


def _jack_jack_cases(max_frames: Optional[int] = None) -> List[Dict]:
    base = ["--config", os.path.join(REPO_ROOT, "configs", "jack_jack.yaml")]
    if max_frames is not None:
        base += ["--max_frames", str(max_frames)]
    return [
        {"id": "jack_jack_poseOptTrue", "group": "I_jack_jack", "args": base + ["--pose_opt", "True"]},
        {"id": "jack_jack_poseOptFalse", "group": "I_jack_jack", "args": base + ["--pose_opt", "False"]},
        {"id": "jack_jack_slac", "group": "I_jack_jack", "args": base + ["--slac", "True"]},
    ]


def _livingroom1_cases() -> List[Dict]:
    base = [
        "--dataset", "redwood_livingroom1",
        "--data_root", DATA_ROOT,
        "--max_frames", "500",
        "--n_frames_per_fragment", "100",
    ]
    return [
        {"id": "livingroom1_500_poseOptTrue", "group": "J_livingroom1", "args": base + ["--pose_opt", "True"]},
        {"id": "livingroom1_500_poseOptFalse", "group": "J_livingroom1", "args": base + ["--pose_opt", "False"]},
    ]


def _parse_metadata_path(stdout: str) -> Optional[str]:
    for line in reversed(stdout.splitlines()):
        if "saved metadata" in line and ":" in line:
            return line.split(":", 1)[1].strip()
    return None


def _load_completed_ids(results_path: str) -> Dict[str, Dict]:
    done: Dict[str, Dict] = {}
    if not os.path.isfile(results_path):
        return done
    with open(results_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("status") == "ok":
                    done[rec["id"]] = rec
            except json.JSONDecodeError:
                continue
    return done


def run_case(case: Dict, logs_dir: str, timeout_sec: int = 3600) -> Dict:
    cid = case["id"]
    cmd = [PYTHON_BIN, RUN_PY] + case["args"]
    log_path = os.path.join(logs_dir, f"{cid}.log")
    print(f"\n>>> [{cid}] {' '.join(case['args'])}", flush=True)
    t0 = time.time()
    status = "ok"
    exit_code = None
    error_summary = ""
    meta_path = None
    metadata = None

    try:
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_sec,
        )
        exit_code = proc.returncode
        with open(log_path, "w", encoding="utf-8") as lf:
            lf.write(proc.stdout)
        if proc.returncode != 0:
            status = "failed"
            error_summary = "\n".join(proc.stdout.splitlines()[-25:])
        else:
            meta_path = _parse_metadata_path(proc.stdout)
            if meta_path and os.path.isfile(meta_path):
                with open(meta_path, "r", encoding="utf-8") as mf:
                    metadata = json.load(mf)
            if case.get("expect_cached") and metadata:
                stats = metadata.get("stats", {})
                cached_flags = {
                    k: stats.get(k, {}).get("cached")
                    for k in ("make_fragments", "register_fragments", "refine_registration")
                }
                if not all(cached_flags.values()):
                    status = "warning"
                    error_summary = f"Expected all upstream stages cached, got: {cached_flags}"
    except subprocess.TimeoutExpired as exc:
        status = "timeout"
        exit_code = -1
        out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        with open(log_path, "w", encoding="utf-8") as lf:
            lf.write(out + f"\n[TIMEOUT after {timeout_sec}s]\n")
        error_summary = f"Timed out after {timeout_sec}s"
    except Exception as exc:
        status = "error"
        exit_code = -2
        error_summary = repr(exc)
        with open(log_path, "w", encoding="utf-8") as lf:
            lf.write(error_summary + "\n")

    elapsed = round(time.time() - t0, 3)
    print(f"<<< [{cid}] status={status} exit={exit_code} elapsed={elapsed:.2f}s", flush=True)
    if error_summary:
        print(f"    note: {error_summary.splitlines()[-1]}", flush=True)

    return {
        "id": cid,
        "group": case["group"],
        "status": status,
        "exit_code": exit_code,
        "elapsed_sec": elapsed,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "args": case["args"],
        "log_path": log_path,
        "meta_path": meta_path,
        "error_summary": error_summary,
        "timings_sec": metadata.get("timings_sec") if metadata else None,
        "stats": metadata.get("stats") if metadata else None,
        "outputs": metadata.get("outputs") if metadata else None,
        "cache_keys": metadata.get("cache_keys") if metadata else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run overnight volume-integration benchmark matrix.")
    parser.add_argument(
        "--phase",
        type=str,
        default="bedroom",
        choices=["bedroom", "sample_redwood", "lounge", "jack_jack", "livingroom1", "all"],
    )
    parser.add_argument("--output_dir", type=str, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--rerun", action="store_true", help="Re-run even completed cases.")
    parser.add_argument("--timeout", type=int, default=3600, help="Per-case timeout in seconds.")
    parser.add_argument("--no_lounge_mt", action="store_true", help="Run full lounge single-threaded.")
    parser.add_argument("--jack_jack_max_frames", type=int, default=None)
    parser.add_argument("--only", type=str, default=None, help="Comma-separated case IDs to run.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    logs_dir = os.path.join(args.output_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    results_path = os.path.join(args.output_dir, "results.jsonl")

    cases: List[Dict] = []
    if args.phase in ("bedroom", "all"):
        cases.extend(_bedroom_cases())
    if args.phase in ("sample_redwood", "all"):
        cases.extend(_sample_redwood_cases())
    if args.phase in ("lounge", "all"):
        cases.extend(_lounge_cases(use_mt=not args.no_lounge_mt))
    if args.phase in ("jack_jack", "all"):
        cases.extend(_jack_jack_cases(max_frames=args.jack_jack_max_frames))
    if args.phase in ("livingroom1", "all"):
        cases.extend(_livingroom1_cases())

    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        cases = [c for c in cases if c["id"] in wanted]

    completed = {} if args.rerun else _load_completed_ids(results_path)
    print(f"Benchmark phase={args.phase}: {len(cases)} case(s), {len(completed)} already ok.", flush=True)

    counts = {"ok": 0, "warning": 0, "failed": 0, "timeout": 0, "error": 0, "skipped": 0}
    with open(results_path, "a", encoding="utf-8") as rf:
        for case in cases:
            if case["id"] in completed:
                print(f"--- [{case['id']}] already ok, skipping.", flush=True)
                counts["skipped"] += 1
                continue
            rec = run_case(case, logs_dir, timeout_sec=args.timeout)
            rf.write(json.dumps(rec) + "\n")
            rf.flush()
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1

    print("\n=== Benchmark Summary ===", flush=True)
    print(json.dumps(counts, indent=2), flush=True)
    return 0 if (counts["failed"] == 0 and counts["timeout"] == 0 and counts["error"] == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
