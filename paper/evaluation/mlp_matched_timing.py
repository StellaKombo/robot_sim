"""Predictor replacement using the historical native32 GPU execution approach.

Stop after a completed trial if MLP's mean worker time is below the saved KCF
mean for that same case, as requested by the user. This outcome-dependent stop
is diagnostic and cannot produce the planned 432-trial paper table.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import mlp_timing as base
from mlp_native_adapter import install

ROOT = base.ROOT
SCRIPT = Path(__file__).resolve()
DEFAULT = ROOT / "data/data/paper_mlp_timing_matched_v2"
OLD = ROOT / "data/data/paper_mlp_timing_v1"
base.SCRIPT = SCRIPT


def initialize(output):
    output.mkdir(parents=True, exist_ok=False)
    old = base.read_json(OLD / "manifest.json")
    snapshot = output / "source"
    shutil.copytree(OLD / "source", snapshot, symlinks=True)
    shutil.copytree(OLD / "reference_cases", output / "reference_cases")
    shutil.copyfile(OLD / "validation_probes.npz", output / "validation_probes.npz")
    (snapshot / "data/data").unlink()
    (output / "runs").mkdir()
    (snapshot / "data/data").symlink_to(output / "runs", target_is_directory=True)
    audit = install(snapshot)
    # Preserve the historical KCF kernels byte for byte.
    for name, digest in audit["kcf_native_sources_unchanged"].items():
        assert digest == base.sha(OLD / "source/deploy_robot/kcf_mpc/mpc/native" / name)
    manifest = deepcopy(old)
    manifest.pop("prerun_amendments", None)
    manifest["version"] = 2
    manifest["name"] = output.name
    manifest["base_settings"]["jax"]["compilation_cache_dir"] = str(output / "jax_cache")
    for pair in manifest["pairs"]:
        pair["run"] = f"mlp_matched_v2_{pair['mode']}_{pair['replicate']:03d}"
    manifest["protocol"].update(
        execution_engine="Same native32 GPU batching approach as historical KCF: 512-thread block per candidate, sequential horizon loop; same cooperative committed-prefix approach.",
        shared_code="Same ProjectedJaxMPCBackend cost and iCEM optimizer, scheduler, timing and synchronization. Original KCF native source files unchanged.",
        mlp_tuning="KCF costs, bounds, horizon, sampler and all controller settings; replace only predictor/checkpoint and output/cache paths.",
        stop_rule="After every completed measured case, stop if MLP trial-mean worker time is below the historical matched KCF trial mean. Diagnostic outcome-dependent stopping; report count and times, not a completed 432-trial table.",
        prediction="Original one-step-trained MLP recursively predicts the full 103-state vector for all 20 horizon steps, without correction or residual connection.")
    protected = {str(p): base.sha(p) for p in snapshot.rglob("*")
        if p.is_file() and not p.is_symlink() and p.suffix in (".py", ".cu", ".cc", ".cuh")}
    for path in (SCRIPT, SCRIPT.with_name("mlp_timing.py"),
                 SCRIPT.with_name("mlp_native_adapter.py"), output / "validation_probes.npz"):
        protected[str(path)] = base.sha(path)
    for path, digest in old["protected_hashes"].items():
        p = Path(path)
        if p.is_relative_to(OLD) or p.is_relative_to(ROOT / "paper/evaluation"):
            continue
        assert base.sha(p) == digest, path
        protected[path] = digest
    csv_path = base.BASELINE / "final/trial_metrics.csv"
    protected[str(csv_path)] = base.sha(csv_path)
    manifest["protected_hashes"] = protected
    manifest["execution_audit"] = audit
    base.write_json(output / "manifest.json", manifest)
    packages = base.read_json(OLD / "environment.json")["packages"]
    versions = {p: importlib.metadata.version(p) for p in packages}
    assert versions == packages
    base.write_json(output / "environment.json", dict(python=sys.version, packages=versions,
        gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip()))
    (output / "README.txt").write_text(
        "MATCHED NATIVE32 MLP PREDICTOR REPLACEMENT\n\n"
        "Historical KCF/SI code, cases, settings and measurements are preserved.\n"
        "MLP uses KCF's native candidate batching and committed-prefix approach,\n"
        "shared costs/iCEM, and the original full recursive MLP predictor.\n"
        "Validation must pass before any measured trial. See validation.json.\n\n"
        "USER STOP RULE: stop after a completed case if MLP's mean worker time\n"
        "is lower than its historical matched KCF trial mean. Report STOP_REPORT.json.\n"
        "A stopped diagnostic is not a completed Monte Carlo paper result.\n"
        "Original independently tuned SI used two iterations; KCF and MLP use three.\n")
    print(json.dumps(dict(prepared=str(output), planned_trials=432, stop_rule=manifest["protocol"]["stop_rule"]), indent=2))


def matched_kcf():
    with (base.BASELINE / "final/trial_metrics.csv").open() as f:
        return {r["pair"]: r for r in csv.DictReader(f) if r["prediction_model"] == "kcf"}


def run(output, limit=None):
    lock = (output / "runner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = base.read_json(output / "manifest.json")
    assert base.read_json(output / "validation.json")["passed"]
    base.verify_protected(manifest)
    if (output / "STOP_REPORT.json").exists():
        raise RuntimeError("User's faster-MLP stop rule already triggered; do not resume")
    base.write_json(output / "runner.json", dict(pid=os.getpid(), started_unix=time.time(), python=sys.executable))
    baseline = matched_kcf()
    records = []
    launched = 0
    for index, pair in enumerate(manifest["pairs"]):
        result_path = output / "runs" / pair["run"] / "evaluation_result.json"
        if result_path.exists():
            records.append(base.read_json(result_path))
        else:
            if limit is not None and launched >= limit:
                break
            if shutil.disk_usage(ROOT).free < 650_000_000:
                raise RuntimeError("Less than 650 MB free")
            base.verify_protected(manifest)
            with (output / "runs" / (pair["run"] + ".log")).open("a") as stream:
                subprocess.run([sys.executable, "-u", str(SCRIPT), "case", str(output),
                    "--index", str(index)], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
            records.append(base.read_json(result_path))
            launched += 1
        r = records[-1]
        old = baseline[pair["pair"]]
        mlp_ms, kcf_ms = r["solve_ms"]["mean"], float(old["worker_mean_ms"])
        base.export(output, records, final=len(records) == 432)
        faster = mlp_ms < kcf_ms
        state = "stopped_mlp_faster" if faster else ("complete" if len(records) == 432 else "running")
        progress = dict(state=state, completed_runs=len(records), planned_runs=432,
            last_run=pair["run"], updated_unix=time.time(), records=records)
        base.write_json(output / "progress.json", progress)
        print(f"Progress {len(records)}/432: {pair['pair']}; MLP worker {mlp_ms:.3f} ms; matched KCF {kcf_ms:.3f} ms", flush=True)
        if faster:
            report = dict(state=state, reason="User requested stop if MLP is faster than matched KCF",
                pair=pair["pair"], completed_mlp_trials=len(records),
                mlp_worker_mean_ms=mlp_ms, matched_historical_kcf_worker_mean_ms=kcf_ms,
                mlp_request_p99_ms=r["request_latency_ms"]["p99"],
                comparison_scope="One completed matched case; KCF collected in the historical session. No claim of completed 432-trial comparison.",
                updated_unix=time.time())
            base.write_json(output / "STOP_REPORT.json", report)
            print(json.dumps(report, indent=2), flush=True)
            return
        if (output / "STOP_AFTER_CURRENT_TRIAL").exists():
            return


def validate(output):
    base.validate(output)
    report = base.read_json(output / "validation.json")
    report.update(execution_engine="native32_direct_mlp_fp32",
        common_cost_and_optimizer=True, source_audit="source/deploy_robot/kcf_mpc/mpc/mlp_native/execution_audit.json")
    base.write_json(output / "validation.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("init", "validate", "case", "run", "report"))
    parser.add_argument("directory", nargs="?", type=Path, default=DEFAULT)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--child", choices=("controller", "simulator"))
    parser.add_argument("--run-directory", type=Path)
    args = parser.parse_args()
    output = args.directory.resolve()
    if args.child:
        base.child(args.run_directory.absolute(), args.child)
    elif args.action == "init": initialize(output)
    elif args.action == "validate": validate(output)
    elif args.action == "case": base.case(output, args.index, args.pilot)
    elif args.action == "run": run(output, args.limit)
    elif args.action == "report":
        manifest = base.read_json(output / "manifest.json")
        records = [base.read_json(output / "runs" / p["run"] / "evaluation_result.json")
            for p in manifest["pairs"] if (output / "runs" / p["run"] / "evaluation_result.json").exists()]
        base.export(output, records, final=len(records) == 432)
    else: parser.error("Specify an action")


if __name__ == "__main__":
    main()
