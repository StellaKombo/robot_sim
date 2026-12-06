"""Frozen, independently tuned MLP evaluation on the 432 historical MC cases.

Uses the verified native32 MLP and original simulator, costs, iCEM, scheduler,
scoring and timing. Search/gains are frozen before the first case. Runtime and
accuracy never trigger outcome-dependent stopping or automatic retuning.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
import fcntl
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import mlp_timing as base

ROOT = base.ROOT
SCRIPT = Path(__file__).resolve()
TUNING = ROOT / "data/data/paper_mlp_large_search_gain_check_v1"
MATCHED = ROOT / "data/data/paper_mlp_timing_matched_v2"
DEFAULT = ROOT / "data/data/paper_mlp_mc_tuned_v1"
base.SCRIPT = SCRIPT


def initialize(output):
    tuning = base.read_json(TUNING / "manifest.json")
    base.verify_protected(tuning)
    manifest = deepcopy(base.read_json(MATCHED / "manifest.json"))
    settings = base.read_json(TUNING / "selected_mpc_settings.json")
    assert settings["icem"]["iterations"] == 10
    assert settings["icem"]["population"] == 512
    assert settings["icem"]["elites"] == 20
    assert settings["icem"]["decay"] == 1.25
    assert settings["prediction_model"] == "mlp" and settings["horizon"] == 20
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / "source"
    shutil.copytree(TUNING / "source", snapshot, symlinks=True)
    (snapshot / "data/data").unlink()
    (output / "runs").mkdir()
    (snapshot / "data/data").symlink_to(output / "runs", target_is_directory=True)
    shutil.copytree(MATCHED / "reference_cases", output / "reference_cases")
    shutil.copyfile(MATCHED / "validation_probes.npz", output / "validation_probes.npz")
    settings["jax"]["compilation_cache_dir"] = str(output / "jax_cache")
    manifest.update(version=3, name=output.name, base_settings=settings)
    for pair in manifest["pairs"]:
        pair["run"] = f"mlp_mc_tuned_v1_{pair['mode']}_{pair['replicate']:03d}"
    assert len(manifest["pairs"]) == 432
    assert set(Counter(p["mode"] for p in manifest["pairs"]).values()) == {54}
    assert len({p["pair"] for p in manifest["pairs"]}) == 432
    training_cases = base.read_json(TUNING / "manifest.json")["cases"]
    assert not ({p["seed"] for p in training_cases} & {p["seed"] for p in manifest["pairs"]})
    manifest["protocol"].update(
        comparison="Independently tuned end-to-end controllers; not an equal-work or model-only ablation.",
        mlp_tuning="Frozen selected gains: position/heading stage and terminal weights tripled; 10 iCEM iterations, initial population512, elites20, decay1.25, warm_std0.1. No tuning on these 432 cases.",
        baseline_tuning="Historical KCF and SI measurements unchanged, with their independent settings (3 and 2 iCEM iterations respectively).",
        stop_rule="All 432 predefined cases regardless of accuracy or speed. No 20ms runtime cutoff or faster-than-KCF stopping. Preserve falls; stop on infrastructure failure, input modification, low disk space, or an explicit user stop.",
        tuning_provenance=str(TUNING / "comparison.json"),
        tuning_case_scope="Selected on one separate stop-turn-go tuning case; its seed is excluded from the 432 evaluation cases.",
        retention="Original verified compaction: preserve all compact trajectories and request timings, full diagnostics for replicate0 or failed episodes; losslessly gzip verbose logs.")
    protected = {str(p): base.sha(p) for p in snapshot.rglob("*")
                 if p.is_file() and not p.is_symlink() and p.suffix in (".py", ".cu", ".cc", ".cuh")}
    for path, digest in tuning["protected_hashes"].items():
        if Path(path).is_relative_to(TUNING):
            continue
        assert base.sha(path) == digest, path
        protected[path] = digest
    for path in (SCRIPT, TUNING / "selected_mpc_settings.json", TUNING / "comparison.json",
                 output / "validation_probes.npz"):
        protected[str(path)] = base.sha(path)
    for path in (output / "reference_cases").rglob("*"):
        if path.is_file():
            protected[str(path)] = base.sha(path)
    manifest["protected_hashes"] = protected
    base.write_json(output / "manifest.json", manifest)
    base.write_json(output / "selected_mpc_settings.json", settings)
    base.write_json(output / "progress.json", dict(state="prepared", completed_runs=0,
                    planned_runs=432, updated_unix=time.time()))
    (output / "README.txt").write_text(
        "FROZEN TUNED MLP MONTE CARLO\n\n432 historical matched cases: 54 per task.\n"
        "Fixed trained MLP and independently tuned gains/search. No outcome-based stopping.\n"
        "Historical KCF/SI results are preserved, collected in an earlier session.\n"
        "See manifest.json, validation.json, progress.json, runner.log and interim/final.\n"
        "Warmup/compilation excluded. All completed request timings retained.\n"
        "Tracking tables distinguish full-duration episodes and falls.\n")
    print(dict(prepared=str(output), planned_trials=432,
               nominal_physics_hours=sum(p["duration_seconds"] for p in manifest["pairs"]) / 3600))


def validate(output):
    packages = base.read_json(MATCHED / "environment.json")["packages"]
    actual = {name: importlib.metadata.version(name) for name in packages}
    assert actual == packages, "Software versions changed from historical baseline"
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total",
                                   "--format=csv,noheader"], text=True).strip()
    assert gpu == base.read_json(MATCHED / "environment.json")["gpu"]
    base.write_json(output / "environment.json", dict(python=sys.version, packages=actual, gpu=gpu))
    base.validate(output)
    report = base.read_json(output / "validation.json")
    report.update(frozen_settings_sha256=base.sha(output / "selected_mpc_settings.json"),
                  configuration="10 iterations, population512, elites20, decay1.25, tuned pose costs")
    base.write_json(output / "validation.json", report)


def case(output, index):
    trial, mc = base.activate(output)
    manifest = base.read_json(output / "manifest.json")
    base.verify_protected(manifest)
    pair = deepcopy(manifest["pairs"][index])
    directory = output / "runs" / pair["run"]
    if (directory / "evaluation_result.json").exists():
        return mc.compact_result(manifest, pair, "mlp")
    expected = mc.scaled_settings(manifest["base_settings"], pair["mode"], pair["speed_scale"])
    if directory.exists():
        if not (directory / "launcher_result.json").exists():
            raise RuntimeError(f"Preserving unfinished attempt for inspection: {directory}")
    else:
        def selected_settings(*, horizon=None, prediction_model=None):
            settings = deepcopy(expected)
            if horizon is not None:
                settings["horizon"] = horizon
            return settings
        options = dict(duration=pair["duration_seconds"])
        if pair["mode"] == "fixed":
            options = dict(experiment=dict(maximum_duration_seconds=pair["duration_seconds"],
                holding_seconds=5., recovery_timeout_seconds=pair["duration_seconds"]))
        with patch.object(trial, "get_default_mpc_config", selected_settings):
            trial.parent(pair["run"], initial_xy=pair["initial_pose"][:2],
                initial_yaw=pair["initial_pose"][2], reference_mode=pair["mode"],
                seed=pair["seed"], headless=True, synchronous=False, **options)
    reference = output / "reference_cases" / pair["pair"]
    with np.load(reference / "initial_state.npz") as original, np.load(directory / "initial_state.npz") as actual:
        assert set(original.files) == set(actual.files)
        for key in original.files:
            np.testing.assert_array_equal(original[key], actual[key])
    original = base.read_json(reference / "trial_plan.json")["mpc"]
    actual = base.read_json(directory / "trial_plan.json")["mpc"]
    # The unchanged launcher fills these per-case fields after reading config.
    expected["seed"] = pair["seed"]
    if expected.get("reference_startup") is not None:
        expected["reference_startup"]["initial_pose"] = pair["initial_pose"]
    allowed = {"prediction_model", "results_dir", "live_trace", "jax", "live_plots",
               "icem", "state_weights", "terminal_state_weights"}
    for key in set(original) | set(actual):
        if key not in allowed and original.get(key) != actual.get(key):
            raise RuntimeError(f"Undeclared historical setting change: {pair['pair']} {key}")
    for key in expected:
        if key not in {"live_trace", "jax"} and actual.get(key) != expected[key]:
            raise RuntimeError(f"Frozen tuned configuration changed: {pair['pair']} {key}")
    for key in expected["jax"]:
        assert actual["jax"][key] == expected["jax"][key], key
    record = mc.compact_result(manifest, pair, "mlp")
    record.update(initial_state_matches_original=True,
                  controller_settings_match_frozen_profile=True,
                  independently_tuned=True, pilot=False)
    base.write_json(directory / "evaluation_result.json", record)
    mc.compress_logs(directory, pair["replicate"])
    return record


def export(output, records, final=False):
    base.export(output, records, final=final)
    if not records:
        return
    destination = output / ("final" if final else "interim")
    with (base.BASELINE / "final/trial_metrics.csv").open() as stream:
        historical = list(csv.DictReader(stream))
    all_rows = [dict(mode=r["mode"], method={"kcf":"KCF", "single_integrator":"SI"}[r["prediction_model"]],
        full_duration=r["full_duration"] == "True", outcome=r["outcome"],
        position_rmse_cm=float(r["position_rmse_cm"]) if r["position_rmse_cm"] else None,
        heading_rmse_degrees=float(r["heading_rmse_degrees"]) if r["heading_rmse_degrees"] else None)
        for r in historical]
    all_rows.extend(dict(r, method="MLP") for r in records)
    groups = []
    for mode in dict.fromkeys(p["mode"] for p in base.read_json(output / "manifest.json")["pairs"]):
        for method in ("KCF", "MLP", "SI"):
            rows = [r for r in all_rows if r["mode"] == mode and r["method"] == method]
            complete = [r for r in rows if r["full_duration"]]
            group = dict(mode=mode, method=method, attempted_trials=len(rows),
                         full_duration_trials=len(complete), falls=sum(r["outcome"] == "fall" for r in rows))
            for metric in ("position_rmse_cm", "heading_rmse_degrees"):
                values = [r[metric] for r in complete if r[metric] is not None]
                group[metric + "_mean"] = float(np.mean(values)) if values else None
                group[metric + "_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            groups.append(group)
    with (destination / "tracking_group_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(groups[0]))
        writer.writeheader()
        writer.writerows(groups)
    base.write_json(destination / "tracking_summary.json", dict(
        state="complete" if final else "incomplete", completed_mlp_trials=len(records),
        scope="Independently tuned controllers. RMSE summaries use full-duration trials; falls and attempts reported separately.",
        groups=groups))
    if final:
        table = destination / "runtime_table_compact.tex"
        text = table.read_text().replace("Laptop timing across 432 trials per controller.",
            "Laptop timing across 432 trials per independently tuned controller.")
        table.write_text(text)


def run(output):
    lock = (output / "runner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = base.read_json(output / "manifest.json")
    assert base.read_json(output / "validation.json")["passed"]
    base.verify_protected(manifest)
    base.write_json(output / "runner.json", dict(pid=os.getpid(), started_unix=time.time(), python=sys.executable))
    records = []
    try:
        for index, pair in enumerate(manifest["pairs"]):
            result = output / "runs" / pair["run"] / "evaluation_result.json"
            if not result.exists():
                if shutil.disk_usage(ROOT).free < 650_000_000:
                    raise RuntimeError("Less than 650 MB free; preserving data and stopping before next trial")
                base.verify_protected(manifest)
                base.write_json(output / "progress.json", dict(state="running", completed_runs=len(records),
                    planned_runs=432, active_pair=pair["pair"], updated_unix=time.time()))
                with (output / "runs" / (pair["run"] + ".log")).open("a") as stream:
                    subprocess.run([sys.executable, "-u", str(SCRIPT), "case", str(output),
                        "--index", str(index)], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
            records.append(base.read_json(result))
            r = records[-1]
            final = len(records) == 432
            base.write_json(output / "progress.json", dict(state="complete" if final else "running",
                completed_runs=len(records), planned_runs=432, last_pair=pair["pair"],
                updated_unix=time.time(), records=records))
            print(f"{len(records)}/432 {pair['pair']}: outcome={r['outcome']} position={r['position_rmse_cm']}cm heading={r['heading_rmse_degrees']}degrees worker={r['solve_ms']['mean']:.3f}ms", flush=True)
            if len(records) == 1 or len(records) % 8 == 0 or final:
                export(output, records, final=final)
            if (output / "STOP_AFTER_CURRENT_TRIAL").exists():
                export(output, records)
                base.write_json(output / "progress.json", dict(state="stopped_after_current_trial",
                    completed_runs=len(records), planned_runs=432, updated_unix=time.time()))
                return
    except Exception as error:
        base.write_json(output / "progress.json", dict(state="error", completed_runs=len(records),
            planned_runs=432, active_pair=pair["pair"], error=repr(error), updated_unix=time.time()))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("init", "validate", "case", "run", "start", "report"))
    parser.add_argument("directory", nargs="?", type=Path, default=DEFAULT)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--child", choices=("controller", "simulator"))
    parser.add_argument("--run-directory", type=Path)
    args = parser.parse_args()
    output = args.directory.resolve()
    if args.child:
        base.child(args.run_directory.absolute(), args.child)
    elif args.action == "init": initialize(output)
    elif args.action == "validate": validate(output)
    elif args.action == "case": case(output, args.index)
    elif args.action == "run": run(output)
    elif args.action == "start":
        assert base.read_json(output / "validation.json")["passed"]
        with (output / "runner.log").open("a") as stream:
            process = subprocess.Popen([sys.executable, "-u", str(SCRIPT), "run", str(output)],
                cwd=ROOT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        print(dict(started_pid=process.pid, directory=str(output), log=str(output / "runner.log")))
    elif args.action == "report":
        manifest = base.read_json(output / "manifest.json")
        records = [base.read_json(output / "runs" / p["run"] / "evaluation_result.json")
            for p in manifest["pairs"] if (output / "runs" / p["run"] / "evaluation_result.json").exists()]
        export(output, records, final=len(records) == 432)
    else:
        parser.error("Specify an action")


if __name__ == "__main__":
    main()
