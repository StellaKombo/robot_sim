"""Six predeclared small/wide MLP pairs with identical corrected MPC settings.

This is an exploratory architecture comparison, separate from the completed
432-trial benchmark. Both checkpoints are frozen; there is no tuning or
outcome-dependent case selection. Each size uses the same GPU algorithm,
candidate batching, correction, simulator, costs, seeds, and initial states.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import mlp_corrected_monte_carlo as existing
import mlp_timing as base
import check_mlp_wide_corrected as correction

ROOT = base.ROOT
SCRIPT = Path(__file__).resolve()
SOURCE = ROOT / "data/data/paper_mlp_corrected_mc_v1"
DEFAULT = ROOT / "data/data/paper_mlp_size_corrected_pilot_v1"
MODELS = {
    "small": ROOT / "KCF_MPC/results/g1_mlp_walk_onestep_seed43",
    "wide": ROOT / "KCF_MPC/results/g1_mlp_walk_onestep_width2688_seed43",
}
MODES = ("lissajous", "slalom", "stop_turn_go")
REPLICATES = (2, 3)


def configure(output):
    base.SCRIPT = SCRIPT
    base.MODEL = Path(base.read_json(output / "manifest.json")["base_settings"]["results_dir"])


def resize_native(snapshot, width):
    """Change only static layer dimensions and packed-parameter offsets."""
    native = snapshot / "deploy_robot/kcf_mpc/mpc/mlp_native"
    dims = [106, width, width, width, 103]
    weights, biases, gammas, betas = [], [], [], []
    offset = 0
    for a, b in zip(dims, dims[1:]):
        weights.append(offset)
        offset += a*b
    for b in dims[1:]:
        biases.append(offset)
        offset += b
    for _ in range(3):
        gammas.append(offset)
        offset += width
        betas.append(offset)
        offset += width
    count = offset
    text = (native / "rollout.cu").read_text()
    text = text.replace("2688", str(width))
    for name, values in (("kWeight", weights), ("kBias", biases),
                         ("kGamma", gammas), ("kBeta", betas)):
        text, n = re.subn(rf"({name}\[\d\] = )\{{[^}}]+\}};",
                          lambda m: m[1] + "{" + ",".join(map(str, values)) + "};", text)
        assert n == 1, name
    text, n = re.subn(r"constexpr int kMean = .*?;\nconstexpr int kInputScale = .*?;",
                     f"constexpr int kMean = {count}, kScale = {count+103}, kInputMean = {count+206};\n"
                     f"constexpr int kInputScale = {count+209}, kEpsilon = {count+212};", text)
    assert n == 1
    (native / "rollout.cu").write_text(text)
    ffi = native / "rollout_ffi.cc"
    ffi.write_text(ffi.read_text().replace("kParameters = 15036990", f"kParameters = {count+215}")
                   .replace("kForwardWorkspacePerStep = 8064", f"kForwardWorkspacePerStep = {3*width}"))
    runtime = native / "runtime.py"
    text = runtime.read_text().replace("15036990, 8064", f"{count+215}, {3*width}")
    runtime.write_text(text.replace("2688", str(width)))
    return count


def initialize(output):
    original = base.read_json(SOURCE / "manifest.json")
    assert base.read_json(SOURCE / "progress.json")["state"] == "complete"
    assert original["predictor_validation"]["passed"]
    output.mkdir(parents=True, exist_ok=False)
    pairs = [deepcopy(next(p for p in original["pairs"] if p["mode"] == mode and p["replicate"] == rep))
             for rep in REPLICATES for mode in MODES]
    # Case list and alternating execution order are frozen before any new run.
    jobs = []
    for i, pair in enumerate(pairs):
        for variant in (("small", "wide") if i % 2 == 0 else ("wide", "small")):
            jobs.append(dict(variant=variant, case_index=i, pair=pair["pair"]))
    manifests = {}
    for variant, model in MODELS.items():
        destination = output / variant
        destination.mkdir()
        (destination / "runs").mkdir()
        snapshot = destination / "source"
        shutil.copytree(SOURCE / "source", snapshot, symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "build", ".cache"))
        (snapshot / "data/data").unlink()
        (snapshot / "data/data").symlink_to(destination / "runs", target_is_directory=True)
        config = base.read_json(model / "config.json")
        assert config["training_horizon"] == 1 and config["num_hidden_layers"] == 3
        assert config["normalization_sha256"] == base.sha(MODELS["wide"] / "normalization.npz")
        if variant == "small":
            assert resize_native(snapshot, config["hidden_dim"]) == config["trainable_parameters"]
        settings = deepcopy(original["base_settings"])
        settings["results_dir"] = str(model)
        settings["jax"]["compilation_cache_dir"] = str(destination / "jax_cache")
        selected = deepcopy(pairs)
        for pair in selected:
            pair["run"] = f"size_pilot_{variant}_{pair['pair']}"
            shutil.copytree(SOURCE / "reference_cases" / pair["pair"],
                            destination / "reference_cases" / pair["pair"])
        shutil.copyfile(SOURCE / "validation_probes.npz", destination / "validation_probes.npz")
        base.write_json(destination / "selected_mpc_settings.json", settings)
        protected = {str(p): base.sha(p) for p in snapshot.rglob("*")
                     if p.is_file() and not p.is_symlink() and p.suffix in (".py", ".cu", ".cc", ".cuh")}
        for path in [SCRIPT, Path(base.__file__), Path(existing.__file__), Path(correction.__file__),
                     SOURCE / "manifest.json", SOURCE / "final/summary.json",
                     destination / "selected_mpc_settings.json", destination / "validation_probes.npz",
                     model / "model_final.pt", model / "normalization.npz", model / "config.json"]:
            protected[str(path)] = base.sha(path)
        manifest = dict(name=destination.name, variant=variant, base_settings=settings, pairs=selected,
                        protected_hashes=protected, predictor_variant="MLP + physics-informed correction",
                        predictor_validation=dict(passed=False),
                        model_parameters=config["trainable_parameters"], hidden_width=config["hidden_dim"],
                        protocol=dict(purpose="Exploratory size comparison; six cases, no tuning.",
                                      horizon=20, sample_dt=.02, correction_balance=.1,
                                      candidate_mapping="one1024-thread block per candidate; sequential horizon; identical FP32 ILP4 primitives",
                                      prefix_mapping="32 cooperative1024-thread blocks; weights streamed in both sizes",
                                      controls="Same costs, bounds, rate limits, standing hold, handover, iCEM20x1, elites5, and frozen case definitions.",
                                      training="Both one-step checkpoints; identical dataset normalizer, training seed, objective terms and sampling period. Training duration/checkpoint selection are not identical.",
                                      scope="Selected checkpoints and fixed shared controller settings; no general claim that larger networks are necessary."))
        base.write_json(destination / "manifest.json", manifest)
        manifests[variant] = str(destination / "manifest.json")
    # Only architecture-dependent native files may differ between variants.
    changed = []
    for a in (output / "small/source").rglob("*"):
        if not a.is_file() or a.is_symlink() or a.suffix not in (".py", ".cu", ".cc", ".cuh"):
            continue
        relative = a.relative_to(output / "small/source")
        b = output / "wide/source" / relative
        if base.sha(a) != base.sha(b):
            changed.append(str(relative))
    assert set(changed) == {"deploy_robot/kcf_mpc/mpc/mlp_native/rollout.cu",
                            "deploy_robot/kcf_mpc/mpc/mlp_native/runtime.py",
                            "deploy_robot/kcf_mpc/mpc/mlp_native/rollout_ffi.cc"}, changed
    settings = [base.read_json(output/v/"selected_mpc_settings.json") for v in MODELS]
    for s in settings:
        s.pop("results_dir")
        s["jax"].pop("compilation_cache_dir")
    assert settings[0] == settings[1]
    base.write_json(output / "manifest.json", dict(predeclared_unix=time.time(), pairs=pairs, jobs=jobs,
                    variants=manifests, changed_native_files=changed, settings_equal_except_model_and_cache=True,
                    purpose="Test whether the chosen wider checkpoint improves corrected MPC tracking in a small controlled pilot.",
                    stopping_rule="Run all twelve episodes, retain all outcomes; no tuning or result-dependent stopping."))
    base.write_json(output / "progress.json", dict(state="prepared", completed_runs=0, planned_runs=12))
    print(json.dumps(dict(output=str(output), cases=6, runs=12, matched_settings=True), indent=2))


def validate(output):
    configure(output)
    correction.validate(output)
    manifest = base.read_json(output / "manifest.json")
    manifest["predictor_validation"] = base.read_json(output / "validation.json")
    base.write_json(output / "manifest.json", manifest)


def case(output, index):
    configure(output)
    manifest = base.read_json(output / "manifest.json")
    assert manifest["predictor_validation"]["passed"]
    record = existing.case(output, index)
    record.update(pilot=True, independently_tuned=False, variant=manifest["variant"],
                  shared_mpc_settings=True, model_parameters=manifest["model_parameters"])
    base.write_json(output / "runs" / record["run"] / "evaluation_result.json", record)
    return record


def report(output):
    manifest = base.read_json(output / "manifest.json")
    rows = []
    for job in manifest["jobs"]:
        sub = output / job["variant"]
        m = base.read_json(sub / "manifest.json")
        pair = m["pairs"][job["case_index"]]
        path = sub / "runs" / pair["run"] / "evaluation_result.json"
        if not path.exists():
            continue
        r = base.read_json(path)
        rows.append(dict(variant=job["variant"], pair=pair["pair"], task=pair["mode"],
                         position_rmse_cm=r["position_rmse_cm"], heading_rmse_deg=r["heading_rmse_degrees"],
                         worker_mean_ms=r["solve_ms"]["mean"], request_p99_ms=r["request_latency_ms"]["p99"],
                         full_duration=r["full_duration"], outcome=r["outcome"], solve_failures=r["solve_failures"]))
    if rows:
        with (output / "results.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["variant"]].append(row)
    summary = dict(state="complete" if len(rows) == 12 else "running", completed_runs=len(rows),
                   planned_runs=12, rows=rows, groups={})
    for variant, records in grouped.items():
        summary["groups"][variant] = dict(n=len(records),
            position_rmse_cm_mean=float(np.mean([r["position_rmse_cm"] for r in records])),
            heading_rmse_deg_mean=float(np.mean([r["heading_rmse_deg"] for r in records])),
            trial_mean_worker_ms=float(np.mean([r["worker_mean_ms"] for r in records])),
            full_duration=sum(r["full_duration"] for r in records),
            falls=sum(r["outcome"] == "fall" for r in records),
            solve_failures=sum(r["solve_failures"] for r in records))
    base.write_json(output / "summary.json", summary)
    return summary


def run(output):
    manifest = base.read_json(output / "manifest.json")
    def child(action, destination, index=None):
        command = [sys.executable, "-u", str(SCRIPT), action, str(destination)]
        if index is not None:
            command += ["--index", str(index)]
        log = destination / (f"case_{index:02d}.log" if index is not None else "validation_console.log")
        with log.open("w") as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=os.environ.copy())
        if result.returncode:
            raise RuntimeError(f"{action} failed: {log}\n{log.read_text()[-2500:]}")
    for variant in MODELS:
        destination = output / variant
        validation = destination / "validation.json"
        if not validation.exists():
            child("validate", destination)
        assert base.read_json(validation)["passed"]
        print(f"Numerical validation passed: {variant}", flush=True)
    for i, job in enumerate(manifest["jobs"]):
        if shutil.disk_usage(output).free < 650*1024**2:
            raise RuntimeError("Pilot stopped before next episode: less than650MiB free")
        base.write_json(output / "progress.json", dict(state="running", completed_runs=i, planned_runs=12,
                        active=job, updated_unix=time.time()))
        child("case", output / job["variant"], job["case_index"])
        summary = report(output)
        r = summary["rows"][-1]
        print(f"{i+1}/12 {job['variant']} {job['pair']}: position={r['position_rmse_cm']:.3f}cm "
              f"heading={r['heading_rmse_deg']:.3f}deg worker={r['worker_mean_ms']:.3f}ms", flush=True)
        base.write_json(output / "progress.json", dict(state=summary["state"], completed_runs=i+1,
                        planned_runs=12, updated_unix=time.time()))
    print(json.dumps(report(output)["groups"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("init", "validate", "case", "run", "report"))
    parser.add_argument("directory", nargs="?", type=Path, default=DEFAULT)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--child", choices=("controller", "simulator"))
    parser.add_argument("--run-directory", type=Path)
    args = parser.parse_args()
    if args.child:
        base.SCRIPT = SCRIPT
        base.child(args.run_directory.absolute(), args.child)
        return
    output = args.directory.resolve()
    if args.action == "init": initialize(output)
    elif args.action == "validate": validate(output)
    elif args.action == "case": case(output, args.index)
    elif args.action == "run": run(output)
    elif args.action == "report": print(json.dumps(report(output), indent=2))
    else: parser.error("Specify an action")


if __name__ == "__main__":
    main()
