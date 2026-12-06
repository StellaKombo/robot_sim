"""Extend the saved walking timing study with 432 direct-MLP trials.

Original cases, policy, physics, scheduler, trace timestamps, and iCEM code
are frozen in a separate source snapshot. KCF/SI summary values are reused
without modification. MLP uses KCF's sampler and cost settings, not a newly
tuned profile. All warmup and validation happen outside measured episodes.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import fcntl
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()
DEFAULT = ROOT / "data/data/paper_mlp_timing_v1"
BASELINE = ROOT / "data/data/paper_mc_tracking_full_v2/stage1/balanced_54"
MODEL = ROOT / "KCF_MPC/results/g1_mlp_walk_onestep_seed43"
MLP_REVISION = "7c9a7785327829be2a3cd2ecffea006b2c0dc67a"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def archive(repository, revision, names, destination):
    payload = subprocess.check_output(["git", "-C", str(repository), "archive", revision, *names])
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(payload)) as stream:
        stream.extractall(destination, filter="data")


def replace_once(path, before, after, count=1):
    text = path.read_text()
    if text.count(before) != count:
        raise RuntimeError(f"Unexpected frozen source in {path}: {before[:70]}")
    path.write_text(text.replace(before, after))


def install_adapter(snapshot):
    deploy = snapshot / "deploy_robot/kcf_mpc"
    original = subprocess.check_output(["git", "-C", str(ROOT / "KCF_MPC"), "show",
                                        MLP_REVISION + ":models/mlp_dynamics.py"])
    config = read_json(MODEL / "config.json")
    assert hashlib.sha256(original).hexdigest() == config["source_sha256"]["models/mlp_dynamics.py"]
    (deploy / "models/mlp_dynamics.py").write_bytes(original)
    shutil.copyfile(SCRIPT.with_name("mlp_jax_backend.py"), deploy / "mpc/mlp_jax_backend.py")
    path = deploy / "mpc/mpc.py"
    replace_once(path, "from kcf_mpc.models.projected import ProjectedG1KCF, is_projected_g1",
                 "from kcf_mpc.models.projected import ProjectedG1KCF, is_projected_g1\n"
                 "from kcf_mpc.models.mlp_dynamics import DirectDynamicsMLP")
    replace_once(path, "if not is_projected_g1(model):",
                 "if not (is_projected_g1(model) or isinstance(model, DirectDynamicsMLP)):", count=2)
    replace_once(path, 'if self.prediction_model not in ("kcf", "single_integrator"):',
                 'if self.prediction_model not in ("kcf", "single_integrator", "mlp"):')
    replace_once(path, "            self._jax_backend = ProjectedJaxMPCBackend(\n",
                 "            backend_type = ProjectedJaxMPCBackend\n"
                 "            if self.prediction_model == 'mlp':\n"
                 "                from kcf_mpc.mpc.mlp_jax_backend import MLPJaxMPCBackend\n"
                 "                backend_type = MLPJaxMPCBackend\n"
                 "            self._jax_backend = backend_type(\n")
    replace_once(path, "    model, _, _ = load_saved_model(\n"
                 "        results_dir,\n        device,\n        mpc_config[\"checkpoint\"],\n    )",
                 "    loader = load_saved_model\n"
                 "    if mpc_config.get('prediction_model') == 'mlp':\n"
                 "        from kcf_mpc.mpc.mlp_jax_backend import load_mlp\n"
                 "        loader = load_mlp\n"
                 "    model, _, _ = loader(results_dir, device, mpc_config['checkpoint'])")
    for path, before in [
        (snapshot / "utils/kcf_controller.py", 'selected_model not in ("kcf", "single_integrator")'),
        (snapshot / "KCF_MPC/config/mpc_config.py", 'model not in ("kcf", "single_integrator")')]:
        replace_once(path, before, before[:-1] + ', "mlp")')


def extract_reference_cases(output, baseline):
    """Read only reference initial states/plans and small numerical probes."""
    index = read_json(ROOT / "data/archives/2026-11-30/monte_carlo_trials.files.json")
    index = index.get("files", index)
    names = {}
    for pair in baseline["pairs"]:
        prefix = pair.get("run_prefix", baseline["name"])
        run = f"{prefix}_{pair['mode']}_{pair['replicate']:03d}_kcf"
        names[run] = pair
    target = output / "reference_cases"
    target.mkdir()
    probes, commands, probe_modes = [], [], []
    found = set()
    source = ROOT / "data/archives/2026-11-30/monte_carlo_trials.tar.zst"
    process = subprocess.Popen(["zstd", "-q", "-d", "-c", str(source)], stdout=subprocess.PIPE)
    with tarfile.open(fileobj=process.stdout, mode="r|") as stream:
        for member in stream:
            parts = Path(member.name).parts
            if not member.isfile() or not parts or parts[0] not in names:
                continue
            pair = names[parts[0]]
            if len(parts) == 2 and parts[1] in ("initial_state.npz", "trial_plan.json"):
                payload = stream.extractfile(member).read()
                recorded = index[member.name]
                expected = recorded.get("sha256", recorded.get("source_sha256"))
                assert hashlib.sha256(payload).hexdigest() == expected
                folder = target / pair["pair"]
                folder.mkdir(exist_ok=True)
                (folder / parts[1]).write_bytes(payload)
                found.add((pair["pair"], parts[1]))
            elif pair["replicate"] == 0 and len(parts) == 3 and parts[1] == "mpc_traces" and parts[2].endswith(".npz"):
                payload = stream.extractfile(member).read()
                with np.load(io.BytesIO(payload), allow_pickle=False) as data:
                    valid = np.flatnonzero(data["completed"] & data["success"])
                    take = valid[np.linspace(0, len(valid) - 1, 12, dtype=int)]
                    probes.append(data["observation"][take].copy())
                    commands.append(data["optimized_controls"][take].astype(np.float32))
                    probe_modes.extend([pair["mode"]] * len(take))
    process.stdout.read()
    process.stdout.close()
    assert process.wait() == 0 and len(found) == 864 and len(probes) == 8
    np.savez_compressed(output / "validation_probes.npz", states=np.concatenate(probes),
                        controls=np.concatenate(commands), modes=np.array(probe_modes))


def initialize(output):
    output.mkdir(parents=True, exist_ok=False)
    baseline = read_json(BASELINE / "manifest.json")
    assert len(baseline["pairs"]) == 432
    snapshot = output / "source"
    archive(ROOT, baseline["revisions"]["."], ["sim", "utils", "policy", "models"], snapshot)
    archive(ROOT / "KCF_MPC", baseline["revisions"]["KCF_MPC"],
            ["config", "models", "mpc", "scripts", "util"], snapshot / "KCF_MPC")
    archive(ROOT / "deploy_robot", baseline["revisions"]["deploy_robot"],
            ["kcf_mpc", "utils"], snapshot / "deploy_robot")
    for name in ("models", "policy"):
        (snapshot / "deploy_robot" / name).symlink_to(ROOT / "deploy_robot" / name, target_is_directory=True)
    (snapshot / "KCF_MPC/results").symlink_to(ROOT / "KCF_MPC/results", target_is_directory=True)
    evaluate = snapshot / "paper/evaluation"
    evaluate.mkdir(parents=True)
    for name in ("monte_carlo.py", "report_monte_carlo.py", "trial_worker.py"):
        payload = SCRIPT.with_name(name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != baseline["evaluation_source_hashes"]["paper/evaluation/" + name]:
            raise RuntimeError(f"Original evaluation source changed: {name}")
        (evaluate / name).write_bytes(payload)
    original_files = {str(p.relative_to(snapshot)): sha(p) for p in snapshot.rglob("*")
                      if p.is_file() and not p.is_symlink() and p.suffix in (".py", ".cu", ".cc", ".cuh")}
    for relative, expected in original_files.items():
        if relative in baseline["source_hashes"]:
            assert expected == baseline["source_hashes"][relative], relative
    install_adapter(snapshot)
    changed = [rel for rel, old in original_files.items() if sha(snapshot / rel) != old]
    assert set(changed) == {"utils/kcf_controller.py", "KCF_MPC/config/mpc_config.py",
                            "deploy_robot/kcf_mpc/mpc/mpc.py"}
    extract_reference_cases(output, baseline)
    base = deepcopy(baseline["base_settings"])
    base.update(prediction_model="mlp", results_dir=str(MODEL), checkpoint="final")
    base["jax"]["compilation_cache_dir"] = str(output / "jax_cache")
    pairs = deepcopy(baseline["pairs"])
    for pair in pairs:
        pair["run"] = f"mlp_timing_v1_{pair['mode']}_{pair['replicate']:03d}"
    protected = {str(p): sha(p) for p in snapshot.rglob("*")
                 if p.is_file() and not p.is_symlink() and p.suffix in (".py", ".cu", ".cc", ".cuh")}
    for path in (SCRIPT, SCRIPT.with_name("mlp_jax_backend.py"), BASELINE / "manifest.json",
                 BASELINE / "final/summary.json", output / "validation_probes.npz"):
        protected[str(path)] = sha(path)
    for directory in (MODEL, ROOT / "KCF_MPC/results/g1_kcf_handoff_epoch03240"):
        for name in ("config.json", "model_final.pt", "normalization.npz"):
            protected[str(directory / name)] = sha(directory / name)
    for key, expected in baseline["source_hashes"].items():
        if key.startswith("deploy_robot/models/") or key == "deploy_robot/policy/g1/g1_29dof_vel.onnx":
            assert sha(ROOT / key) == expected
            protected[str(ROOT / key)] = expected
    manifest = dict(version=1, name=output.name, baseline_manifest=str(BASELINE / "manifest.json"),
                    baseline_summary=str(BASELINE / "final/summary.json"),
                    baseline_manifest_sha256=sha(BASELINE / "manifest.json"),
                    source_revisions=baseline["revisions"], mlp_source_revision=MLP_REVISION,
                    base_settings=base, pairs=pairs, original_source_hashes=original_files,
                    modified_snapshot_files=changed, protected_hashes=protected,
                    protocol=dict(execution="asynchronous_realtime", trials=432,
                        tasks=8, trials_per_task=54, horizon=20, sample_dt=.02, budget_ms=20,
                        timing=baseline["protocol"]["timing"],
                        aggregation="Mean and sample SD across 432 trial-mean worker times; request p99/misses pooled over completed requests.",
                        mlp_tuning="Unmodified KCF costs, bounds, standing-hold and iCEM settings, including three iterations; no MLP-specific tuning.",
                        baseline_tuning="Existing independent KCF/SI tuning retained; KCF 3 iterations and SI 2. Not an equal-work three-way ablation.",
                        prediction="Direct 103-state one-step-trained MLP recursively rolled out without projection or residual connection.",
                        pairing="Original initial states, references, speed variations, duration and sampler seeds; source SHA-256 and per-case equality checks.",
                        hardware="Original i9-14900HX / RTX 4080 Laptop GPU; runs collected in a later session.",
                        failed_trials="Falls retained, not rerun or hidden. Infrastructure failures stop the batch. Timing counts identify all attempted/completed episodes.",
                        pilot="Separate validation/pilot excluded from all 432 trial statistics."))
    write_json(output / "manifest.json", manifest)
    (output / "runs").mkdir()
    (snapshot / "data").mkdir(exist_ok=True)
    (snapshot / "data/data").symlink_to(output / "runs", target_is_directory=True)
    packages = read_json(ROOT / "data/data/paper_mc_tracking_full_v2/environment.json")["packages"]
    environment = dict(python=sys.version, packages={p: importlib.metadata.version(p) for p in packages},
                       gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip())
    assert environment["packages"] == packages, "Software versions differ from original timing study"
    write_json(output / "environment.json", environment)
    print(json.dumps(dict(prepared=str(output), runs=432,
                         nominal_simulation_hours=sum(p["duration_seconds"] for p in pairs) / 3600), indent=2))


def activate(output):
    snapshot = output / "source"
    os.environ["ROBOT_SIM_ROOT_DIR"] = str(snapshot)
    os.environ["RSS_MLP_TIMING_STUDY"] = str(output)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    for directory in (snapshot, snapshot / "KCF_MPC", snapshot / "sim/single",
                      snapshot / "paper/evaluation", snapshot / "deploy_robot"):
        sys.path.insert(0, str(directory))
    from KCF_MPC.scripts import visual_recovery_trial as trial
    import monte_carlo as mc
    import trial_worker
    # Preserve the launcher's lexical ROOT/data/data path contract; the link
    # stores its generated files in this study's runs directory.
    trial.DATA_ROOT = snapshot / "data/data"
    trial.SCRIPT = SCRIPT
    trial.trial_monitor = trial_worker.monitor
    manifest = read_json(output / "manifest.json")

    def protected():
        return {path: sha(path) for path in manifest["protected_hashes"]}

    trial.source_hashes = protected
    mc.run_name = lambda _manifest, pair, _model: pair["run"]
    return trial, mc


def verify_protected(manifest):
    for path, expected in manifest["protected_hashes"].items():
        if sha(path) != expected:
            raise RuntimeError(f"Protected experiment input changed: {path}")


def child(run_directory, kind):
    output = Path(os.environ["RSS_MLP_TIMING_STUDY"])
    trial, _ = activate(output)
    plan = read_json(run_directory / "trial_plan.json")
    {"controller": trial.controller_child, "simulator": trial.simulator_child}[kind](run_directory, plan)


def case(output, index, pilot=False):
    trial, mc = activate(output)
    manifest = read_json(output / "manifest.json")
    verify_protected(manifest)
    pair = deepcopy(manifest["pairs"][index])
    if pilot:
        pair["run"] = "pilot_" + pair["run"]
    directory = output / "runs" / pair["run"]
    if (directory / "evaluation_result.json").exists():
        return read_json(directory / "evaluation_result.json")
    if directory.exists():
        if not (directory / "launcher_result.json").exists():
            raise RuntimeError(f"Preserving an unfinished attempt for inspection: {directory}")
    else:
        base = mc.scaled_settings(manifest["base_settings"], pair["mode"], pair["speed_scale"])
        def settings(*, horizon=None, prediction_model=None):
            selected = deepcopy(base)
            if horizon is not None:
                selected["horizon"] = horizon
            return selected
        options = dict(duration=pair["duration_seconds"])
        if pair["mode"] == "fixed":
            options = dict(experiment=dict(maximum_duration_seconds=pair["duration_seconds"],
                                           holding_seconds=5., recovery_timeout_seconds=pair["duration_seconds"]))
        with patch.object(trial, "get_default_mpc_config", settings):
            trial.parent(pair["run"], initial_xy=pair["initial_pose"][:2],
                         initial_yaw=pair["initial_pose"][2], reference_mode=pair["mode"],
                         seed=pair["seed"], headless=True, synchronous=False, **options)
    reference = output / "reference_cases" / pair["pair"]
    with np.load(reference / "initial_state.npz") as original, np.load(directory / "initial_state.npz") as actual:
        assert set(original.files) == set(actual.files)
        for key in original.files:
            np.testing.assert_array_equal(original[key], actual[key])
    original = read_json(reference / "trial_plan.json")["mpc"]
    actual = read_json(directory / "trial_plan.json")["mpc"]
    allowed = {"prediction_model", "results_dir", "live_trace", "jax", "live_plots"}
    for key in set(original) | set(actual):
        if key not in allowed and original.get(key) != actual.get(key):
            raise RuntimeError(f"Historical settings mismatch: {pair['pair']} {key}")
    assert {k:v for k,v in original["jax"].items() if k != "compilation_cache_dir"} == {
        k:v for k,v in actual["jax"].items() if k != "compilation_cache_dir"}
    record = mc.compact_result(manifest, pair, "mlp")
    record.update(initial_state_matches_original=True, controller_settings_match_original=True,
                  pilot=pilot)
    write_json(directory / "evaluation_result.json", record)
    mc.compress_logs(directory, pair["replicate"])
    print(f"Finished {pair['run']}: {record['outcome']}; worker={record['solve_ms']['mean']:.3f} ms", flush=True)
    return record


def export(output, records, final=False):
    manifest = read_json(output / "manifest.json")
    baseline = read_json(manifest["baseline_summary"])
    completed = {r["pair"]: r for r in records}
    assert len(completed) == len(records) and not any(r.get("pilot") for r in records)
    if final and len(records) != 432:
        raise RuntimeError("Incomplete experiment cannot produce a final table")
    destination = output / ("final" if final else "interim")
    destination.mkdir(exist_ok=True)
    worker_means, requests, workers = [], [], []
    for record in records:
        worker_means.append(record["solve_ms"]["mean"])
        with np.load(output / "runs" / record["run"] / "evaluation_data.npz") as data:
            requests.append(data["solve_request_latency_seconds"] * 1000)
            workers.append(data["solve_compute_seconds"] * 1000)
    if not records:
        return
    def stats(values):
        values = np.asarray(values)
        assert np.isfinite(values).all()
        return dict(n=len(values), mean=float(values.mean()),
                    sd=float(values.std(ddof=1)) if len(values) > 1 else None,
                    p99=float(np.percentile(values, 99)), maximum=float(values.max()))
    request, worker = np.concatenate(requests), np.concatenate(workers)
    mlp = dict(attempted_trials=len(records), full_duration_trials=sum(r["full_duration"] for r in records),
               falls=sum(r["outcome"] == "fall" for r in records),
               trial_mean_worker_ms=stats(worker_means), all_solve_worker_ms=stats(worker),
               all_request_latency_ms=stats(request), request_budget_miss_count=int((request > 20).sum()),
               solve_budget_miss_count=int((worker > 20).sum()),
               solve_failures=sum(r["solve_failures"] for r in records))
    overall = {"kcf": baseline["overall"]["kcf"], "mlp": mlp,
               "single_integrator": baseline["overall"]["single_integrator"]}
    write_json(destination / "summary.json", dict(state="complete" if final else "incomplete",
               overall=overall, protocol=manifest["protocol"], completed_mlp_trials=len(records),
               baseline_summary_sha256=sha(manifest["baseline_summary"])))
    if final:
        rows = []
        for key, label in (("kcf", "KCF"), ("mlp", "MLP"), ("single_integrator", "SI")):
            d = overall[key]
            metric = d["trial_mean_worker_ms"]
            rows.append(f"        {label} & ${metric['mean']:.2f} \\pm {metric['sd']:.2f}$ & "
                        f"{d['all_request_latency_ms']['p99']:.2f} & "
                        f"{d['request_budget_miss_count']}/{d['all_request_latency_ms']['n']}" + r" \\")
        latex = r"""% Requires \usepackage{booktabs}.
\begin{table}[!t]
    \centering
    \footnotesize
    \setlength{\tabcolsep}{3pt}
    \caption{Laptop timing across 432 trials per controller. Worker mean $\pm$ SD
    is across per-trial means; request p99 and counts exceeding 20\,ms use all
    completed requests. Compilation and warmup are excluded.}
    \label{tab:mc-runtime-compact}
    \begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrr@{}}
        \toprule
        Method & Worker (ms) & Request p99 (ms) & Requests $>20$\,ms \\
        \midrule
""" + "\n".join(rows) + r"""
        \bottomrule
    \end{tabular*}
\end{table}
"""
        (destination / "runtime_table_compact.tex").write_text(latex)
    with (destination / "trial_metrics.csv").open("w", newline="") as stream:
        fields = ["pair", "mode", "run", "outcome", "full_duration", "position_rmse_cm", "heading_rmse_degrees", "worker_mean_ms", "request_p99_ms", "completed_requests"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in records:
            writer.writerow({key:r[key] for key in fields[:7]} | dict(
                worker_mean_ms=r["solve_ms"]["mean"], request_p99_ms=r["request_latency_ms"]["p99"],
                completed_requests=r["request_latency_ms"]["n"]))


def run(output, limit=None):
    lock = (output / "runner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = read_json(output / "manifest.json")
    validation = read_json(output / "validation.json")
    assert validation["passed"], "Numerical validation must pass before collecting trials"
    verify_protected(manifest)
    write_json(output / "runner.json", dict(pid=os.getpid(), started_unix=time.time(), python=sys.executable))
    records = []
    launched = 0
    for index, pair in enumerate(manifest["pairs"]):
        result_path = output / "runs" / pair["run"] / "evaluation_result.json"
        if result_path.exists():
            records.append(read_json(result_path))
        else:
            if limit is not None and launched >= limit:
                break
            if shutil.disk_usage(ROOT).free < 650_000_000:
                raise RuntimeError("Less than 650 MB free; stopping before the next trial")
            verify_protected(manifest)
            log = output / "runs" / (pair["run"] + ".log")
            with log.open("a") as stream:
                subprocess.run([sys.executable, "-u", str(SCRIPT), "case", str(output),
                                "--index", str(index)], cwd=ROOT, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
            records.append(read_json(result_path))
            launched += 1
        write_json(output / "progress.json", dict(completed_runs=len(records), planned_runs=432,
                   state="complete" if len(records) == 432 else "running", last_run=pair["run"],
                   updated_unix=time.time(), records=records))
        print(f"Progress {len(records)}/432: {pair['run']}, "
              f"{records[-1]['solve_ms']['mean']:.3f} ms", flush=True)
        export(output, records, final=len(records) == 432)
        if (output / "STOP_AFTER_CURRENT_TRIAL").exists():
            break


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
        child(args.run_directory.absolute(), args.child)
    elif args.action == "init":
        initialize(output)
    elif args.action == "validate":
        validate(output)
    elif args.action == "case":
        case(output, args.index, args.pilot)
    elif args.action == "run":
        run(output, args.limit)
    elif args.action == "report":
        manifest = read_json(output / "manifest.json")
        records = [read_json(output / "runs" / p["run"] / "evaluation_result.json")
                   for p in manifest["pairs"] if (output / "runs" / p["run"] / "evaluation_result.json").exists()]
        export(output, records, final=len(records) == 432)
    else:
        parser.error("Specify an action")


def validate(output):
    activate(output)
    import torch
    import jax
    from kcf_mpc.mpc.mpc import create_mpc_controller
    manifest = read_json(output / "manifest.json")
    verify_protected(manifest)
    torch.set_num_threads(4)
    settings = deepcopy(manifest["base_settings"])
    controller = create_mpc_controller(settings)
    backend = controller._get_jax_backend()
    with np.load(output / "validation_probes.npz") as data:
        states, controls = data["states"].copy(), data["controls"].copy()
    local = np.stack([controller.observation_to_prediction_frame(s)[0] for s in states])
    with torch.no_grad():
        expected = controller.model.rollout(torch.from_numpy(local), torch.from_numpy(controls)).numpy()
    actual = np.stack([np.asarray(backend.native_rollout(backend.lift(s), u)) for s, u in zip(local, controls)])
    batched = []
    for state, command in zip(local[:8], controls[:8]):
        repeated = np.broadcast_to(command, (5, *command.shape)).copy()
        evaluated = np.asarray(backend._population_rollout(backend._array(state), backend._array(repeated), backend.parameters))
        batched.append(evaluated)
    scale = controller.model.normalizer.state_scale.numpy()
    one_step = float(np.max(np.abs((actual[:, :1] - expected[:, :1]) / scale)))
    multi_step = float(np.max(np.abs((actual - expected) / scale)))
    np.testing.assert_allclose(actual[:, 0] / scale, expected[:, 0] / scale, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(actual / scale, expected / scale, rtol=2e-3, atol=2e-3)
    for index, candidate in enumerate(batched):
        np.testing.assert_allclose(candidate / scale, np.broadcast_to(expected[index], candidate.shape) / scale,
                                   rtol=2e-3, atol=2e-3)
    reference = np.broadcast_to(np.r_[local[0, :7], local[0, 8:11]], (20, 10)).copy()
    plan, result = controller.solve(states[0], reference, preceding_command=np.zeros(3))
    assert result.success and np.isfinite(plan).all()
    changes = np.diff(np.vstack((np.zeros(3), plan)), axis=0)
    assert np.all(np.abs(changes) <= np.array(settings["icem"]["command_rate_limits"]) * .02 + 1e-7)
    jax.effects_barrier()
    report = dict(passed=True, backend=backend.execution_implementation,
                  device=str(backend.device), probes=len(local), horizon=20,
                  one_step_max_normalized_difference=one_step,
                  rollout_max_normalized_difference=multi_step,
                  population_rollout_matches_torch=True, optimizer_success=True,
                  command_bounds_and_rate_limits_verified=True,
                  checkpoint_sha256=sha(MODEL / "model_final.pt"))
    write_json(output / "validation.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
