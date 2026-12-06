"""Reproducible, serial, paired paper evaluations of the existing live controller.

This orchestrator never edits controller settings on disk. Each run uses the
existing asynchronous MuJoCo launcher, with an explicitly saved reference and
initial condition. Launch with the robot_sim Python environment and GPU access.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from KCF_MPC.scripts import visual_recovery_trial as trial
from KCF_MPC.config.mpc_config import get_default_mpc_config, REFERENCE_MODES
from utils.kcf_reference import PlanarReference

MODES = REFERENCE_MODES
# Keep the originally specified three paths and seeds unchanged on expansion.
SEED_OFFSETS = {mode:1000*index for index,mode in enumerate(
    ("lissajous","rounded_square","star","fixed","waypoints","hairpin","slalom","stop_turn_go"))}
CONTROLLERS = ("kcf", "single_integrator")
BASE_SEED = 20261129


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def load_json(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scaled_settings(base, mode, speed_scale):
    settings = deepcopy(base)
    settings["reference_mode"] = mode
    key = 'waypoint_reference' if mode == 'waypoints' else f"{mode}_reference"
    if mode == "lissajous":
        settings[key]["omega"] *= speed_scale
    elif mode == "waypoints":
        settings[key]["times_s"] = [t/speed_scale for t in settings[key]["times_s"]]
    elif mode == "fixed":
        settings["reference_startup"]["maximum_linear_speed"] *= speed_scale
        settings["reference_startup"]["maximum_yaw_rate"] *= speed_scale
    else:
        settings[key]["speed"] *= speed_scale
        if mode in ("star", "stop_turn_go"):
            settings[key]["yaw_rate"] *= speed_scale
    return settings


def build_manifest(name, count, *, reuse=None):
    base = get_default_mpc_config()
    original = None if reuse is None else load_json(reuse / 'manifest.json')
    if original is not None:
        if trial.source_hashes() != original['source_hashes']:
            raise RuntimeError('Controller/physics/checkpoint changed; cannot reuse the original trials')
        if count != original['trials_per_controller_per_path']:
            raise ValueError('Expansion must preserve the original replication count')
        base = deepcopy(original['base_settings'])
    pairs = []
    for replicate in range(count):
        for mode in MODES:
            seed = BASE_SEED + SEED_OFFSETS[mode] + replicate
            rng = np.random.default_rng(seed)
            scale = float(rng.uniform(0.9, 1.1))
            jitter = np.r_[rng.uniform(-0.05, 0.05, 2), rng.uniform(-math.pi / 36, math.pi / 36)]
            settings = scaled_settings(base, mode, scale)
            path = PlanarReference(settings)
            initial = (np.zeros(3) if mode == 'fixed' else path.reference(0.0)[0]) + jitter
            path.set_initial_pose(initial)
            if mode == 'fixed':
                duration = 30.0
            else:
                period = (2 * math.pi / path.omega if mode == "lissajous" else
                          path.duration if path.duration is not None else path.period)
                duration = math.ceil((period + path.startup_delay + 2.0) / 0.02) * 0.02
            # Randomized order is fixed before any outcomes are available.
            order = list(CONTROLLERS)
            if rng.integers(2):
                order.reverse()
            pairs.append(dict(pair=f"{mode}_{replicate:03d}", mode=mode,
                replicate=replicate, seed=seed, speed_scale=scale,
                initial_pose=initial.tolist(), initial_perturbation=jitter.tolist(),
                duration_seconds=duration,
                score_start_seconds=float(path.startup['hold_seconds'] + path._startup_duration),
                controller_order=order))
    if original is not None:
        previous = {p['pair']:p for p in original['pairs']}
        for pair in pairs:
            if pair['pair'] in previous:
                if pair != previous[pair['pair']]:
                    raise RuntimeError(f"Expansion changed a predefined case: {pair['pair']}")
                pair['run_prefix'] = original['name']
    manifest = dict(version=2, name=name, trials_per_controller_per_path=count,
        modes=list(MODES), controllers=list(CONTROLLERS), base_seed=BASE_SEED,
        execution="asynchronous_realtime", base_settings=base,
        protocol=dict(
            comparison="End-to-end controllers with their pre-existing independent tuning; not a model-only ablation.",
            pairing="Identical initial full robot state, reference, and sampler seed within each pair; serial GPU execution.",
            randomization="Uniform initial XY offsets +/-0.05 m, yaw +/-5 degrees, speed multiplier U[0.9,1.1]. Waypoints use inverse time scaling; fixed pose uses startup speed scaling. No mass/friction changes or pushes.",
            path_coverage="One complete cycle for repeating references or the entire finite sequence, followed by 2 s and the recorded startup delay. Fixed-pose acquisition/holding uses a common 30 s horizon with no error-based early termination.",
            scoring="Primary tracking RMSE is computed at matching reference times after smooth startup through the fixed episode end. No nearest-path alignment, smoothing, or time warping.",
            aggregation="Mean +/- sample SD (ddof=1) of per-trial metrics. Tracking summaries identify the full-duration subset and report falls separately. Paired bootstrap CIs use complete pairs only.",
            timing="Completed solve worker wall time includes handover prediction, trace preparation, optimization and completed GPU-to-host output; excludes startup compilation. Request-to-completion latency is recorded separately.",
            timing_display="Bar height is the mean of per-trial mean worker latencies; error bars are between-trial sample SD. All-solve p99 and deadline misses are tabulated separately.",
            budget_ms=1000 * base["live_command_deadline"],
            policy="Same frozen 29-DoF walking ONNX policy and MuJoCo robot/PD gains for both controllers.",
            controller_differences="Current KCF and SI cost gains, standing-hold gains, iCEM warm_std, and iCEM iteration counts are retained and serialized. KCF uses 3 iterations; SI uses 2. This is not equal solver work.",
            retention="All trials retain plans, initial states, compact measured/reference trajectories and every completed solve timing/outcome. Full high-dimensional diagnostic traces are also retained for replicate 0 and failed episodes. Other redundant generated full-state files are removed only after compact verification; verbose text logs are losslessly gzip-compressed after each completed run.",
            inference_scope="Results apply to this laptop, software stack, frozen policy, reference family and tested perturbation distribution. Empirical deadlines do not establish a hard real-time guarantee."),
        source_hashes=trial.source_hashes(),
        evaluation_source_hashes={str(path.relative_to(ROOT)):digest(path) for path in
            (Path(__file__), Path(__file__).with_name("report_monte_carlo.py"),
             Path(__file__).with_name("trial_worker.py"))},
        revisions={str(directory.relative_to(ROOT)) or ".":subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=directory, text=True).strip()
            for directory in (ROOT, ROOT / "KCF_MPC", ROOT / "deploy_robot")}, pairs=pairs)
    if original is not None:
        manifest['expansion'] = dict(original_manifest=str((reuse/'manifest.json').resolve()),
            original_manifest_sha256=digest(reuse/'manifest.json'),
            preserved_pair_definitions=len(original['pairs']),
            reason='User requested coverage of every configured reference mode; original outcomes and predefined cases retained.')
    return manifest


def run_name(manifest, pair, model):
    tag = "kcf" if model == "kcf" else "si"
    return f"{pair.get('run_prefix',manifest['name'])}_{pair['mode']}_{pair['replicate']:03d}_{tag}"


def run_case(manifest_path, pair_index, model):
    manifest = load_json(manifest_path)
    pair = manifest["pairs"][pair_index]
    if trial.source_hashes() != manifest["source_hashes"]:
        raise RuntimeError("Controller/physics/checkpoint sources changed since manifest creation")
    if manifest['version'] >= 2:
        for relative, expected in manifest['evaluation_source_hashes'].items():
            if relative.endswith('report_monte_carlo.py'):
                continue  # Presentation updates are versioned by the exporter.
            if digest(ROOT/relative) != expected:
                raise RuntimeError(f'Evaluation source changed: {relative}')
    base = scaled_settings(manifest["base_settings"], pair["mode"], pair["speed_scale"])

    def selected_settings(*, horizon=None, prediction_model=None):
        settings = deepcopy(base)
        if horizon is not None:
            settings["horizon"] = horizon
        return settings

    options = dict(duration=pair['duration_seconds'])
    script = trial.SCRIPT
    if pair['mode'] == 'fixed':
        script = Path(__file__).with_name('trial_worker.py')
        options = dict(experiment=dict(maximum_duration_seconds=pair['duration_seconds'],
            holding_seconds=5.0, recovery_timeout_seconds=pair['duration_seconds']))
    original_hashes = trial.source_hashes

    def execution_hashes():
        hashes = original_hashes()
        hashes.pop('paper/evaluation/report_monte_carlo.py',None)
        return hashes

    with patch.object(trial, "get_default_mpc_config", selected_settings), patch.object(trial,'SCRIPT',script), patch.object(trial,'source_hashes',execution_hashes):
        trial.parent(run_name(manifest, pair, model), initial_xy=pair["initial_pose"][:2],
            initial_yaw=pair["initial_pose"][2], reference_mode=pair["mode"],
            seed=pair["seed"],
            single_integrator=model == "single_integrator", headless=True,
            synchronous=False, **options)


def statistics(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    return dict(n=len(values), mean=float(values.mean()),
        sd=float(values.std(ddof=1)) if len(values) > 1 else None,
        p99=float(np.percentile(values, 99)), maximum=float(values.max()))


def compact_result(manifest, pair, model):
    directory = trial.DATA_ROOT / run_name(manifest, pair, model)
    result_path = directory / "evaluation_result.json"
    if result_path.exists():
        record = load_json(result_path)
        if digest(directory / "evaluation_data.npz") != record["compact_sha256"]:
            raise RuntimeError(f"Compact data hash mismatch: {directory}")
        return record
    launcher = load_json(directory / "launcher_result.json")
    result = launcher.get("simulator")
    if (not launcher["sources_unchanged"] or launcher["interrupted"] or result is None
            or launcher["simulator_returncode"] != 0 or launcher["controller_returncode"] != 0
            or result["outcome"] not in ("complete", "fall")):
        raise RuntimeError(f"Infrastructure failure, not a valid trial: {directory}")
    plan = load_json(directory / "trial_plan.json")
    reference = PlanarReference(plan["mpc"])
    with np.load(directory / "g1_rom_data.npz", allow_pickle=False) as data:
        poses = data["q_rom_log"][0].astype(float)
        times = np.arange(len(poses)) * float(data["log_dt"])
        command = data["cmd_log"][0].copy()
    target = reference.reference(times)[0]
    position = np.linalg.norm(poses[:, :2] - target[:, :2], axis=1)
    heading = np.degrees(np.arctan2(np.sin(poses[:, 2] - target[:, 2]), np.cos(poses[:, 2] - target[:, 2])))
    if not np.isfinite(np.c_[poses, target, position, heading]).all():
        raise RuntimeError(f"Nonfinite measurement/reference: {directory}")
    keep = (times >= pair["score_start_seconds"] - 1e-8) & (times <= pair["duration_seconds"] + 1e-8)
    traces = list((directory / "mpc_traces").glob("*.npz"))
    if len(traces) != 1:
        raise RuntimeError(f"Expected one complete trace: {directory}")
    with np.load(traces[0], allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        if metadata.get("dropped", 0) or metadata.get("dropped_ticks", 0):
            raise RuntimeError(f"Trace capture overflow: {directory}")
        completed = data["completed"]
        arrays = {"time_s":times, "measured_pose":poses, "reference_pose":target,
            "command":command, "position_error_m":position, "heading_error_degrees":heading,
            "scored":keep}
        for key in ("state_time", "compute_seconds", "prediction_seconds", "request_latency_seconds",
                    "success", "deadline_missed", "latency_missed", "plan_accepted", "handover_reason"):
            arrays["solve_" + key] = data[key][completed].copy()
        for key in ("state_time", "callback_seconds", "reason", "solve_pending", "command", "plan_age"):
            arrays["tick_" + key] = data["tick_" + key].copy()
    if not len(arrays["solve_compute_seconds"]):
        raise RuntimeError(f"No completed solves: {directory}")
    compact = directory / "evaluation_data.npz"
    np.savez_compressed(compact, **arrays)
    with np.load(compact, allow_pickle=False) as saved:
        for key, value in arrays.items():
            np.testing.assert_array_equal(saved[key], value)
    solve_ms = arrays["solve_compute_seconds"] * 1000
    latency_ms = arrays["solve_request_latency_seconds"] * 1000
    full_duration = result["outcome"] == "complete" and result["sim_time"] >= pair["duration_seconds"] - 0.021
    p = position[keep]
    h = heading[keep]
    record = dict(pair=pair["pair"], mode=pair["mode"], replicate=pair["replicate"],
        seed=pair["seed"], prediction_model=model, run=directory.name,
        outcome=result["outcome"], full_duration=full_duration,
        observed_seconds=result["sim_time"], requested_seconds=pair["duration_seconds"],
        scored_samples=int(keep.sum()),
        position_rmse_cm=float(100 * np.sqrt(np.mean(p*p))) if len(p) else None,
        heading_rmse_degrees=float(np.sqrt(np.mean(h*h))) if len(h) else None,
        mean_position_error_cm=float(100 * p.mean()) if len(p) else None,
        position_p95_cm=float(100 * np.percentile(p,95)) if len(p) else None,
        solve_ms=statistics(solve_ms), request_latency_ms=statistics(latency_ms),
        solve_budget_miss_count=int(np.sum(solve_ms > 1000 * plan['mpc']['live_command_deadline'])),
        solve_failures=int(np.sum(~arrays['solve_success'])),
        policy_tick_count=len(arrays['tick_state_time']),
        handover_reasons={str(reason):int(np.sum(arrays['solve_handover_reason'] == reason))
                          for reason in np.unique(arrays['solve_handover_reason'])},
        physics_wall_seconds=result['wall_seconds'],
        compact_sha256=digest(compact),
        source_trace_sha256=digest(traces[0]),
        full_diagnostics_retained=pair['replicate'] == 0 or not full_duration)
    save_json(result_path, record)
    if not record["full_diagnostics_retained"]:
        # Only redundant files generated by this experiment are compacted.
        traces[0].unlink()
        for name in ('g1_29dof_data.npz', 'g1_rom_data.npz', 'applied_policy_commands.npz'):
            (directory / name).unlink(missing_ok=True)
    return record


def verify_pair(manifest, pair):
    directories = [trial.DATA_ROOT / run_name(manifest, pair, model) for model in CONTROLLERS]
    with np.load(directories[0] / 'initial_state.npz') as a, np.load(directories[1] / 'initial_state.npz') as b:
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    plans = [load_json(directory / 'trial_plan.json')['mpc'] for directory in directories]
    keys = ['reference_mode', 'reference', 'reference_startup', 'horizon',
            'input_lower_bounds', 'input_upper_bounds']
    if pair['mode'] != 'fixed':
        keys.append('waypoint_reference' if pair['mode']=='waypoints' else f"{pair['mode']}_reference")
    for key in keys:
        if plans[0][key] != plans[1][key]:
            raise RuntimeError(f"Pair reference/configuration mismatch for {key}: {pair['pair']}")


def compress_logs(directory, replicate):
    if replicate == 0:
        return
    provenance = directory/'compressed_logs.json'
    records = load_json(provenance) if provenance.exists() else {}
    for name in ('controller.log','simulator.log'):
        path = directory/name
        if not path.exists() or path.stat().st_size < 100_000:
            continue
        raw = path.read_bytes()
        compressed = gzip.compress(raw, compresslevel=6, mtime=0)
        if gzip.decompress(compressed) != raw:
            raise RuntimeError('Lossless log compression verification failed')
        target = path.with_suffix(path.suffix+'.gz')
        if target.exists():
            if gzip.decompress(target.read_bytes()) != raw:
                raise RuntimeError(f'Conflicting compressed log: {target}')
        else:
            target.write_bytes(compressed)
        records[name] = dict(uncompressed_sha256=hashlib.sha256(raw).hexdigest(),
            compressed_sha256=digest(target),original_bytes=len(raw),compressed_bytes=len(compressed))
        save_json(provenance,records)
        path.unlink()


def run_batch(directory, limit=None):
    directory = directory.resolve()
    manifest_path = directory / "manifest.json"
    manifest = load_json(manifest_path)
    handle = (directory / "runner.lock").open("a")
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    by_run = {}
    for pair in manifest['pairs']:
        for model in CONTROLLERS:
            run = trial.DATA_ROOT/run_name(manifest,pair,model)
            if (run/'evaluation_result.json').exists():
                by_run[run.name] = load_json(run/'evaluation_result.json')
    records = list(by_run.values())
    launched = 0
    save_json(directory / "runner.json", dict(pid=os.getpid(), started_unix=time.time(), python=sys.executable,
        evaluation_source_sha256=digest(Path(__file__))))
    for index, pair in enumerate(manifest["pairs"]):
        for model in pair["controller_order"]:
            run = trial.DATA_ROOT / run_name(manifest, pair, model)
            if not (run / "evaluation_result.json").exists():
                if limit is not None and launched >= limit:
                    return
                if trial.source_hashes() != manifest["source_hashes"]:
                    raise RuntimeError("Sources changed; refusing to mix experimental configurations")
                if shutil.disk_usage(ROOT).free < 650_000_000:
                    raise RuntimeError("Less than 650 MB free; preserving data and stopping before the next trial")
                if run.exists():
                    # Resume extraction after a finished trial, but never overwrite a failed attempt.
                    if not (run / 'launcher_result.json').exists():
                        raise RuntimeError(f"Incomplete attempt needs inspection before resuming: {run}")
                else:
                    print(f"Starting {run.name} ({len(records)+1}/{2*len(manifest['pairs'])})", flush=True)
                    with (directory / f"{run.name}.log").open("x") as log:
                        subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()),
                            'case', str(manifest_path), str(index), model], cwd=ROOT,
                            env=dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1'),
                            stdout=log, stderr=subprocess.STDOUT, check=True)
                    launched += 1
            record = compact_result(manifest, pair, model)
            compress_logs(run,pair['replicate'])
            by_run[record['run']] = record
            records = list(by_run.values())
            save_json(directory / 'progress.json', dict(completed_runs=len(records),
                planned_runs=2*len(manifest['pairs']), last_run=record['run'],
                state='running', updated_unix=time.time(), records=records))
            error = record['position_rmse_cm']
            error_label = 'not observed before termination' if error is None else f'{error:.3f} cm'
            print(f"Finished {record['run']}: {record['outcome']}; position RMSE={error_label}; worker mean={record['solve_ms']['mean']:.3f} ms", flush=True)
            if (directory/'STOP_AFTER_CURRENT_TRIAL').exists():
                print('Stop requested after current trial; all measured data saved.',flush=True)
                return
        verify_pair(manifest, pair)
        subprocess.run([sys.executable,str(Path(__file__).with_name('report_monte_carlo.py')),
            str(directory)],cwd=ROOT,check=True)
    subprocess.run([sys.executable,str(Path(__file__).with_name('report_monte_carlo.py')),
        str(directory),'--final'],cwd=ROOT,check=True)
    save_json(directory / 'progress.json', dict(completed_runs=len(records),
        planned_runs=len(records), state='complete', updated_unix=time.time(), records=records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    init = sub.add_parser('init')
    init.add_argument('directory', type=Path)
    init.add_argument('--name', default='mc_walk_v1')
    init.add_argument('--count', type=int, default=100)
    init.add_argument('--reuse',type=Path,help='Expand an unchanged existing three-path manifest without rerunning its cases')
    run = sub.add_parser('run')
    run.add_argument('directory', type=Path)
    run.add_argument('--limit', type=int)
    case = sub.add_parser('case')
    case.add_argument('manifest', type=Path)
    case.add_argument('index', type=int)
    case.add_argument('model', choices=CONTROLLERS)
    args = parser.parse_args()
    if args.command == 'init':
        trial.validate_run_name(args.name)
        if args.count < 2:
            parser.error('At least two replicates are required for between-trial SD')
        manifest = build_manifest(args.name, args.count,reuse=args.reuse)
        args.directory.mkdir(parents=True, exist_ok=False)
        save_json(args.directory / 'manifest.json', manifest)
        shutil.copy2(__file__, args.directory / 'monte_carlo_source.py')
        shutil.copy2(Path(__file__).with_name('report_monte_carlo.py'), args.directory / 'report_source.py')
        shutil.copy2(Path(__file__).with_name('trial_worker.py'), args.directory / 'trial_worker_source.py')
        total = 2 * sum(pair['duration_seconds'] for pair in manifest['pairs'])
        print(json.dumps(dict(pairs=len(manifest['pairs']), runs=2*len(manifest['pairs']),
            realtime_physics_hours=total/3600, manifest=str(args.directory/'manifest.json')), indent=2))
    elif args.command == 'case':
        run_case(args.manifest, args.index, args.model)
    else:
        run_batch(args.directory, args.limit)


if __name__ == '__main__':
    main()
