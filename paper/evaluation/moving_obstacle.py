#!/usr/bin/env python3
"""Paired moving-obstacle evaluation using frozen, isolated repository sources.

Physics and the original controller run synchronously at 50 Hz in simulation
time. This experiment measures avoidance/tracking, not real-time latency.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()
MODELS = ("kcf", "single_integrator")


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def activate(output):
    snapshot = output / "source"
    os.environ["ROBOT_SIM_ROOT_DIR"] = str(snapshot)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    os.environ.setdefault("MUJOCO_GL", "egl")
    for directory in (snapshot, snapshot / "KCF_MPC", snapshot / "sim/single"):
        sys.path.insert(0, str(directory))
    return snapshot


def archive(repository, revision, names, destination):
    payload = subprocess.check_output(
        ["git", "archive", "--format=tar", revision, *names], cwd=repository)
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(payload)) as stream:
        stream.extractall(destination, filter="data")


def initialize(output, repeats):
    output.mkdir(parents=True, exist_ok=False)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    controller_revision = subprocess.check_output(
        ["git", "rev-parse", "feature/icem-mpc-walking-obstacle"],
        cwd=ROOT / "KCF_MPC", text=True).strip()
    snapshot = output / "source"
    archive(ROOT, revision, ["sim", "utils", "policy", "models"], snapshot)
    archive(ROOT / "KCF_MPC", controller_revision,
            ["config", "models", "mpc", "scripts", "util"], snapshot / "KCF_MPC")
    (snapshot / "deploy_robot").symlink_to(ROOT / "deploy_robot", target_is_directory=True)
    (snapshot / "KCF_MPC/results").symlink_to(ROOT / "KCF_MPC/results", target_is_directory=True)
    activate(output)
    from KCF_MPC.config.mpc_config import get_default_mpc_config
    from sim.single.obstacle import MocapSphere
    from utils.kcf_reference import PlanarReference

    base = get_default_mpc_config()
    base["reference_mode"] = "waypoints"
    base["waypoint_reference"] = dict(times_s=[0., 1., 11., 16.],
        poses=[[-1., 0., 0.], [-1., 0., 0.], [1., 0., 0.], [1., 0., 0.]])
    # Logging/cache destinations do not change the numerical controller.
    base["live_trace"]["enabled"] = False
    base["jax"]["compilation_cache_dir"] = str(output / "jax_cache")
    base["results_dir"] = str((ROOT / "KCF_MPC/results/g1_kcf_handoff_epoch03240").resolve())
    pairs = pair_definitions(base, repeats)
    source_files = sorted(p for p in snapshot.rglob("*") if p.is_file()
                          and "__pycache__" not in p.parts and p.suffix in (".py", ".cu", ".cc", ".cuh"))
    assets = [ROOT / "deploy_robot/policy/g1/g1_29dof_vel.onnx",
              Path(base["results_dir"]) / "model_final.pt",
              Path(base["results_dir"]) / "config.json",
              Path(base["results_dir"]) / "normalization.npz"]
    assets += sorted((ROOT / "deploy_robot/models/g1").rglob("*.xml"))
    protected = {str(p): sha(p) for p in source_files + assets if p.is_file()}
    manifest = dict(name=output.name, root_revision=revision,
        controller_revision=controller_revision, base_settings=base, pairs=pairs,
        protected_hashes=protected, evaluation_sha256=sha(SCRIPT),
        protocol=dict(
            execution="synchronous_lockstep_full_MuJoCo_physics_50Hz_policy_and_MPC",
            scope="Controlled avoidance/tracking evaluation; not a wall-clock real-time timing benchmark.",
            comparison="Frozen KCF and SI controllers retain their existing independent tuning, including different iCEM populations and iterations; not a predictor-only ablation.",
            pairing="Identical initial complete physical state, locomotion policy, reference, obstacle shape and time schedule, sampler seed; randomized serial controller order.",
            variations="Three predetermined obstacle crossing phases (-0.75, 0, +0.75 s relative to the reference crossing), initial XY U[-.05,.05] m and yaw U[-5,5] degrees.",
            obstacle_information="Original controller receives current obstacle position and timestamp only; it estimates velocity from past samples. Future scripted motion is not supplied.",
            contact="Any nonpositive-distance contact between obstacle and robot collision geometries, checked every 2 ms physics step; floor and decorative geometries excluded.",
            clearance="Minimum signed distance from obstacle to robot collision geometries, measured at 50 Hz using mj_geomDistance; not base-center distance.",
            completion="Entire 20 s simulated episode, no fall/contact, and XY error <=.10 m and absolute wrapped heading error <=5 degrees throughout final 1 s.",
            scoring="Same-time XY and wrapped-heading RMSE at 100 Hz from 3.5 s to fixed episode end; avoidance deviations included, no time warp. Failed/truncated trials remain in counts and raw records.",
            reporting="Mean +/- sample SD (ddof=1) of full-duration per-trial RMSE; full-duration and collision-free goal counts reported separately.",
            pilot="Any pilot is labeled separately and excluded from evaluation statistics; scenario is fixed before controller outcomes."))
    write_json(output / "manifest.json", manifest)
    print(f"Prepared {len(pairs)} matched pairs ({2*len(pairs)} trials).", flush=True)


def pair_definitions(base, repeats):
    from sim.single.obstacle import MocapSphere
    from utils.kcf_reference import PlanarReference
    pairs = []
    for replicate in range(repeats):
        for phase_name, offset in (("early", -.75), ("coincident", 0.), ("late", .75)):
            seed = 2026113000 + 3 * replicate + len(pairs) % 3
            rng = np.random.default_rng(seed)
            jitter = np.r_[rng.uniform(-.05, .05, 2), rng.uniform(-math.pi / 36, math.pi / 36)]
            pose = np.array([-1., 0., 0.]) + jitter
            path = PlanarReference(base)
            path.set_initial_pose(pose)
            crossing_time = 6. + path.startup_delay
            center_time = crossing_time + offset
            speed, half_extent = .35, 1.4
            start, end = center_time - half_extent / speed, center_time + half_extent / speed
            obstacle = dict(enabled=True, collisions=True, radius=.07,
                position=[0., -half_extent, .15], rgba=[.43, .66, .51, 1.],
                velocity=[0., 0., 0.],
                velocity_changes=[[start, [0., speed, 0.]], [end, [0., 0., 0.]]],
                repeat_period=None)
            sphere = MocapSphere(**obstacle)
            duration = path.duration + path.startup_delay + 2.
            stamps = np.arange(0., duration + .005, .01)
            reference = path.reference(stamps)[0]
            centers = np.array([sphere.sample(t)[0] for t in stamps])
            distance = np.linalg.norm(reference[:, :2] - centers[:, :2], axis=1)
            assert distance.min() < .30, "Obstacle does not sufficiently cross the reference"
            assert start > 0. and end < duration
            order = list(MODELS)
            if rng.integers(2):
                order.reverse()
            pairs.append(dict(pair=f"{phase_name}_{replicate:02d}", phase=phase_name,
                seed=seed, initial_pose=pose.tolist(), obstacle=obstacle,
                crossing_offset_s=offset, reference_crossing_time_s=crossing_time,
                duration_s=duration, score_start_s=3.5, controller_order=order,
                nominal_minimum_center_distance_m=float(distance.min())))
    return pairs


def expand(output, repeats):
    """Append predefined replications while preserving all existing case definitions."""
    activate(output)
    manifest = json.loads((output / "manifest.json").read_text())
    pairs = pair_definitions(manifest["base_settings"], repeats)
    old_count = len(manifest["pairs"])
    assert len(pairs) > old_count
    assert pairs[:old_count] == manifest["pairs"], "Expansion would change existing cases"
    for name, expected in manifest["protected_hashes"].items():
        assert sha(Path(name)) == expected
    manifest["expansion"] = dict(original_pairs=old_count, expanded_pairs=len(pairs),
        original_evaluation_sha256=manifest["evaluation_sha256"],
        original_manifest_sha256=sha(output / "manifest.json"),
        reason="User requested 54 trials per controller, matching the earlier tracking benchmark.",
        original_case_definitions_unchanged=True,
        controller_and_scenario_settings_unchanged=True)
    manifest["pairs"] = pairs
    manifest["evaluation_sha256"] = sha(SCRIPT)
    write_json(output / "manifest.json", manifest)
    print(f"Expanded {old_count} to {len(pairs)} pairs; original cases unchanged.", flush=True)


def worker(output, index, model, pilot=False):
    activate(output)
    import torch
    torch.set_num_threads(4)
    import mujoco
    import simulation
    from control_base import RobotState
    from control_custom import CustomCommand
    from KCF_MPC.config.mpc_config import resolve_mpc_model_config
    from sim.single.obstacle import MocapSphere, OBSTACLE_GEOM
    from utils.kcf_reference import PlanarReference
    from utils.math_utils import q_to_rom

    manifest = json.loads((output / "manifest.json").read_text())
    case = manifest["pairs"][index]
    directory = output / ("pilot" if pilot else "trials") / f"{case['pair']}_{model}"
    directory.mkdir(parents=True, exist_ok=False)
    settings = resolve_mpc_model_config(manifest["base_settings"], prediction_model=model)
    settings["seed"] = case["seed"]
    settings["reference_startup"]["initial_pose"] = case["initial_pose"]
    settings["live_trace"]["directory"] = str(directory / "mpc_traces")
    sim = simulation.Simulation(simulation.XML_PATH, simulation.POLICY_PATH,
        simulation.SIM_DT, headless=True, log_name=None,
        obstacle=MocapSphere(**case["obstacle"]))
    sim.data.qpos[:2] = case["initial_pose"][:2]
    yaw = case["initial_pose"][2]
    sim.data.qpos[3:7] = [math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)]
    mujoco.mj_forward(sim.model, sim.data)
    np.savez_compressed(directory / "initial_state.npz", q=sim.data.qpos.copy(),
        v=sim.data.qvel.copy(), previous_action=sim.prev_action.copy(),
        ctrl=sim.data.ctrl.copy(), act=sim.data.act.copy(), warmstart=sim.data.qacc_warmstart.copy())
    write_json(directory / "settings.json", dict(controller=settings, case=case))
    obstacle_id = sim.model.geom(OBSTACLE_GEOM).id
    pelvis = sim.model.body("pelvis").id
    robot_geoms = [g for g in range(sim.model.ngeom)
        if sim.model.body_rootid[sim.model.geom_bodyid[g]] == pelvis
        and (sim.model.geom_contype[g] & sim.model.geom_conaffinity[obstacle_id]
             or sim.model.geom_contype[obstacle_id] & sim.model.geom_conaffinity[g])]
    assert robot_geoms, "No robot collision geometries found"
    robot_set = set(robot_geoms)
    path = PlanarReference(settings)
    source = CustomCommand(sim.cfg.cmd_scale, settings=settings, quiet=True,
                           feedback_is_synchronous=True)
    source.t_start = 0.
    samples, clearances, contacts, episode_starts = [], [], [], []
    active_contact = False
    outcome = "complete"
    start_wall = time.perf_counter()
    try:
        steps = int(round(case["duration_s"] / simulation.SIM_DT))
        for step in range(steps + 1):
            t = float(sim.data.time)
            if step % sim.decimation == 0:
                minimum = min(float(mujoco.mj_geomDistance(sim.model, sim.data,
                    obstacle_id, g, 10., None)) for g in robot_geoms)
                clearances.append((t, minimum))
                state = RobotState(t=t, q=sim.data.qpos.copy(), v=sim.data.qvel.copy(),
                    prev_action=sim.prev_action.copy(), obstacle_position=sim.obstacle_position,
                    obstacle_time=t)
                if step < steps:
                    command = source.get(state)
                    if not np.isfinite(command).all():
                        raise RuntimeError("Nonfinite MPC command")
                    sim.set_cmd(command)
                    sim.policy_step()
            if step % 5 == 0:
                samples.append((t, sim.data.qpos.copy(), sim.data.qvel.copy(),
                    sim.prev_action.copy(), sim.cmd.copy(), sim.obstacle_position.copy()))
            touching = False
            for contact in sim.data.contact:
                if obstacle_id not in (contact.geom1, contact.geom2) or contact.dist > 0.:
                    continue
                other = contact.geom2 if contact.geom1 == obstacle_id else contact.geom1
                if other in robot_set:
                    touching = True
                    contacts.append((t, other, float(contact.dist)))
            if touching and not active_contact:
                episode_starts.append(t)
            active_contact = touching
            if sim.data.qpos[2] < .50:
                outcome = "fall"
                break
            if step < steps:
                sim.step()
            if step % 2500 == 0:
                print(f"{model} {case['pair']} t={t:.1f}s contacts={len(episode_starts)}", flush=True)
    finally:
        source.close()
    times = np.array([r[0] for r in samples])
    q = np.array([r[1] for r in samples])
    poses = np.array([q_to_rom(row)[:3] for row in q])
    reference = path.reference(times)[0]
    error = poses - reference
    error[:, 2] = np.arctan2(np.sin(error[:, 2]), np.cos(error[:, 2]))
    score = times >= case["score_start_s"] - 1e-8
    squared = np.sum(error[:, :2] ** 2, axis=1)
    tail = times >= case["duration_s"] - 1. - 1e-8
    full = bool(outcome == "complete" and times[-1] >= case["duration_s"] - .011)
    goal = bool(full and tail.any() and np.all(squared[tail] <= .10**2)
                and np.all(abs(error[tail, 2]) <= math.radians(5.)))
    arrays = dict(time_s=times, q=q, v=np.array([r[2] for r in samples]),
        previous_action=np.array([r[3] for r in samples]), command=np.array([r[4] for r in samples]),
        obstacle=np.array([r[5] for r in samples]), measured_pose=poses, reference_pose=reference,
        error=error, scored=score, clearance=np.asarray(clearances),
        contact_samples=np.asarray(contacts).reshape(-1, 3),
        contact_episode_start_s=np.asarray(episode_starts), robot_collision_geoms=np.array(robot_geoms))
    np.savez_compressed(directory / "data.npz", **arrays)
    with np.load(directory / "data.npz", allow_pickle=False) as saved:
        for key, value in arrays.items():
            np.testing.assert_array_equal(saved[key], value)
    complete = dict(pair=case["pair"], model=model, phase=case["phase"], pilot=pilot,
        outcome=outcome, full_duration=full, goal_reached=goal,
        collision_free_goal=bool(goal and not contacts), contact_episodes=len(episode_starts),
        contact_samples=len(contacts), minimum_body_clearance_m=float(np.min(np.array(clearances)[:, 1])),
        position_rmse_cm=float(100 * np.sqrt(squared[score].mean())) if score.any() else None,
        heading_rmse_deg=float(np.degrees(np.sqrt(np.mean(error[score, 2] ** 2)))) if score.any() else None,
        final_position_error_cm=float(100*np.sqrt(squared[-1])),
        sim_end_s=float(times[-1]), wall_s=time.perf_counter()-start_wall,
        data_sha256=sha(directory / "data.npz"))
    write_json(directory / "result.json", complete)
    print(json.dumps(complete), flush=True)


def run(output, pilot=False):
    manifest = json.loads((output / "manifest.json").read_text())
    if sha(SCRIPT) != manifest["evaluation_sha256"]:
        raise RuntimeError("Evaluation source changed since experiment initialization")
    for name, expected in manifest["protected_hashes"].items():
        if sha(Path(name)) != expected:
            raise RuntimeError(f"Protected source/asset changed: {name}")
    with (output / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        indices = [1] if pilot else range(len(manifest["pairs"]))
        for index in indices:
            pair = manifest["pairs"][index]
            for model in pair["controller_order"]:
                directory = output / ("pilot" if pilot else "trials") / f"{pair['pair']}_{model}"
                if (directory / "result.json").exists():
                    continue
                if directory.exists():
                    raise RuntimeError(f"Unfinished trial retained for inspection: {directory}")
                log_dir = output / ("pilot_logs" if pilot else "logs")
                log_dir.mkdir(exist_ok=True)
                print(f"START {index+1}/{len(manifest['pairs'])} {pair['pair']} {model}", flush=True)
                command = [sys.executable, "-u", str(SCRIPT), "worker", str(output),
                           "--index", str(index), "--model", model]
                if pilot:
                    command.append("--pilot")
                with (log_dir / f"{pair['pair']}_{model}.log").open("x") as stream:
                    subprocess.run(command, cwd=ROOT, stdout=stream,
                                   stderr=subprocess.STDOUT, check=True)
                result = json.loads((directory / "result.json").read_text())
                print(f"DONE {result}", flush=True)
                write_json(output / "progress.json", dict(pilot=pilot,
                    completed_trials=len(list((output / ("pilot" if pilot else "trials")).glob("*/result.json"))),
                    expected_trials=2 if pilot else 2*len(manifest["pairs"])))
            first, second = [output / ("pilot" if pilot else "trials") / f"{pair['pair']}_{m}" for m in MODELS]
            with np.load(first / "initial_state.npz") as a, np.load(second / "initial_state.npz") as b:
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key])
            with np.load(first / "data.npz") as a, np.load(second / "data.npz") as b:
                count = min(len(a["time_s"]), len(b["time_s"]))
                for key in ("time_s", "reference_pose", "obstacle"):
                    np.testing.assert_array_equal(a[key][:count], b[key][:count])
        if not pilot:
            report(output)


def report(output):
    manifest = json.loads((output / "manifest.json").read_text())
    records = [json.loads(p.read_text()) for p in sorted((output / "trials").glob("*/result.json"))]
    expected = 2 * len(manifest["pairs"])
    if len(records) != expected:
        raise RuntimeError(f"Incomplete experiment: {len(records)}/{expected}")
    summary = {}
    for model in MODELS:
        selected = [r for r in records if r["model"] == model]
        full = [r for r in selected if r["full_duration"]]
        statistics = {}
        for key in ("position_rmse_cm", "heading_rmse_deg", "minimum_body_clearance_m"):
            values = np.array([r[key] for r in full])
            statistics[key] = dict(mean=float(values.mean()), sd=float(values.std(ddof=1)), n=len(values))
        summary[model] = dict(trials=len(selected), full_duration=len(full),
            collision_free_goal=sum(r["collision_free_goal"] for r in selected),
            trials_with_contact=sum(r["contact_samples"] > 0 for r in selected),
            falls=sum(r["outcome"] == "fall" for r in selected), **statistics)
    final = output / "final"
    final.mkdir(exist_ok=True)
    write_json(final / "summary.json", dict(expected_trials=expected, groups=summary,
        protocol=manifest["protocol"], controller_revision=manifest["controller_revision"]))
    with (final / "trial_metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    rows = []
    for model, label in (("kcf", "KCF"), ("single_integrator", "SI")):
        d = summary[model]
        metric = d["position_rmse_cm"]
        rows.append(f"        {label} & {d['collision_free_goal']}/{d['trials']} & "
                    f"{d['trials_with_contact']}/{d['trials']} & "
                    f"${metric['mean']:.2f} \\pm {metric['sd']:.2f}$" + r" \\")
    table = r"""% Requires \usepackage{booktabs}.
\begin{table}[!t]
    \centering
    \footnotesize
    \setlength{\tabcolsep}{3pt}
    \caption{Matched simulated moving-obstacle trials with independently tuned
    controllers. Position RMSE is mean $\pm$ sample SD over full-duration trials.
    Physics and control advance synchronously in simulation time.}
    \label{tab:moving-obstacle}
    \begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrr@{}}
        \toprule
        Method & Contact-free goal & Trials with contact & Position (cm) \\
        \midrule
""" + "\n".join(rows) + r"""
        \bottomrule
    \end{tabular*}
\end{table}
"""
    (final / "table.tex").write_text(table)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "expand", "pilot", "run", "worker", "report"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--index", type=int)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.action == "init":
        initialize(output, args.repeats)
    elif args.action == "expand":
        expand(output, args.repeats)
    elif args.action in ("pilot", "run"):
        run(output, pilot=args.action == "pilot")
    elif args.action == "worker":
        worker(output, args.index, args.model, args.pilot)
    else:
        report(output)


if __name__ == "__main__":
    main()
