"""Reconstruct recorded running iCEM proposals using the original deployment.

This exports illustration data only. Offline replay timings are not evidence of
real-time performance. Neither the deployment checkout nor recordings are edited.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import replay_candidates as replay

np, torch, jax = replay.np, replay.torch, replay.jax
ROOT = replay.ROOT
REVISION = "bdeea36f381f8e0382c585b6a639155105829b79"
CHECKPOINT_SHA = "18e23c6239566d683498298bcd095508c2fece961d977f057c4208c94a1972a0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-times", nargs="+", type=float, default=[51., 52., 53.])
    parser.add_argument("--output", type=Path,
                        default=ROOT/"data/data/paper_icem/_working/running_candidates")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    replay.SOURCE_REVISION = REVISION
    snapshot = replay.import_recorded_source()
    model_dir = Path(snapshot.name)/"running_checkpoint"
    model_dir.mkdir()
    for name in ("config.json", "normalization.npz", "provenance.json"):
        content = subprocess.check_output(["git", "-C", str(ROOT/"deploy_robot"),
            "show", f"{REVISION}:policy/g1/kcf/running/{name}"])
        (model_dir/name).write_bytes(content)
    checkpoint = ROOT/"deploy_robot/.git/lfs/objects"/CHECKPOINT_SHA[:2]/CHECKPOINT_SHA[2:4]/CHECKPOINT_SHA
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == CHECKPOINT_SHA
    (model_dir/"model_final.pt").symlink_to(checkpoint)
    from kcf_mpc.mpc.mpc import create_mpc_controller
    path = Path.home()/"Desktop/RSS2027/live_traces/mpc_trace_ts9tqb3s.npz"
    trace_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as z:
        a = {key: z[key] for key in z.files}
    config = json.loads(str(a["metadata"]))["settings"]
    recorded_config = json.loads(json.dumps(config))
    config["results_dir"] = str(model_dir)
    config["jax"].update(platform="gpu", pinned_host_output=False,
        compilation_cache_dir="/tmp/rss-running-icem-jax-cache", compiler_options={})
    solver = create_mpc_controller(config)
    backend = solver._get_jax_backend()
    evaluate = backend._population_cost_function
    capture = []

    def save(controls, costs):
        capture.append((np.array(controls, copy=True), np.array(costs, copy=True)))

    def captured(initial, controls, reference, preceding, parameters):
        costs = evaluate(initial, controls, reference, preceding, parameters)
        jax.debug.callback(save, controls, costs, ordered=True)
        return costs

    backend._population_cost_function = captured
    calibration = json.loads((ROOT/"data/data/paper_r4/_working/calibration.json").read_text())
    offset = calibration["runs"]["kcf"]["video_minus_state_s"]
    reports = []
    for vt in args.video_times:
        row = int(np.argmin(abs(a["state_time"] - (vt-offset))))
        assert a["success"][row] and a["completed"][row]
        solver.rng.bit_generator.state = json.loads(str(a["rng_state"][row]))
        solver.previous_solution = a["previous_solution"][row].copy() if a["has_previous"][row] else None
        solver.restore_optimizer_state((a["sampler_mean"][row], a["sampler_elites"][row])
            if a["has_sampler_memory"][row] else None)
        capture.clear()
        plan, result = solver.solve(a["observation"][row], a["reference"][row],
            preceding_command=a["preceding_command"][row],
            heading_world=float(a["heading_world"][row]),
            warm_start_steps=int(a["warm_start_steps"][row]))
        jax.effects_barrier()
        assert len(capture) == 1
        controls, costs = capture[0]
        initial, frame = solver.observation_to_prediction_frame(a["observation"][row],
            heading_world=float(a["heading_world"][row]))
        states = np.asarray(backend._population_rollout(backend._array(initial),
            backend._array(controls), backend.parameters))
        states = solver.prediction_from_prediction_frame(states, frame)
        states = np.concatenate((np.broadcast_to(a["observation"][row],
            (len(states), 1, solver.observation_dim)), states), axis=1)
        difference = float(np.max(abs(plan-a["optimized_controls"][row])))
        cost_difference = float(abs(result.fun-a["cost"][row])/max(1., abs(a["cost"][row])))
        selected = int(np.argmin(np.max(abs(controls-plan), axis=(1, 2))))
        if difference > 1e-5 or cost_difference > 1e-5:
            raise RuntimeError(f"Recorded solve does not match at {vt}: {difference}, {cost_difference}")
        report = dict(video_time_requested_s=vt, trace_row=row,
            aligned_video_time_s=float(a["state_time"][row]+offset),
            state_time_s=float(a["state_time"][row]),
            plan_start_time_s=float(a["plan_start_time"][row]),
            candidate_count=len(costs), horizon_steps=solver.horizon,
            horizon_s=solver.horizon*solver.model.dt,
            cost=float(result.fun), recorded_cost=float(a["cost"][row]),
            cost_relative_difference=cost_difference,
            controls_max_abs_difference=difference,
            selected_matches_recorded=True, selected_candidate_index=selected,
            minimum_cost_index=int(np.argmin(costs)),
            recorded_worker_ms=float(a["compute_seconds"][row]*1000),
            source_revision=REVISION, source_trace=str(path), source_trace_sha256=trace_sha,
            checkpoint_sha256=CHECKPOINT_SHA, replay_platform=backend.device.platform,
            scope="Offline replay of original running hardware solve; replay timing is not measured hardware performance.",
            candidate_composition="10 population slots (fitted mean, four stopping proposals, five noisy proposals), one shifted elite, one shifted previous plan.")
        np.savez_compressed(args.output/f"candidates_{vt:g}.npz", controls=controls,
            costs=costs, states=states, selected_index=selected,
            reference=a["reference"][row], initial_state=a["observation"][row],
            metadata=json.dumps(report))
        reports.append(report)
        print(json.dumps(report), flush=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == trace_sha
    (args.output/"replay_validation.json").write_text(json.dumps(reports, indent=2)+"\n")
    (args.output/"recorded_settings.json").write_text(json.dumps(recorded_config, indent=2)+"\n")
    snapshot.cleanup()


if __name__ == "__main__":
    main()
