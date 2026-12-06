"""Matched open-loop comparison of the two frozen, corrected walking MLPs.

Uses replicate-zero KCF/SI recordings of three motions, chosen before evaluating
either MLP. Restores no full recordings to disk. Only the initial measured state
is supplied to each recurrent rollout; all later state channels are predicted.
This analysis does not optimize commands, run MPC, or benchmark runtime.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/data/paper_mlp_corrected_mc_v1/source"
sys.path[:0] = [str(SOURCE), str(SOURCE / "deploy_robot")]
from kcf_mpc.models.mlp_dynamics import DirectDynamicsMLP, DirectMLPConfig
from kcf_mpc.models.kinematics import project_state, kinematic_residual
from utils.g1_kcf_state import g1_closed_loop_state
from utils.g1_kcf_state_frame import G1KCFSinCosFrame

DEFAULT = ROOT / "data/data/paper_mlp_size_open_loop_v1"
MODELS = {
    "small": ROOT / "KCF_MPC/results/g1_mlp_walk_onestep_seed43",
    "large": ROOT / "KCF_MPC/results/g1_mlp_walk_onestep_width2688_seed43",
}
MODES = ("lissajous", "slalom", "stop_turn_go")
DT, HORIZON, MAX_WINDOWS, BALANCE = .02, 100, 12, .1
ARCHIVE = ROOT / "data/archives/2026-11-30/monte_carlo_trials.tar.zst"
ARCHIVE_INDEX = ARCHIVE.with_name("monte_carlo_trials.files.json")
MC_MANIFEST = ROOT / "data/data/paper_mc_tracking_full_v2/manifest.json"


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            value.update(block)
    return value.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def npz(payload):
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        return {k: data[k].copy() for k in data.files}


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(MC_MANIFEST.read_text())
    archive_files = json.loads(ARCHIVE_INDEX.read_text())["files"]
    cases, wanted = [], set()
    for mode in MODES:
        pair = next(p for p in manifest["pairs"] if p["mode"] == mode and p["replicate"] == 0)
        for source in ("kcf", "si"):
            name = f"{pair.get('run_prefix', manifest['name'])}_{mode}_000_{source}"
            files = [k for k in archive_files if k.startswith(name + "/") and (
                k.endswith(("g1_29dof_data.npz", "applied_policy_commands.npz",
                            "evaluation_result.json", "trial_plan.json"))
                or "/mpc_traces/mpc_trace_" in k)]
            assert len(files) == 5, (name, files)
            wanted.update(files)
            cases.append(dict(run=name, mode=mode, source_controller=source,
                              score_start_seconds=pair["score_start_seconds"], files=files))
    # Written before predictions or any outcome-dependent inspection.
    protocol = dict(
        purpose="Exploratory open-loop comparison of two selected frozen MLP checkpoints.",
        cases=cases, horizon_steps=HORIZON, sample_dt=DT, maximum_windows_per_recording=MAX_WINDOWS,
        selection="Up to 12 uniformly spaced, nonoverlapping 2-second windows after the original scoring start in each recording. Same windows at all lead times; no selection using prediction errors.",
        model_parameters={k: json.loads((p / "config.json").read_text())["trainable_parameters"] for k,p in MODELS.items()},
        correction="Unit heading/gravity normalization and weighted p/v consistency at every step, balance=0.1 for both models.",
        propagation="Only the initial 103D state is measured; recursively predict all subsequent channels. Replay the identical actually applied body-frame commands. Do not inject measured intermediate states, gait, or actions.",
        reference="Measured simulator trajectories, not desired reference paths; KCF and SI generated the data, neither MLP did.",
        horizons_seconds=[.4, 1., 2.],
        metrics="Position RMSE is sqrt(mean(||predicted_xy-measured_xy||^2)) in cm, pooled over windows and steps 1..H. Heading RMSE uses wrapped angular differences in degrees. Endpoint RMSE uses step H only. No initial-state zero error included.",
        limitation="Six recordings of three tasks, not independent Monte Carlo replicates or a controlled retraining study; checkpoint selection and training duration differ.",
    )
    save_json(output / "protocol.json", protocol)
    payloads, hashes = {}, {}
    process = subprocess.Popen(["zstd", "-q", "-d", "-c", str(ARCHIVE)], stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
            for member in archive:
                if member.name not in wanted:
                    continue
                assert member.isfile()
                content = archive.extractfile(member).read()
                checksum = hashlib.sha256(content).hexdigest()
                assert checksum == archive_files[member.name]["sha256"], member.name
                assert len(content) == archive_files[member.name]["size"]
                payloads[member.name], hashes[member.name] = content, checksum
        process.stdout.read()
        assert process.wait() == 0 and set(payloads) == wanted
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdout.close()
    states, controls, windows, checks = [], [], [], {}
    for case in cases:
        run = case["run"]
        data = npz(payloads[f"{run}/g1_29dof_data.npz"])
        applied = npz(payloads[f"{run}/applied_policy_commands.npz"])
        result = json.loads(payloads[f"{run}/evaluation_result.json"])
        assert result["outcome"] == "complete" and result["full_duration"]
        q, v = data["q_log"][0], data["v_log"][0]
        times, commands, previous = (applied[k] for k in ("time", "command", "previous_policy_action"))
        assert abs(float(data["control_dt"]) - DT) < 1e-12
        np.testing.assert_allclose(np.diff(times), DT, atol=1e-9, rtol=0)
        index = np.rint(times / float(data["log_dt"])).astype(int)
        np.testing.assert_allclose(index * float(data["log_dt"]), times, atol=1e-8, rtol=0)
        measured = np.array([g1_closed_loop_state(SimpleNamespace(t=float(t), q=q[j], v=v[j],
                          prev_action=previous[i]), gait_period=.6)
                          for i,(t,j) in enumerate(zip(times,index))], dtype=np.float32)
        assert measured.shape == (len(times), 103) and np.isfinite(measured).all()
        trace_name = next(k for k in case["files"] if "/mpc_traces/" in k)
        trace = npz(payloads[trace_name])
        ticks = np.rint(trace["state_time"] / DT).astype(int)
        keep = ticks < len(times)
        np.testing.assert_allclose(times[ticks[keep]], trace["state_time"][keep], atol=1e-8, rtol=0)
        np.testing.assert_allclose(measured[ticks[keep]], trace["measured_observation"][keep], atol=1e-5, rtol=1e-5)
        checks[run] = dict(matched_measured_mpc_observations=int(keep.sum()),
            maximum_absolute_encoder_difference=float(abs(measured[ticks[keep]] - trace["measured_observation"][keep]).max()))
        first = np.searchsorted(times, case["score_start_seconds"] - 1e-8)
        eligible = np.arange(first, len(times) - HORIZON, HORIZON)
        selected = eligible[np.unique(np.rint(np.linspace(0,len(eligible)-1,min(MAX_WINDOWS,len(eligible)))).astype(int))]
        assert len(selected) > 0
        for start in selected:
            frame = G1KCFSinCosFrame.from_state(measured[start])
            states.append(frame.state_to_local(measured[start:start+HORIZON+1]))
            controls.append(commands[start:start+HORIZON])
            windows.append(dict(run=run, mode=case["mode"], source_controller=case["source_controller"],
                                start_tick=int(start), time_seconds=float(times[start])))
        print(f"Prepared {run}: {len(selected)} windows; state alignment verified", flush=True)
    states, controls = np.stack(states), np.stack(controls)
    np.testing.assert_allclose(states[:,0,:4], np.broadcast_to([0,0,0,1],states[:,0,:4].shape),atol=2e-6)
    np.savez_compressed(output / "matched_windows.npz", states=states, controls=controls)
    save_json(output / "windows.json", windows)
    save_json(output / "state_reconstruction_verification.json", checks)
    protected = {str(path.relative_to(ROOT)): digest(path) for path in (
        MC_MANIFEST, ARCHIVE_INDEX, Path(__file__), output / "protocol.json",
        output / "matched_windows.npz", output / "windows.json",
        SOURCE / "utils/g1_kcf_state.py", SOURCE / "utils/g1_kcf_state_frame.py",
        SOURCE / "utils/math_utils.py", SOURCE / "utils/relative_frame.py",
        SOURCE / "deploy_robot/kcf_mpc/models/mlp_dynamics.py",
        SOURCE / "deploy_robot/kcf_mpc/models/kinematics.py",
        SOURCE / "deploy_robot/kcf_mpc/models/layers.py",
        SOURCE / "deploy_robot/kcf_mpc/models/normalization.py")}
    for model in MODELS.values():
        for file in ("model_final.pt", "config.json", "normalization.npz"):
            protected[str((model / file).relative_to(ROOT))] = digest(model / file)
    save_json(output / "provenance.json", dict(protected_files_sha256=protected,
               archived_source_files_sha256=hashes, archive=str(ARCHIVE.relative_to(ROOT))))
    print(f"Prepared {len(windows)} shared windows; frozen inputs saved", flush=True)


def load_model(directory, device):
    config = json.loads((directory / "config.json").read_text())
    assert config["training_horizon"] == 1 and not config["projection"]
    with np.load(directory / "normalization.npz", allow_pickle=False) as data:
        normalization = {k:data[k].copy() for k in data.files}
    model = DirectDynamicsMLP(DirectMLPConfig.from_mapping(config), normalization, dt=DT)
    unsafe = torch.serialization.get_unsafe_globals_in_checkpoint(directory / "model_final.pt")
    assert set(unsafe) <= {"numpy._core.multiarray._reconstruct", "numpy.ndarray", "numpy.dtype"}
    safe = [np._core.multiarray._reconstruct, np.ndarray, np.dtype]
    safe += [type(np.dtype(k)) for k in ("float64","float32","int64","int32","uint64","uint32","bool")]
    with torch.serialization.safe_globals(safe):
        checkpoint = torch.load(directory / "model_final.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.normalizer.assert_matches(normalization)
    assert sum(p.numel() for p in model.parameters()) == config["trainable_parameters"]
    return model.to(device).eval().requires_grad_(False), checkpoint["completed_epoch"]


def evaluate(output, device):
    provenance = json.loads((output / "provenance.json").read_text())
    for name, value in provenance["protected_files_sha256"].items():
        assert digest(ROOT / name) == value, name
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_grad_enabled(False)
    data = np.load(output / "matched_windows.npz", allow_pickle=False)
    x = torch.from_numpy(data["states"]).to(device)
    u = torch.from_numpy(data["controls"]).to(device)
    windows = json.loads((output / "windows.json").read_text())
    reference = x[:,1:].cpu().numpy()
    predictions, verification, epochs = {}, {}, {}
    for variant, directory in MODELS.items():
        model, epochs[variant] = load_model(directory, device)
        if variant == "small":
            scales = model.normalizer.numpy_statistics()
        else:
            for k, a in scales.items():
                np.testing.assert_array_equal(a, model.normalizer.numpy_statistics()[k])
        current = x[:,0].clone()
        trajectory = []
        residual_max = 0.
        for i, command in enumerate(u.unbind(1)):
            raw = model(current,command)
            following = project_state(current,raw,model.normalizer.state_scale,dt=DT,balance=BALANCE)
            trajectory.append(following)
            current = following
        prediction = torch.stack(trajectory,1)
        assert torch.isfinite(prediction).all()
        previous = torch.cat((x[:,:1],prediction[:,:-1]),1)
        residual_max = float(kinematic_residual(previous,prediction,DT).abs().max())
        heading_norm = float((prediction[...,2:4].norm(dim=-1)-1).abs().max())
        gravity_norm = float((prediction[...,8:11].norm(dim=-1)-1).abs().max())
        assert residual_max < 1e-6 and heading_norm < 1e-6 and gravity_norm < 1e-6
        # Independently repeat the first three steps in CPU FP32 for two windows.
        expected = prediction[:2,:3].cpu()
        model.cpu()
        cpu_state = x[:2,0].cpu()
        cpu_steps = []
        for command in u[:2,:3].cpu().unbind(1):
            cpu_state = project_state(cpu_state,model(cpu_state,command),model.normalizer.state_scale,dt=DT,balance=BALANCE)
            cpu_steps.append(cpu_state)
        actual = torch.stack(cpu_steps,1)
        torch.testing.assert_close(actual,expected,atol=1e-4,rtol=1e-4)
        verification[variant] = dict(kinematic_residual_max_m=residual_max,
            heading_unit_norm_max_error=heading_norm, gravity_unit_norm_max_error=gravity_norm,
            cpu_three_step_max_absolute_difference=float((actual-expected).abs().max()),
            checkpoint_epoch=int(epochs[variant]), intermediate_truth_feedback=False)
        predictions[variant] = prediction.cpu().numpy()
        print(f"Evaluated {variant}: {len(windows)} corrected 100-step open-loop rollouts",flush=True)
        del model, prediction, trajectory
    np.savez_compressed(output / "predictions.npz", **predictions)
    errors = {}
    for variant,prediction in predictions.items():
        error = prediction-reference
        heading = np.arctan2(prediction[...,2],prediction[...,3])-np.arctan2(reference[...,2],reference[...,3])
        errors[variant] = dict(
            position_cm=np.square(error[...,:2]).sum(-1)*1e4,
            heading_deg=np.square(np.rad2deg(np.arctan2(np.sin(heading),np.cos(heading)))),
            velocity_mps=np.square(error[...,4:6]).sum(-1),
            yaw_rate_rps=np.square(error[...,6]),
            normalized_full_state=np.square(error/scales["state_scale"]).mean(-1))
    rows, window_rows = [], []
    for variant,metrics in errors.items():
        for mode in (*MODES,"all"):
            chosen = np.array([w["mode"] == mode or mode == "all" for w in windows])
            for h in (20,50,100):
                record = dict(model=variant, task=mode, horizon_s=h*DT, windows=int(chosen.sum()))
                for name,squared in metrics.items():
                    record[name+"_rollout_rmse"] = float(np.sqrt(squared[chosen,:h].mean()))
                    record[name+"_endpoint_rmse"] = float(np.sqrt(squared[chosen,h-1].mean()))
                rows.append(record)
        for i,window in enumerate(windows):
            for h in (20,50,100):
                record = dict(**window,model=variant,horizon_s=h*DT)
                for name,squared in metrics.items():
                    record[name+"_rollout_rmse"] = float(np.sqrt(squared[i,:h].mean()))
                    record[name+"_endpoint_rmse"] = float(np.sqrt(squared[i,h-1]))
                window_rows.append(record)
    for filename,records in (("summary.csv",rows),("per_window_metrics.csv",window_rows)):
        with (output / filename).open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
    save_json(output / "verification.json",verification)
    summary = dict(recordings=6,windows=len(windows),horizons_seconds=[.4,1.,2.],
                   metrics=rows,checkpoint_epochs=epochs,
                   aggregation="RMSE pooled over all selected windows and future steps; all-task result pools windows, not an unweighted mean of per-task RMSEs.")
    save_json(output / "summary.json",summary)
    lines = ["Matched corrected-MLP open-loop prediction pilot",f"6 recordings, {len(windows)} windows; no intermediate state feedback.",
             "Both models use balance=0.1 geometry and p/v correction after every step.",
             "Position is planar Euclidean prediction error; heading differences are wrapped.",
             "Rollout RMSE pools steps 1..H; endpoint RMSE evaluates step H only.",""]
    for row in rows:
        lines.append(f"{row['model']:5s} {row['task']:13s} {row['horizon_s']:.1f}s n={row['windows']:2d} "
                     f"pos={row['position_cm_rollout_rmse']:.3f}cm heading={row['heading_deg_rollout_rmse']:.3f}deg "
                     f"endpoint_pos={row['position_cm_endpoint_rmse']:.3f}cm endpoint_heading={row['heading_deg_endpoint_rmse']:.3f}deg")
    lines += ["", "Exploratory comparison of selected checkpoints, not proof that capacity caused any difference.",
              "No model weights, MPC settings, or completed Monte Carlo data were changed."]
    (output / "REPORT.txt").write_text("\n".join(lines)+"\n")
    for name, value in provenance["protected_files_sha256"].items():
        assert digest(ROOT / name) == value, name
    print("\n".join(lines),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","evaluate"))
    parser.add_argument("--output",type=Path,default=DEFAULT)
    parser.add_argument("--device",default="cuda")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output.resolve())
    else:
        evaluate(args.output.resolve(),args.device)


if __name__ == "__main__":
    main()
