#!/usr/bin/env python3
"""Fixed-checkpoint, CPU-only walking predictor correction ablation.

Replays immutable, completed replicate-zero MC recordings. No controller,
checkpoint, Monte Carlo source, or GPU execution is changed. All four variants
re-lift their own predicted state after each step. Full correction is checked
against the deployed Torch predictor before the evaluation is accepted.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

# Set before importing numerical libraries; leave the GPU to the live MC study.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["MPLCONFIGDIR"] = "/tmp/paper_correction_ablation_mpl"

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy_robot"))
sys.path.insert(0, str(ROOT))
from kcf_mpc.config.model_config import model_config_from_mapping
from kcf_mpc.models.projected import ProjectedG1KCF
from kcf_mpc.models.kinematics import (
    POSITION, VELOCITY, body_to_local_rotation, kinematic_residual,
    project_state, unit_geometry,
)
from utils.g1_kcf_state import g1_closed_loop_state
from utils.g1_kcf_state_frame import G1KCFSinCosFrame

VARIANTS = ("none", "geometry", "position_velocity", "both")
LABELS = ("KCF (uncorrected)", "KCF + geometry", "KCF + p–v", "Physics-informed KCF")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_model():
    directory = ROOT / "KCF_MPC/results/g1_kcf_handoff_epoch03240"
    config = json.loads((directory / "config.json").read_text())
    saved = torch.load(directory / "model_final.pt", map_location="cpu", weights_only=False)
    model = ProjectedG1KCF(
        model_config_from_mapping(config), dt=config["sample_dt"],
        projection_balance=config["projection_balance"],
    )
    model.load_state_dict(saved["model_state_dict"])
    model.eval().requires_grad_(False)
    assert model.config.state_dim == 103 and model.config.nH == 256
    return model, config, directory


def projected_pair(previous, raw, model):
    """P/v-only correction: normalized rotations, unchanged stored h/g vectors."""
    a = 0.5 * model.dt * body_to_local_rotation(raw)
    b = previous[..., list(POSITION)] + 0.5 * model.dt * (
        body_to_local_rotation(previous) @ previous[..., list(VELOCITY), None]
    ).squeeze(-1)
    scales = model.normalizer.state_scale
    wp = model.projection_balance / scales[list(POSITION)].clamp_min(1e-4).square()
    wv = 1.0 / scales[list(VELOCITY)].clamp_min(1e-4).square()
    matrix = a.transpose(-1, -2) @ (wp[:, None] * a) + torch.diag(wv)
    rhs = wv * raw[..., list(VELOCITY)] + (
        a.transpose(-1, -2) @ (wp * (raw[..., list(POSITION)] - b)).unsqueeze(-1)
    ).squeeze(-1)
    velocity = torch.linalg.solve_ex(matrix, rhs.unsqueeze(-1)).result.squeeze(-1)
    following = raw.clone()
    following[..., list(POSITION)] = b + (a @ velocity.unsqueeze(-1)).squeeze(-1)
    following[..., list(VELOCITY)] = velocity
    return following


def physical_operators(model, controls):
    """Exactly the deployed inference optimization: evaluate C A(u), not all A."""
    features = model.normalizer.normalize_control(controls)
    if model.config.command_mode_feature:
        moving = (torch.norm(controls, dim=-1, keepdim=True)
                  >= model.config.stand_cmd_threshold).to(features.dtype)
        features = torch.cat((features, moving), -1)
    network = model.transition_network.matrix_network
    for layer in list(network.network.children())[:-1]:
        features = layer(features)
    rows = model.config.state_dim * model.config.nH
    values = F.linear(features, network.output_layer.weight[:rows],
                      network.output_layer.bias[:rows])
    return values.reshape(*controls.shape[:-1], model.config.state_dim, model.config.nH)


def predict_variants(model, initial, controls):
    matrices = physical_operators(model, controls)
    previous = initial.unsqueeze(0).expand(4, -1, -1).clone()
    states, residuals = [], []
    for i in range(controls.shape[1]):
        lifted = model.lift(previous)
        normalized_raw = torch.einsum("bij,vbj->vbi", matrices[:, i], lifted)
        raw = model.normalizer.denormalize_state(normalized_raw)
        following = raw.clone()
        following[1] = unit_geometry(raw[1])
        following[2] = projected_pair(previous[2], raw[2], model)
        following[3] = project_state(
            previous[3], raw[3], model.normalizer.state_scale,
            dt=model.dt, balance=model.projection_balance,
        )
        residuals.append(kinematic_residual(previous, following, model.dt))
        states.append(following)
        previous = following
    return torch.stack(states, 2), torch.stack(residuals, 2)


def verify_predictor(model, initial, controls):
    """Interventions and complete rollout must match the deployed equations."""
    actual, _ = predict_variants(model, initial, controls)
    expected = model.rollout_details(initial, controls)["states"]
    max_error = float((actual[3] - expected).abs().max())
    # Different CPU GEMM batch/output shapes accumulate FP32 rounding over
    # 100 recurrent steps. Also bound the actual plotted quantities tightly.
    absolute_tolerance = 2e-5 if controls.shape[1] <= 20 else 1e-4
    torch.testing.assert_close(actual[3], expected,
                               atol=absolute_tolerance, rtol=2e-5)
    max_position_error = float((actual[3, ..., :2] - expected[..., :2]).norm(dim=-1).max())
    heading_difference = (torch.atan2(actual[3, ..., 2], actual[3, ..., 3])
                          - torch.atan2(expected[..., 2], expected[..., 3]))
    max_heading_error = float(torch.rad2deg(torch.atan2(
        torch.sin(heading_difference), torch.cos(heading_difference))).abs().max())
    assert max_position_error <= 2e-6 and max_heading_error <= 2e-4
    # ProjectedG1KCF overrides step_lifted, so use the raw operator explicitly.
    raw = model.state(torch.bmm(model.transition(controls[:, 0]),
                                model.lift(initial).unsqueeze(-1)).squeeze(-1))
    torch.testing.assert_close(actual[0, :, 0], raw, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(actual[1, :, 0], unit_geometry(raw), atol=2e-5, rtol=2e-5)
    unchanged = [i for i in range(103) if i not in POSITION + VELOCITY]
    torch.testing.assert_close(actual[2, :, 0][:, unchanged], raw[:, unchanged],
                               atol=2e-5, rtol=2e-5)
    return {"full_rollout_max_absolute_state_difference": max_error,
            "absolute_tolerance": absolute_tolerance, "relative_tolerance": 2e-5,
            "maximum_planar_position_difference_m": max_position_error,
            "maximum_heading_difference_degrees": max_heading_error,
            "planar_position_tolerance_m": 2e-6,
            "heading_tolerance_degrees": 2e-4,
            "one_step_interventions_verified": True,
            "full_deployed_torch_rollout_equivalence": True}


def load_episode(directory, model, pair, max_windows, horizon):
    with np.load(directory / "g1_29dof_data.npz", allow_pickle=False) as data:
        q, v = data["q_log"][0], data["v_log"][0]
        log_dt, control_dt = float(data["log_dt"]), float(data["control_dt"])
    with np.load(directory / "applied_policy_commands.npz", allow_pickle=False) as data:
        times = data["time"].copy()
        commands = data["command"].copy()
        previous = data["previous_policy_action"].copy()
    if abs(control_dt - model.dt) > 1e-12:
        raise ValueError("Recorded policy period differs from predictor period")
    np.testing.assert_allclose(np.diff(times), control_dt, atol=1e-9, rtol=0)
    index = np.rint(times / log_dt).astype(int)
    np.testing.assert_allclose(index * log_dt, times, atol=1e-8, rtol=0)
    assert index[-1] < len(q) and len(previous) == len(times)
    states = np.array([
        g1_closed_loop_state(SimpleNamespace(t=float(t), q=q[j], v=v[j],
                                            prev_action=previous[i]), gait_period=0.6)
        for i, (t, j) in enumerate(zip(times, index))
    ], dtype=np.float32)
    assert np.isfinite(states).all() and np.isfinite(commands).all()
    np.testing.assert_allclose(np.linalg.norm(states[:, 2:4], axis=-1), 1, atol=2e-6)
    np.testing.assert_allclose(np.linalg.norm(states[:, 8:11], axis=-1), 1, atol=2e-5)
    traces = list((directory / "mpc_traces").glob("*.npz"))
    assert len(traces) == 1
    with np.load(traces[0], allow_pickle=False) as data:
        stamps = data["state_time"]
        recorded_states = data["measured_observation"]
    tick_index = np.rint(stamps / control_dt).astype(int)
    keep = tick_index < len(states)
    np.testing.assert_allclose(times[tick_index[keep]], stamps[keep], atol=1e-8, rtol=0)
    np.testing.assert_allclose(states[tick_index[keep]], recorded_states[keep],
                               atol=1e-5, rtol=1e-5)
    encoder_check = dict(matched_feedback_samples=int(keep.sum()),
        maximum_absolute_state_difference=float(np.max(np.abs(
            states[tick_index[keep]] - recorded_states[keep]))))
    first = int(np.searchsorted(times, pair["score_start_seconds"] - 1e-8))
    # Nonoverlapping future intervals; their initial/end states may share a boundary.
    eligible = np.arange(first, len(times) - horizon, horizon)
    selected = eligible[np.unique(np.rint(np.linspace(
        0, len(eligible) - 1, min(max_windows, len(eligible)))).astype(int))]
    if not len(selected):
        raise ValueError(f"No complete scoring windows in {directory}")
    windows = []
    for start in selected:
        frame = G1KCFSinCosFrame.from_state(states[start])
        windows.append(frame.state_to_local(states[start:start + horizon + 1]))
    x = np.stack(windows)
    u = np.stack([commands[s:s + horizon] for s in selected])
    np.testing.assert_allclose(x[:, 0, :4],
                               np.broadcast_to([0, 0, 0, 1], x[:, 0, :4].shape), atol=2e-6)
    return x, u, selected, times[selected], encoder_check


def summarize(episodes, metric_arrays, output, sample_dt):
    modes = list(dict.fromkeys(e["mode"] for e in episodes))
    case_metrics = {}
    for name, array in metric_arrays.items():
        curves = []
        for mode in modes:
            selected = [slice(e["window_offset"], e["window_offset"] + e["windows"])
                        for e in episodes if e["mode"] == mode]
            values = np.concatenate([array[:, s] for s in selected], axis=1)
            curves.append(np.sqrt(values.mean(axis=1)))
        case_metrics[name] = np.stack(curves, axis=0)
    curves = {name: {"mean": a.mean(axis=0).tolist(),
                     "sd": a.std(axis=0, ddof=1).tolist(),
                     "per_case": a.tolist()}
              for name, a in case_metrics.items()}
    pos, heading = case_metrics["position_cm"], case_metrics["heading_degrees"]
    horizons = np.arange(1, pos.shape[-1] + 1) * sample_dt

    def at_horizon(index):
        return [{"variant": variant, "label": LABELS[vi],
                 "endpoint_position_rmse_cm_mean": float(pos[:, vi, index].mean()),
                 "endpoint_position_rmse_cm_sd": float(pos[:, vi, index].std(ddof=1)),
                 "endpoint_heading_rmse_degrees_mean": float(heading[:, vi, index].mean()),
                 "endpoint_heading_rmse_degrees_sd": float(heading[:, vi, index].std(ddof=1)),
                 "nonfinite_windows": 0}
                for vi, variant in enumerate(VARIANTS)]

    rows = at_horizon(-1)
    with (output / "metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    milestones = []
    for seconds in [.4, 1., 2.]:
        matches = np.flatnonzero(np.isclose(horizons, seconds, atol=1e-12, rtol=0))
        if len(matches):
            milestones.extend(dict(horizon_seconds=seconds, **row)
                              for row in at_horizon(int(matches[0])))
    with (output / "horizon_metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(milestones[0]))
        writer.writeheader(); writer.writerows(milestones)
    result = {"variants": list(VARIANTS), "labels": list(LABELS), "modes": modes,
              "horizon_seconds": horizons.tolist(),
              "aggregation": "Per-case RMSE pools the two source-controller recordings; curves are the arithmetic mean +/- sample SD (ddof=1) across eight reference cases. Variation is descriptive, not a confidence interval over independent MC replicates.",
              "endpoint_metrics": rows, "milestone_metrics": milestones, "curves": curves}
    json_save(output / "metrics.json", result)
    return result


def export_plots(output, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    sys.path.insert(0, str(ROOT / "paper/figures"))
    from paper_style import apply_style, COLORS
    apply_style(plt)
    times = np.array(metrics["horizon_seconds"])
    colors = (COLORS["reference"], COLORS["reference"], COLORS["si"], COLORS["kcf"])
    lines = (":", "--", "-.", "-")

    def draw(ax, key, count=None, label=None, simple=False):
        mean = np.array(metrics["curves"][key]["mean"])
        sd = np.array(metrics["curves"][key]["sd"])
        count = len(times) if count is None else count
        for i in ([0, 3] if simple else range(4)):
            ax.fill_between(times[:count], np.maximum(0, mean[i, :count] - sd[i, :count]),
                            mean[i, :count] + sd[i, :count], color=colors[i],
                            alpha=0.045 if i < 3 else 0.1, linewidth=0)
            ax.plot(times[:count], mean[i, :count], color=colors[i], ls=lines[i],
                    lw=1.1 if i < 3 else 1.35,
                    label=("KCF without corrections" if i == 0 and simple else LABELS[i]))
        ax.set_xlim(0, times[-1])
        ax.set_ylim(0, float((mean + sd).max()) * 1.5)
        ax.set_xticks(np.linspace(0, times[-1], 5))
        ax.set_xlabel("Prediction horizon (s)", labelpad=1.5)
        ax.set_ylabel("Position RMSE (cm)" if key == "position_cm" else "Heading RMSE (°)", labelpad=2)
        legend = ax.legend(loc="upper right", ncol=1 if simple else 2,
                           fontsize=7, handlelength=1.7,
                           columnspacing=.8, handletextpad=.4, labelspacing=.25,
                           borderaxespad=.35, frameon=False)
        if label is not None:
            ax.text(.025, .97, label, transform=ax.transAxes, va="top", ha="left", fontsize=8)
        return legend

    dpi = 600
    for key, name in [("position_cm", "position_prediction"),
                      ("heading_degrees", "heading_prediction")]:
        fig, ax = plt.subplots(figsize=(3.4, 1.85))
        fig.subplots_adjust(left=.15, right=.96, bottom=.24, top=.98)
        draw(ax, key)
        fig.savefig(output / f"{name}.pdf", backend="pgf",
                    metadata={"Creator": "", "Author": ""})
        fig.savefig(output / f"{name}.png", dpi=dpi)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(3.4, 1.85))
        fig.subplots_adjust(left=.15, right=.96, bottom=.24, top=.98)
        draw(ax, key, simple=True)
        fig.savefig(output / f"{name}_simple.pdf", backend="pgf",
                    metadata={"Creator": "", "Author": ""})
        fig.savefig(output / f"{name}_simple.png", dpi=dpi)
        plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 2.85))
    fig.subplots_adjust(left=.15, right=.96, bottom=.14, top=.985, hspace=.23)
    for ax, key, label in zip(axes, ("position_cm", "heading_degrees"), ("(a)", "(b)")):
        draw(ax, key, label=label)
    axes[0].set_xlabel("")
    fig.savefig(output / "correction_ablation.pdf", backend="pgf",
                metadata={"Creator": "", "Author": ""})
    fig.savefig(output / "correction_ablation.png", dpi=dpi)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 2.85))
    fig.subplots_adjust(left=.15, right=.96, bottom=.14, top=.985, hspace=.23)
    for ax, key, label in zip(axes, ("position_cm", "heading_degrees"), ("(a)", "(b)")):
        draw(ax, key, label=label, simple=True)
    axes[0].set_xlabel("")
    fig.savefig(output / "correction_comparison.pdf", backend="pgf",
                metadata={"Creator": "", "Author": ""})
    fig.savefig(output / "correction_comparison.png", dpi=dpi)
    plt.close(fig)
    # Horizon-reveal animation: these are prediction horizons, not robot video time.
    frames = output / "frames"
    frames.mkdir(exist_ok=True)
    images = []
    single_images = {name: [] for name in (
        "position_prediction", "heading_prediction",
        "position_prediction_simple", "heading_prediction_simple")}
    frame_counts = np.unique(np.rint(np.linspace(1, len(times), 20)).astype(int))
    simple_images = []
    for frame_index, n in enumerate(frame_counts, start=1):
        fig, axes = plt.subplots(2, 1, figsize=(3.4, 2.85))
        fig.subplots_adjust(left=.15, right=.96, bottom=.14, top=.985, hspace=.23)
        for ax, key, label in zip(axes, ("position_cm", "heading_degrees"), ("(a)", "(b)")):
            draw(ax, key, count=n, label=label)
        axes[0].set_xlabel("")
        path = frames / f"frame_{frame_index:03d}.png"
        fig.savefig(path, dpi=300)
        plt.close(fig)
        with Image.open(path) as im:
            images.append(im.convert("RGB").copy())
        directory = frames / "correction_comparison"
        directory.mkdir(exist_ok=True)
        fig, axes = plt.subplots(2, 1, figsize=(3.4, 2.85))
        fig.subplots_adjust(left=.15, right=.96, bottom=.14, top=.985, hspace=.23)
        for ax, key, label in zip(axes, ("position_cm", "heading_degrees"), ("(a)", "(b)")):
            draw(ax, key, count=n, label=label, simple=True)
        axes[0].set_xlabel("")
        path = directory / f"frame_{frame_index:03d}.png"
        fig.savefig(path, dpi=300)
        plt.close(fig)
        with Image.open(path) as im:
            simple_images.append(im.convert("RGB").copy())
        for key, base_name in [("position_cm", "position_prediction"),
                               ("heading_degrees", "heading_prediction")]:
            for simple in (False, True):
                name = base_name + ("_simple" if simple else "")
                directory = frames / name
                directory.mkdir(exist_ok=True)
                fig, ax = plt.subplots(figsize=(3.4, 1.85))
                fig.subplots_adjust(left=.15, right=.96, bottom=.24, top=.98)
                draw(ax, key, count=n, simple=simple)
                path = directory / f"frame_{frame_index:03d}.png"
                fig.savefig(path, dpi=300)
                plt.close(fig)
                with Image.open(path) as im:
                    single_images[name].append(im.convert("RGB").copy())
    images[0].save(output / "correction_ablation.gif", save_all=True,
                   append_images=images[1:] + [images[-1]] * 10, duration=100, loop=0)
    simple_images[0].save(output / "correction_comparison.gif", save_all=True,
                         append_images=simple_images[1:] + [simple_images[-1]] * 10,
                         duration=100, loop=0)
    for name, items in single_images.items():
        items[0].save(output / f"{name}.gif", save_all=True,
                       append_images=items[1:] + [items[-1]] * 10, duration=100, loop=0)
    json_save(frames / "timing.json", {"fps": 10, "frame_axis": "prediction horizon",
              "frame_horizons_seconds": times[frame_counts-1].tolist(),
              "final_hold_seconds": 1.0})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/data/paper_correction_ablation")
    parser.add_argument("--max-windows-per-episode", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--horizon-seconds", type=float, default=.4)
    parser.add_argument("--plots-only", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    if args.plots_only:
        export_plots(out, json.loads((out / "metrics.json").read_text()))
        return
    os.nice(15)
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    model, config, checkpoint_dir = load_model()
    horizon = int(round(args.horizon_seconds / model.dt))
    if (not 1 <= horizon <= config['maximum_rollout_horizon']
            or not np.isclose(horizon * model.dt, args.horizon_seconds, atol=1e-12)):
        raise ValueError("Horizon must be a positive multiple of sample_dt within the training horizon")
    manifest_path = ROOT / "data/data/paper_mc_tracking_full_v2/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    protected = {path: digest(ROOT / path) for path in manifest["source_hashes"]}
    assert protected == manifest["source_hashes"]
    rows, episodes, provenance, metrics = [], [], {}, []
    verification = {}
    offset = 0
    for pair in manifest["pairs"]:
        if pair["replicate"] != 0:
            continue
        for controller in ("kcf", "si"):
            run = f"{pair.get('run_prefix',manifest['name'])}_{pair['mode']}_000_{controller}"
            directory = ROOT / "data/data" / run
            record = json.loads((directory / "evaluation_result.json").read_text())
            if record["outcome"] != "complete" or not record["full_duration"]:
                raise ValueError(f"Replicate-zero source incomplete: {run}")
            paths = [directory / p for p in ("g1_29dof_data.npz", "applied_policy_commands.npz",
                                            "trial_plan.json", "evaluation_result.json")]
            before = {str(p.relative_to(ROOT)): digest(p) for p in paths}
            x, u, starts, times, encoder_check = load_episode(
                directory, model, pair, args.max_windows_per_episode, horizon)
            checks = np.unique([0, len(x)//2, len(x)-1])
            verification[run] = verify_predictor(
                model, torch.from_numpy(x[checks, 0]), torch.from_numpy(u[checks]))
            verification[run]["feedback_encoder"] = encoder_check
            values = {key: [] for key in ("position_cm", "heading_degrees", "residual_m",
                                         "heading_norm", "gravity_norm")}
            begun = time.perf_counter()
            for start in range(0, len(x), args.batch_size):
                batch_x = torch.from_numpy(x[start:start+args.batch_size])
                batch_u = torch.from_numpy(u[start:start+args.batch_size])
                prediction, residual = predict_variants(model, batch_x[:, 0], batch_u)
                if not torch.isfinite(prediction).all():
                    raise FloatingPointError(f"Nonfinite ablation prediction in {run}")
                error = prediction - batch_x[:, 1:][None]
                actual_heading = torch.atan2(batch_x[:, 1:, 2], batch_x[:, 1:, 3])
                heading = torch.atan2(prediction[..., 2], prediction[..., 3]) - actual_heading
                heading = torch.rad2deg(torch.atan2(torch.sin(heading), torch.cos(heading)))
                values["position_cm"].append((error[..., :2].square().sum(-1) * 10000).numpy())
                values["heading_degrees"].append(heading.square().numpy())
                values["residual_m"].append(residual.square().sum(-1).numpy())
                values["heading_norm"].append((prediction[..., 2:4].norm(dim=-1)-1).square().numpy())
                values["gravity_norm"].append((prediction[..., 8:11].norm(dim=-1)-1).square().numpy())
            metrics.append({k:np.concatenate(v, axis=1) for k,v in values.items()})
            episode = dict(mode=pair["mode"], source_controller=controller, run=run,
                           replicate=0, windows=len(x), window_offset=offset,
                           first_start_seconds=float(times[0]), last_start_seconds=float(times[-1]))
            episodes.append(episode)
            rows.extend(dict(run=run, mode=pair["mode"], source_controller=controller,
                             policy_tick_index=int(s), time_seconds=float(t))
                        for s,t in zip(starts,times))
            offset += len(x)
            assert before == {str(p.relative_to(ROOT)): digest(p) for p in paths}
            provenance.update(before)
            print(f"{run}: {len(x)} windows; CPU {time.perf_counter()-begun:.1f}s", flush=True)
    arrays = {k:np.concatenate([m[k] for m in metrics], axis=1) for k in metrics[0]}
    np.savez_compressed(out / "window_squared_errors.npz", **arrays)
    with (out / "windows.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    result = summarize(episodes, arrays, out, model.dt)
    verification["protected_mc_sources_unchanged"] = (
        protected == {path:digest(ROOT/path) for path in protected})
    assert verification["protected_mc_sources_unchanged"]
    json_save(out / "verification.json", verification)
    json_save(out / "provenance.json", {
        "script": str(Path(__file__).relative_to(ROOT)), "script_sha256": digest(__file__),
        "model": str((checkpoint_dir / "model_final.pt").relative_to(ROOT)),
        "model_sha256": digest(checkpoint_dir / "model_final.pt"),
        "config_sha256": digest(checkpoint_dir / "config.json"),
        "manifest_sha256": digest(manifest_path), "input_files_sha256": provenance,
        "episodes": episodes, "source_policy": "same frozen 29-DoF walking policy",
        "scope": "Inference correction ablation of one checkpoint trained with full correction. Not a training ablation, not a closed-loop controller comparison, and not an independent Monte Carlo replication study.",
        "state_reconstruction": "Exact 103-channel encoder applied to 100 Hz q/v at 50 Hz pre-policy timestamps; recorded pre-policy previous action; ungated 0.6 s gait phase; each window anchored in its initial fixed ground/yaw frame.",
        "window_selection": f"Replicate 0 of every predeclared MC path and both source controllers. Starts after each case's original score-start time. Up to {args.max_windows_per_episode} uniformly spaced nonoverlapping {horizon}-step windows per recording, selected without looking at errors. The same full-length windows supply every plotted lead time and milestone.",
        "inference": "CPU FP32, one intra-op and inter-op thread, low process priority; shared physical operator rows across variants; all variants re-lift every step.",
        "rotation_convention": "All rotations reconstructed using unit heading/gravity directions. Geometry toggle controls stored predicted vectors; p/v-only leaves stored geometry channels unchanged.",
        "maximum_horizon_seconds": horizon * model.dt, "sample_dt": model.dt,
        "training_maximum_horizon_steps": config['maximum_rollout_horizon'],
        "deployed_mpc_horizon_seconds": .4,
        "projection_balance": model.projection_balance,
    })
    export_plots(out, result)
    print(json.dumps({"recordings":len(episodes),"windows":offset,
                      "endpoint_metrics":result["endpoint_metrics"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
