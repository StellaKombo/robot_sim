#!/usr/bin/env python3
"""Audit R1 attitude from immutable hardware traces, without changing figures.

Use the original R1 task window and shared valid time intervals. Reconstruct
ZYX body attitude from measured projected gravity and continuous world yaw.
The recorded reference includes upright gravity as well as commanded heading.
All calculations are CPU-only; no policy, dynamics model, or MPC runs.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper/figures/r1"))
import build_r1 as r1


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def angles_from_gravity(gravity):
    gravity = gravity / np.linalg.norm(gravity, axis=-1, keepdims=True)
    roll = np.arctan2(-gravity[:, 1], -gravity[:, 2])
    pitch = np.arctan2(gravity[:, 0], np.linalg.norm(gravity[:, 1:], axis=1))
    return roll, pitch, gravity


def rotation_metrics(rotation, yaw_reference):
    reference = Rotation.from_euler("z", yaw_reference)
    error = reference.inv() * rotation
    full = error.magnitude()
    gravity = rotation.inv().apply(np.broadcast_to([0., 0., -1.], (len(full), 3)))
    tilt = np.arctan2(np.linalg.norm(gravity[:, :2], axis=1), -gravity[:, 2])
    return full, tilt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/home/subuntu/Desktop/RSS2027"))
    parser.add_argument("--output", type=Path, default=ROOT / "data/data/paper_r1/_working/audits/attitude")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    original_metrics_path = ROOT / "data/data/paper_r1/final/metadata/metrics.json"
    original_metrics = json.loads(original_metrics_path.read_text())
    original_figures = [p for p in (ROOT / "data/data/paper_r1/final").rglob("*")
                        if p.is_file() and p.suffix in {".pdf", ".png", ".gif"}]
    figure_hashes = {str(p): digest(p) for p in original_figures}
    paths = {key: args.data_root / "live_traces" / f"mpc_trace_{name}.npz"
             for key, (name, _, _) in r1.METHODS.items()}
    before = {key: digest(path) for key, path in paths.items()}
    runs = r1.load_runs(args.data_root)
    baseline = r1.common_metrics(runs)
    assert baseline == original_metrics
    duration = baseline["duration_s"]
    knots = np.unique(np.concatenate([[0., duration], np.arange(0., duration, .001)] +
                     [r["t"][(r["t"] > 0) & (r["t"] < duration)] for r in runs.values()]))
    dt = np.diff(knots)
    midpoint = (knots[:-1] + knots[1:]) / 2
    valid = np.ones(len(dt), bool)
    for run in runs.values():
        index = np.searchsorted(run["t"], midpoint, side="right") - 1
        inside = (index >= 0) & (index < len(run["t"]) - 1)
        index = np.clip(index, 0, len(run["t"]) - 2)
        valid &= inside & (np.diff(run["t"])[index] <= .10000001)
    assert float(dt[valid].sum()) == baseline["common_valid_s"]

    def average(values, mask=valid):
        return float(np.sum((.5 * (values[:-1] + values[1:]))[mask] * dt[mask]) / dt[mask].sum())

    def rms(values, mask=valid):
        return float(np.sqrt(average(values * values, mask)))

    def distribution(values, mask=valid):
        mids = (.5 * (values[:-1] + values[1:]))[mask]
        weights = dt[mask]
        order = np.argsort(mids)
        index = np.searchsorted(np.cumsum(weights[order]), .95 * weights.sum())
        return dict(rms_deg=float(np.degrees(rms(values, mask))),
                    time_weighted_mean_abs_deg=float(np.degrees(average(np.abs(values), mask))),
                    time_weighted_p95_abs_deg=float(np.degrees(mids[order[index]])),
                    maximum_on_valid_interpolated_support_deg=float(np.degrees(max(
                        np.max(values[:-1][mask]), np.max(values[1:][mask])))))

    _, twist = runs["kcf"]["path"].reference(midpoint + runs["kcf"]["path"].task_start)
    turning = np.abs(twist[:, 2]) > 1e-6
    translating = np.linalg.norm(twist[:, :2], axis=1) > 1e-6
    phases = dict(turning=valid & turning,
                  translating_without_turning=valid & ~turning & translating,
                  dwelling=valid & ~turning & ~translating)
    assert np.all(sum(mask.astype(int) for mask in phases.values()) == valid.astype(int))

    results, diagnostics, rows = {}, {}, []
    references = []
    for key, run in runs.items():
        trace = run["a"]
        settings = json.loads(str(trace["metadata"]))["settings"]
        assert np.array_equal(settings["reference"][6:9], [0., 0., -1.])
        assert np.all(trace["reference"][..., 7:10] == [0., 0., -1.])
        measured = trace["measured_observation"].astype(float)
        assert measured.shape[1] == 103 and np.isfinite(measured).all()
        raw_gravity = measured[:, 8:11]
        norms = np.linalg.norm(raw_gravity, axis=1)
        assert np.max(np.abs(norms - 1)) < 1e-5
        raw_roll, raw_pitch, raw_unit_gravity = angles_from_gravity(raw_gravity)
        gravity = np.column_stack([np.interp(knots, run["t"], raw_gravity[:, j]) for j in range(3)])
        roll, pitch, gravity = angles_from_gravity(gravity)
        yaw = np.interp(knots, run["t"], run["pose"][:, 2])
        reference, _ = run["path"].reference(knots + run["path"].task_start)
        references.append(reference)
        orientation = Rotation.from_euler("xyz", np.c_[roll, pitch, yaw])
        reconstructed_gravity = orientation.inv().apply(np.broadcast_to([0., 0., -1.], gravity.shape))
        np.testing.assert_allclose(reconstructed_gravity, gravity, atol=2e-14, rtol=0)
        full, tilt = rotation_metrics(orientation, reference[:, 2])
        heading = np.arctan2(np.sin(yaw - reference[:, 2]), np.cos(yaw - reference[:, 2]))
        assert abs(np.degrees(rms(heading)) - baseline["metrics"][key]["heading_rmse_deg"]) < 1e-10
        relative = Rotation.from_euler("z", reference[:, 2]).inv() * orientation
        trace_angle = np.arccos(np.clip((np.trace(relative.as_matrix(), axis1=1, axis2=2) - 1) / 2, -1, 1))
        np.testing.assert_allclose(full, trace_angle, atol=1e-10, rtol=0)
        np.testing.assert_allclose(tilt, np.arccos(np.clip(-gravity[:, 2], -1, 1)), atol=1e-10, rtol=0)
        raw_orientation = Rotation.from_euler("xyz", np.c_[raw_roll, raw_pitch, run["pose"][:, 2]])
        slerp = Slerp(run["t"], raw_orientation)(knots)
        slerp_full, slerp_tilt = rotation_metrics(slerp, reference[:, 2])
        values = dict(heading_error=np.abs(heading), roll_from_upright=np.abs(roll),
                      pitch_from_upright=np.abs(pitch), body_tilt_from_upright=tilt,
                      full_orientation_error=full)
        results[key] = dict(metrics={name: distribution(value) for name, value in values.items()},
                            within_trial_roll_mean_deg=float(np.degrees(average(roll))),
                            within_trial_pitch_mean_deg=float(np.degrees(average(pitch))),
                            within_trial_roll_sd_deg=float(np.degrees(rms(roll - average(roll)))),
                            within_trial_pitch_sd_deg=float(np.degrees(rms(pitch - average(pitch)))),
                            by_reference_phase={phase: dict(valid_s=float(dt[mask].sum()),
                                metrics={name: distribution(value, mask) for name, value in values.items()})
                                for phase, mask in phases.items() if np.any(mask)})
        diagnostics[key] = dict(source_trace=str(paths[key]), source_sha256=before[key],
                                samples=int(len(measured)), gravity_norm_range=[float(norms.min()), float(norms.max())],
                                reference_horizon_max_abs_error=run["horizon_max_error"],
                                upright_gravity_reference_confirmed_in_every_horizon=True,
                                gravity_state_weights=settings["state_weights"][7:10],
                                gravity_terminal_weights=settings["terminal_state_weights"][7:10],
                                reconstruction_gravity_max_abs_error=float(np.max(np.abs(reconstructed_gravity-gravity))),
                                so3_matrix_trace_crosscheck_max_error_rad=float(np.max(np.abs(full-trace_angle))),
                                slerp_full_orientation_rms_deg=float(np.degrees(rms(slerp_full))),
                                slerp_body_tilt_rms_deg=float(np.degrees(rms(slerp_tilt))),
                                slerp_full_orientation_rms_delta_deg=float(np.degrees(rms(slerp_full)-rms(full))),
                                slerp_body_tilt_rms_delta_deg=float(np.degrees(rms(slerp_tilt)-rms(tilt))))
        for name, value in results[key]["metrics"].items():
            rows.append(dict(controller=key.upper(), metric=name, **value))
    np.testing.assert_allclose(references[0], references[1], atol=1e-10, rtol=0)
    changes = {name: 100 * (1 - results["kcf"]["metrics"][name]["rms_deg"] /
                              results["si"]["metrics"][name]["rms_deg"])
               for name in results["kcf"]["metrics"]}
    summary = dict(window=dict(task_start_s=0, task_end_s=duration,
                               common_valid_s=baseline["common_valid_s"], coverage_percent=baseline["coverage_percent"],
                               identical_to_existing_r1_window_and_gap_mask=True,
                               max_interpolation_bracket_s=.1, quadrature_step_s=.001,
                               excludes="Startup staging and post-task final hold."),
                   n_trials_per_controller=1, results=results,
                   rms_reduction_percent_kcf_relative_to_si=changes, diagnostics=diagnostics,
                   definitions=dict(orientation="R = Rz(measured heading) Ry(pitch) Rx(roll), with roll/pitch reconstructed from normalized logged projected down-gravity.",
                                    reference="Rd = Rz(commanded heading); the recorded MPC gravity target is [0,0,-1].",
                                    full_orientation_error="Magnitude of Rd.inv() * R, i.e. the shortest 3D rotation angle, not the norm of Euler angle differences.",
                                    body_tilt="Angle between logged down-gravity and [0,0,-1]; independent of heading.",
                                    primary_interpolation="Normalize linearly interpolated measured gravity and combine with continuously interpolated world heading; independently checked with SO(3) SLERP.",
                                    rms="Square root of time-integrated squared angle divided by shared valid duration; trapezoidal quadrature. These are within-trial metrics, not across-trial mean/SD.",
                                    reference_phases="Turning if |commanded yaw rate|>1e-6 rad/s (translation may coexist); otherwise translation if XY reference speed>1e-6m/s; otherwise dwell."),
                   interpretation=dict(full_orientation="Lower KCF full-attitude RMSE in this recorded pair, primarily accompanying better heading tracking.",
                                       body_tilt="Roll, pitch, and heading-independent tilt RMSE are higher for KCF in this pair; this does not support improved uprightness.",
                                       stability="No general or causal stability claim follows from these angle metrics or one independently tuned trial per controller. Larger tilt alone is not evidence of instability.",
                                       sensing="Attitude is reconstructed from controller feedback; raw full quaternions and the estimator's operating mode are not recorded in these MPC traces. This is not independent optical attitude ground truth."),
                   method_reference="https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.magnitude.html",
                   source_script_sha256=digest(Path(__file__)), existing_r1_metrics_sha256=digest(original_metrics_path))
    assert {key: digest(path) for key, path in paths.items()} == before
    assert {str(p): digest(p) for p in original_figures} == figure_hashes
    summary["original_traces_and_paper_figures_unchanged"] = True
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["R1 attitude investigation (one hardware trial per independently tuned controller)",
             f"Task window: 0 to {duration:.8f}s; shared valid duration {baseline['common_valid_s']:.8f}s.",
             "Same window and gap handling as the published R1 tracking metrics.", "",
             "Metric                             KCF RMS (degrees)   SI RMS (degrees)"]
    for name in results["kcf"]["metrics"]:
        lines.append(f"{name:34s} {results['kcf']['metrics'][name]['rms_deg']:17.6f} {results['si']['metrics'][name]['rms_deg']:18.6f}")
    lines += ["", f"Full-orientation RMSE reduction: {changes['full_orientation_error']:.2f}%.",
              f"KCF heading-independent tilt RMSE is {-changes['body_tilt_from_upright']:.2f}% higher.",
              "", "Supported descriptive statement: KCF has lower heading and full-orientation tracking error in this recorded trial pair.",
              "Unsupported extension: improved roll/pitch regulation, uprightness, or general locomotion stability.",
              "Full-attitude improvement is not independent evidence beyond heading: the metric includes heading, while tilt is slightly larger.",
              "", "The recorded MPC target includes upright gravity, correcting the earlier incomplete description that emphasized planar heading only.",
              "Full 3D error uses the relative-rotation angle, not Euler-angle subtraction. Rotation/gravity reconstruction and matrix-trace formulas were checked independently; SLERP sensitivity is in summary.json.",
              "Feedback attitude is reconstructed from gravity and world heading; estimator sensor mode is not identifiable from these traces alone.",
              "Original traces and final paper figures were not modified. All calculations ran on CPU."]
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nSLERP sensitivity:", json.dumps({k: {n:v for n,v in d.items() if n.startswith("slerp_")}
                                             for k,d in diagnostics.items()}, indent=2))
    print(f"\nAudit saved to {out}")


if __name__ == "__main__":
    main()
