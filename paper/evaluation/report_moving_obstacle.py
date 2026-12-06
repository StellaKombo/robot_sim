#!/usr/bin/env python3
"""Independently verify/export the completed matched moving-obstacle trials."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--pairs", type=int,
                        help="Analyze the first N complete pairs in the original manifest order")
    args = parser.parse_args()
    output = args.experiment.resolve()
    manifest = json.loads((output / "manifest.json").read_text())
    if args.pairs is not None and not 1 < args.pairs <= len(manifest["pairs"]):
        raise ValueError("Requested pair count must be between 2 and the original planned count")
    selected_pairs = manifest["pairs"][:args.pairs]
    selected_records = []
    from moving_obstacle import activate
    activate(output)
    from utils.kcf_reference import PlanarReference
    from utils.math_utils import q_to_rom
    groups, phase_groups, reductions, paired_differences = defaultdict(list), defaultdict(list), [], []
    for pair in selected_pairs:
        pair_arrays, pair_results, initials = [], [], []
        for model in ("kcf", "single_integrator"):
            directory = output / "trials" / f"{pair['pair']}_{model}"
            result = json.loads((directory / "result.json").read_text())
            assert not result["pilot"]
            assert digest(directory / "data.npz") == result["data_sha256"]
            with np.load(directory / "data.npz", allow_pickle=False) as loaded:
                a = {key: loaded[key] for key in loaded.files}
            with np.load(directory / "initial_state.npz", allow_pickle=False) as loaded:
                initials.append({key: loaded[key] for key in loaded.files})
            times, e = a["time_s"], a["error"]
            assert np.all(np.diff(times) > 0)
            assert np.isfinite(a["q"]).all() and np.isfinite(e).all()
            settings = json.loads((directory / "settings.json").read_text())["controller"]
            reference = PlanarReference(settings).reference(times)[0]
            poses = np.array([q_to_rom(q)[:3] for q in a["q"]])
            raw_error = poses - reference
            raw_error[:, 2] = np.arctan2(np.sin(raw_error[:, 2]), np.cos(raw_error[:, 2]))
            np.testing.assert_array_equal(reference, a["reference_pose"])
            np.testing.assert_array_equal(poses, a["measured_pose"])
            np.testing.assert_array_equal(raw_error, e)
            score = times >= pair["score_start_s"] - 1e-8
            np.testing.assert_array_equal(a["scored"], score)
            if score.any():
                rmse = 100 * np.sqrt(np.sum(e[score, :2]**2, axis=1).mean())
                np.testing.assert_allclose(rmse, result["position_rmse_cm"], rtol=1e-12)
            assert len(a["contact_samples"]) == result["contact_samples"]
            assert len(a["contact_episode_start_s"]) == result["contact_episodes"]
            assert all(int(row[1]) in a["robot_collision_geoms"] for row in a["contact_samples"])
            tail = times >= pair["duration_s"] - 1. - 1e-8
            goal = bool(result["full_duration"] and tail.any()
                and np.all(np.linalg.norm(e[tail, :2], axis=1) <= .10)
                and np.all(abs(e[tail, 2]) <= np.pi/36))
            assert goal == result["goal_reached"]
            assert result["collision_free_goal"] == (goal and not len(a["contact_samples"]))
            assert np.min(a["clearance"][:, 1]) == result["minimum_body_clearance_m"]
            pair_arrays.append(a)
            pair_results.append(result)
            selected_records.append(result)
            groups[model].append(result)
            phase_groups[pair["phase"], model].append(result)
        for key in initials[0]:
            np.testing.assert_array_equal(initials[0][key], initials[1][key])
        count = min(len(a["time_s"]) for a in pair_arrays)
        for key in ("time_s", "reference_pose", "obstacle"):
            np.testing.assert_array_equal(pair_arrays[0][key][:count], pair_arrays[1][key][:count])
        if all(r["full_duration"] for r in pair_results):
            paired_differences.append(pair_results[0]["position_rmse_cm"] - pair_results[1]["position_rmse_cm"])
            reductions.append(100 * (1-pair_results[0]["position_rmse_cm"]/pair_results[1]["position_rmse_cm"]))
    for name, expected in manifest["protected_hashes"].items():
        assert digest(Path(name)) == expected, f"Protected source or checkpoint changed: {name}"

    final = output / ("final" if args.pairs is None else f"primary_{2*len(selected_pairs)}_runs")
    final.mkdir(exist_ok=True)
    aggregate = {}
    for model, records in groups.items():
        full = [r for r in records if r["full_duration"]]
        aggregate[model] = dict(trials=len(records), full_duration=len(full),
            collision_free_goal=sum(r["collision_free_goal"] for r in records),
            trials_with_contact=sum(r["contact_samples"] > 0 for r in records),
            falls=sum(r["outcome"] == "fall" for r in records))
        for key in ("position_rmse_cm", "heading_rmse_deg", "minimum_body_clearance_m"):
            values = np.array([r[key] for r in full])
            aggregate[model][key] = dict(mean=float(values.mean()), sd=float(values.std(ddof=1)), n=len(values))
    rng = np.random.default_rng(20261201)
    differences = np.asarray(paired_differences)
    phase_indices = defaultdict(list)
    complete_pairs = [p for p in selected_pairs
        if all(json.loads((output / "trials" / f"{p['pair']}_{m}" / "result.json").read_text())["full_duration"]
               for m in ("kcf", "single_integrator"))]
    for i, pair in enumerate(complete_pairs):
        phase_indices[pair["phase"]].append(i)
    draws = np.concatenate([rng.choice(indices, size=(20000, len(indices)))
                            for indices in phase_indices.values()], axis=1)
    ci = np.quantile(differences[draws].mean(axis=1), [.025, .975])
    verification = dict(pairs=len(selected_pairs), trials=sum(len(g) for g in groups.values()),
        all_initial_states_identical_within_pairs=True,
        all_references_and_obstacle_positions_identical_within_pairs=True,
        all_results_recomputed_from_saved_arrays=True, protected_sources_unchanged=True,
        pilots_excluded=True, paired_position_rmse_difference_cm=dict(
            definition="KCF minus SI; paired bootstrap resampled within each predefined crossing phase.",
            mean=float(differences.mean()), bootstrap_ci95=ci.tolist(), resamples=20000),
        relative_reduction_of_overall_mean_position_rmse_percent=100*(1-
            aggregate["kcf"]["position_rmse_cm"]["mean"]/aggregate["single_integrator"]["position_rmse_cm"]["mean"]))
    (final / "verification.json").write_text(json.dumps(verification, indent=2)+"\n")
    (final / "verified_metrics.json").write_text(json.dumps(aggregate, indent=2)+"\n")
    selection = dict(original_planned_pairs=len(manifest["pairs"]),
        completed_trial_records=len(list((output / "trials").glob("*/result.json"))),
        included_pairs=len(selected_pairs), included_runs=2*len(selected_pairs),
        rule="First complete pairs in the original, fixed manifest order; no outcome-based selection.",
        selected_pair_ids=[p["pair"] for p in selected_pairs],
        excluded_pair_ids=[p["pair"] for p in manifest["pairs"][len(selected_pairs):]],
        reason="User requested a reduced primary analysis after the planned experiment had finished."
               if args.pairs is not None else "Complete original experiment.",
        original_manifest_sha256=digest(output / "manifest.json"),
        reporter_sha256=digest(Path(__file__)), raw_data_retained=True)
    (final / "analysis_selection.json").write_text(json.dumps(selection, indent=2)+"\n")
    with (final / "trial_metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selected_records[0]))
        writer.writeheader()
        writer.writerows(selected_records)
    with (final / "phase_metrics.csv").open("w") as stream:
        fields = ["phase", "model", "trials", "collision_free_goal", "position_rmse_cm_mean", "position_rmse_cm_sd"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for (phase, model), records in phase_groups.items():
            values = [r["position_rmse_cm"] for r in records if r["full_duration"]]
            writer.writerow(dict(phase=phase, model=model, trials=len(records),
                collision_free_goal=sum(r["collision_free_goal"] for r in records),
                position_rmse_cm_mean=np.mean(values), position_rmse_cm_sd=np.std(values, ddof=1)))
    rows = []
    best = min(d["position_rmse_cm"]["mean"] for d in aggregate.values())
    for model, label in (("kcf", "KCF"), ("single_integrator", "SI")):
        d = aggregate[model]
        metric = d["position_rmse_cm"]
        mean = f"{metric['mean']:.2f}"
        if metric["mean"] == best:
            mean = r"\mathbf{"+mean+"}"
        rows.append(f"        {label} & {d['collision_free_goal']}/{d['trials']} & "
            f"{d['trials_with_contact']}/{d['trials']} & ${mean} \\pm {metric['sd']:.2f}$" + r" \\")
    table = r"""% Requires \usepackage{booktabs}. One-column table, official RSS class.
\begin{table}[!t]
    \centering
    \footnotesize
    \setlength{\tabcolsep}{3pt}
    \caption{Matched moving-obstacle trials (30 pairs), independently tuned
    controllers, synchronous simulation. RMSE includes avoidance deviations:
    mean $\pm$ sample SD; lower mean in bold. Goals require settling within
    10\,cm and $5^\circ$ for the final
    1\,s without contact or falls.}
    \label{tab:moving-obstacle}
    \begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrr@{}}
        \toprule
        Method & \shortstack{Contact-free\\goal} & \shortstack{Trials with\\contact}
          & \shortstack{Position\\RMSE (cm)} \\
        \midrule
"""+"\n".join(rows)+r"""
        \bottomrule
    \end{tabular*}
\end{table}
"""
    table = table.replace("(30 pairs)", f"({len(selected_pairs)} pairs)")
    (final / "table.tex").write_text(table)
    source = ROOT / "data/data/paper_mc_tracking_full_v2/stage1/compact_paper/IEEEtran.cls"
    shutil.copyfile(source, final / "IEEEtran.cls")
    preview = r"""\documentclass[conference]{IEEEtran}
\usepackage{times}
\usepackage{booktabs}
\pagestyle{empty}
\begin{document}
\input{table.tex}
\subsubsection{Controlled Moving-Obstacle Comparison}
We evaluate 30 matched trial pairs on a straight waypoint reference with
three predefined obstacle crossing times. Each pair shares the initial state,
reference, obstacle motion, and sampler seed. Both controllers receive current
obstacle measurements and estimate its motion from past samples.
\end{document}
"""
    preview = preview.replace("30 matched trial pairs", f"{len(selected_pairs)} matched trial pairs")
    (final / "rss_preview.tex").write_text(preview)
    for _ in range(2):
        result = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "rss_preview.tex"],
                                cwd=final, check=True, capture_output=True, text=True)
    if "Overfull \\hbox" in result.stdout or "Overfull \\vbox" in result.stdout:
        raise RuntimeError("One-column table overflows the RSS template")
    subprocess.run(["pdftoppm", "-f", "1", "-singlefile", "-scale-to", "1600", "-png",
                    "rss_preview.pdf", "rss_preview"], cwd=final, check=True)
    phase_counts = {phase:sum(p["phase"] == phase for p in selected_pairs)
                    for phase in ("early", "coincident", "late")}
    (final / "README.txt").write_text(
        f"Controlled moving-obstacle analysis: {len(selected_pairs)} matched pairs ({2*len(selected_pairs)} trials).\n"
        "Use table.tex, rss_preview.pdf, and verified_metrics.json in this folder.\n"
        "analysis_selection.json records the exact case selection and retained extra runs.\n"
        "verification.json audits every result from saved arrays, checks all matched initial\n"
        "states/references/obstacle schedules, and verifies original source/checkpoint hashes.\n"
        "Pilot trials are separate and excluded from all table statistics.\n"
        "The waypoint reference goes from (-1,0) to (1,0); a sphere crosses perpendicularly\n"
        "at x=0 at 7.25, 8.0 or 8.75 seconds. Sphere radius=.07 m, center height=.15 m,\n"
        f"speed=.35 m/s, travel from y=-1.4 to +1.4 m. Selected pair counts: {phase_counts}.\n"
        "Initial XY offsets +/-5 cm and yaw +/-5 degrees; identical sampler seed within pairs.\n"
        "Both controllers retain existing independent tuning, with 1.0 s prediction horizons;\n"
        "KCF iCEM population16/1 iteration, SI42/2 iterations. This is not a predictor-only ablation.\n"
        "Original physics/policy/controller code runs in synchronous simulation at 50 Hz.\n"
        "This isolates task performance from wall-clock scheduling; it does not measure\n"
        "asynchronous real-time deployment latency. Use the separate tracking benchmark for timing.\n"
        "Primary RMSE uses the same-time reference from 3.5 to20s including avoidance and final hold.\n"
        "Collision-free goal: no obstacle/robot collision, no fall, and every sample in final\n"
        "one second lies within 10 cm XY and5 degrees heading of the final reference.\n"
        "Contacts checked each 2ms physics step; body-surface clearance sampled at50Hz.\n"
        "All trial data, failures, exact settings, physical states, commands and contacts are retained.\n")
    print(json.dumps(dict(groups=aggregate, verification=verification), indent=2))


if __name__ == "__main__":
    main()
