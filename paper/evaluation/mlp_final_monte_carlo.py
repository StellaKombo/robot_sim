"""Final compact-MLP Monte Carlo and three-controller paper tables.

The manifest and source snapshot are self-contained. Older MLP experiment
directories are not needed to run, resume, validate or report this study.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import mlp_timing as base
import mlp_monte_carlo as study

ROOT = base.ROOT
SCRIPT = Path(__file__).resolve()
DEFAULT = ROOT / "data/data/paper_mlp_mc_final_v1"
base.SCRIPT = SCRIPT
ORDER = ("KCF", "SI", "MLP")
MODEL_KEYS = {"KCF": "kcf", "SI": "single_integrator", "MLP": "mlp"}
LABELS = dict(fixed="Fixed pose", lissajous="Figure-eight", waypoints="Waypoints",
              rounded_square="Rounded square", hairpin="Hairpin", slalom="Slalom",
              stop_turn_go="Stop--turn--go", star="Star")


def validate(output):
    expected = base.read_json(output / "environment_expected.json")
    versions = {name: importlib.metadata.version(name) for name in expected["packages"]}
    assert versions == expected["packages"], "Software changed from the historical benchmark"
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total",
                                   "--format=csv,noheader"], text=True).strip()
    assert gpu == expected["gpu"], "GPU differs from the original timing benchmark"
    base.write_json(output / "environment.json", dict(python=sys.version, packages=versions, gpu=gpu))
    base.validate(output)
    result = base.read_json(output / "validation.json")
    result.update(configuration="Compact MLP; original gains; iCEM3/pop42/elites10/decay6/warm_std0.1",
                  frozen_settings_sha256=base.sha(output / "selected_mpc_settings.json"))
    base.write_json(output / "validation.json", result)


def table(body, caption, label, header):
    return (
        "% Requires \\usepackage{booktabs}.\n"
        "\\begin{table}[!t]\n"
        "    \\centering\n    \\footnotesize\n"
        "    \\setlength{\\tabcolsep}{3pt}\n"
        "    \\caption{" + caption + "}\n"
        "    \\label{" + label + "}\n"
        "    \\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}lrrr@{}}\n"
        "        \\toprule\n        " + header + r" \\" + "\n"
        "        \\midrule\n" + "\n".join(body) + "\n"
        "        \\bottomrule\n    \\end{tabular*}\n\\end{table}\n"
    )


def final_report(output):
    manifest = base.read_json(output / "manifest.json")
    base.verify_protected(manifest)
    records = [base.read_json(output / "runs" / pair["run"] / "evaluation_result.json")
               for pair in manifest["pairs"]]
    assert len(records) == 432 and len({r["pair"] for r in records}) == 432
    assert all(r["initial_state_matches_original"] and
               r["controller_settings_match_frozen_profile"] for r in records)
    study.export(output, records, final=True)
    destination = output / "final"
    tracking = base.read_json(destination / "tracking_summary.json")
    groups = {(g["mode"], g["method"]): g for g in tracking["groups"]}
    assert all(groups[(mode, method)]["attempted_trials"] == 54
               for mode in LABELS for method in ORDER)
    full = all(g["full_duration_trials"] == 54 for g in groups.values())
    for metric, units, stem in (
            ("position_rmse_cm", "cm", "position"),
            ("heading_rmse_degrees", r"$^\circ$", "heading")):
        rows = []
        for mode, label in LABELS.items():
            values = [groups[(mode, method)][metric + "_mean"] for method in ORDER]
            best = min(v for v in values if v is not None) if any(v is not None for v in values) else None
            cells = []
            for method in ORDER:
                group = groups[(mode, method)]
                mean, sd = group[metric + "_mean"], group[metric + "_sd"]
                if mean is None:
                    cells.append("--")
                else:
                    number = r"\mathbf{" + f"{mean:.2f}" + "}" if mean == best else f"{mean:.2f}"
                    cells.append("$" + number + (r" \pm " + f"{sd:.2f}" if sd is not None else "") + "$")
            rows.append("        " + label + " & " + " & ".join(cells) + r" \\")
        count = ("54 matched trials per task" if full else
                 "full-duration trials; episode counts are reported separately")
        caption = (f"Walking {stem} RMSE ({units}; mean $\\pm$ sample standard deviation) over "
                   + count + ". Controllers are independently tuned; best means are bold.")
        (destination / f"tracking_{stem}_table.tex").write_text(
            table(rows, caption, f"tab:mc-{stem}-three-models", "Task & KCF & SI & MLP"))
    completion = []
    for mode, label in LABELS.items():
        completion.append("        " + label + " & " + " & ".join(
            f"{groups[(mode, method)]['full_duration_trials']}/54" for method in ORDER) + r" \\")
    (destination / "completion_table.tex").write_text(table(
        completion, "Full-duration simulation episodes over 54 matched trials per task.",
        "tab:mc-completion", "Task & KCF & SI & MLP"))
    summary = base.read_json(destination / "summary.json")
    runtime = []
    for method in ORDER:
        group = summary["overall"][MODEL_KEYS[method]]
        timing = group["trial_mean_worker_ms"]
        runtime.append(
            f"        {method} & $" + f"{timing['mean']:.2f} \\pm {timing['sd']:.2f}$ & "
            f"{group['all_request_latency_ms']['p99']:.2f} & "
            f"{group['request_budget_miss_count']}/{group['all_request_latency_ms']['n']}" + r" \\")
    (destination / "runtime_table_compact.tex").write_text(table(
        runtime,
        "Laptop timing across 432 trials per independently tuned controller. "
        "Worker mean $\\pm$ SD is across per-trial means; request p99 and counts "
        "exceeding 20\\,ms use all completed requests. Compilation and warmup are excluded.",
        "tab:mc-runtime-compact",
        r"Method & Worker (ms) & Request p99 (ms) & Requests $>20$\,ms"))
    with (base.BASELINE / "final/trial_metrics.csv").open() as stream:
        historical = list(csv.DictReader(stream))
    combined = [dict(pair=r["pair"], mode=r["mode"],
        method={"kcf":"KCF", "single_integrator":"SI"}[r["prediction_model"]],
        outcome=r["outcome"], full_duration=r["full_duration"],
        position_rmse_cm=r["position_rmse_cm"], heading_rmse_degrees=r["heading_rmse_degrees"],
        worker_mean_ms=r["worker_mean_ms"]) for r in historical]
    combined.extend(dict(pair=r["pair"], mode=r["mode"], method="MLP",
        outcome=r["outcome"], full_duration=r["full_duration"],
        position_rmse_cm=r["position_rmse_cm"], heading_rmse_degrees=r["heading_rmse_degrees"],
        worker_mean_ms=r["solve_ms"]["mean"]) for r in records)
    with (destination / "trial_metrics_all_controllers.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(combined[0]))
        writer.writeheader()
        writer.writerows(combined)
    lines = ["Completed 432 MLP trials, 54 per task.", "",
             "Position / heading RMSE: mean +/- sample SD over full-duration episodes.",
             "Historical KCF/SI results are unchanged. Controllers independently tuned.", ""]
    for mode, label in LABELS.items():
        lines.append(label.replace("--", "-"))
        for method in ORDER:
            g = groups[(mode, method)]
            lines.append(f"  {method}: position={g['position_rmse_cm_mean']} +/- {g['position_rmse_cm_sd']} cm; "
                f"heading={g['heading_rmse_degrees_mean']} +/- {g['heading_rmse_degrees_sd']} degrees; "
                f"full episodes={g['full_duration_trials']}/54; falls={g['falls']}")
    lines.append("\nTiming: worker mean +/- between-trial SD; pooled request p99 and >20ms counts.")
    for method in ORDER:
        g = summary["overall"][MODEL_KEYS[method]]
        w = g["trial_mean_worker_ms"]
        lines.append(f"  {method}: {w['mean']:.6f} +/- {w['sd']:.6f} ms; "
                     f"request p99={g['all_request_latency_ms']['p99']:.6f} ms; "
                     f">20ms={g['request_budget_miss_count']}/{g['all_request_latency_ms']['n']}")
    (destination / "REPORT.txt").write_text("\n".join(lines) + "\n")
    base.write_json(output / "completion.json", dict(state="complete", mlp_trials=432,
        tasks=8, trials_per_task=54, report_directory=str(destination),
        tables=["tracking_position_table.tex", "tracking_heading_table.tex",
                "runtime_table_compact.tex", "completion_table.tex"],
        finalized_unix=time.time()))
    print("\n".join(lines), flush=True)


def run(output):
    base.write_json(output / "supervisor.json", dict(pid=os.getpid(), started_unix=time.time()))
    try:
        study.run(output)
        progress = base.read_json(output / "progress.json")
        if progress["state"] == "complete" and progress["completed_runs"] == 432:
            final_report(output)
    except Exception as error:
        base.write_json(output / "supervisor_error.json", dict(error=repr(error), unix=time.time()))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("validate", "case", "run", "start", "report"))
    parser.add_argument("directory", nargs="?", type=Path, default=DEFAULT)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--child", choices=("controller", "simulator"))
    parser.add_argument("--run-directory", type=Path)
    args = parser.parse_args()
    output = args.directory.resolve()
    if args.child:
        base.child(args.run_directory.absolute(), args.child)
    elif args.action == "validate": validate(output)
    elif args.action == "case": study.case(output, args.index)
    elif args.action == "run": run(output)
    elif args.action == "report": final_report(output)
    elif args.action == "start":
        assert base.read_json(output / "validation.json")["passed"]
        with (output / "runner.log").open("a") as stream:
            process = subprocess.Popen([sys.executable, "-u", str(SCRIPT), "run", str(output)],
                cwd=ROOT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True)
        print(dict(started_pid=process.pid, directory=str(output)))
    else:
        parser.error("Specify an action")


if __name__ == "__main__":
    main()
