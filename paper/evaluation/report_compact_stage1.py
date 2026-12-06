#!/usr/bin/env python3
"""Compact presentation of the fixed 54-pair-per-task Monte Carlo analysis.

Reads the finalized summary only. No new trials, selection, or statistical
aggregation are performed; all values retain the original metric definitions.
"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/"data/data/paper_mc_tracking_full_v2/stage1/balanced_54/final"
OUTPUT = ROOT/"data/data/paper_mc_tracking_full_v2/stage1/compact_paper"
PATHS = [("fixed", "Fixed pose"), ("lissajous", "Figure-eight"),
         ("waypoints", "Waypoints"), ("rounded_square", "Rounded square"),
         ("hairpin", "Hairpin"), ("slalom", "Slalom"),
         ("stop_turn_go", "Stop--turn--go"), ("star", "Star")]


def fmt(metric, bold_mean=False):
    mean = f"{metric['mean']:.2f}"
    if bold_mean:
        mean = r"\mathbf{" + mean + "}"
    return f"${mean} \\pm {metric['sd']:.2f}$"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source_file = SOURCE/"summary.json"
    source_hash = hashlib.sha256(source_file.read_bytes()).hexdigest()
    data = json.loads(source_file.read_text())
    assert data["analysis_selection"]["included_runs"] == 864
    groups = {(g["mode"], g["prediction_model"]): g for g in data["groups"]}
    assert len(groups) == 16
    rows = []
    reductions = []
    for mode, label in PATHS:
        kcf, si = groups[mode, "kcf"], groups[mode, "single_integrator"]
        assert all(g["attempted_trials"] == g["full_duration_trials"] == 54 for g in (kcf, si))
        values = [kcf["position_rmse_cm"], si["position_rmse_cm"],
                  kcf["heading_rmse_degrees"], si["heading_rmse_degrees"]]
        best_position = min(v["mean"] for v in values[:2])
        best_heading = min(v["mean"] for v in values[2:])
        cells = [fmt(v, bold_mean=v["mean"] == (best_position if i < 2 else best_heading))
                 for i, v in enumerate(values)]
        rows.append(label+" & "+" & ".join(cells)+r" \\")
        reductions.append(dict(path=mode, position_percent=100*(1-values[0]["mean"]/values[1]["mean"]),
                               heading_percent=100*(1-values[2]["mean"]/values[3]["mean"])))
    table = r"""% Requires \usepackage{booktabs}. Use instead of the 16-row tracking table.
\begin{table}[!t]
    \centering
    \footnotesize
    \setlength{\tabcolsep}{2pt}
    \caption{Simulated walking RMSE: mean $\pm$ sample SD over 54 matched
    trials per controller/task. All groups completed 54/54;
    controllers independently tuned. Lower is better; best means are bold.}
    \label{tab:mc-tracking}
    \begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}
        \toprule
        & \multicolumn{2}{c}{Position (cm)} & \multicolumn{2}{c}{Heading (${}^\circ$)} \\
        \cmidrule(lr){2-3}\cmidrule(lr){4-5}
        Path & KCF & SI & KCF & SI \\
        \midrule
"""+"\n".join("        "+row for row in rows)+r"""
        \bottomrule
    \end{tabular*}
\end{table}
"""
    (OUTPUT/"tracking_table_compact.tex").write_text(table)
    runtime = []
    for key, label in [("kcf", "KCF"), ("single_integrator", "SI")]:
        d = data["overall"][key]
        runtime.append(f"        {label} & {fmt(d['trial_mean_worker_ms'])} & "
                       f"{d['all_request_latency_ms']['p99']:.2f} & "
                       f"{d['request_budget_miss_count']}/{d['all_request_latency_ms']['n']}"+r" \\")
    (OUTPUT/"runtime_table_compact.tex").write_text(r"""% Optional alternative to a runtime paragraph or chart.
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
"""+"\n".join(runtime)+r"""
        \bottomrule
    \end{tabular*}
\end{table}
""")
    preview = r"""\documentclass[conference]{IEEEtran}
\usepackage{times}
\usepackage{booktabs}
\pagestyle{empty}
\begin{document}
\input{tracking_table_compact.tex}
\subsection{Preliminary Results}
\subsubsection{Trajectory Tracking}
We evaluate eight reference tasks using 54 matched trials per controller and
task (864 episodes). Each pair shares the initial state, reference, and sampler
seed. Across pairs, planar position varies within $\pm5$\,cm, yaw within
$\pm5^\circ$, and reference speed within $\pm10\%$.
Table~\ref{tab:mc-tracking} reports mean and sample standard deviation of
per-trial tracking RMSE. KCF achieves lower mean position and heading RMSE on
all eight tasks; all trials complete. Both controllers retain independent tuning.

\subsubsection{Computational Performance}
Mean worker time is 10.10\,ms for KCF and 1.93\,ms for SI. Request-to-completion
p99 latency is 12.74 and 3.74\,ms, respectively. One of 861,788 KCF requests
exceeds 20\,ms; no SI requests exceed this budget. All completed worker solves
remain below 20\,ms. These measurements describe the laptop benchmark.
\newpage
\input{runtime_table_compact.tex}
\subsection{Optional Timing Table}
This two-row timing table is an alternative to reporting the same values in
the computation paragraph. The eight-path timing chart remains available in
the original final-results folder.
\end{document}
"""
    (OUTPUT/"rss_preview.tex").write_text(preview)
    shutil.copyfile(SOURCE/"IEEEtran.cls", OUTPUT/"IEEEtran.cls")
    for _ in range(2):
        result = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "rss_preview.tex"],
                                cwd=OUTPUT, capture_output=True, text=True, check=True)
    if "Overfull \\hbox" in result.stdout or "Overfull \\vbox" in result.stdout:
        raise RuntimeError("Table preview overflows the official template")
    subprocess.run(["pdftoppm", "-f", "1", "-singlefile", "-scale-to", "1600", "-png",
                    "rss_preview.pdf", "rss_preview"], cwd=OUTPUT, check=True)
    assert hashlib.sha256(source_file.read_bytes()).hexdigest() == source_hash
    (OUTPUT/"verification.json").write_text(json.dumps(dict(source_summary=str(source_file),
        source_sha256=source_hash, source_unchanged=True, trajectories=8, trials_per_controller_task=54,
        included_runs=864, values_copied_without_reaggregation=True, latex_overflow=False,
        reductions_of_task_mean_rmse=reductions), indent=2)+"\n")
    (OUTPUT/"README.txt").write_text(
        "Space-saving display of the existing balanced 54-trial analysis.\n"
        "tracking_table_compact.tex: 8 rows with both controllers' position and heading RMSE.\n"
        "Lower mean RMSE is bold within each task/metric; standard deviations retain regular weight.\n"
        "Use in place of the original tracking_table.tex; both share tab:mc-tracking.\n"
        "All 16 controller/task groups complete 54/54; completion is stated once in the caption.\n"
        "runtime_table_compact.tex: optional 2-row aggregate timing table.\n"
        "rss_preview.pdf/png: actual one-column RSS template layout, using footnotesize table text.\n"
        "Requires \\usepackage{booktabs}. No resizebox, template modifications, or font shrinking.\n"
        "Copy tracking_table_compact.tex into figures/monte_carlo/ in Overleaf, then use:\n"
        "\\input{figures/monte_carlo/tracking_table_compact.tex}\n"
        "All source values and experiment selections remain unchanged.\n")
    print(OUTPUT)
    print("Position reduction range:", min(r["position_percent"] for r in reductions),
          max(r["position_percent"] for r in reductions))


if __name__ == "__main__":
    main()
