"""Report the predeclared model-size pilot without modifying its inputs."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "data/data/paper_mlp_size_corrected_pilot_v1"
LABELS = {"lissajous":"Figure-eight", "slalom":"Slalom", "stop_turn_go":"Stop--turn--go"}


def main(output):
    plan = json.loads((output / "manifest.json").read_text())
    groups = defaultdict(list)
    by_pair = defaultdict(dict)
    request_times = defaultdict(list)
    audits = []
    for job in plan["jobs"]:
        variant = job["variant"]
        sub = output / variant
        manifest = json.loads((sub / "manifest.json").read_text())
        pair = manifest["pairs"][job["case_index"]]
        directory = sub / "runs" / pair["run"]
        record = json.loads((directory / "evaluation_result.json").read_text())
        assert record["initial_state_matches_original"]
        assert record["controller_settings_match_frozen_profile"]
        groups[(pair["mode"],variant)].append(record)
        by_pair[pair["pair"]][variant] = record
        with np.load(directory / "evaluation_data.npz") as a:
            request_times[variant].append(a["solve_request_latency_seconds"]*1000)
    for pair, records in by_pair.items():
        assert set(records)=={"small","wide"}
        paths = {v:output/v/"runs"/r["run"] for v,r in records.items()}
        with np.load(paths["small"] / "initial_state.npz") as a, np.load(paths["wide"] / "initial_state.npz") as b:
            assert set(a.files)==set(b.files)
            for key in a.files:
                np.testing.assert_array_equal(a[key],b[key])
        plans = [json.loads((paths[v]/"trial_plan.json").read_text())["mpc"] for v in ("small","wide")]
        for p in plans:
            p.pop("results_dir")
            p.pop("live_trace",None)
            p["jax"].pop("compilation_cache_dir")
        assert plans[0]==plans[1],pair
        audits.append(dict(pair=pair,physical_initial_state_identical=True,mpc_settings_identical=True))
    aggregates = {}
    for variant in ("small","wide"):
        records = [r[variant] for r in by_pair.values()]
        def mean_sd(key):
            a=np.array([r[key] for r in records]);return dict(mean=float(a.mean()),sample_sd=float(a.std(ddof=1)))
        requests=np.concatenate(request_times[variant])
        worker=np.array([r["solve_ms"]["mean"] for r in records])
        aggregates[variant]=dict(cases=len(records),position_rmse_cm=mean_sd("position_rmse_cm"),
            heading_rmse_degrees=mean_sd("heading_rmse_degrees"),
            worker_ms=dict(mean=float(worker.mean()),sample_sd=float(worker.std(ddof=1))),
            request_p99_ms=float(np.percentile(requests,99)),
            requests_over20ms=int((requests>20).sum()),completed_requests=len(requests),
            full_duration=sum(r["full_duration"] for r in records),
            falls=sum(r["outcome"]=="fall" for r in records),
            solve_failures=sum(r["solve_failures"] for r in records))
    paired = [dict(pair=pair,small_position_cm=r["small"]["position_rmse_cm"],
                   wide_position_cm=r["wide"]["position_rmse_cm"],
                   wide_minus_small_position_cm=r["wide"]["position_rmse_cm"]-r["small"]["position_rmse_cm"],
                   small_heading_deg=r["small"]["heading_rmse_degrees"],
                   wide_heading_deg=r["wide"]["heading_rmse_degrees"])
              for pair,r in by_pair.items()]
    result = dict(scope="Six exploratory matched pairs; two initial states per trajectory. No tuning on these cases.",
                  execution="Asynchronous real-time MPC; changing model speed changes feedback/replanning frequency.",
                  limitation="Comparison of two selected trained checkpoints under a shared MPC configuration; not a controlled retraining study or a proof that one architecture size is necessary.",
                  aggregates=aggregates,paired=paired,pairing_audits=audits,
                  wide_lower_position_cases=sum(r["wide_minus_small_position_cm"]<0 for r in paired),
                  small_lower_position_cases=sum(r["wide_minus_small_position_cm"]>0 for r in paired))
    (output/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    lines=["MLP SIZE PILOT: SIX MATCHED PAIRS",result["scope"],result["execution"],result["limitation"],""]
    for name,a in aggregates.items():
        lines.append(f"{name}: position {a['position_rmse_cm']['mean']:.4f} cm; heading {a['heading_rmse_degrees']['mean']:.4f} degrees; worker {a['worker_ms']['mean']:.4f} ms; request p99 {a['request_p99_ms']:.4f} ms; requests >20ms {a['requests_over20ms']}/{a['completed_requests']}; full-duration {a['full_duration']}/6; falls {a['falls']}")
    lines += ["",f"Wide lower position RMSE in {result['wide_lower_position_cases']}/6 pairs.",
              f"Small lower position RMSE in {result['small_lower_position_cases']}/6 pairs."]
    tex=[r"% Requires \usepackage{booktabs}.",r"\begin{table}[!t]",r"\centering\footnotesize",
         r"\setlength{\tabcolsep}{3pt}",
         r"\caption{Exploratory MLP-size comparison: two matched cases per trajectory, with identical MPC settings and physics-informed correction. Entries are means over the two cases.}",
         r"\label{tab:mlp-size-pilot}",
         r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}\toprule",
         r"& \multicolumn{2}{c}{Position RMSE (cm)} & \multicolumn{2}{c}{Worker (ms)}\\",
         r"Task & 0.636M & 15.04M & 0.636M & 15.04M\\\midrule"]
    for mode in LABELS:
        s,w=groups[(mode,"small")],groups[(mode,"wide")]
        values=[np.mean([r['position_rmse_cm'] for r in s]),np.mean([r['position_rmse_cm'] for r in w]),
                np.mean([r['solve_ms']['mean'] for r in s]),np.mean([r['solve_ms']['mean'] for r in w])]
        tex.append(LABELS[mode]+" & "+" & ".join(f"{v:.2f}" for v in values)+r" \\")
        lines.append(LABELS[mode]+": "+"; ".join(f"{v:.4f}" for v in values))
    tex += [r"\bottomrule\end{tabular*}",r"\end{table}"]
    (output/"pilot_table.tex").write_text("\n".join(tex)+"\n")
    (output/"REPORT.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",nargs="?",type=Path,default=DEFAULT)
    main(parser.parse_args().directory.resolve())
