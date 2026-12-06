"""Queue eight matched small-search trials after the current MC releases its GPU.

The waiter uses only the standard library. Numerical imports, source copying,
validation, and simulations happen only after the 432-trial run has completed
and its runner has exited. No current MC files, settings or processes change.
"""
from __future__ import annotations

import argparse
import csv
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()
MC = ROOT / "data/data/paper_mlp_mc_tuned_v1"
OUTPUT = ROOT / "data/data/paper_mlp_small_search_check_v1"
QUEUE = ROOT / "data/data/paper_mlp_small_search_check_queue_v1"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def process_alive(pid):
    try:
        # State follows the parenthesized command name, which may contain spaces.
        state = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return state not in {"Z", "X"}
    except FileNotFoundError:
        return False


def mc_finished(directory):
    progress = read(directory / "progress.json")
    complete = (progress.get("state") == "complete"
                and progress.get("completed_runs") == 432
                and progress.get("planned_runs") == 432)
    if not complete:
        return False
    runner = directory / "runner.json"
    return runner.exists() and not process_alive(read(runner)["pid"])


def initialize():
    # Imported only after the running MC has exited.
    import mlp_monte_carlo as study
    import mlp_timing as base
    study.initialize(OUTPUT)
    manifest = base.read_json(OUTPUT / "manifest.json")
    large = base.read_json(MC / "manifest.json")
    assert manifest["base_settings"]["state_weights"] == large["base_settings"]["state_weights"]
    assert manifest["base_settings"]["terminal_state_weights"] == large["base_settings"]["terminal_state_weights"]
    pairs = [deepcopy(p) for p in large["pairs"] if p["replicate"] == 0]
    assert len(pairs) == 8 and len({p["mode"] for p in pairs}) == 8
    for pair in pairs:
        pair["run"] = f"mlp_small_search_v1_{pair['mode']}_000"
    settings = manifest["base_settings"]
    settings["icem"].update(iterations=3, population=42, elites=10, decay=6.)
    manifest["pairs"] = pairs
    manifest["protocol"].update(trials=8, trials_per_task=1,
        comparison="Matched screening of search configurations with the current tuned gains fixed. One case per task; not 54-trial task averages.",
        mlp_tuning="Current tuned pose costs unchanged. Only iCEM iterations/population/elites/decay change to3/42/10/6; warm_std0.1 and all other parameters unchanged.",
        stop_rule="Run all eight cases, preserving accuracy and latency outcomes; no speed-dependent stopping.",
        larger_comparison=str(MC),
        scheduling="Starts after the 432-trial MC completes, its runner exits and the GPU has no compute processes.")
    manifest["protected_hashes"][str(SCRIPT)] = base.sha(SCRIPT)
    base.write_json(OUTPUT / "manifest.json", manifest)
    base.write_json(OUTPUT / "selected_mpc_settings.json", settings)
    base.write_json(OUTPUT / "progress.json", dict(state="prepared", completed_runs=0, planned_runs=8))
    (OUTPUT / "README.txt").write_text(
        "Eight-case small-search screen, queued after the larger MC.\n"
        "Current tuned costs fixed; sampler changes to3 iterations/pop42/elites10/decay6.\n"
        "Original replicate0 cases match the larger MC exactly.\n"
        "One case per task; not a full Monte Carlo or comparison of the earlier small-gain profile.\n")


def report(records):
    import numpy as np
    large_manifest = read(MC / "manifest.json")
    large_runs = {p["pair"]: p["run"] for p in large_manifest["pairs"]}
    rows = []
    requests = []
    for record in records:
        large = read(MC / "runs" / large_runs[record["pair"]] / "evaluation_result.json")
        with np.load(OUTPUT / "runs" / record["run"] / "evaluation_data.npz") as data:
            latency = data["solve_request_latency_seconds"] * 1000
            requests.append(latency.copy())
        small_position, big_position = record["position_rmse_cm"], large["position_rmse_cm"]
        small_heading, big_heading = record["heading_rmse_degrees"], large["heading_rmse_degrees"]
        rows.append(dict(pair=record["pair"], mode=record["mode"],
            small_outcome=record["outcome"], large_outcome=large["outcome"],
            small_full_duration=record["full_duration"], large_full_duration=large["full_duration"],
            small_position_rmse_cm=small_position, large_position_rmse_cm=big_position,
            small_heading_rmse_degrees=small_heading, large_heading_rmse_degrees=big_heading,
            small_worker_mean_ms=record["solve_ms"]["mean"], large_worker_mean_ms=large["solve_ms"]["mean"],
            small_request_p99_ms=record["request_latency_ms"]["p99"],
            small_requests_over20ms=int((latency > 20).sum()),
            small_completed_requests=len(latency),
            small_lower_position_rmse=(small_position < big_position if small_position is not None and big_position is not None else None),
            small_lower_heading_rmse=(small_heading < big_heading if small_heading is not None and big_heading is not None else None)))
    if not rows:
        return
    with (OUTPUT / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pooled = np.concatenate(requests)
    write(OUTPUT / "comparison.json", dict(state="complete" if len(records) == 8 else "incomplete",
        completed_trials=len(records), planned_trials=8,
        scope="One matched case per task; gains fixed to the current larger-search controller. No claim about 54-trial averages.",
        mean_of_trial_worker_means_ms=float(np.mean([r["solve_ms"]["mean"] for r in records])),
        pooled_request_p99_ms=float(np.percentile(pooled, 99)),
        requests_over20ms=int((pooled > 20).sum()), completed_requests=len(pooled), cases=rows))


def execute():
    import mlp_monte_carlo as study
    import mlp_timing as base
    if not OUTPUT.exists():
        initialize()
    manifest = base.read_json(OUTPUT / "manifest.json")
    base.verify_protected(manifest)
    if not (OUTPUT / "validation.json").exists():
        # Exit the validation process before timing any case, releasing its
        # CUDA context and memory, just as in the original MC protocol.
        subprocess.run([sys.executable, "-u", str(SCRIPT), "validate"], cwd=ROOT, check=True)
    assert base.read_json(OUTPUT / "validation.json")["passed"]
    records = []
    for index, pair in enumerate(manifest["pairs"]):
        result = OUTPUT / "runs" / pair["run"] / "evaluation_result.json"
        if not result.exists():
            base.verify_protected(manifest)
            with (OUTPUT / "runs" / (pair["run"] + ".log")).open("a") as stream:
                subprocess.run([sys.executable, "-u", str(SCRIPT), "case", "--index", str(index)],
                    cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
        records.append(base.read_json(result))
        report(records)
        write(OUTPUT / "progress.json", dict(state="complete" if len(records) == 8 else "running",
            completed_runs=len(records), planned_runs=8, last_pair=pair["pair"], updated_unix=time.time()))


def wait_and_run():
    write(QUEUE / "queue.json", dict(state="waiting_for_mc_completion", pid=os.getpid(),
        prerequisite=str(MC / "progress.json"), output=str(OUTPUT), planned_trials=8,
        gains="Current tuned gains fixed", search="iterations3/population42/elites10/decay6",
        launched_simulations=0))
    while not mc_finished(MC):
        time.sleep(30)
    # No numerical libraries imported until the MC runner is gone.
    while True:
        raw = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
        if not any(line.strip().isdigit() for line in raw.splitlines()):
            break
        time.sleep(30)
    write(QUEUE / "queue.json", dict(state="running_small_search_check", pid=os.getpid(),
        output=str(OUTPUT), planned_trials=8, current_mc_completed=True, mc_runner_exited=True))
    try:
        execute()
    except Exception as error:
        write(QUEUE / "queue.json", dict(state="error", error=repr(error), output=str(OUTPUT)))
        raise
    write(QUEUE / "queue.json", dict(state="complete", completed_trials=8, output=str(OUTPUT)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("start", "wait", "case", "validate"))
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--child", choices=("controller", "simulator"))
    parser.add_argument("--run-directory", type=Path)
    args = parser.parse_args()
    if args.child or args.action == "case":
        import mlp_monte_carlo as study
        import mlp_timing as base
        base.SCRIPT = SCRIPT
        if args.child:
            base.child(args.run_directory.absolute(), args.child)
        else:
            study.case(OUTPUT, args.index)
    elif args.action == "validate":
        import mlp_timing as base
        base.SCRIPT = SCRIPT
        base.validate(OUTPUT)
        validation = base.read_json(OUTPUT / "validation.json")
        validation.update(configuration="3 iterations, population42, elites10, decay6; current tuned gains",
            frozen_settings_sha256=base.sha(OUTPUT / "selected_mpc_settings.json"))
        base.write_json(OUTPUT / "validation.json", validation)
    elif args.action == "start":
        if QUEUE.exists():
            previous = read(QUEUE / "queue.json")
            assert previous["state"] == "waiting_for_mc_completion"
            assert not process_alive(previous["pid"]), "Waiting process is already active"
        else:
            QUEUE.mkdir(parents=True, exist_ok=False)
        with (QUEUE / "queue.log").open("a") as stream:
            process = subprocess.Popen([sys.executable, "-u", str(SCRIPT), "wait"], cwd=ROOT,
                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        print(dict(queued_pid=process.pid, queue=str(QUEUE)))
    elif args.action == "wait":
        wait_and_run()
    else:
        parser.error("Specify start, wait or case")


if __name__ == "__main__":
    main()
