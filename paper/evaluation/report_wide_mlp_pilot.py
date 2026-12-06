"""Independently recompute wide-MLP pilot metrics and preserve their scope."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / 'data/data/paper_mlp_width2688_block1024_v1'
HISTORICAL = ROOT / 'data/data/paper_mc_tracking_full_v2/stage1/balanced_54/final/trial_metrics.csv'


def report(directory, stage='all_reference_pilot', prefix='pilot'):
    manifest = json.loads((directory / 'manifest.json').read_text())
    jobs = [j for j in manifest['jobs'] if j['stage'] == stage]
    if not jobs:
        raise ValueError(f'No declared jobs for stage {stage}')
    with HISTORICAL.open() as stream:
        previous = list(csv.DictReader(stream))
    rows, requests, worker_means = [], [], []
    for job in jobs:
        run = directory / 'runs' / job['run']
        if not (run / 'evaluation_result.json').exists():
            continue
        result = json.loads((run / 'evaluation_result.json').read_text())
        with np.load(run / 'evaluation_data.npz') as d:
            score = d['scored']
            position = np.linalg.norm(d['measured_pose'][:, :2] - d['reference_pose'][:, :2], axis=1)
            difference = d['measured_pose'][:, 2] - d['reference_pose'][:, 2]
            heading = np.degrees(np.arctan2(np.sin(difference), np.cos(difference)))
            xy = float(100 * np.sqrt(np.mean(position[score] ** 2)))
            yaw = float(np.sqrt(np.mean(heading[score] ** 2)))
            worker = d['solve_compute_seconds'] * 1000
            request = d['solve_request_latency_seconds'] * 1000
            accepted = d['solve_plan_accepted']
            np.testing.assert_allclose(xy, result['position_rmse_cm'], rtol=1e-12)
            np.testing.assert_allclose(yaw, result['heading_rmse_degrees'], rtol=1e-12)
            np.testing.assert_allclose(worker.mean(), result['solve_ms']['mean'], rtol=1e-12)
            row = dict(task=job['case']['mode'], pair=job['case']['pair'], profile=job['profile'],
                       outcome=result['outcome'], full_duration=result['full_duration'],
                       position_rmse_cm=xy, heading_rmse_degrees=yaw,
                       worker_mean_ms=float(worker.mean()), request_p99_ms=float(np.percentile(request, 99)),
                       requests_over20ms=int(np.sum(request > 20)), completed_requests=len(request),
                       accepted_plans=int(accepted.sum()), solve_failures=result['solve_failures'])
            for model, label in [('kcf', 'KCF'), ('single_integrator', 'SI')]:
                old = [r for r in previous if r['mode'] == row['task'] and r['prediction_model'] == model]
                assert len(old) == 54
                row[label + '_historical_position_mean_cm'] = float(np.mean([float(r['position_rmse_cm']) for r in old]))
                row[label + '_historical_heading_mean_degrees'] = float(np.mean([float(r['heading_rmse_degrees']) for r in old]))
            rows.append(row)
            requests.append(request.copy())
            worker_means.append(float(worker.mean()))
    all_requests = np.concatenate(requests) if requests else np.array([])
    result = dict(state='complete' if len(rows) == len(jobs) else 'incomplete', stage=stage,
                  completed_runs=len(rows), planned_runs=len(jobs), rows=rows,
                  scope='One fresh case per reference for the frozen candidate; not54-trial Monte Carlo results. Historical KCF/SI columns are54-trial means from different cases, not matched comparisons.',
                  tracking='Same-time XY RMSE and absolute-wrapped-heading RMSE, after the original startup interval through full episode end. No alignment or smoothing.',
                  timing='Completed worker wall time includes latency compensation, full optimization and GPU-to-host output. Request latency includes queuing. Compilation and warmup excluded.',
                  worker_mean_of_trial_means_ms=float(np.mean(worker_means)) if worker_means else None,
                  worker_sd_of_trial_means_ms=float(np.std(worker_means, ddof=1)) if len(worker_means) > 1 else None,
                  pooled_request_p99_ms=float(np.percentile(all_requests, 99)) if len(all_requests) else None,
                  requests_over20ms=int(np.sum(all_requests > 20)), completed_requests=len(all_requests),
                  independent_metric_recomputation_passed=True,
                  baseline_trial_csv_sha256=hashlib.sha256(HISTORICAL.read_bytes()).hexdigest(),
                  report_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (directory / (prefix + '_report.json')).write_text(json.dumps(result, indent=2) + '\n')
    if rows:
        with (directory / (prefix + '_comparison.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, default=DEFAULT)
    parser.add_argument('--stage', default='all_reference_pilot')
    parser.add_argument('--prefix', default='pilot')
    args = parser.parse_args()
    if not args.prefix.replace('_', '').isalnum():
        parser.error('Prefix must contain only letters, numbers or underscores')
    report(args.directory.resolve(), args.stage, args.prefix)
