"""Read-only independent checks of retained first-replicate diagnostics."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from utils.kcf_reference import PlanarReference
from monte_carlo import run_name, verify_pair, digest, save_json


def audit(directory):
    manifest=json.loads((directory/'manifest.json').read_text())
    rows=[]
    pairs_checked=[]
    for pair in manifest['pairs']:
        if pair['replicate'] != 0:
            continue
        present=[]
        for model in ('kcf','single_integrator'):
            run=ROOT/'data/data'/run_name(manifest,pair,model)
            if not (run/'evaluation_result.json').exists():
                continue
            present.append(model)
            result=json.loads((run/'evaluation_result.json').read_text())
            plan=json.loads((run/'trial_plan.json').read_text())
            reference=PlanarReference(plan['mpc'])
            with np.load(run/'evaluation_data.npz') as compact:
                times=compact['time_s']
                target=reference.reference(times)[0]
                np.testing.assert_array_equal(target,compact['reference_pose'])
                difference=compact['measured_pose']-target
                pos=np.linalg.norm(difference[:,:2],axis=1)
                heading=np.degrees(np.angle(np.exp(1j*difference[:,2])))
                np.testing.assert_allclose(pos,compact['position_error_m'],rtol=0,atol=1e-14)
                np.testing.assert_allclose(heading,compact['heading_error_degrees'],rtol=0,atol=1e-12)
                scored=compact['scored']
                if np.any(scored):
                    np.testing.assert_allclose(np.sqrt(np.mean(pos[scored]**2))*100,result['position_rmse_cm'],rtol=0,atol=1e-12)
                    np.testing.assert_allclose(np.sqrt(np.mean(heading[scored]**2)),result['heading_rmse_degrees'],rtol=0,atol=1e-12)
                else:
                    assert result['position_rmse_cm'] is None
                    assert result['heading_rmse_degrees'] is None
                with np.load(next((run/'mpc_traces').glob('*.npz'))) as trace:
                    horizon_times=trace['plan_start_time'][:,None]+.02*np.arange(1,plan['mpc']['horizon']+1)
                    horizon_reference=reference.track(*reference.reference(horizon_times))
                    horizon_error=float(np.max(np.abs(horizon_reference-trace['reference'])))
                    if horizon_error > 1e-10:
                        raise RuntimeError(f'Commanded-reference mismatch: {run}: {horizon_error}')
                    completed=trace['completed']
                    np.testing.assert_array_equal(trace['compute_seconds'][completed],compact['solve_compute_seconds'])
                    np.testing.assert_array_equal(trace['success'][completed],compact['solve_success'])
                    np.testing.assert_array_equal(trace['request_latency_seconds'][completed],compact['solve_request_latency_seconds'])
                worker=compact['solve_compute_seconds']*1000
                np.testing.assert_allclose(worker.mean(),result['solve_ms']['mean'],atol=1e-12)
            if digest(run/'evaluation_data.npz') != result['compact_sha256']:
                raise RuntimeError(f'Compact-data hash mismatch: {run}')
            rows.append(dict(run=run.name,reference_horizon_max_abs_error=horizon_error,
                compact_values_match_raw_trace=True,tracking_metrics_recomputed=True,
                observed_physics_realtime_ratio=result['observed_seconds']/result['physics_wall_seconds']))
        if len(present)==2:
            verify_pair(manifest,pair)
            pairs_checked.append(pair['pair'])
    report=dict(state='passed_available_first_replicate_diagnostics',
        audited_runs=rows,exact_initial_state_and_reference_pairs=pairs_checked,
        audit_source_sha256=digest(Path(__file__)))
    save_json(directory/'audit.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.directory),indent=2))
