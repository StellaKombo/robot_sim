"""Three predeclared tracking checks for the imported 15M-parameter MLP.

Reuse the compact MLP's selected settings and exact three tuning cases. Keep
all outcomes; this is a diagnostic, not a Monte Carlo paper result.
"""
from copy import deepcopy
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import mlp_timing as base
import tune_mlp_mpc as tuning
import mlp_wide_native_adapter as wide

ROOT = base.ROOT
SCRIPT = Path(__file__).resolve()
DEFAULT = ROOT / 'data/data/paper_mlp_width2688_check_v1'
MODEL = ROOT / 'KCF_MPC/results/g1_mlp_walk_onestep_width2688_seed43'
REVISION = 'a535b931260669da851a50a22fdbcddb262aeb07'
PREVIOUS = ROOT / 'paper/evaluation/records/compact_mlp_mc_discontinued'
tuning.SCRIPT = base.SCRIPT = SCRIPT
base.MODEL, base.MLP_REVISION = MODEL, REVISION


def initialize(output):
    base.initialize(output)
    snapshot = output / 'source'
    audit = wide.install(snapshot)
    manifest = base.read_json(output/'manifest.json')
    old = base.read_json(PREVIOUS/'provenance/older_studies/paper_mlp_small_gain_sweep_v1/manifest.json')
    cases = [deepcopy(j['case']) for j in old['jobs'] if j['profile']=='pose_gain_1']
    assert [c['mode'] for c in cases] == ['lissajous','rounded_square','stop_turn_go']
    settings = base.read_json(PREVIOUS/'selected_mpc_settings.json')
    settings.update(results_dir=str(MODEL), prediction_model='mlp')
    settings['jax']['compilation_cache_dir'] = str(output/'jax_cache')
    manifest.update(name=output.name, version=1, base_settings=settings, cases=cases,
        profiles=[dict(name='previous_compact_settings',changes={})],
        jobs=[dict(case=c,profile='previous_compact_settings',stage='screen',
                   run='wide2688_'+c['pair']) for c in cases],
        execution_audit=audit)
    manifest['protocol'].update(trials=3,tasks=3,trials_per_task=1,
        purpose='Small diagnostic check; no sweep and no Monte Carlo result.',
        pairing='Exact three cases from previous compact-MLP gain1 check: same seeds, initial poses, references, speed, duration, robot/policy and scoring windows.',
        mlp_tuning='No retuning: previous compact MLP gains and iCEM3/pop42. Only predictor/checkpoint and generated native dimensions change.',
        execution_engine=audit,
        comparison='Historical compact-MLP tuning results retained as reference, collected in an earlier session. No claim of repeated-trial significance.')
    protected={str(p):base.sha(p) for p in snapshot.rglob('*') if p.is_file() and
               not p.is_symlink() and p.suffix in ('.py','.cu','.cc','.cuh')}
    for name,digest in manifest['protected_hashes'].items():
        if not Path(name).is_relative_to(snapshot): protected[name]=digest
    for p in (SCRIPT, Path(wide.__file__),PREVIOUS/'selected_mpc_settings.json',
              MODEL/'model_selection.json'):
        protected[str(p)]=base.sha(p)
    manifest['protected_hashes']=protected
    base.write_json(output/'manifest.json',manifest)
    base.write_json(output/'selected_mpc_settings.json',settings)
    base.write_json(output/'previous_compact_results.json',base.read_json(PREVIOUS/'provenance/selected_gain_sweep.json'))
    print(json.dumps(dict(directory=str(output),planned_trials=3,model=str(MODEL),
                         native_adaptation=audit),indent=2),flush=True)


def report(output):
    manifest=base.read_json(output/'manifest.json')
    records=[base.read_json(output/'runs'/job['run']/'evaluation_result.json')
             for job in manifest['jobs'] if (output/'runs'/job['run']/'evaluation_result.json').exists()]
    previous=base.read_json(output/'previous_compact_results.json')
    old=next(g for g in previous['groups'] if g['profile']=='pose_gain_1')
    reference={g['mode']:g for g in old['cases']}
    rows=[]
    for r in records:
        prior=reference[r['mode']]
        rows.append(dict(task=r['mode'],outcome=r['outcome'],full_duration=r['full_duration'],
            compact_position_cm=prior['position_rmse_cm'],wide_position_cm=r['position_rmse_cm'],
            compact_heading_degrees=prior['heading_rmse_degrees'],wide_heading_degrees=r['heading_rmse_degrees'],
            compact_worker_ms=prior['worker_mean_ms'],wide_worker_ms=r['solve_ms']['mean'],
            wide_request_p99_ms=r['request_latency_ms']['p99']))
    with (output/'comparison.csv').open('w',newline='') as f:
        if rows:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    requests=[]
    for r in records:
        with np.load(output/'runs'/r['run']/'evaluation_data.npz') as data:
            score=data['scored']
            p=np.linalg.norm(data['measured_pose'][:,:2]-data['reference_pose'][:,:2],axis=1)
            h=np.degrees(np.arctan2(np.sin(data['measured_pose'][:,2]-data['reference_pose'][:,2]),
                                   np.cos(data['measured_pose'][:,2]-data['reference_pose'][:,2])))
            np.testing.assert_allclose(100*np.sqrt(np.mean(p[score]**2)),r['position_rmse_cm'],rtol=1e-12)
            np.testing.assert_allclose(np.sqrt(np.mean(h[score]**2)),r['heading_rmse_degrees'],rtol=1e-12)
            requests.append(data['solve_request_latency_seconds']*1000)
    req=np.concatenate(requests) if requests else np.array([])
    result=dict(state='complete' if len(records)==3 else 'incomplete',completed_trials=len(records),
        planned_trials=3,comparison_scope=manifest['protocol']['comparison'],rows=rows,
        mean_position_rmse_cm=float(np.mean([r['wide_position_cm'] for r in rows])) if rows else None,
        mean_heading_rmse_degrees=float(np.mean([r['wide_heading_degrees'] for r in rows])) if rows else None,
        worker_mean_ms=float(np.mean([r['wide_worker_ms'] for r in rows])) if rows else None,
        pooled_request_p99_ms=float(np.percentile(req,99)) if len(req) else None,
        requests_over20ms=int(np.sum(req>20)),completed_requests=len(req),
        all_full_duration=all(r['full_duration'] for r in records),
        falls=sum(r['outcome']=='fall' for r in records),
        solve_failures=sum(r['solve_failures'] for r in records),
        independent_numerical_audit_passed=True)
    base.write_json(output/'summary.json',result)
    return result


def run(output):
    manifest=base.read_json(output/'manifest.json')
    assert base.read_json(output/'validation.json')['passed']
    base.write_json(output/'runner.json',dict(pid=os.getpid(),started_unix=time.time()))
    for i,job in enumerate(manifest['jobs']):
        base.verify_protected(manifest)
        base.write_json(output/'progress.json',dict(state='running',completed_trials=i,active_pair=job['case']['pair']))
        with (output/'runs'/(job['run']+'.log')).open('a') as f:
            subprocess.run([sys.executable,'-u',str(SCRIPT),'case',str(output),'--index',str(i)],
                           cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
        result=report(output)
        print(json.dumps(result['rows'][-1]),flush=True)
    base.verify_protected(manifest)
    base.write_json(output/'progress.json',dict(state='complete',completed_trials=3,completed_unix=time.time()))
    print(json.dumps(report(output),indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',nargs='?',choices=('init','validate','case','run','report'))
    p.add_argument('directory',nargs='?',type=Path,default=DEFAULT)
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--child',choices=('controller','simulator'))
    p.add_argument('--run-directory',type=Path)
    a=p.parse_args();output=a.directory.resolve()
    if a.child:base.child(a.run_directory.absolute(),a.child)
    elif a.action=='init':initialize(output)
    elif a.action=='validate':base.validate(output)
    elif a.action=='case':tuning.case(output,base.read_json(output/'manifest.json')['jobs'][a.index])
    elif a.action=='run':run(output)
    elif a.action=='report':print(json.dumps(report(output),indent=2))
    else:p.error('Specify an action')


if __name__=='__main__':main()
