"""Accuracy-first tuning of the frozen width2688 MLP on declared simulation cases."""
from copy import deepcopy
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import mlp_timing as base
import tune_mlp_mpc as common

ROOT = base.ROOT
SCRIPT = Path(__file__).resolve()
DEFAULT = ROOT / 'data/data/paper_mlp_width2688_tuning_v1'
SOURCE = ROOT / 'data/data/paper_mlp_width2688_latency_check_v1'
MODEL = ROOT / 'KCF_MPC/results/g1_mlp_walk_onestep_width2688_seed43'
base.SCRIPT = common.SCRIPT = SCRIPT
base.MODEL = MODEL


def initialize(output):
    output.mkdir(exist_ok=False)
    (output/'runs').mkdir()
    shutil.copytree(SOURCE/'source',output/'source',symlinks=True)
    (output/'source/data/data').unlink()
    (output/'source/data/data').symlink_to(output/'runs',target_is_directory=True)
    original=base.read_json(SOURCE/'manifest.json')
    settings=deepcopy(original['base_settings'])
    settings['live_handover'].update(initial_steps=6,maximum_steps=8)
    settings['jax']['compilation_cache_dir']=str(output/'jax_cache')
    compact=dict(population=20,iterations=1,elites=5)
    pose=deepcopy(settings['state_weights']);pose[:4]=[10*v for v in pose[:4]]
    terminal=deepcopy(settings['terminal_state_weights']);terminal[:4]=[10*v for v in terminal[:4]]
    velocity=deepcopy(settings['state_weights']);velocity[4:7]=[2000.,2000.,500.]
    velocity_terminal=deepcopy(settings['terminal_state_weights']);velocity_terminal[4:7]=[3000.,3000.,750.]
    profiles=[
        dict(name='frequent_feedback',changes={'icem':compact}),
        dict(name='strong_pose',changes={'icem':compact,'state_weights':pose,'terminal_state_weights':terminal}),
        dict(name='strong_velocity',changes={'icem':compact,'state_weights':velocity,'terminal_state_weights':velocity_terminal}),
        dict(name='balanced_aggressive',changes={'icem':dict(compact,warm_std=.2),
            'state_weights':[1000.,1000.,500.,500.,500.,500.,100.,100.,100.,20.],
            'terminal_state_weights':[3000.,3000.,1500.,1500.,1000.,1000.,200.,300.,300.,60.],
            'command_change_weights':[1.,1.,1.]})]
    first=deepcopy(original['cases'][0])
    jobs=[dict(case=deepcopy(first),profile=p['name'],stage='screen',
               run='wide_tune_'+p['name']+'_'+first['pair'],retain_full_diagnostics=i==0)
          for i,p in enumerate(profiles)]
    # Permit observer-only full-diagnostics retention without changing simulation.
    observer=output/'source/paper/evaluation/monte_carlo.py'
    text=observer.read_text()
    before="full_diagnostics_retained=pair['replicate'] == 0 or not full_duration)"
    assert text.count(before)==1
    observer.write_text(text.replace(before,"full_diagnostics_retained=bool(manifest.get('retain_full_diagnostics')) or pair['replicate'] == 0 or not full_duration)"))
    protected={str(p):base.sha(p) for p in (output/'source').rglob('*') if p.is_file()
               and not p.is_symlink() and p.suffix in ('.py','.cu','.cc','.cuh')}
    for name,digest in original['protected_hashes'].items():
        if not Path(name).is_relative_to(SOURCE/'source'):
            protected[name]=digest
    for p in (SCRIPT,Path(common.__file__),Path(base.__file__)):
        protected[str(p)]=base.sha(p)
    manifest=dict(name=output.name,version=1,base_settings=settings,profiles=profiles,
        cases=deepcopy(original['cases']),jobs=jobs,protected_hashes=protected,
        predictor_validation=base.read_json(SOURCE/'validation.json'),
        protocol=dict(purpose='Accuracy-first tuning, not final Monte Carlo results.',
            fixed='Checkpoint, physical robot/policy, normalization, command bounds, dt20ms, FP32, native candidate batching and original score definitions.',
            varied='Declared optimizer budget, physical tracking weights and command regularization; operational handover must fit measured runtime.',
            selection='Full-duration, zero-fall, zero-solve-failure candidates; prioritize worst normalized position error across references, then mean position and heading. Report runtime; never select for being slower.',
            target='SI-like walking tracking; previously accepted stop-turn-go6.58cm against historical SI4.76cm remains an acceptable practical target. Compare all eight references before declaring success.',
            observer_change='Only full-diagnostics retention flag; no numerical execution source changed from the validated predictor.',
            historical_diagnostics=str(SOURCE)))
    base.write_json(output/'manifest.json',manifest)
    shutil.copy2(SOURCE/'validation.json',output/'validation.json')
    shutil.copy2(SOURCE/'environment.json',output/'environment.json')
    base.write_json(output/'progress.json',dict(state='prepared',completed_runs=0,planned_runs=len(jobs)))
    print(json.dumps(dict(output=str(output),profiles=[p['name'] for p in profiles],jobs=len(jobs))),flush=True)


def case(output,index):
    trial,mc=base.activate(output)
    manifest=base.read_json(output/'manifest.json');base.verify_protected(manifest)
    job=manifest['jobs'][index];pair=job['case']
    profile=next(p for p in manifest['profiles'] if p['name']==job['profile'])
    settings=mc.scaled_settings(common.apply_profile(manifest['base_settings'],profile),pair['mode'],pair['speed_scale'])
    directory=output/'runs'/job['run']
    if (directory/'evaluation_result.json').exists():return
    if directory.exists():raise RuntimeError(f'Preserving incomplete attempt:{directory}')
    def selected_settings(*,horizon=None,prediction_model=None):
        value=deepcopy(settings)
        if horizon is not None:value['horizon']=horizon
        return value
    options=dict(duration=pair['duration_seconds'])
    if pair['mode']=='fixed':
        options=dict(experiment=dict(maximum_duration_seconds=pair['duration_seconds'],holding_seconds=5.,recovery_timeout_seconds=pair['duration_seconds']))
    with patch.object(trial,'get_default_mpc_config',selected_settings):
        trial.parent(job['run'],initial_xy=pair['initial_pose'][:2],initial_yaw=pair['initial_pose'][2],
            reference_mode=pair['mode'],seed=pair['seed'],headless=True,synchronous=False,**options)
    actual=base.read_json(directory/'trial_plan.json')['mpc']
    for key in ('horizon','prediction_sample_period','input_lower_bounds','input_upper_bounds','dtype',
                'backend','solver','num_threads','cpu_affinity','live_command_deadline','live_handover',
                'standing_hold','icem','state_weights','terminal_state_weights','input_weight','command_change_weights'):
        assert actual[key]==settings[key],key
    for previous in manifest['jobs']:
        ref=output/'runs'/previous['run']
        if previous['case']['pair']!=pair['pair'] or ref==directory or not(ref/'evaluation_result.json').exists():continue
        with np.load(ref/'initial_state.npz') as a,np.load(directory/'initial_state.npz') as b:
            for key in a.files:np.testing.assert_array_equal(a[key],b[key])
    mc.run_name=lambda *args:job['run']
    record=mc.compact_result(dict(manifest,retain_full_diagnostics=job.get('retain_full_diagnostics',False)),pair,'mlp')
    record.update(profile=profile['name'],stage=job['stage'],declared_settings_verified=True)
    base.write_json(directory/'evaluation_result.json',record)
    mc.compress_logs(directory,pair['replicate'])


def report(output):
    manifest=base.read_json(output/'manifest.json')
    records=[base.read_json(output/'runs'/j['run']/'evaluation_result.json')
             for j in manifest['jobs'] if(output/'runs'/j['run']/'evaluation_result.json').exists()]
    rows=[]
    for r in records:
        with np.load(output/'runs'/r['run']/'evaluation_data.npz') as d:
            accepted=int(d['solve_plan_accepted'].sum())
        rows.append(dict(profile=r['profile'],stage=r['stage'],task=r['mode'],pair=r['pair'],
            position_rmse_cm=r['position_rmse_cm'],heading_rmse_degrees=r['heading_rmse_degrees'],
            worker_mean_ms=r['solve_ms']['mean'],request_p99_ms=r['request_latency_ms']['p99'],
            accepted_plans=accepted,completed_requests=r['solve_ms']['n'],full_duration=r['full_duration'],
            outcome=r['outcome'],solve_failures=r['solve_failures']))
    if rows:
        with(output/'results.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=dict(state='complete' if len(records)==len(manifest['jobs']) else 'incomplete',
                completed_runs=len(records),planned_runs=len(manifest['jobs']),rows=rows)
    base.write_json(output/'summary.json',result)
    return result


def run(output,limit=None):
    lock=(output/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=base.read_json(output/'manifest.json')
    assert manifest['predictor_validation']['passed']
    base.write_json(output/'runner.json',dict(pid=os.getpid(),started_unix=time.time()))
    launched=0
    for i,job in enumerate(manifest['jobs']):
        if not(output/'runs'/job['run']/'evaluation_result.json').exists():
            if limit is not None and launched>=limit:break
            assert shutil.disk_usage(ROOT).free>650_000_000
            base.verify_protected(manifest)
            base.write_json(output/'progress.json',dict(state='running',completed_runs=i,
                planned_runs=len(manifest['jobs']),profile=job['profile'],active_pair=job['case']['pair']))
            with(output/'runs'/(job['run']+'.log')).open('a') as stream:
                subprocess.run([sys.executable,'-u',str(SCRIPT),'case',str(output),'--index',str(i)],
                    cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
            launched+=1
        result=report(output);print(json.dumps(result['rows'][-1]),flush=True)
        if(output/'STOP_AFTER_CURRENT_TRIAL').exists():break
    result=report(output)
    base.write_json(output/'progress.json',dict(state=result['state'],completed_runs=result['completed_runs'],planned_runs=len(manifest['jobs'])))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',nargs='?',choices=('init','case','run','report'))
    parser.add_argument('directory',nargs='?',type=Path,default=DEFAULT)
    parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--child',choices=('controller','simulator'))
    parser.add_argument('--run-directory',type=Path)
    a=parser.parse_args();output=a.directory.resolve()
    if a.child:base.child(a.run_directory.absolute(),a.child)
    elif a.action=='init':initialize(output)
    elif a.action=='case':case(output,a.index)
    elif a.action=='run':run(output,a.limit)
    elif a.action=='report':print(json.dumps(report(output),indent=2))
    else:parser.error('Specify an action')


if __name__=='__main__':main()
