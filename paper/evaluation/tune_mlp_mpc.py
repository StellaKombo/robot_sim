"""Controller-only MLP tuning, separate from the historical Monte Carlo study.

Keep the trained network, native32 predictor, robot/policy, sampling time,
20-step horizon, command bounds/rate limits, asynchronous scheduler, precision,
and timing boundaries fixed. Predeclare candidate MPC profiles and new seeds.
Report all outcomes, accuracy and timing; do not select for slower execution.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import mlp_timing as base

ROOT = base.ROOT
SCRIPT = Path(__file__).resolve()
SOURCE = ROOT / "data/data/paper_mlp_timing_matched_v2"
DEFAULT = ROOT / "data/data/paper_mlp_tuning_v1"
base.SCRIPT = SCRIPT


def candidate_profiles(settings):
    si = settings['single_integrator_gains']
    pose_q = list(settings['state_weights'][:4]) + [0.] * 6
    pose_t = list(settings['terminal_state_weights'][:4]) + [0.] * 6
    return [
        dict(name='inherited_kcf', changes={}),
        dict(name='wide_search', changes={'icem': {'warm_std': .1}}),
        dict(name='iterations5', changes={'icem': {'iterations': 5}}),
        dict(name='iterations5_wide', changes={'icem': {'iterations': 5, 'warm_std': .1}}),
        dict(name='population84_wide', changes={'icem': {'population': 84, 'decay': 2., 'warm_std': .1}}),
        dict(name='si_costs_wide', changes={'icem': {'warm_std': .1},
             'state_weights': si['state_weights'], 'terminal_state_weights': si['terminal_state_weights']}),
        dict(name='smoother_wide', changes={'icem': {'warm_std': .1},
             'command_change_weights': [50., 50., 30.]}),
        dict(name='pose_cost_wide', changes={'icem': {'warm_std': .1},
             'state_weights': pose_q, 'terminal_state_weights': pose_t}),
    ]


def apply_profile(settings, profile):
    settings = deepcopy(settings)
    for key, value in profile['changes'].items():
        if isinstance(value, dict): settings[key].update(value)
        else: settings[key] = deepcopy(value)
    return settings


def initialize(output):
    output.mkdir(parents=True, exist_ok=False)
    original = base.read_json(SOURCE / 'manifest.json')
    snapshot = output / 'source'
    shutil.copytree(SOURCE / 'source', snapshot, symlinks=True)
    (snapshot / 'data/data').unlink()
    (output / 'runs').mkdir()
    (snapshot / 'data/data').symlink_to(output / 'runs', target_is_directory=True)
    settings = deepcopy(original['base_settings'])
    settings['jax']['compilation_cache_dir'] = str(output / 'jax_cache')
    profiles = candidate_profiles(settings)
    protected = {str(p): base.sha(p) for p in snapshot.rglob('*')
        if p.is_file() and not p.is_symlink() and p.suffix in ('.py', '.cu', '.cc', '.cuh')}
    for p, digest in original['protected_hashes'].items():
        if Path(p).is_relative_to(SOURCE) or Path(p).is_relative_to(ROOT / 'paper/evaluation'): continue
        assert base.sha(p) == digest
        protected[p] = digest
    for p in (SCRIPT, SCRIPT.with_name('mlp_timing.py')):
        protected[str(p)] = base.sha(p)
    manifest = dict(version=1, name=output.name, base_settings=settings,
        profiles=profiles, protected_hashes=protected,
        predictor_validation=base.read_json(SOURCE / 'validation.json'),
        protocol=dict(purpose='Controller tuning only; these are not paper Monte Carlo results.',
            fixed='Frozen MLP checkpoint/architecture and native32 execution, robot/policy, 20-step horizon and dt=.02, bounds/rate limits, scheduler and timing.',
            varied='Declared iCEM search settings, cost weights; no network retraining or added physics correction.',
            sampling='New random initial XY +/-5cm, yaw +/-5degrees and speed +/-10%; no original 54-trial case is used for tuning.',
            stage1='Eight predefined profiles on new fixed-pose, rounded-square and stop-turn-go cases. Full durations.',
            stage2='Best feasible profile and inherited profile on two new replicates of fixed, rounded-square, stop-turn-go and figure-eight; no selection on this held-out set.',
            selection='First exclude falls, failures and profiles whose maximum per-case request p99 exceeds 20ms. Among remaining profiles with mean heading RMSE <= 110% of inherited, choose lowest mean position RMSE across all stage1 tasks. If none improves both metrics, record that no acceptable tuning improvement was found.',
            timing='Identical completed worker wall time and request-latency definitions to historical KCF/SI. Warmup and compilation excluded.',
            stop_rule='Prior faster-MLP timing diagnostic remains stopped. This new explicitly requested accuracy-tuning study does not stop or select on whether MLP is slower/faster than KCF.',
            retention='All compact results and per-request times retained. Verified redundant high-dimensional logs removed after each successful trial; failures retained.'))
    base.write_json(output / 'manifest.json', manifest)
    # Import precisely this frozen simulator/reference implementation.
    _, mc = base.activate(output)
    from utils.kcf_reference import PlanarReference
    cases = []
    for replicate in (1, 2, 3):
        modes = ('fixed', 'rounded_square', 'stop_turn_go') if replicate == 1 else ('fixed', 'rounded_square', 'stop_turn_go', 'lissajous')
        for mode in modes:
            index = ('fixed','rounded_square','stop_turn_go','lissajous').index(mode)
            seed = 700_000_000 + index * 1000 + replicate
            rng = np.random.default_rng(seed)
            speed = float(rng.uniform(.9, 1.1))
            jitter = np.r_[rng.uniform(-.05, .05, 2), rng.uniform(-math.pi/36, math.pi/36)]
            selected = mc.scaled_settings(settings, mode, speed)
            path = PlanarReference(selected)
            initial = (np.zeros(3) if mode == 'fixed' else path.reference(0.)[0]) + jitter
            path.set_initial_pose(initial)
            if mode == 'fixed': duration = 30.
            else:
                period = 2*math.pi/path.omega if mode=='lissajous' else path.duration if path.duration is not None else path.period
                duration = math.ceil((period + path.startup_delay + 2.)/.02)*.02
            cases.append(dict(pair=f'{mode}_tune{replicate:02d}', mode=mode, replicate=replicate,
                seed=seed, speed_scale=speed, initial_pose=initial.tolist(),
                duration_seconds=duration,
                score_start_seconds=float(path.startup['hold_seconds']+path._startup_duration)))
    jobs = []
    order_rng = np.random.default_rng(12022026)
    for case in [c for c in cases if c['replicate']==1]:
        for i in order_rng.permutation(len(profiles)):
            profile=profiles[int(i)]
            jobs.append(dict(case=case, profile=profile['name'], stage='screen',
                run=f"tune_mlp_{profile['name']}_{case['pair']}"))
    manifest.update(cases=cases, jobs=jobs)
    base.write_json(output / 'manifest.json', manifest)
    shutil.copyfile(SOURCE / 'environment.json', output / 'environment.json')
    (output / 'README.txt').write_text('MLP CONTROLLER TUNING\n\nAll eight candidate profiles and seeds are declared in manifest.json. Frozen checkpoint and native32 predictor. All trials use the existing asynchronous simulator, costs/iCEM implementation and timing boundaries. Stage1 screens search settings and cost weights on three new cases. Stage2 validates one selected profile against the inherited settings on eight new held-out cases. This study is separate from the paper Monte Carlo benchmark. See progress.json, results.csv, summary.json and selection.json.\n')
    print(json.dumps(dict(prepared=str(output), stage1_jobs=len(jobs), profiles=[p['name'] for p in profiles]),indent=2))


def case(output, job):
    trial, mc = base.activate(output)
    manifest = base.read_json(output / 'manifest.json')
    base.verify_protected(manifest)
    pair = job['case']
    profile = next(p for p in manifest['profiles'] if p['name']==job['profile'])
    settings = mc.scaled_settings(apply_profile(manifest['base_settings'], profile), pair['mode'], pair['speed_scale'])
    directory = output / 'runs' / job['run']
    if (directory/'evaluation_result.json').exists(): return base.read_json(directory/'evaluation_result.json')
    if directory.exists(): raise RuntimeError(f'Preserving incomplete attempt: {directory}')
    def selected_settings(*, horizon=None, prediction_model=None):
        result=deepcopy(settings)
        if horizon is not None: result['horizon']=horizon
        return result
    options=dict(duration=pair['duration_seconds'])
    if pair['mode']=='fixed': options=dict(experiment=dict(maximum_duration_seconds=30.,holding_seconds=5.,recovery_timeout_seconds=30.))
    with patch.object(trial,'get_default_mpc_config',selected_settings):
        trial.parent(job['run'],initial_xy=pair['initial_pose'][:2],initial_yaw=pair['initial_pose'][2],
            reference_mode=pair['mode'],seed=pair['seed'],headless=True,synchronous=False,**options)
    # Check paired initial physical states, not only the requested base pose.
    for previous in manifest['jobs']:
        reference=output/'runs'/previous['run']
        if previous['case']['pair'] != pair['pair'] or reference==directory or not (reference/'evaluation_result.json').exists(): continue
        with np.load(reference/'initial_state.npz') as a, np.load(directory/'initial_state.npz') as b:
            assert set(a.files)==set(b.files)
            for key in a.files: np.testing.assert_array_equal(a[key],b[key])
    # Permit only the declared controller-tuning parameters.
    actual=base.read_json(directory/'trial_plan.json')['mpc']
    for key in ('horizon','prediction_sample_period','input_lower_bounds','input_upper_bounds','dtype','backend','solver','num_threads','cpu_affinity','live_command_deadline','live_handover','standing_hold'):
        assert actual[key]==settings[key],key
    for key in ('icem','state_weights','terminal_state_weights','input_weight','command_change_weights'):
        assert actual[key]==settings[key],key
    mc.run_name=lambda _manifest,_pair,_model:job['run']
    record=mc.compact_result(manifest,pair,'mlp')
    record.update(profile=profile['name'],stage=job['stage'],declared_settings_verified=True)
    base.write_json(directory/'evaluation_result.json',record)
    mc.compress_logs(directory,pair['replicate'])
    return record


def report(output, records):
    groups={}
    for stage in ('screen','validation'):
        profiles=sorted({r['profile'] for r in records if r['stage']==stage})
        for profile in profiles:
            rows=[r for r in records if r['stage']==stage and r['profile']==profile]
            groups[f'{stage}/{profile}']=dict(stage=stage,profile=profile,n=len(rows),
                falls=sum(r['outcome']=='fall' for r in rows),full_duration=sum(r['full_duration'] for r in rows),
                position_rmse_cm=float(np.mean([r['position_rmse_cm'] for r in rows if r['position_rmse_cm'] is not None])),
                heading_rmse_degrees=float(np.mean([r['heading_rmse_degrees'] for r in rows if r['heading_rmse_degrees'] is not None])),
                worker_mean_ms=float(np.mean([r['solve_ms']['mean'] for r in rows])),
                maximum_trial_request_p99_ms=max(r['request_latency_ms']['p99'] for r in rows),
                solve_failures=sum(r['solve_failures'] for r in rows))
    base.write_json(output/'summary.json',dict(purpose='Controller tuning, not final Monte Carlo results',groups=groups))
    with (output/'results.csv').open('w',newline='') as f:
        keys=['stage','profile','pair','outcome','position_rmse_cm','heading_rmse_degrees','worker_mean_ms','request_p99_ms']
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
        for r in records:
            writer.writerow({k:r[k] for k in keys[:6]}|dict(worker_mean_ms=r['solve_ms']['mean'],request_p99_ms=r['request_latency_ms']['p99']))
    return groups


def select(output, records, groups):
    manifest=base.read_json(output/'manifest.json')
    baseline=groups['screen/inherited_kcf']
    feasible=[g for g in groups.values() if g['stage']=='screen' and g['n']==3 and not g['falls'] and not g['solve_failures'] and g['full_duration']==3
        and g['maximum_trial_request_p99_ms']<=20. and g['heading_rmse_degrees']<=1.1*baseline['heading_rmse_degrees']]
    best=min(feasible,key=lambda g:g['position_rmse_cm']) if feasible else baseline
    improved=best['profile']!='inherited_kcf' and best['position_rmse_cm']<baseline['position_rmse_cm']
    chosen=best['profile'] if improved else 'inherited_kcf'
    result=dict(selected_profile=chosen,improved=improved,baseline=baseline,best=best,
        rule=manifest['protocol']['selection'],warning='Selection uses tuning cases only. Confirm on held-out cases; do not claim MLP must outperform either baseline.')
    base.write_json(output/'selection.json',result)
    profiles=[chosen] if chosen=='inherited_kcf' else ['inherited_kcf',chosen]
    rng=np.random.default_rng(12022027)
    for c in [p for p in manifest['cases'] if p['replicate']!=1]:
        for name in rng.permutation(profiles):
            manifest['jobs'].append(dict(case=c,profile=str(name),stage='validation',run=f'tune_mlp_{name}_{c["pair"]}'))
    base.write_json(output/'manifest.json',manifest)
    return result


def run(output, limit=None):
    lock=(output/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=base.read_json(output/'manifest.json');base.verify_protected(manifest)
    assert manifest['predictor_validation']['passed']
    base.write_json(output/'runner.json',dict(pid=os.getpid(),started_unix=time.time()))
    records=[];index=0;launched=0
    while index<len(manifest['jobs']):
        job=manifest['jobs'][index];result=output/'runs'/job['run']/'evaluation_result.json'
        if result.exists(): records.append(base.read_json(result))
        else:
            if limit is not None and launched>=limit: break
            if shutil.disk_usage(ROOT).free<650_000_000: raise RuntimeError('Less than 650MB free')
            base.verify_protected(manifest)
            with (output/'runs'/(job['run']+'.log')).open('a') as stream:
                subprocess.run([sys.executable,'-u',str(SCRIPT),'case',str(output),'--index',str(index)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
            records.append(base.read_json(result));launched+=1
        groups=report(output,records)
        r=records[-1]
        print(f"{index+1}/{len(manifest['jobs'])}: {r['profile']} {r['pair']}; position={r['position_rmse_cm']:.2f}cm heading={r['heading_rmse_degrees']:.2f}degrees worker={r['solve_ms']['mean']:.2f}ms request_p99={r['request_latency_ms']['p99']:.2f}ms",flush=True)
        index+=1
        if index==24 and not (output/'selection.json').exists():
            choice=select(output,records,groups);print(json.dumps(choice,indent=2),flush=True)
            manifest=base.read_json(output/'manifest.json')
        state='complete' if index==len(manifest['jobs']) else 'running'
        base.write_json(output/'progress.json',dict(state=state,completed_runs=index,planned_runs=len(manifest['jobs']),last_run=job['run'],updated_unix=time.time()))
        if (output/'STOP_AFTER_CURRENT_TRIAL').exists(): return
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',nargs='?',choices=('init','case','run','report'))
    parser.add_argument('directory',nargs='?',type=Path,default=DEFAULT)
    parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--child',choices=('controller','simulator'))
    parser.add_argument('--run-directory',type=Path)
    args=parser.parse_args();output=args.directory.resolve()
    if args.child: base.child(args.run_directory.absolute(),args.child)
    elif args.action=='init': initialize(output)
    elif args.action=='case': case(output,base.read_json(output/'manifest.json')['jobs'][args.index])
    elif args.action=='run': run(output,args.limit)
    elif args.action=='report':
        m=base.read_json(output/'manifest.json')
        records=[base.read_json(output/'runs'/j['run']/'evaluation_result.json') for j in m['jobs'] if (output/'runs'/j['run']/'evaluation_result.json').exists()]
        print(json.dumps(report(output,records),indent=2))
    else: parser.error('Specify an action')


if __name__=='__main__': main()
