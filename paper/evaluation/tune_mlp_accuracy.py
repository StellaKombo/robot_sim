"""Continue frozen-MLP controller tuning with accuracy prioritized over latency.

User amendment: permit additional computation if it improves tracking; keep
the 20ms reference budget for reporting, not as a filter excluding candidates.
"""
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import tune_mlp_mpc as tuning

base = tuning.base
SCRIPT = Path(__file__).resolve()
tuning.SCRIPT = base.SCRIPT = SCRIPT


def amend(output):
    lock=(output/'runner.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=base.read_json(output/'manifest.json')
    if manifest.get('accuracy_amendment'): raise RuntimeError('Already amended')
    prior={k:deepcopy(manifest['protocol'][k]) for k in ('stage1','selection')}
    template=deepcopy(next(p for p in manifest['profiles'] if p['name']=='si_costs_wide')['changes'])
    additions=[]
    for name,params in (
        ('si_costs_iterations5',dict(iterations=5)),
        ('si_costs_iterations9',dict(iterations=9)),
        ('si_costs_population256_iterations7',dict(population=256,iterations=7,decay=2.)),
    ):
        changes=deepcopy(template);changes['icem'].update(params)
        additions.append(dict(name=name,changes=changes))
    additions.append(dict(name='narrow_population168_iterations7',changes={
        'icem':dict(population=168,iterations=7,decay=2.,warm_std=.03)}))
    manifest['profiles'].extend(additions)
    rng=np.random.default_rng(12022028)
    for c in [c for c in manifest['cases'] if c['replicate']==1]:
        for i in rng.permutation(len(additions)):
            name=additions[int(i)]['name']
            manifest['jobs'].append(dict(case=c,profile=name,stage='screen',
                run=f'tune_mlp_{name}_{c["pair"]}'))
    manifest['protocol']['stage1']='Twelve declared profiles on the same three new tuning cases. Four added budget/cost combinations follow the user amendment after 16 completed trials; all outcomes are retained.'
    manifest['protocol']['selection']='Exclude falls, failures and incomplete episodes. Among profiles whose mean heading RMSE does not exceed inherited settings, choose minimum mean position RMSE across the three tuning cases. Timing is reported without a 20ms feasibility filter. Record the accuracy/compute Pareto set and confirm the single selected profile on held-out cases.'
    manifest['protocol']['budget']='20ms remains the common reported reference budget and scheduler setting; high-budget profiles may miss it. No change to command bounds, horizon, precision or predictor.'
    manifest['accuracy_amendment']=dict(recorded_unix=time.time(),completed_trials=16,
        reason='User explicitly allows higher runtime for improved MLP tracking.',prior=prior,
        added_profiles=[p['name'] for p in additions],
        source_and_checkpoint='Unchanged; only controller profile definitions and selection rule amended.')
    manifest['protected_hashes'][str(SCRIPT)]=base.sha(SCRIPT)
    base.write_json(output/'manifest.json',manifest)
    (output/'STOP_AFTER_CURRENT_TRIAL').unlink(missing_ok=True)
    with (output/'README.txt').open('a') as f:
        f.write('\nACCURACY AMENDMENT: four higher-budget profiles added after 16 tuning trials at the user\'s request. Runtime above 20ms is allowed; retain and report deadline misses. Choose by tracking performance, then validate on new cases. Use tune_mlp_accuracy.py to resume.\n')
    print(json.dumps(manifest['accuracy_amendment'],indent=2))


def select(output, records, groups):
    manifest=base.read_json(output/'manifest.json')
    baseline=groups['screen/inherited_kcf']
    candidates=[g for g in groups.values() if g['stage']=='screen' and g['n']==3
        and not g['falls'] and not g['solve_failures'] and g['full_duration']==3]
    feasible=[g for g in candidates if g['heading_rmse_degrees']<=baseline['heading_rmse_degrees']]
    best=min(feasible,key=lambda g:g['position_rmse_cm']) if feasible else baseline
    chosen=best['profile'] if best['position_rmse_cm']<baseline['position_rmse_cm'] else 'inherited_kcf'
    def dominates(a,b):
        keys=('position_rmse_cm','heading_rmse_degrees','worker_mean_ms')
        return all(a[k]<=b[k] for k in keys) and any(a[k]<b[k] for k in keys)
    pareto=[g for g in candidates if not any(dominates(a,g) for a in candidates)]
    result=dict(selected_profile=chosen,improved=chosen!='inherited_kcf',baseline=baseline,best=best,
        rule=manifest['protocol']['selection'],pareto=pareto,
        scope='Tuning selection only. No requirement that MLP be slower than KCF. Held-out checks follow.')
    base.write_json(output/'selection.json',result)
    profile=next(p for p in manifest['profiles'] if p['name']==chosen)
    selected=tuning.apply_profile(manifest['base_settings'],profile)
    base.write_json(output/'selected_mpc_settings.json',selected)
    profiles=[chosen] if chosen=='inherited_kcf' else ['inherited_kcf',chosen]
    rng=np.random.default_rng(12022027)
    for c in [p for p in manifest['cases'] if p['replicate']!=1]:
        for name in rng.permutation(profiles):
            manifest['jobs'].append(dict(case=c,profile=str(name),stage='validation',
                run=f'tune_mlp_{name}_{c["pair"]}'))
    base.write_json(output/'manifest.json',manifest)
    return result


def run(output,limit=None):
    lock=(output/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=base.read_json(output/'manifest.json');base.verify_protected(manifest)
    assert manifest['predictor_validation']['passed'] and manifest['accuracy_amendment']
    base.write_json(output/'runner.json',dict(pid=os.getpid(),started_unix=time.time()))
    screen_count=sum(j['stage']=='screen' for j in manifest['jobs'])
    records=[];index=0;launched=0
    while index<len(manifest['jobs']):
        job=manifest['jobs'][index];result=output/'runs'/job['run']/'evaluation_result.json'
        if result.exists(): records.append(base.read_json(result))
        else:
            if limit is not None and launched>=limit: break
            if shutil.disk_usage(tuning.ROOT).free<650_000_000: raise RuntimeError('Less than 650MB free')
            base.verify_protected(manifest)
            with (output/'runs'/(job['run']+'.log')).open('a') as stream:
                subprocess.run([sys.executable,'-u',str(SCRIPT),'case',str(output),'--index',str(index)],cwd=tuning.ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
            records.append(base.read_json(result));launched+=1
        groups=tuning.report(output,records);r=records[-1]
        print(f"{index+1}/{len(manifest['jobs'])}: {r['profile']} {r['pair']}; position={r['position_rmse_cm']:.2f}cm heading={r['heading_rmse_degrees']:.2f}degrees worker={r['solve_ms']['mean']:.2f}ms request_p99={r['request_latency_ms']['p99']:.2f}ms",flush=True)
        index+=1
        if index==screen_count and not (output/'selection.json').exists():
            choice=select(output,records,groups);print(json.dumps(choice,indent=2),flush=True)
            manifest=base.read_json(output/'manifest.json')
        state='complete' if index==len(manifest['jobs']) else 'running'
        base.write_json(output/'progress.json',dict(state=state,completed_runs=index,
            planned_runs=len(manifest['jobs']),last_run=job['run'],updated_unix=time.time()))
        if (output/'STOP_AFTER_CURRENT_TRIAL').exists(): return
    return records


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='amend':
        amend(Path(sys.argv[2]).resolve() if len(sys.argv)>2 else tuning.DEFAULT)
    else:
        tuning.run=run
        tuning.main()
