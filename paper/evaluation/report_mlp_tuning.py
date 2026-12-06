"""Summarize all controller-tuning outcomes and the held-out MLP comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DEFAULT=ROOT/'data/data/paper_mlp_tuning_v1'


def read(path): return json.loads(path.read_text())


def stats(values):
    a=np.asarray(values,float)
    assert np.isfinite(a).all() and a.size
    return dict(n=len(a),mean=float(a.mean()),sd=float(a.std(ddof=1)) if len(a)>1 else None,
        p99=float(np.percentile(a,99)),maximum=float(a.max()))


def report(output):
    progress=read(output/'progress.json')
    if progress['state']!='complete': raise RuntimeError('Held-out validation is not complete')
    manifest=read(output/'manifest.json');selection=read(output/'selection.json')
    chosen=selection['selected_profile']
    records=[]
    for j in manifest['jobs']:
        p=output/'runs'/j['run']/'evaluation_result.json'
        records.append(read(p))
    expected=[j for j in manifest['jobs'] if j['stage']=='validation']
    rows=[r for r in records if r['stage']=='validation']
    assert len(rows)==len(expected) and len({r['run'] for r in records})==len(records)
    comparisons={}
    for name in sorted({r['profile'] for r in rows}):
        group=[r for r in rows if r['profile']==name]
        requests=[];workers=[]
        for r in group:
            p=output/'runs'/r['run']/'evaluation_data.npz'
            assert hashlib.sha256(p.read_bytes()).hexdigest()==r['compact_sha256']
            with np.load(p,allow_pickle=False) as d:
                requests.append(d['solve_request_latency_seconds']*1000)
                workers.append(d['solve_compute_seconds']*1000)
        request=np.concatenate(requests);worker=np.concatenate(workers)
        comparisons[name]=dict(trials=len(group),full_duration=sum(r['full_duration'] for r in group),
            falls=sum(r['outcome']=='fall' for r in group),failures=sum(r['solve_failures'] for r in group),
            position_rmse_cm=stats([r['position_rmse_cm'] for r in group]),
            heading_rmse_degrees=stats([r['heading_rmse_degrees'] for r in group]),
            trial_mean_worker_ms=stats([r['solve_ms']['mean'] for r in group]),
            pooled_worker_ms=stats(worker),pooled_request_ms=stats(request),
            requests_over_20ms=int((request>20).sum()),workers_over_20ms=int((worker>20).sum()))
    improved=False
    if chosen!='inherited_kcf':
        a,b=comparisons['inherited_kcf'],comparisons[chosen]
        assert a['trials']==b['trials']==8
        improved=(b['full_duration']==8 and not b['falls'] and not b['failures']
            and b['position_rmse_cm']['mean']<a['position_rmse_cm']['mean']
            and b['heading_rmse_degrees']['mean']<a['heading_rmse_degrees']['mean'])
    result=dict(state='complete',selected_profile=chosen,validation_improved_both_metrics=improved,
        scope='Controller-tuning and eight held-out validation cases; not the 432-trial paper Monte Carlo study.',
        fixed_checkpoint=manifest['base_settings']['results_dir'],checkpoint_sha256=manifest['predictor_validation']['checkpoint_sha256'],
        architecture_and_predictor_unchanged=True,shared_native32_gpu_execution=True,
        selection_rule=manifest['protocol']['selection'],comparisons=comparisons,
        caveat='Additional computation is allowed, but a latency disadvantage is reported only if measured. No KCF/SI accuracy claim is made on unmatched cases.',
        settings=str(output/'selected_mpc_settings.json'))
    (output/'final_tuning_report.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['Frozen-MLP controller tuning and held-out validation','',
        f'Selected profile: {chosen}',f'Improved both mean position and heading RMSE on held-out cases: {improved}',
        '', '| Profile | Position RMSE (cm) | Heading RMSE (degrees) | Worker mean (ms) | Request p99 (ms) | Requests >20ms |',
        '|---|---:|---:|---:|---:|---:|']
    for name,d in comparisons.items():
        lines.append(f"| {name} | {d['position_rmse_cm']['mean']:.2f} | {d['heading_rmse_degrees']['mean']:.2f} | {d['trial_mean_worker_ms']['mean']:.2f} | {d['pooled_request_ms']['p99']:.2f} | {d['requests_over_20ms']}/{d['pooled_request_ms']['n']} |")
    lines+=['','Accuracy entries average per-trial RMSE across the eight held-out cases. Worker means average per-trial means; request p99 and deadline counts pool completed requests. Compilation and warmup are excluded.','',result['scope'],result['caveat']]
    (output/'final_tuning_report.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',nargs='?',type=Path,default=DEFAULT)
    parser.add_argument('--wait',action='store_true')
    args=parser.parse_args();output=args.directory.resolve()
    if args.wait:
        until=time.monotonic()+7200
        while time.monotonic()<until:
            path=output/'progress.json'
            if path.exists() and read(path).get('state')=='complete': break
            time.sleep(10)
        else: raise RuntimeError('Tuning did not complete within two hours; inspect runner.log')
    report(output)
