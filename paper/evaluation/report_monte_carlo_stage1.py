"""Final Stage-1 presentation exports for the user-approved shortened study.

The original experiment exporter remains unchanged for reproducible resumption.
This exporter adds explicit sample counts, request-latency miss counts, and the
shared Times/Type-1 figure styling without changing trial scoring.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

LABELS = {"fixed":"Fixed pose", "lissajous":"Figure-eight", "waypoints":"Waypoints",
    "rounded_square":"Rounded square", "hairpin":"Hairpin", "slalom":"Slalom",
    "stop_turn_go":"Stop–turn–go", "star":"Star"}
MODELS = ("kcf", "single_integrator")
MODEL_LABELS = {"kcf":"KCF", "single_integrator":"SI"}
MODEL_DEFINITIONS = {"kcf":"KCF-iCEM-MPC", "single_integrator":"SI-iCEM-MPC"}


def distribution(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    return dict(n=len(values), mean=float(values.mean()),
        sd=float(values.std(ddof=1)) if len(values) > 1 else None)


def fmt(stats):
    if stats is None:
        return "--"
    if stats["sd"] is None:
        return f"{stats['mean']:.2f}"
    return f"{stats['mean']:.2f} $\\pm$ {stats['sd']:.2f}"


def _export(directory, *, final=False, force_plot=False, records=None, timing_arrays=None):
    from monte_carlo import run_name, statistics, save_json, digest
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if records is None:
        records = []
        for pair in manifest['pairs']:
            for model in MODELS:
                result = ROOT / 'data/data' / run_name(manifest, pair, model) / 'evaluation_result.json'
                if result.exists():
                    records.append(json.loads(result.read_text()))
    expected_keys = {(pair['pair'],model) for pair in manifest['pairs'] for model in MODELS}
    observed_keys = [(r['pair'],r['prediction_model']) for r in records]
    if len(observed_keys) != len(set(observed_keys)) or not set(observed_keys) <= expected_keys:
        raise RuntimeError('Records do not uniquely match the analysis manifest')
    expected = 2*len(manifest['pairs'])
    if final and len(records) != expected:
        raise RuntimeError('Refusing to label an incomplete batch as final')
    out = directory / ('final' if final else 'interim')
    out.mkdir(exist_ok=True)
    report_hash=digest(Path(__file__))
    versions=directory/'report_versions'
    versions.mkdir(exist_ok=True)
    snapshot=versions/f'{report_hash}.py'
    if not snapshot.exists():
        shutil.copy2(__file__,snapshot)
    groups = []
    all_latencies = {}
    all_requests = {}
    for mode in manifest['modes']:
        for model in MODELS:
            selected = [r for r in records if r['mode'] == mode and r['prediction_model'] == model]
            complete = [r for r in selected if r['full_duration']]
            latency, request = [], []
            for row in selected:
                if timing_arrays is not None:
                    worker, completion = timing_arrays[row['run']]
                    latency.append(worker*1000)
                    request.append(completion*1000)
                else:
                    with np.load(ROOT / 'data/data' / row['run'] / 'evaluation_data.npz') as data:
                        latency.append(data['solve_compute_seconds']*1000)
                        request.append(data['solve_request_latency_seconds']*1000)
            latency = np.concatenate(latency) if latency else np.array([])
            request = np.concatenate(request) if request else np.array([])
            all_latencies[mode,model] = latency
            all_requests[mode,model] = request
            groups.append(dict(mode=mode, prediction_model=model,
                attempted_trials=len(selected), full_duration_trials=len(complete),
                falls=sum(r['outcome'] == 'fall' for r in selected),
                position_rmse_cm=distribution([r['position_rmse_cm'] for r in complete]),
                heading_rmse_degrees=distribution([r['heading_rmse_degrees'] for r in complete]),
                mean_position_error_cm=distribution([r['mean_position_error_cm'] for r in complete]),
                trial_mean_worker_ms=distribution([r['solve_ms']['mean'] for r in selected]),
                all_solve_worker_ms=statistics(latency),
                all_request_latency_ms=statistics(request),
                solve_budget_miss_count=int(np.sum(latency > manifest['protocol']['budget_ms'])),
                request_budget_miss_count=int(np.sum(request > manifest['protocol']['budget_ms'])),
                solve_budget_miss_percent=float(100*np.mean(latency > manifest['protocol']['budget_ms'])) if len(latency) else None,
                request_budget_miss_percent=float(100*np.mean(request > manifest['protocol']['budget_ms'])) if len(request) else None,
                solve_failures=sum(r['solve_failures'] for r in selected)))
    paired = {}
    rng = np.random.default_rng(392026)
    for mode in manifest['modes']:
        pairs = []
        for pair in [p for p in manifest['pairs'] if p['mode'] == mode]:
            members = {r['prediction_model']:r for r in records if r['pair'] == pair['pair'] and r['full_duration']}
            if len(members) == 2:
                pairs.append(members)
        values = {}
        for metric in ('position_rmse_cm', 'heading_rmse_degrees'):
            differences = np.array([p['single_integrator'][metric]-p['kcf'][metric] for p in pairs])
            if len(differences):
                stats = distribution(differences)
                if len(differences) > 1:
                    means = differences[rng.integers(0, len(differences), (10000, len(differences)))].mean(axis=1)
                    stats['mean_difference_95_percent_bootstrap_ci'] = np.percentile(means, [2.5,97.5]).tolist()
                stats['positive_mean_favors'] = 'kcf'
                values[metric] = stats
        paired[mode] = values
    overall = {}
    for model in MODELS:
        latency = np.concatenate([all_latencies[mode,model] for mode in manifest['modes']])
        request = np.concatenate([all_requests[mode,model] for mode in manifest['modes']])
        selected = [r for r in records if r['prediction_model'] == model]
        overall[model] = dict(
            attempted_trials=len(selected),
            full_duration_trials=sum(r['full_duration'] for r in selected),
            falls=sum(r['outcome'] == 'fall' for r in selected),
            trial_mean_worker_ms=distribution([r['solve_ms']['mean'] for r in selected]),
            all_solve_worker_ms=statistics(latency),
            all_request_latency_ms=statistics(request),
            solve_budget_miss_count=int(np.sum(latency > manifest['protocol']['budget_ms'])),
            request_budget_miss_count=int(np.sum(request > manifest['protocol']['budget_ms'])),
            solve_failures=sum(r['solve_failures'] for r in selected))
    summary = dict(state='complete' if final else 'PRELIMINARY_INCOMPLETE',
        observed_runs=len(records), planned_runs=expected,
        report_source_sha256=report_hash,
        style_sha256=digest(ROOT/'paper/figures/style.json'),
        controller_labels=MODEL_LABELS,
        controller_definitions=MODEL_DEFINITIONS,
        protocol=manifest['protocol'], groups=groups, paired_differences=paired,
        overall=overall, stopping_amendment=manifest.get('stopping_amendment'),
        analysis_selection=manifest.get('analysis_selection'),
        pairs_per_path={mode:sum(p['mode'] == mode for p in manifest['pairs']) for mode in manifest['modes']})
    save_json(out / 'summary.json', summary)
    fields = ['pair','mode','prediction_model','seed','outcome','full_duration',
        'position_rmse_cm','heading_rmse_degrees','mean_position_error_cm',
        'observed_seconds','requested_seconds','scored_samples','solve_failures']
    with (out/'trial_metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields+['worker_mean_ms','worker_p99_ms','worker_maximum_ms','solve_budget_miss_count'], extrasaction='ignore')
        writer.writeheader()
        for r in records:
            writer.writerow(dict(r, worker_mean_ms=r['solve_ms']['mean'], worker_p99_ms=r['solve_ms']['p99'], worker_maximum_ms=r['solve_ms']['maximum']))
    with (out/'group_metrics.csv').open('w', newline='') as stream:
        fields2=['trajectory','controller','attempted','full_duration','falls',
            'position_rmse_cm_mean','position_rmse_cm_sd','heading_rmse_degrees_mean','heading_rmse_degrees_sd',
            'worker_ms_mean_of_trial_means','worker_ms_sd_of_trial_means','worker_ms_p99_all_solves',
            'worker_budget_miss_percent','request_ms_p99','request_budget_miss_percent',
            'worker_budget_miss_count','request_budget_miss_count','completed_solve_count']
        writer = csv.writer(stream)
        writer.writerow(fields2)
        for g in groups:
            p,h,t = (g[k] or {} for k in ('position_rmse_cm','heading_rmse_degrees','trial_mean_worker_ms'))
            writer.writerow([LABELS[g['mode']], MODEL_LABELS[g['prediction_model']],
                g['attempted_trials'], g['full_duration_trials'], g['falls'],
                p.get('mean'),p.get('sd'),h.get('mean'),h.get('sd'),t.get('mean'),t.get('sd'),
                (g['all_solve_worker_ms'] or {}).get('p99'), g['solve_budget_miss_percent'],
                (g['all_request_latency_ms'] or {}).get('p99'),g['request_budget_miss_percent'],
                g['solve_budget_miss_count'],g['request_budget_miss_count'],
                (g['all_solve_worker_ms'] or {}).get('n')])
    prefix = '' if final else '% PRELIMINARY: incomplete batch; do not use as final paper evidence.\n'
    counts = {mode:sum(p['mode'] == mode for p in manifest['pairs']) for mode in manifest['modes']}
    common = min(counts.values())
    extra = [f"{count} for {LABELS[mode].lower()}" for mode,count in counts.items() if count != common]
    sample_note = f"{common} matched trials per controller and path"
    if extra:
        sample_note += ' ('+', '.join(extra)+')'
    tracking = [prefix+r'\begin{table}[!t]',r'\centering',r'\footnotesize',
        r'\setlength{\tabcolsep}{2pt}',r'\renewcommand{\arraystretch}{1.03}',
        r'\caption{Simulated tracking over '+sample_note+r'. Values are mean $\pm$ sample SD of per-trial RMSE. Full: completed/attempted episodes. Both controllers use the same frozen policy and retain their independent tuning.}',
        r'\label{tab:mc-tracking}',
        r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llccc@{}}',r'\toprule',
        r'Path & Method & Position (cm) & Heading (${}^\circ$) & Full \\',r'\midrule']
    runtime = [prefix+r'\begin{table}[t]',r'\centering',r'\setlength{\tabcolsep}{2pt}',r'\footnotesize',
        r'\caption{Planning time on an RTX 4080 Laptop GPU: '+sample_note+r'. Mean $\pm$ SD is across per-trial worker means; p99 and budget misses are across completed worker solves. Worker time includes handover prediction and completed GPU output, excluding startup compilation. Request-to-completion latency is reported separately.}',
        r'\label{tab:mc-runtime}',r'\begin{tabular}{llccc}',r'\hline',
        r'Path & Controller & Mean (ms) & p99 (ms) & $>20$ ms (\%) \\',r'\hline']
    requests = [prefix+r'\begin{table}[t]',r'\centering',r'\setlength{\tabcolsep}{2pt}',r'\footnotesize',
        r'\caption{Request-to-completion latency, including queuing: p99 and maximum across completed requests, and the exact count exceeding the 20\,ms budget. Trial counts match Table~\ref{tab:mc-tracking}.}',
        r'\label{tab:mc-request-latency}',r'\begin{tabular}{llccc}',r'\hline',
        r'Path & Controller & p99 (ms) & Max. (ms) & $>20$ ms \\',r'\hline']
    for group_index,g in enumerate(groups):
        model = MODEL_LABELS[g['prediction_model']]
        name = LABELS[g['mode']].replace('–','--')
        if group_index and group_index % 2 == 0:
            tracking.append(r'\addlinespace[1pt]')
        tracking.append(f"{name if group_index % 2 == 0 else ''} & {model} & {fmt(g['position_rmse_cm'])} & {fmt(g['heading_rmse_degrees'])} & {g['full_duration_trials']}/{g['attempted_trials']} " + r'\\')
        tail = '--' if g['all_solve_worker_ms'] is None else f"{g['all_solve_worker_ms']['p99']:.2f}"
        miss = '--' if g['solve_budget_miss_percent'] is None else f"{g['solve_budget_miss_percent']:.2f}"
        runtime.append(f"{name} & {model} & {fmt(g['trial_mean_worker_ms'])} & {tail} & {miss} " + r'\\')
        request = g['all_request_latency_ms']
        if request:
            requests.append(f"{name} & {model} & {request['p99']:.2f} & {request['maximum']:.2f} & {g['request_budget_miss_count']} " + r'\\')
        else:
            requests.append(f"{name} & {model} & -- & -- & -- " + r'\\')
    for lines,name in ((tracking,'tracking_table.tex'),(runtime,'runtime_table.tex'),(requests,'request_latency_table.tex')):
        lines += ([r'\bottomrule',r'\end{tabular*}',r'\end{table}'] if name == 'tracking_table.tex'
                  else [r'\hline',r'\end{tabular}',r'\end{table}'])
        (out/name).write_text('\n'.join(lines)+'\n')
    # Regenerate the visual at the end of each first replicate/path, every 10
    # complete pairs thereafter, and at completion; statistics update every pair.
    if final or force_plot or len(records) <= 6 or len(records) % 20 == 0:
        plot(groups, manifest, out, final=final)
    caption = (
        'MPC planning time across eight reference tasks, with '+sample_note+'. '
        r'Bars and error bars show the mean and sample SD of per-trial mean worker times. '
        r'The dashed line marks the 20\,ms planning budget. '
        r'KCF and SI denote independently tuned KCF-iCEM-MPC and SI-iCEM-MPC '
        r'using the same frozen locomotion policy on an RTX 4080 Laptop GPU. '
        r'Timing includes handover prediction and completed GPU output and excludes startup compilation.'
    )
    (out/'solve_time_caption.tex').write_text(caption+'\n')
    (out/'include_figure.tex').write_text(
        '\\begin{figure*}[!t]\n'
        '    \\centering\n'
        '    \\includegraphics[width=\\textwidth]{figures/monte_carlo/solve_time.pdf}\n'
        '    \\setlength{\\abovecaptionskip}{2pt}\n'
        '    \\caption{'+caption+'}\n'
        '    \\label{fig:mc-solve-time}\n'
        '\\end{figure*}\n')
    return summary


def export(directory, *, final=False, force_plot=False, records=None, timing_arrays=None):
    # Manual style refreshes and automatic reports may target the same files.
    directory=Path(directory)
    with (directory/'report.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        return _export(directory,final=final,force_plot=force_plot,
                       records=records,timing_arrays=timing_arrays)


def plot(groups, manifest, out, *, final):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/rss_monte_carlo_matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from paper.figures.paper_style import apply_style
    style = json.loads((ROOT/'paper/figures/style.json').read_text())
    apply_style(plt)
    wide = len(manifest['modes']) > 4
    fig, ax = plt.subplots(figsize=(7.12 if wide else 3.45,2.15))
    fig.subplots_adjust(left=.075 if wide else .14, right=.985, bottom=.23 if wide else .20, top=.97)
    x = np.arange(len(manifest['modes']))
    width=.30
    ymax = manifest['protocol']['budget_ms']*1.34
    bars=[]
    value_labels=[]
    for index, model in enumerate(MODELS):
        selected = [next(g for g in groups if g['mode']==mode and g['prediction_model']==model) for mode in manifest['modes']]
        means=np.array([g['trial_mean_worker_ms']['mean'] if g['trial_mean_worker_ms'] else np.nan for g in selected])
        sds=np.array([(g['trial_mean_worker_ms']['sd'] or 0) if g['trial_mean_worker_ms'] else 0 for g in selected])
        finite=np.isfinite(means)
        if finite.any():
            ymax=max(ymax, 1.25*float(np.max(means[finite]+sds[finite])))
        color = style['colors']['kcf' if model=='kcf' else 'si']
        container=ax.bar(x+(index-.5)*width,means,width,color=color,
            label=MODEL_LABELS[model],zorder=2,
            yerr=sds,error_kw=dict(elinewidth=.65,capsize=2,capthick=.65,ecolor=style['colors']['reference']))
        bars.append((container,means,sds))
        for rect,mean,sd in zip(container,means,sds):
            if np.isfinite(mean):
                value_labels.append(ax.annotate(f'{mean:.1f}',(rect.get_x()+rect.get_width()/2,mean+sd),
                    xytext=(0,3),textcoords='offset points',ha='center',va='bottom',fontsize=7))
    ax.axhline(manifest['protocol']['budget_ms'],color=style['colors']['reference'],lw=.75,ls=(0,(4,3)),zorder=1)
    ax.text(.015,manifest['protocol']['budget_ms']+.45,'20 ms budget',transform=ax.get_yaxis_transform(),fontsize=7)
    names=[LABELS[m].replace('Rounded square','Rounded\nsquare') if wide else LABELS[m] for m in manifest['modes']]
    ax.set(xticks=x,xticklabels=names,
        xlim=(-.6,len(x)-.4),ylim=(0,ymax),ylabel='Planning time (ms)')
    ax.legend(loc='upper right',ncol=1,frameon=False,labelspacing=.3,handlelength=1.2)
    ax.grid(False)
    if not final:
        n=['/'.join(str(next(g for g in groups if g['mode']==mode and g['prediction_model']==model)['attempted_trials'])
                    for model in MODELS) for mode in manifest['modes']]
        fig.text(.075 if wide else .14,.025,'Preliminary; KCF/SI trials per path: '+', '.join(n),fontsize=6.5,color='#666666')
    fig.savefig(out/'solve_time.pdf',backend='pgf')
    fig.savefig(out/'solve_time.png',dpi=600)
    if final:
        from PIL import Image
        frames=out/'frames'/'solve_time'
        frames.mkdir(parents=True,exist_ok=True)
        images=[]
        for index,alpha in enumerate(np.linspace(0,1,25)):
            for container,means,sds in bars:
                for rect in container:
                    rect.set_alpha(alpha)
                for artist in (*container.errorbar.lines[1],*container.errorbar.lines[2]):
                    artist.set_alpha(alpha)
            for label in value_labels:
                label.set_alpha(alpha)
            path=frames/f'frame_{index:04d}.png'
            fig.savefig(path,dpi=300)
            with Image.open(path) as im:
                images.append(im.convert('RGB').resize((1600,483) if wide else (1000,623)))
        images[0].save(out/'solve_time.gif',save_all=True,append_images=images[1:],duration=[70]*24+[1200],loop=0)
        (frames/'timing.json').write_text(json.dumps(dict(type='Illustrative result reveal; not an experiment time axis',fps=14.2857,frames=25),indent=2)+'\n')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--final',action='store_true')
    parser.add_argument('--plots',action='store_true',help='Refresh plots immediately with current styling')
    args=parser.parse_args()
    export(args.directory,final=args.final,force_plot=args.plots)
