"""Export the first 54 matched pairs per task directly from the verified archive."""

from copy import deepcopy
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'paper/evaluation'))
import report_monte_carlo_stage1 as report


def main():
    study = ROOT / 'data/data/paper_mc_tracking_full_v2'
    target = study / 'stage1/balanced_54'
    target.mkdir(parents=True, exist_ok=True)
    manifest = deepcopy(json.loads((study / 'stage1/manifest.json').read_text()))
    progress = json.loads((study / 'progress.json').read_text())
    records = [r for r in progress['records'] if r['replicate'] < 54]
    manifest['pairs'] = [p for p in manifest['pairs'] if p['replicate'] < 54]
    manifest['trials_per_controller_per_path'] = 54
    manifest['trials_per_controller_by_path'] = {m:54 for m in manifest['modes']}
    manifest['analysis_selection'] = dict(
        rule='First 54 preassigned matched replicates (indices 0--53) in every task, as requested by the user.',
        complete_runs_available=866, included_runs=864, included_pairs=432,
        excluded_pair='fixed_054',
        exclusion_reason='Balance sample counts across tasks; independent of outcomes.',
        extra_pair_retained_in_archive=True)
    assert len(records) == 864 and len(manifest['pairs']) == 432
    for mode in manifest['modes']:
        for model in report.MODELS:
            selected = [r for r in records if r['mode'] == mode and r['prediction_model'] == model]
            assert len(selected) == 54 and all(r['full_duration'] for r in selected)
    (target/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    archive = ROOT / 'data/archives/2026-11-30/monte_carlo_trials.tar.zst'
    wanted = {r['run']:r for r in records}
    timing = {}
    process = subprocess.Popen(['zstd','-q','-d','-c',str(archive)],stdout=subprocess.PIPE)
    print('Reading the 864 selected compact traces directly from the archive; no data folders are restored.',flush=True)
    with tarfile.open(fileobj=process.stdout,mode='r|') as tar:
        for member in tar:
            parts = Path(member.name).parts
            if len(parts) != 2 or parts[1] != 'evaluation_data.npz' or parts[0] not in wanted:
                continue
            row = wanted[parts[0]]
            raw = tar.extractfile(member).read()
            assert hashlib.sha256(raw).hexdigest() == row['compact_sha256']
            with np.load(io.BytesIO(raw),allow_pickle=False) as data:
                timing[row['run']] = (data['solve_compute_seconds'].copy(),
                                      data['solve_request_latency_seconds'].copy())
            np.testing.assert_allclose(timing[row['run']][0].mean()*1000,row['solve_ms']['mean'],atol=1e-12)
    assert not process.stdout.read().strip(b'\0')
    process.stdout.close()
    assert process.wait() == 0 and len(timing) == 864
    summary = report.export(target,final=True,records=records,timing_arrays=timing)
    out = target/'final'
    groups = {(g['mode'],g['prediction_model']):g for g in summary['groups']}
    with (out/'results_table.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Task','Pairs','KCF position RMSE (cm)','SI position RMSE (cm)',
                         'KCF heading RMSE (degrees)','SI heading RMSE (degrees)',
                         'KCF worker time (ms)','SI worker time (ms)'])
        for mode in manifest['modes']:
            values = []
            for metric in ('position_rmse_cm','heading_rmse_degrees','trial_mean_worker_ms'):
                for model in report.MODELS:
                    stat = groups[mode,model][metric]
                    values.append(f"{stat['mean']:.2f} ± {stat['sd']:.2f}")
            writer.writerow([report.LABELS[mode],54,*values])
    (out/'README.txt').write_text('''PRIMARY PAPER REPORT: BALANCED 54-PAIR ANALYSIS
864 runs = 432 matched pairs = 54 pairs per task, across eight reference tasks.
Every controller/task row has 54 full-duration episodes out of 54 attempts.
Statistics were recomputed from replicate indices 0--53, not relabeled.
The additional fixed-pose pair (replicate 54) is retained in the verified archive.
The previous 866-run report remains in ../../final for audit purposes.

tracking_table.tex: compact one-column table; requires \\usepackage{booktabs}.
runtime_table.tex and request_latency_table.tex: separate one-column timing tables.
solve_time.pdf/png/gif: timing bars recomputed for the same balanced sample.
results_table.csv: readable combined table; group_metrics.csv: full precision.
summary.json: complete summary, including the sample selection and stopping history.
rss_preview.pdf/png: layout preview using the official RSS IEEEtran class.
table_preview.pdf/png: standalone rendering of the table at its native column width.

Overleaf preamble: \\usepackage{booktabs}
Upload tracking_table.tex to figures/monte_carlo/, then insert:
  \\input{figures/monte_carlo/tracking_table.tex}
It uses table[!t] and columnwidth to occupy one column at a top float position.

Regenerate from repository root without restoring raw trial folders:
  PYTHONDONTWRITEBYTECODE=1 /home/subuntu/miniconda3/envs/robot_sim/bin/python paper/evaluation/report_balanced_54.py
''')
    shutil.copy2(__file__,out/'balanced_export_source.py')
    verification = dict(included_runs=864,included_pairs=432,replicate_indices=[0,53],
        compact_archive_hashes_verified=864,trial_mean_timings_checked=864,
        full_duration_counts=[g['full_duration_trials'] for g in summary['groups']],
        extra_fixed_pair_preserved=True,raw_data_folders_restored=False)
    (out/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    print('Balanced export complete:',out,flush=True)


if __name__ == '__main__':
    main()
