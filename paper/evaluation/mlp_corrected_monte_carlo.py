"""Frozen width-2688 MLP + correction benchmark on the 432 historical cases.

The tmux launcher holds a temporary lid/sleep inhibitor for this process.
All trajectories run serially, headless, with asynchronous MPC and fixed gains.
Completed episodes resume by their verified records; no outcome-based stopping.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np
import mlp_timing as base
import mlp_monte_carlo as study
import mlp_final_monte_carlo as reporting
import check_mlp_wide_corrected as correction

ROOT = base.ROOT
SCRIPT = Path(__file__).resolve()
SOURCE = ROOT / 'data/data/paper_mlp_width2688_corrected_v1'
REFERENCES = ROOT / 'data/data/paper_mlp_width2688_check_v1/reference_cases'
PROFILE = SCRIPT.parent / 'configs/mlp_corrected.json'
DEFAULT = ROOT / 'data/data/paper_mlp_corrected_mc_v1'
base.SCRIPT = study.SCRIPT = reporting.SCRIPT = SCRIPT
base.MODEL = ROOT / 'KCF_MPC/results/g1_mlp_walk_onestep_width2688_seed43'


def initialize(output):
    original = base.read_json(SOURCE / 'manifest.json')
    base.verify_protected(original)
    assert original['predictor_validation']['passed']
    selected = base.read_json(PROFILE)
    frozen = base.read_json(SOURCE / 'selected_mpc_settings.json')
    for key in frozen:
        if key != 'reference_mode':
            assert selected[key] == frozen[key], key
    baseline = base.read_json(base.BASELINE / 'manifest.json')
    pairs = deepcopy(baseline['pairs'])
    assert len(pairs) == 432 and set(Counter(p['mode'] for p in pairs).values()) == {54}
    assert len({p['pair'] for p in pairs}) == 432
    tuning_seeds = {j['case']['seed'] for j in original['jobs']}
    assert not (tuning_seeds & {p['seed'] for p in pairs})
    output.mkdir(parents=True, exist_ok=False)
    (output / 'runs').mkdir()
    snapshot = output / 'source'
    shutil.copytree(SOURCE / 'source', snapshot, symlinks=True)
    (snapshot / 'data/data').unlink()
    (snapshot / 'data/data').symlink_to(output / 'runs', target_is_directory=True)
    shutil.copytree(REFERENCES, output / 'reference_cases')
    shutil.copy2(SOURCE / 'validation_probes.npz', output / 'validation_probes.npz')
    shutil.copy2(SOURCE / 'selection_before_fresh_eight.json', output / 'tuning_selection.json')
    shutil.copy2(SOURCE / 'validation_report.json', output / 'eight_reference_pilot.json')
    shutil.copy2(SOURCE / 'correction_audit.json', output / 'correction_audit.json')
    selected['jax']['compilation_cache_dir'] = str(output / 'jax_cache')
    base.write_json(output / 'selected_mpc_settings.json', selected)
    for pair in pairs:
        pair['run'] = f"mlp_corrected_mc_v1_{pair['mode']}_{pair['replicate']:03d}"
        folder = output / 'reference_cases' / pair['pair']
        assert (folder / 'initial_state.npz').is_file() and (folder / 'trial_plan.json').is_file()
    protected = {str(p): base.sha(p) for p in snapshot.rglob('*')
                 if p.is_file() and not p.is_symlink()
                 and p.suffix in ('.py','.cu','.cc','.cuh','.xml','.onnx')}
    # The generated runtime must be byte-identical to the numerically validated source.
    for p, digest in protected.items():
        assert digest == base.sha(SOURCE / 'source' / Path(p).relative_to(snapshot)), p
    helpers = (SCRIPT, Path(base.__file__), Path(study.__file__), Path(reporting.__file__),
               Path(correction.__file__), PROFILE, output / 'selected_mpc_settings.json',
               output / 'validation_probes.npz', base.BASELINE / 'manifest.json',
               base.BASELINE / 'final/summary.json', base.BASELINE / 'final/trial_metrics.csv')
    assets = list(base.MODEL.glob('*.json')) + [base.MODEL / 'model_final.pt', base.MODEL / 'normalization.npz']
    assets += list((ROOT / 'deploy_robot/models/g1').rglob('*.xml'))
    assets += [ROOT / 'deploy_robot/policy/g1/g1_29dof_vel.onnx']
    for p in [*helpers, *assets, *(output / 'reference_cases').rglob('*')]:
        if p.is_file():
            protected[str(p)] = base.sha(p)
    expected_environment = base.read_json(SOURCE / 'environment.json')
    base.write_json(output / 'environment_expected.json', expected_environment)
    manifest = dict(version=1, name=output.name,
        baseline_manifest=str(base.BASELINE / 'manifest.json'),
        baseline_summary=str(base.BASELINE / 'final/summary.json'),
        baseline_manifest_sha256=base.sha(base.BASELINE / 'manifest.json'),
        source_revisions=baseline['revisions'], base_settings=selected, pairs=pairs,
        protected_hashes=protected, predictor_variant='MLP + physics-informed correction',
        display_label='MLP', predictor_validation=dict(passed=False),
        protocol=dict(execution='asynchronous_realtime', headless=True,
            trials=432, tasks=8, trials_per_task=54, horizon=20, sample_dt=.02, budget_ms=20,
            timing=baseline['protocol']['timing'],
            aggregation='Mean and sample SD of432 per-trial mean worker times; request p99/misses pooled over every completed request. Compilation and warmup excluded.',
            pairing='Original54 cases per trajectory, reference timings, initial full physical states and sampler seeds; equality verified per episode.',
            model='Frozen15,036,775-parameter MLP checkpoint; geometric and weighted position/velocity correction at every prediction step, including committed-command latency prediction; balance0.1.',
            execution_engine='Validated FP32 ILP4 kernel; one1024-thread block per candidate and sequential horizon20;32 cooperative blocks for latency prediction.',
            comparison='Independently tuned end-to-end controllers; historical KCF/SI numbers retained from an earlier session. Not model-only or equal solver work.',
            mlp_tuning='Frozen selected gains, population20, iterations1, elites5, warm_std0.1. No gain/search selection on these432 cases.',
            baseline_tuning='Historical KCF3 iterations and SI2; existing costs and execution settings retained.',
            stop_rule='Run all432 regardless of accuracy or timing. Stop on infrastructure/input errors, low disk, or explicit STOP_AFTER_CURRENT_TRIAL; never stop because MLP is faster or slower.',
            retention='Verified compact traces and all request timings retained for every run; full diagnostics for replicate0 and incomplete episodes; verbose logs gzip-compressed.',
            power='tmux plus process-scoped systemd inhibitor for handle-lid-switch,sleep,idle; requires laptop power throughout.',
            selection_source=str(SOURCE / 'selection_before_fresh_eight.json')))
    base.write_json(output / 'manifest.json', manifest)
    base.write_json(output / 'progress.json', dict(state='prepared',completed_runs=0,
                    planned_runs=432,updated_unix=time.time()))
    print(json.dumps(dict(prepared=str(output), trials=432, tasks=8, trials_per_task=54,
        nominal_simulation_hours=sum(p['duration_seconds'] for p in pairs)/3600), indent=2), flush=True)


def validate(output):
    expected = base.read_json(output / 'environment_expected.json')
    packages = {p: importlib.metadata.version(p) for p in expected['packages']}
    assert packages == expected['packages'], 'Package versions changed'
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total',
                                   '--format=csv,noheader'],text=True).strip()
    assert gpu == expected['gpu'], 'GPU changed'
    base.write_json(output / 'environment.json', dict(python=sys.version,packages=packages,gpu=gpu))
    correction.validate(output)
    report = base.read_json(output / 'validation.json')
    report['frozen_settings_sha256'] = base.sha(output / 'selected_mpc_settings.json')
    base.write_json(output / 'validation.json', report)


def case(output, index):
    trial, mc = base.activate(output)
    manifest = base.read_json(output / 'manifest.json')
    base.verify_protected(manifest)
    pair = deepcopy(manifest['pairs'][index])
    directory = output / 'runs' / pair['run']
    if (directory / 'evaluation_result.json').exists():
        return mc.compact_result(manifest, pair, 'mlp')
    expected = mc.scaled_settings(manifest['base_settings'], pair['mode'], pair['speed_scale'])
    if directory.exists():
        if not (directory / 'launcher_result.json').exists():
            raise RuntimeError(f'Preserving unfinished attempt for inspection: {directory}')
    else:
        def selected_settings(*, horizon=None, prediction_model=None):
            value = deepcopy(expected)
            if horizon is not None:
                value['horizon'] = horizon
            return value
        options = dict(duration=pair['duration_seconds'])
        if pair['mode'] == 'fixed':
            options = dict(experiment=dict(maximum_duration_seconds=pair['duration_seconds'],
                holding_seconds=5.,recovery_timeout_seconds=pair['duration_seconds']))
        with patch.object(trial, 'get_default_mpc_config', selected_settings):
            trial.parent(pair['run'], initial_xy=pair['initial_pose'][:2],
                initial_yaw=pair['initial_pose'][2], reference_mode=pair['mode'],
                seed=pair['seed'], headless=True, synchronous=False, **options)
    reference = output / 'reference_cases' / pair['pair']
    with np.load(reference / 'initial_state.npz') as a, np.load(directory / 'initial_state.npz') as b:
        assert set(a.files) == set(b.files)
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    actual = base.read_json(directory / 'trial_plan.json')['mpc']
    historical = base.read_json(reference / 'trial_plan.json')['mpc']
    expected['seed'] = pair['seed']
    expected['reference_startup']['initial_pose'] = pair['initial_pose']
    allowed = {'prediction_model','results_dir','live_trace','jax','live_plots','icem',
               'state_weights','terminal_state_weights','live_handover','standing_hold'}
    for key in set(historical) | set(actual):
        if key not in allowed and historical.get(key) != actual.get(key):
            raise RuntimeError(f'Undeclared historical setting change: {pair["pair"]} {key}')
    for key in expected:
        if key != 'live_trace' and actual.get(key) != expected[key]:
            raise RuntimeError(f'Frozen configuration changed: {pair["pair"]} {key}')
    record = mc.compact_result(manifest, pair, 'mlp')
    record.update(initial_state_matches_original=True,controller_settings_match_frozen_profile=True,
                  independently_tuned=True,pilot=False,predictor_variant=manifest['predictor_variant'])
    base.write_json(directory / 'evaluation_result.json', record)
    mc.compress_logs(directory, pair['replicate'])
    return record


def report(output):
    manifest = base.read_json(output / 'manifest.json')
    records = [base.read_json(output / 'runs' / p['run'] / 'evaluation_result.json')
               for p in manifest['pairs'] if (output / 'runs' / p['run'] / 'evaluation_result.json').exists()]
    if len(records) == 432:
        reporting.final_report(output)
        (output / 'final/method_notes.txt').write_text(
            'MLP denotes the frozen15M-parameter MLP with the same geometric/kinematic correction used by KCF.\n'
            'MLP: population20, iterations1, horizon20; fixed selected costs; no retraining.\n'
            'KCF/SI historical measurements were collected in an earlier session on this laptop.\n'
            'Independently tuned end-to-end controllers; these are not equal-work batch-inference times.\n')
    else:
        study.export(output, records, final=False)


class Tee:
    def __init__(self, terminal, stream): self.terminal, self.stream = terminal, stream
    def write(self, value):
        self.terminal.write(value); self.stream.write(value); self.flush()
        return len(value)
    def flush(self): self.terminal.flush(); self.stream.flush()


def launch(output):
    import contextlib
    with (output / 'runner.log').open('a',buffering=1) as stream:
        with contextlib.redirect_stdout(Tee(sys.stdout,stream)), contextlib.redirect_stderr(Tee(sys.stderr,stream)):
            try:
                print('Frozen MLP + correction benchmark: validation, then432 trials.',flush=True)
                validate(output)
                study.run(output)
                if base.read_json(output / 'progress.json')['state'] == 'complete': report(output)
            except Exception as error:
                base.write_json(output / 'supervisor_error.json',dict(error=repr(error),unix=time.time()))
                traceback.print_exc()
                raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',nargs='?',choices=('init','validate','case','run','launch','report'))
    p.add_argument('directory',nargs='?',type=Path,default=DEFAULT)
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--child',choices=('controller','simulator'))
    p.add_argument('--run-directory',type=Path)
    a=p.parse_args(); output=a.directory.resolve()
    if a.child: base.child(a.run_directory.absolute(),a.child)
    elif a.action=='init': initialize(output)
    elif a.action=='validate': validate(output)
    elif a.action=='case': case(output,a.index)
    elif a.action=='run':
        study.run(output)
        if base.read_json(output / 'progress.json')['state']=='complete': report(output)
    elif a.action=='launch': launch(output)
    elif a.action=='report': report(output)
    else: p.error('Specify an action')


if __name__=='__main__': main()
