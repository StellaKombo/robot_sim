"""Visible simulation using the selected, validated 103-state MLP + correction.

The frozen runtime is intentional: the normal checkout currently uses a
different state schema. KCF and SI demos use their historical tuned settings.
Live rendering is for inspection; use the headless protocol for paper timing.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import uuid
from unittest.mock import patch

import numpy as np
import mlp_timing as base

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()
STUDY = ROOT / 'data/data/paper_mlp_width2688_corrected_v1'
PROFILE = SCRIPT.parent / 'configs/mlp_corrected.json'
BASELINE = ROOT / 'data/data/paper_mc_tracking_full_v2/stage1/balanced_54/manifest.json'
base.SCRIPT = SCRIPT


def run(args):
    manifest = base.read_json(STUDY / 'manifest.json')
    base.verify_protected(manifest)
    assert manifest['predictor_validation']['passed']
    trial, mc = base.activate(STUDY)
    cases = base.read_json(STUDY / 'planned_validation_cases_v2.json')['cases']
    case = deepcopy(next(c for c in cases if c['mode'] == args.reference))
    settings = base.read_json(PROFILE) if args.model == 'mlp' else base.read_json(BASELINE)['base_settings']
    if args.model == 'single_integrator':
        settings = trial.resolve_mpc_model_config(settings, prediction_model=args.model)
    settings['reference_mode'] = args.reference
    settings = mc.scaled_settings(settings, args.reference, case['speed_scale'])
    if args.model == 'mlp':
        original = base.read_json(STUDY / 'selected_mpc_settings.json')
        for key in ('icem', 'state_weights', 'terminal_state_weights', 'input_weight',
                    'command_change_weights', 'live_handover', 'horizon',
                    'input_lower_bounds', 'input_upper_bounds'):
            assert settings[key] == original[key], key
    name = args.run_name or ('demo_'+args.reference+'_'+args.model+'_'+uuid.uuid4().hex[:8])
    directory = STUDY / 'runs' / name
    if directory.exists():
        raise ValueError(f'Preserving existing run: {directory}')
    protected = list(manifest['protected_hashes']) + [str(SCRIPT), str(PROFILE)]
    trial.source_hashes = lambda: {p: base.sha(p) for p in protected}

    def selected_settings(*, horizon=None, prediction_model=None):
        selected = deepcopy(settings)
        if horizon is not None:
            selected['horizon'] = horizon
        return selected

    label = {'mlp': 'MLP + correction', 'kcf': 'KCF', 'single_integrator': 'SI'}[args.model]
    print(f'Running {label}: {name}; visible={not args.headless}', flush=True)
    print(f'Logs: {directory}', flush=True)
    options = dict(duration=case['duration_seconds'])
    if args.reference == 'fixed':
        options = dict(experiment=dict(maximum_duration_seconds=case['duration_seconds'],
            holding_seconds=5., recovery_timeout_seconds=case['duration_seconds']))
    with patch.object(trial, 'get_default_mpc_config', selected_settings):
        trial.parent(name, initial_xy=case['initial_pose'][:2],
                     initial_yaw=case['initial_pose'][2], reference_mode=args.reference,
                     seed=case['seed'], headless=args.headless, synchronous=False, **options)
    actual = base.read_json(directory / 'trial_plan.json')['mpc']
    for key in ('horizon', 'icem', 'state_weights', 'terminal_state_weights',
                'input_weight', 'command_change_weights', 'live_handover'):
        assert actual[key] == settings[key], key
    mc.run_name = lambda *args: name
    record = mc.compact_result(dict(manifest, retain_full_diagnostics=True), case, args.model)
    record.update(predictor_variant=label, demo=True, visible=not args.headless,
                  configuration_path=str(PROFILE if args.model == 'mlp' else BASELINE),
                  note='Live-viewer demo; separate from frozen headless validation and Monte Carlo timing.')
    base.write_json(directory / 'evaluation_result.json', record)
    # The reference validation initial state must be identical, including joints.
    source = STUDY / 'runs' / ('corrected_frozen_'+case['pair']) / 'initial_state.npz'
    with np.load(source) as a, np.load(directory / 'initial_state.npz') as b:
        assert set(a.files) == set(b.files)
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    print(json.dumps(dict(run=str(directory), label=label,
        position_rmse_cm=record['position_rmse_cm'], heading_rmse_degrees=record['heading_rmse_degrees'],
        worker_ms=record['solve_ms']['mean'], outcome=record['outcome']), indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', default='waypoints', choices=('fixed','lissajous','waypoints',
                   'rounded_square','hairpin','slalom','stop_turn_go','star'))
    p.add_argument('--model', default='mlp', choices=('mlp','kcf','single_integrator'))
    p.add_argument('--run-name')
    p.add_argument('--headless', action='store_true')
    p.add_argument('--child', choices=('controller','simulator'))
    p.add_argument('--run-directory', type=Path)
    a = p.parse_args()
    if a.child:
        base.child(a.run_directory.absolute(), a.child)
    else:
        run(a)


if __name__ == '__main__':
    main()
