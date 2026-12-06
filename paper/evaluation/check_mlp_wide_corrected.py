"""Evaluate MLP + the frozen KCF physical correction as a separate baseline.

No checkpoint or production source is edited. Both the committed-command
prediction and candidate rollouts correct each physical next state before the
next neural-network evaluation. Validate against independent PyTorch first.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np
import mlp_timing as base
import tune_mlp_mpc as common
import tune_mlp_width2688 as tuning

SCRIPT = Path(__file__).resolve()
ROOT = base.ROOT
SOURCE = ROOT / 'data/data/paper_mlp_width2688_ilp4_v1'
CASES = ROOT / 'data/data/paper_mlp_width2688_block1024_v1'
DEFAULT = ROOT / 'data/data/paper_mlp_width2688_corrected_v1'
base.SCRIPT = tuning.SCRIPT = SCRIPT
base.MODEL = tuning.MODEL


def replace_once(path, before, after):
    text = path.read_text()
    assert text.count(before) == 1, (path, before)
    path.write_text(text.replace(before, after))


def initialize(output):
    output.mkdir(exist_ok=False)
    (output / 'runs').mkdir()
    shutil.copytree(SOURCE / 'source', output / 'source', symlinks=True)
    (output / 'source/data/data').unlink()
    (output / 'source/data/data').symlink_to(output / 'runs', target_is_directory=True)
    mpc = output / 'source/deploy_robot/kcf_mpc/mpc'
    native = mpc / 'mlp_native'
    for name in ('projection.cuh', 'projection_rounding.cuh'):
        shutil.copy2(mpc / 'native' / name, native / name)
    replace_once(native / 'rollout.cu',
                 '// Native direct MLP, 106 -> 2688^3 -> 103; FP32, no correction.',
                 '// MLP + the exact KCF physical correction, frozen FP32 weights.\n'
                 '#include "projection_rounding.cuh"\n#include "projection.cuh"')
    replace_once(native / 'rollout.cu',
                 '    grid.sync();\n  }\n}\n#include "batch.cu"',
                 '''    grid.sync();
    if (!global_thread) {
      using F = kcf_projection::ReferenceFloat;
      kcf_projection::ProjectionWorkspace<F> projection;
      // Raw output is fully denormalized before this in-place correction.
      // forward() reads its geometry into scratch before writing any output.
      kcf_projection::forward<F, true, float>(previous, states + step * 103,
          parameters + kScale, F(dt), F(balance), states + step * 103, &projection);
    }
    grid.sync();
  }
}
#include "batch.cu"''')
    replace_once(native / 'batch.cu',
                 '''    if (threadIdx.x < 103)
      states[step * 103 + threadIdx.x] = raw[threadIdx.x]
        * parameters[kScale + threadIdx.x] + parameters[kMean + threadIdx.x];
    __syncthreads();''',
                 '''    if (threadIdx.x < 103)
      raw[threadIdx.x] = raw[threadIdx.x]
        * parameters[kScale + threadIdx.x] + parameters[kMean + threadIdx.x];
    __syncthreads();
    if (!threadIdx.x) {
      using F = kcf_projection::ReferenceFloat;
      kcf_projection::ProjectionWorkspace<F> projection;
      kcf_projection::forward<F, true, float>(previous, raw, parameters + kScale,
          F(dt), F(balance), states + step * 103, &projection);
    }
    __syncthreads();''')
    replace_once(native / 'runtime.py',
                 "SOURCE_NAMES = ('rollout.cu', 'batch.cu', 'rollout_ffi.cc', 'runtime.py')",
                 "SOURCE_NAMES = ('rollout.cu', 'batch.cu', 'rollout_ffi.cc', 'runtime.py', 'projection.cuh', 'projection_rounding.cuh')")
    replace_once(native / 'runtime.py', 'self.dt, self.balance = float(model.dt), 1.0',
                 'self.dt, self.balance = float(model.dt), 0.1')
    replace_once(mpc / 'projected_jax.py', "'native32_direct_mlp_fp32'",
                 "'native32_mlp_plus_kcf_correction_fp32'")
    original = base.read_json(SOURCE / 'manifest.json')
    settings = deepcopy(original['base_settings'])
    settings['jax']['compilation_cache_dir'] = str(output / 'jax_cache')
    profiles = [dict(name='corrected_no_gravity_cost', changes={}),
                dict(name='corrected_original_cost', changes={
                    'state_weights': [150.,150.,80.,80.,20.,20.,5.,100.,100.,20.],
                    'terminal_state_weights': [450.,450.,600.,600.,50.,50.,10.,300.,300.,60.]})]
    cases = [deepcopy(c) for c in base.read_json(CASES / 'manifest.json')['validation_cases']
             if c['mode'] in ('slalom', 'waypoints', 'stop_turn_go')]
    # Shortest first; all were already used for tuning the raw MLP.
    cases.sort(key=lambda c: c['duration_seconds'])
    jobs = [dict(case=deepcopy(c), profile=p['name'], stage='correction_screen',
                 run='corrected_'+p['name']+'_'+c['pair'], retain_full_diagnostics=True)
            for c in cases for p in profiles]
    protected = {str(p): base.sha(p) for p in (output / 'source').rglob('*')
                 if p.is_file() and not p.is_symlink()
                 and p.suffix in ('.py', '.cu', '.cc', '.cuh')}
    for name, digest in original['protected_hashes'].items():
        if not Path(name).is_relative_to(SOURCE):
            protected[name] = digest
    protected[str(SCRIPT)] = base.sha(SCRIPT)
    audit = dict(predictor_label='MLP + correction',
                 user_authorized=True, balance=0.1,
                 correction='Exact frozen KCF heading/gravity normalization and weighted position/velocity projection at every step, including latency-compensation prediction.',
                 checkpoint_unchanged=True, raw_mlp_studies_preserved=True,
                 source_reference=str(SOURCE),
                 execution='Same validated four-accumulator FP32 MLP, one1024-thread block per candidate, sequential H20; prefix uses32cooperative blocks.',
                 excluded_claim='This is not the raw MLP, not a retrained model, and not54-trial Monte Carlo evidence.')
    manifest = dict(name=output.name, version=1, base_settings=settings,
                    predictor_variant='MLP + correction', profiles=profiles, cases=cases, jobs=jobs,
                    protected_hashes=protected, predictor_validation=dict(passed=False),
                    correction_audit=audit,
                    protocol=dict(purpose='Accuracy-first tuning of separately labeled MLP + correction.',
                                  fixed='Checkpoint, normalizer, policy, dynamics, score definitions, batching and dt.',
                                  varied='Explicit MPC profiles; correction matches KCF balance0.1.',
                                  fresh_validation='Freeze one profile before testing planned_validation_cases_v2.json.'))
    base.write_json(output / 'manifest.json', manifest)
    base.write_json(output / 'correction_audit.json', audit)
    for name in ('validation_probes.npz', 'environment.json', 'planned_validation_cases_v2.json'):
        shutil.copy2(SOURCE / name, output / name)
    base.write_json(output / 'progress.json', dict(state='awaiting_validation', completed_runs=0, planned_runs=len(jobs)))
    print(json.dumps(dict(output=str(output), jobs=len(jobs), **audit), indent=2))


def validate(output):
    base.activate(output)
    import torch
    import jax
    from kcf_mpc.models.kinematics import project_state, kinematic_residual
    from kcf_mpc.mpc.mpc import create_mpc_controller
    manifest = base.read_json(output / 'manifest.json')
    base.verify_protected(manifest)
    torch.set_num_threads(4)
    controller = create_mpc_controller(deepcopy(manifest['base_settings']))
    backend = controller._get_jax_backend()
    with np.load(output / 'validation_probes.npz') as d:
        states, controls = d['states'].copy(), d['controls'].copy()
    local = np.stack([controller.observation_to_prediction_frame(s)[0] for s in states])
    scale_tensor = controller.model.normalizer.state_scale
    scale = scale_tensor.numpy()

    def reference(initial, commands):
        following = initial
        predictions = []
        with torch.no_grad():
            for u in commands.unbind(1):
                following = project_state(following, controller.model(following, u),
                                          scale_tensor, dt=.02, balance=.1)
                predictions.append(following)
        return torch.stack(predictions, 1).numpy()

    expected = reference(torch.from_numpy(local), torch.from_numpy(controls))
    actual = np.stack([np.asarray(backend.native_rollout(backend.lift(s), u))
                       for s, u in zip(local, controls)])
    np.testing.assert_allclose(actual[:, 0] / scale, expected[:, 0] / scale, rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(actual / scale, expected / scale, rtol=2e-3, atol=2e-3)
    # Test heterogeneous commands and initial states in one population batch.
    batched = np.asarray(backend._population_rollout(
        backend._array(local[:20]), backend._array(controls[:20]), backend.parameters))
    np.testing.assert_allclose(batched / scale, expected[:20] / scale, rtol=2e-3, atol=2e-3)
    previous = torch.from_numpy(np.concatenate((local[:, None], actual[:, :-1]), axis=1))
    residual = kinematic_residual(previous, torch.from_numpy(actual), .02).numpy()
    heading = np.max(np.abs(np.linalg.norm(actual[:, :, 2:4], axis=-1) - 1))
    gravity = np.max(np.abs(np.linalg.norm(actual[:, :, 8:11], axis=-1) - 1))
    assert max(heading, gravity) < 1e-6
    assert np.max(np.abs(residual)) < 2e-6
    reference_state = np.broadcast_to(np.r_[local[0, :7], local[0, 8:11]], (20, 10)).copy()
    plan, result = controller.solve(states[0], reference_state, preceding_command=np.zeros(3))
    assert result.success and np.isfinite(plan).all()
    settings = manifest['base_settings']
    assert np.all(plan >= np.array(settings['input_lower_bounds']) - 1e-7)
    assert np.all(plan <= np.array(settings['input_upper_bounds']) + 1e-7)
    assert np.all(np.abs(np.diff(np.vstack((np.zeros(3), plan)), axis=0))
                  <= np.array(settings['icem']['command_rate_limits']) * .02 + 1e-7)
    jax.effects_barrier()
    report = dict(passed=True, predictor_variant='MLP + correction',
                  reference='Independent PyTorch raw NN + project_state(dt=.02,balance=.1) every step.',
                  backend=backend.execution_implementation, device=str(backend.device),
                  probes=len(local), horizon=20, population_probes=20,
                  one_step_max_normalized_difference=float(np.max(np.abs((actual[:, :1]-expected[:, :1])/scale))),
                  rollout_max_normalized_difference=float(np.max(np.abs((actual-expected)/scale))),
                  population_max_normalized_difference=float(np.max(np.abs((batched-expected[:20])/scale))),
                  max_heading_norm_error=float(heading), max_gravity_norm_error=float(gravity),
                  max_kinematic_residual_metres=float(np.max(np.abs(residual))),
                  optimizer_success=True, command_bounds_and_rate_limits_verified=True,
                  correction_headers_identical_to_kcf=all(base.sha(output/'source/deploy_robot/kcf_mpc/mpc'/ 'native'/n)
                    ==base.sha(output/'source/deploy_robot/kcf_mpc/mpc/mlp_native'/n)
                    for n in ('projection.cuh','projection_rounding.cuh')),
                  checkpoint_sha256=base.sha(base.MODEL / 'model_final.pt'),
                  build_info=backend._native_rollout_kernel.registration.build_info)
    assert report['correction_headers_identical_to_kcf']
    base.write_json(output / 'validation.json', report)
    manifest['predictor_validation'] = report
    base.write_json(output / 'manifest.json', manifest)
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', nargs='?', choices=('init', 'validate', 'case', 'run', 'report'))
    p.add_argument('directory', nargs='?', type=Path, default=DEFAULT)
    p.add_argument('--index', type=int, default=0)
    p.add_argument('--limit', type=int)
    p.add_argument('--child', choices=('controller', 'simulator'))
    p.add_argument('--run-directory', type=Path)
    a = p.parse_args()
    output = a.directory.resolve()
    if a.child:
        base.child(a.run_directory.absolute(), a.child)
    elif a.action == 'init': initialize(output)
    elif a.action == 'validate': validate(output)
    elif a.action == 'case': tuning.case(output, a.index)
    elif a.action == 'run': tuning.run(output, a.limit)
    elif a.action == 'report': print(json.dumps(tuning.report(output), indent=2))
    else: p.error('Specify an action')


if __name__ == '__main__':
    main()
