"""Check independent dot-product accumulators in the existing MLP CUDA batch.

Candidate batching, sequential horizon, FP32 and the checkpoint remain fixed.
Four independent accumulator chains expose instruction-level parallelism.
"""
from copy import deepcopy
import argparse
from pathlib import Path
import shutil

import mlp_timing as base
import tune_mlp_mpc as common
import tune_mlp_width2688 as tuning

SCRIPT = Path(__file__).resolve()
ROOT = base.ROOT
SOURCE = ROOT / 'data/data/paper_mlp_width2688_block1024_v1'
DEFAULT = ROOT / 'data/data/paper_mlp_width2688_ilp4_v1'
base.SCRIPT = tuning.SCRIPT = SCRIPT


def initialize(output):
    output.mkdir(exist_ok=False)
    (output / 'runs').mkdir()
    shutil.copytree(SOURCE / 'source', output / 'source', symlinks=True)
    (output / 'source/data/data').unlink()
    (output / 'source/data/data').symlink_to(output / 'runs', target_is_directory=True)
    path = output / 'source/deploy_robot/kcf_mpc/mpc/mlp_native/batch.cu'
    old = '''    float value = 0.f;
    for (int i = lane; i < inputs; i += 32)
      value += parameters[kWeight[layer] + row * inputs + i] * input[i];'''
    new = '''    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    int i = lane;
    for (; i + 96 < inputs; i += 128) {
      a0 += parameters[kWeight[layer] + row * inputs + i] * input[i];
      a1 += parameters[kWeight[layer] + row * inputs + i + 32] * input[i + 32];
      a2 += parameters[kWeight[layer] + row * inputs + i + 64] * input[i + 64];
      a3 += parameters[kWeight[layer] + row * inputs + i + 96] * input[i + 96];
    }
    for (; i < inputs; i += 32)
      a0 += parameters[kWeight[layer] + row * inputs + i] * input[i];
    float value = (a0 + a1) + (a2 + a3);'''
    text = path.read_text()
    assert text.count(old) == 1
    path.write_text(text.replace(old, new))
    original = base.read_json(SOURCE / 'manifest.json')
    profile = next(p for p in original['profiles'] if p['name'] == 'block1024_no_gravity_cost')
    settings = common.apply_profile(original['base_settings'], profile)
    settings['jax']['compilation_cache_dir'] = str(output / 'jax_cache')
    protected = {str(p): base.sha(p) for p in (output / 'source').rglob('*')
                 if p.is_file() and not p.is_symlink()
                 and p.suffix in ('.py', '.cu', '.cc', '.cuh')}
    for name, digest in original['protected_hashes'].items():
        if not Path(name).is_relative_to(SOURCE):
            protected[name] = digest
    protected[str(SCRIPT)] = base.sha(SCRIPT)
    case = deepcopy(next(c for c in original['validation_cases'] if c['mode'] == 'slalom'))
    audit = dict(change='Four independent FP32 dot-product accumulators; different summation order, independently validated against PyTorch.',
                 unchanged='One candidate per1024-thread CUDA block; sequential horizon20; no projection; same checkpoint, normalization, optimizer, policy and gains.',
                 reference_study=str(SOURCE), numerical_validation_required=True)
    manifest = dict(name=output.name, version=1, base_settings=settings,
                    profiles=[dict(name='ilp4_no_gravity', changes={})], cases=[case],
                    jobs=[dict(case=case, profile='ilp4_no_gravity', stage='execution_check',
                               run='wide_ilp4_slalom_validation01', retain_full_diagnostics=True)],
                    protected_hashes=protected, predictor_validation=dict(passed=False),
                    execution_audit=audit,
                    protocol=dict(purpose='Execution optimization diagnostic, not Monte Carlo results.', fixed=audit['unchanged']))
    base.write_json(output / 'manifest.json', manifest)
    base.write_json(output / 'execution_audit.json', audit)
    for name in ('validation_probes.npz', 'environment.json', 'planned_validation_cases_v2.json'):
        shutil.copy2(SOURCE / name, output / name)
    base.write_json(output / 'progress.json', dict(state='awaiting_validation', completed_runs=0, planned_runs=1))
    print(audit)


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
    elif a.action == 'init':
        initialize(output)
    elif a.action == 'validate':
        base.validate(output)
        manifest = base.read_json(output / 'manifest.json')
        manifest['predictor_validation'] = base.read_json(output / 'validation.json')
        base.write_json(output / 'manifest.json', manifest)
    elif a.action == 'case':
        tuning.case(output, a.index)
    elif a.action == 'run':
        tuning.run(output, a.limit)
    elif a.action == 'report':
        print(tuning.report(output))
    else:
        p.error('Specify an action')


if __name__ == '__main__':
    main()
