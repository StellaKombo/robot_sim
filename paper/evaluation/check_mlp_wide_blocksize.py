"""Check a wider CUDA thread block without changing candidate batching or MPC.

One CUDA block still propagates each candidate sequentially. Only the number
of cooperating threads changes from 512 to 1024 for the width2688 network.
Validate FP32 predictions against the checkpoint before tracking experiments.
"""
from copy import deepcopy
import argparse
import json
from pathlib import Path
import shutil

import mlp_timing as base
import tune_mlp_width2688 as tuning

SCRIPT = Path(__file__).resolve()
ROOT = base.ROOT
SOURCE = ROOT / 'data/data/paper_mlp_width2688_tuning_v1'
DEFAULT = ROOT / 'data/data/paper_mlp_width2688_block1024_v1'
base.SCRIPT = tuning.SCRIPT = SCRIPT


def replace_once(path, before, after):
    value = path.read_text()
    assert value.count(before) == 1, (str(path), before)
    path.write_text(value.replace(before, after))


def initialize(output):
    output.mkdir(exist_ok=False)
    (output / 'runs').mkdir()
    shutil.copytree(SOURCE / 'source', output / 'source', symlinks=True)
    (output / 'source/data/data').unlink()
    (output / 'source/data/data').symlink_to(output / 'runs', target_is_directory=True)
    target = output / 'source/deploy_robot/kcf_mpc/mpc/mlp_native'
    replace_once(target / 'rollout.cu', 'kThreads = 512, kWarps = 16',
                 'kThreads = 1024, kWarps = 32')
    replace_once(target / 'batch.cu', 'row += 16', 'row += kWarps')
    replace_once(target / 'batch.cu', 'temporary[32]', 'temporary[2 * kWarps]')
    replace_once(target / 'rollout_ffi.cc', 'kThreads = 512', 'kThreads = 1024')
    replace_once(target / 'runtime.py', 'blocks=32, threads=512',
                 'blocks=32, threads=1024')
    previous = base.read_json(SOURCE / 'manifest.json')
    settings = deepcopy(previous['base_settings'])
    settings['icem'].update(population=20, iterations=1, elites=5)
    settings['live_handover'].update(initial_steps=6, maximum_steps=12)
    settings['jax']['compilation_cache_dir'] = str(output / 'jax_cache')
    protected = {str(p): base.sha(p) for p in (output / 'source').rglob('*')
                 if p.is_file() and not p.is_symlink()
                 and p.suffix in ('.py', '.cu', '.cc', '.cuh')}
    for name, digest in previous['protected_hashes'].items():
        if not Path(name).is_relative_to(SOURCE / 'source'):
            protected[name] = digest
    protected[str(SCRIPT)] = base.sha(SCRIPT)
    for relative in ('deploy_robot/kcf_mpc/mpc/native',):
        for old in (SOURCE / 'source' / relative).iterdir():
            if old.is_file() and old.suffix in ('.py', '.cu', '.cc', '.cuh'):
                assert base.sha(old) == base.sha(output / 'source' / relative / old.name)
    for relative in ('deploy_robot/kcf_mpc/mpc/projected_jax.py',
                     'deploy_robot/kcf_mpc/mpc/icem.py'):
        assert base.sha(SOURCE / 'source' / relative) == base.sha(output / 'source' / relative)
    cases = deepcopy(previous['cases'])
    jobs = [dict(case=c, profile='block1024_base', stage='launch_size_check',
                 run='wide1024_base_' + c['pair'], retain_full_diagnostics=True)
            for c in cases]
    audit = dict(candidate_mapping='One candidate per CUDA block, sequential horizon: unchanged.',
                 thread_block='1024 threads instead of512; warp count and reduction scratch resized consistently.',
                 model='Same15,036,775-parameter checkpoint, FP32, no physics correction.',
                 fixed='Same optimizer, costs, horizon20, dt20ms, robot/policy and three physical cases.',
                 numerical_validation_required=True,
                 kcf_native_sources_unchanged=True)
    manifest = dict(name=output.name, version=1, base_settings=settings,
                    profiles=[dict(name='block1024_base', changes={})],
                    cases=cases, jobs=jobs, protected_hashes=protected,
                    predictor_validation=dict(passed=False),
                    execution_audit=audit,
                    protocol=dict(purpose='GPU launch-size diagnostic for tracking accuracy; not Monte Carlo results.',
                                  fixed=audit['fixed'], selection='Report all outcomes; do not select for slower execution.'))
    base.write_json(output / 'manifest.json', manifest)
    base.write_json(output / 'execution_audit.json', audit)
    shutil.copy2(ROOT / 'data/data/paper_mlp_width2688_check_v1/validation_probes.npz',
                 output / 'validation_probes.npz')
    shutil.copy2(SOURCE / 'planned_validation_cases.json', output / 'planned_validation_cases.json')
    shutil.copy2(SOURCE / 'environment.json', output / 'environment.json')
    base.write_json(output / 'progress.json', dict(state='awaiting_validation', completed_runs=0, planned_runs=len(jobs)))
    print(json.dumps(audit, indent=2))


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
        print(json.dumps(tuning.report(output), indent=2))
    else:
        p.error('Specify an action')


if __name__ == '__main__':
    main()
