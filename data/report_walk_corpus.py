"""Verify walking shards, assign whole-trajectory splits, and plot coverage."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from policy.actor import WalkingActor
from policy.config import POLICY_PATH
from sim.parallel.parallel_sim import aggregate, atomic_json, audit, digest
from utils.walk_commands import BEHAVIORS, PROFILES, SpatialTracker, integrate, make_program


def report(root, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output.mkdir(parents=True, exist_ok=True)
    records, entries, sources, examples = [], [], [], {}
    policy = WalkingActor(POLICY_PATH)
    provenance = json.loads((root/'provenance.json').read_text())
    if provenance['policy_sha256'] != digest(POLICY_PATH): raise ValueError('Wrong policy')
    for name, expected in provenance['source_sha256'].items():
        if digest(root/'source_snapshot'/name) != expected: raise ValueError('Source snapshot changed: '+name)
    for name, expected in provenance['model_files_sha256'].items():
        if digest(ROOT/name) != expected: raise ValueError('Model/mesh changed: '+name)
    for phase in ['full', 'feedback']:
        manifest_path = root/phase/'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        if manifest['phase'] != phase or manifest['status'] != 'complete' or not manifest['quality']['passed']:
            raise ValueError('Incomplete or failed collection: '+phase)
        if manifest['provenance'] != provenance: raise ValueError('Mixed provenance')
        sources.append(dict(collection_id=root.name+'/'+phase, manifest=str(manifest_path.relative_to(root.parent)),
                            manifest_sha256=digest(manifest_path), episodes=manifest['totals']['episodes'],
                            valid_transitions=manifest['totals']['valid_transitions'], quality=manifest['quality']))
        for entry in manifest['shards']:
            path = manifest_path.parent/entry['filename']
            if digest(path) != entry['sha256']: raise ValueError('Shard checksum mismatch: '+str(path))
            with np.load(path, allow_pickle=False) as archive: data = {key:archive[key] for key in archive.files}
            recorded_valid = data['valid_transition_mask'].copy()
            stats = audit(data, policy)
            np.testing.assert_array_equal(recorded_valid, data['valid_transition_mask'])
            if stats != entry['audit']: raise ValueError('Stored audit disagrees: '+str(path))
            if str(data['policy_sha256']) != provenance['policy_sha256']: raise ValueError('Policy checksum mismatch')
            if int(data['physical_gpu_index']) not in (1, 2): raise ValueError('Unauthorized GPU')
            labels = data['command_profile_labels']
            for row, identity in enumerate(data['trajectory_ids']):
                records.append(dict(trajectory_id=str(identity), profile=str(labels[row]), source=root.name+'/'+phase,
                    shard=entry['filename'], row=row, valid_transitions=int(recorded_valid[row].sum())))
            program = make_program(len(labels), data['policy_cmd_log'].shape[1], seed=manifest['config']['seed'],
                                   offset=int(data['episode_ids'][0]), feedback=phase == 'feedback')
            reference = SpatialTracker(program, data['q_log'][:, 0]).reference if phase == 'feedback' else integrate(data['policy_cmd_log'])
            for label in np.unique(labels):
                if label in examples: continue
                row = int(np.flatnonzero(labels == label)[0])
                examples[str(label)] = dict(q=data['q_log'][row].copy(), commands=data['policy_cmd_log'][row].copy(),
                    reference=reference[row].copy(), goals=data['waypoint_target_log'][row].copy(),
                    goal_valid=data['waypoint_target_valid'][row].copy(), feedback=phase == 'feedback')
            entries.append(entry)
            print('Verified',phase,path.name,flush=True)
    if len({row['trajectory_id'] for row in records}) != len(records): raise ValueError('Duplicate trajectory IDs')
    grouped = defaultdict(list)
    for row in records: grouped[row['profile']].append(row)
    for group in grouped.values():
        group.sort(key=lambda row:hashlib.sha256(('walk-kcf-split-42:'+row['trajectory_id']).encode()).hexdigest())
        train, validation = round(.7*len(group)), round(.15*len(group))
        for i, row in enumerate(group): row['split'] = 'train' if i < train else 'validation' if i < train+validation else 'test'
    counts = dict(Counter(row['split'] for row in records))
    split_path = output/'trajectory_splits.json'
    atomic_json(split_path, dict(seed=42, counts=counts, trajectories=sorted(records, key=lambda row:row['trajectory_id']),
        convention='Disjoint whole trajectories, stratified by profile; construct windows after splitting and fit normalization on train only'))
    totals = aggregate(entries)
    full = json.loads((root/'full/manifest.json').read_text())['totals']
    feedback = json.loads((root/'feedback/manifest.json').read_text())['totals']
    corpus = dict(schema='g1_walk_corpus_v1', status='verified', sources=sources,
        episodes=totals['episodes'], candidate_transitions=totals['transitions'], valid_transitions=totals['valid_transitions'],
        bytes=sum(entry['bytes'] for entry in entries), control_dt=.02, sim_dt=.002, physical_gpus=[1, 2],
        policy_sha256=provenance['policy_sha256'], model_sha256=provenance['model_sha256'],
        command_limits=[.5, .5, 1.], command_convention=provenance['command_convention'],
        trajectory_splits_path=str(split_path.resolve()), trajectory_splits_sha256=digest(split_path), split_counts=counts,
        profile_counts=totals['profiles'], totals=totals,
        feedback_tracking_rms_m=float(np.sqrt(feedback['tracking_squared_error_sum']/feedback['tracking_samples'])),
        provenance_path=str((root/'provenance.json').resolve()), provenance_sha256=digest(root/'provenance.json'),
        runtime_environment_path=str((root/'runtime_environment.json').resolve()),
        runtime_environment_sha256=digest(root/'runtime_environment.json'),
        report_source_sha256=digest(Path(__file__)),
        log_contract=provenance['log_contract'], training_reader='sim.parallel.parallel_sim.expand_log',
        state_contract='All 29 joints, floating base pose/velocity, previous action and fixed 30-frame incoming clock; '
                       'clock free-runs and observed phase is masked below command norm 0.1',
        processing_convention='Raw coordinates are world frame; downstream training windows must use a fixed initial xy/yaw relative frame',
        sufficiency='Motion coverage and numerical integrity passed; held-out KCF prediction errors must establish training adequacy')
    atomic_json(root.parent/'walk_kcf_corpus_v1.json', corpus)
    atomic_json(output/'summary.json', corpus)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), constrained_layout=True)
    names = [*PROFILES, 'figure_eight_feedback', 'ovals_feedback']
    axes[0, 0].barh(names[::-1], [totals['profiles'][name] for name in names[::-1]], color='#3478ac')
    axes[0, 0].set(title='Independent walking trajectories', xlabel='Count')
    matrix = np.asarray(full['directed_transitions'])
    ax = axes[0, 1]; plot = ax.imshow(matrix, cmap='Blues')
    for i in range(9):
        for j in range(9): ax.text(j, i, str(matrix[i, j]), ha='center', va='center', fontsize=7)
    ax.set(xticks=range(9), yticks=range(9), xticklabels=BEHAVIORS, yticklabels=BEHAVIORS, title='72 directed motion transitions')
    ax.tick_params(axis='x', rotation=60); fig.colorbar(plot, ax=ax, shrink=.6)
    for axis, (limit, label) in enumerate(zip([.5, .5, 1.], ['vx [m/s]', 'vy [m/s]', 'yaw [rad/s]'])):
        edges = np.linspace(-limit, limit, 21)
        axes[1, 0].step((edges[:-1]+edges[1:])/2, np.asarray(totals['command_bin_counts'][axis])/1e6, where='mid', label=label)
    axes[1, 0].set(title='Effective command coverage', xlabel='Command', ylabel='Million transitions'); axes[1, 0].legend()
    axes[1, 1].bar(np.arange(30)-.2, full['initial_phase_counts'], width=.4, label='Initial clock')
    axes[1, 1].bar(np.arange(30)+.2, full['restart_phase_counts'], width=.4, label='Restart clock')
    axes[1, 1].set(title='Gait-phase coverage', xlabel='Frame'); axes[1, 1].legend()
    fig.savefig(output/'coverage.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(5, 4, figsize=(18, 19), constrained_layout=True)
    for ax, name in zip(axes.flat, names):
        example = examples[name]; q = example['q']; origin = q[0, :2]
        ax.plot(q[:, 0]-origin[0], q[:, 1]-origin[1], label='Measured')
        if example['feedback']:
            ref = example['reference']; ax.plot(ref[:, 0]-origin[0], ref[:, 1]-origin[1], '--', label='Reference')
        if name == 'waypoint_tracking':
            goals = example['goals'][example['goal_valid']]-origin
            ax.scatter(goals[:, 0], goals[:, 1], s=3, alpha=.25, label='Waypoints')
        ax.set(title=name, xlabel='World x offset [m]', ylabel='World y offset [m]', aspect='equal'); ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    fig.savefig(output/'motion_paths.png', dpi=140); plt.close(fig)
    fig, axes = plt.subplots(5, 4, figsize=(19, 15), constrained_layout=True)
    for ax, name in zip(axes.flat, names):
        commands = examples[name]['commands']; times = np.arange(len(commands))*.02
        ax.plot(times, commands[:, 0], label='vx'); ax.plot(times, commands[:, 1], label='vy'); ax.plot(times, commands[:, 2], label='yaw')
        ax.set(title=name, xlabel='Time [s]'); ax.grid(alpha=.2)
    axes.flat[0].legend(ncol=3); fig.savefig(output/'motion_commands.png', dpi=140); plt.close(fig)
    (output/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>Walking corpus</title>'
        '<style>body{font:16px system-ui;margin:32px;max-width:1400px}img{max-width:100%}pre{white-space:pre-wrap}</style>'
        f'<h1>G1 29-DoF walking corpus</h1><p>{totals["episodes"]:,} trajectories; {totals["valid_transitions"]:,} valid 20 ms transitions. '
        f'GPU1 and GPU2. Feedback path RMS error: {corpus["feedback_tracking_rms_m"]:.3f} m.</p>'
        '<p>Complete trajectories have disjoint training, validation and test assignments. Preview and pilots are excluded. '
        'Effective command limits: ±0.5 m/s in x/y and ±1 rad/s yaw. Raw world coordinates are retained for relative-window processing.</p>'
        '<img src="coverage.png"><img src="motion_paths.png"><img src="motion_commands.png"><pre>'+json.dumps(corpus, indent=2)+'</pre>')
    print(json.dumps({key:corpus[key] for key in ['status', 'episodes', 'valid_transitions', 'bytes', 'split_counts', 'feedback_tracking_rms_m']}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT/'data/data/walk_kcf_corpus_v1')
    parser.add_argument('--output', type=Path, default=ROOT/'reports/walk_kcf_corpus_v1')
    args = parser.parse_args()
    report(args.root.resolve(), args.output.resolve())
