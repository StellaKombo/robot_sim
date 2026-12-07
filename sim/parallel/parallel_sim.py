"""29-DoF walking collection: preview-gated pilots, GPU1/2 rollouts and audits.

Logs store each state/action once. expand_log reconstructs the complete policy
contract losslessly; observations use the recorded IMU inputs, not fresh sensors.
"""

import argparse
from collections import Counter
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import mujoco
import numpy as np
import torch
import mujoco_warp as mw
import warp as wp
from policy.actor import WalkingActor
from policy.config import G1Config, POLICY_PATH, XML_PATH
from utils.math_utils import get_gravity_orientation_batch, world_to_body
from utils.walk_commands import BEHAVIORS, PROFILES, SpatialTracker, behavior, make_program, validate_commands

DEFAULT = dict(collection_id='walk_kcf_corpus_v1', seed=20261121, gpus=[1, 2], batch_size=256,
               shards=32, feedback_shards=4, feedback_batch_size=128, pilot_batch_size=128,
               duration_s=60., feedback_duration_s=120., init_joint_noise=.01,
               init_joint_velocity=.05, init_yaw_range=float(np.pi), init_xy_range=2.,
               minimum_free_gb=2., policy_threads=1, maximum_failure_fraction=.01,
               minimum_valid_fraction=.995, minimum_directed_transition_count=50)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def save_archive(path, values):
    temporary = path.with_suffix('.npz.partial')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED,
                         compresslevel=1, allowZip64=True) as archive:
        for key, value in values.items():
            with archive.open(key+'.npy', 'w', force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)
    temporary.replace(path)


@wp.kernel
def pd_torque(q: wp.array2d(dtype=wp.float32), v: wp.array2d(dtype=wp.float32),
              action: wp.array2d(dtype=wp.float32), target: wp.array(dtype=wp.float32),
              scale: wp.array(dtype=wp.float32), kp: wp.array(dtype=wp.float32),
              kd: wp.array(dtype=wp.float32), ctrl: wp.array2d(dtype=wp.float32)):
    b, j = wp.tid()
    ctrl[b, j] = kp[j]*(action[b, j]*scale[j]+target[j]-q[b, 7+j])-kd[j]*v[b, 6+j]


class ParallelSim:
    def __init__(self, batch, config):
        self.batch, self.config = batch, config
        self.device = torch.device('cuda:0')
        wp.config.kernel_cache_dir = str(ROOT/'reports/walk_warp_cache')
        wp.init()
        self.stream = wp.Stream('cuda:0')
        self.torch_stream = wp.stream_to_torch(self.stream)
        self.policy = WalkingActor(POLICY_PATH, config['policy_threads'])
        self.cfg = G1Config().configure(self.policy.meta)
        self.nu = self.policy.nu
        self.model = mujoco.MjModel.from_xml_path(str(XML_PATH))
        self.model.opt.timestep = .002
        joints = [self.model.joint(self.model.actuator_trnid[i, 0]).name for i in range(self.model.nu)]
        if joints != self.policy.meta['joint_names']: raise ValueError('Robot/ONNX joint order mismatch')
        self.gyro = int(self.model.sensor('pelvis_imu_gyro_sensor').adr[0])
        self.quat = int(self.model.sensor('pelvis_imu_quat_sensor').adr[0])
        initial = mujoco.MjData(self.model)
        initial.qpos[:7], initial.qpos[7:] = self.cfg.default_base_pos, self.cfg.home_joint_pos
        mujoco.mj_forward(self.model, initial)
        self.q0 = torch.tensor(initial.qpos, dtype=torch.float32, device=self.device)
        self.default, self.scale, self.kp, self.kd = [torch.tensor(value, device=self.device)
            for value in [self.cfg.default_joint_pos, self.cfg.action_scale, self.cfg.Kp, self.cfg.Kd]]
        self.action = torch.zeros((batch, self.nu), device=self.device)
        torch.cuda.synchronize()
        with wp.ScopedDevice('cuda:0'), wp.ScopedStream(self.stream):
            self.wm = mw.put_model(self.model)
            self.wd = mw.put_data(self.model, initial, nworld=batch, njmax=300, nconmax=200)
            self.q, self.v, self.sensors = [wp.to_torch(value) for value in
                                            [self.wd.qpos, self.wd.qvel, self.wd.sensordata]]
            self.inputs = [self.wd.qpos, self.wd.qvel, wp.from_torch(self.action),
                wp.from_torch(self.default), wp.from_torch(self.scale), wp.from_torch(self.kp),
                wp.from_torch(self.kd), self.wd.ctrl]
            self.physics_interval()
            torch.cuda.synchronize()
            with wp.ScopedCapture(stream=self.stream) as capture: self.physics_interval()
            self.graph = capture.graph
        print(f'Walking simulator ready: batch={batch}, GPU={torch.cuda.get_device_name(0)}', flush=True)

    def physics_interval(self):
        for _ in range(10):
            wp.launch(pd_torque, dim=(self.batch, self.nu), inputs=self.inputs)
            mw.step(self.wm, self.wd)

    def rollout(self, program, seed):
        b, queries, _ = program['commands'].shape
        if b != self.batch: raise ValueError('Program batch mismatch')
        rng = torch.Generator(device=self.device).manual_seed(seed)
        def uniform(shape, radius):
            return (2*torch.rand(shape, generator=rng, device=self.device)-1)*radius
        q0 = self.q0[None].repeat(b, 1)
        yaw = uniform((b,), self.config['init_yaw_range'])
        q0[:, 3], q0[:, 6] = torch.cos(yaw/2), torch.sin(yaw/2)
        q0[:, :2] += uniform((b, 2), self.config['init_xy_range'])
        q0[:, 7:] += uniform((b, self.nu), self.config['init_joint_noise'])
        v0 = torch.zeros((b, self.nu+6), device=self.device)
        v0[:, 6:] = uniform((b, self.nu), self.config['init_joint_velocity'])
        tracker = SpatialTracker(program, q0.cpu().numpy())
        qlog = torch.empty((b, queries+1, self.nu+7), device=self.device)
        vlog = torch.empty((b, queries+1, self.nu+6), device=self.device)
        actions = torch.empty((b, queries, self.nu), device=self.device)
        sensors = torch.empty((b, queries, 6), device=self.device)
        phases = torch.empty((b, queries, 2), device=self.device)
        commands = np.empty_like(program['commands'])
        targets = np.zeros((b, queries, 2), np.float32)
        target_valid = np.zeros((b, queries), bool); reached = target_valid.copy()
        initial_phase = torch.tensor(program['initial_phase'], device=self.device)
        self.action.zero_()
        started = time.monotonic()
        torch.cuda.synchronize()
        with torch.cuda.stream(self.torch_stream), wp.ScopedDevice('cuda:0'), wp.ScopedStream(self.stream):
            mw.reset_data(self.wm, self.wd)
            self.q.copy_(q0); self.v.copy_(v0)
            mw.forward(self.wm, self.wd)
            qlog[:, 0], vlog[:, 0] = self.q, self.v
            for k in range(queries):
                command = program['commands'][:, k].copy()
                if len(tracker.rows):
                    command, targets[:, k], target_valid[:, k], reached[:, k] = tracker.update(command, self.q.cpu().numpy(), k)
                commands[:, k] = command
                cmd = torch.as_tensor(command, device=self.device)
                angle = 2*np.pi*((initial_phase+k) % 30).double()/30
                phase = torch.stack([angle.sin(), angle.cos()], -1).float()
                phase *= (torch.linalg.vector_norm(cmd, dim=-1) >= .1)[:, None]
                sensor = torch.cat([self.sensors[:, self.gyro:self.gyro+3],
                    get_gravity_orientation_batch(self.sensors[:, self.quat:self.quat+4])], -1)
                obs = torch.cat([sensor, cmd, phase, self.q[:, 7:]-self.default, self.v[:, 6:], self.action], -1)
                self.action.copy_(self.policy(obs))
                actions[:, k], sensors[:, k], phases[:, k] = self.action, sensor, phase
                wp.capture_launch(self.graph, stream=self.stream)
                qlog[:, k+1], vlog[:, k+1] = self.q, self.v
                if (k+1) % 500 == 0:
                    print(f'sim={(k+1)*.02:.0f}s elapsed={time.monotonic()-started:.1f}s', flush=True)
        torch.cuda.synchronize()
        return dict(q_log=qlog.cpu().numpy(), v_log=vlog.cpu().numpy(),
            policy_action_log=actions.cpu().numpy(), policy_sensor_log=sensors.cpu().numpy(),
            policy_gait_phase_log=phases.cpu().numpy(), policy_cmd_log=commands,
            initial_phase_step=program['initial_phase'].astype(np.int16),
            waypoint_target_log=targets, waypoint_target_valid=target_valid, waypoint_reached_log=reached,
            episode_ids=program['episode_ids'], command_profile_labels=program['profile_labels'],
            command_profile_parameters=program['profile_parameters'],
            sim_dt=np.array(.002), control_dt=np.array(.02), motion_period_frames=np.array(30),
            stand_cmd_threshold=np.array(.1), policy_kind=np.array('mlp'),
            policy_state_names=np.array([], dtype=str), joint_names=np.array(self.policy.meta['joint_names']),
            policy_metadata=np.array(json.dumps(self.policy.meta)),
            policy_log_schema=np.array('g1_walk_collection_compact_v1'),
            coordinate_conventions=np.array('q position: world; quaternion: world wxyz; v linear: world; v angular: body; '
                'command: effective body twist after deployment cmd_scale; command[k] drives state[k] to state[k+1]; '
                'clock advances during standing; phase masked at norm(command)<0.1'))


def expand_log(data):
    """Reconstruct repeated channels from the compact archive without policy replay."""
    result = dict(data)
    q, v, actions, command = [data[key] for key in ['q_log', 'v_log', 'policy_action_log', 'policy_cmd_log']]
    batch, queries, joints = actions.shape
    previous = np.concatenate([np.zeros((batch, 1, joints), np.float32), actions[:, :-1]], 1)
    frames = (data['initial_phase_step'][:, None]+np.arange(queries)) % 30
    angle = frames.astype(np.float64)*(2*np.pi/30)
    clock = np.stack([np.sin(angle), np.cos(angle)], -1).astype(np.float32)
    terminal = (frames[:, -1]+1) % 30
    terminal_angle = terminal.astype(np.float64)*(2*np.pi/30)
    times = np.broadcast_to(np.arange(queries+1)*.02, (batch, queries+1))
    metadata = json.loads(str(data['policy_metadata']))
    obs = np.concatenate([data['policy_sensor_log'], command, data['policy_gait_phase_log'],
        q[:, :-1, 7:]-np.asarray(metadata['default_joint_pos'], np.float32), v[:, :-1, 6:], previous], -1)
    result.update(policy_q_log=q[:, :-1], policy_v_log=v[:, :-1], policy_time_log=times[:, :-1],
        time_log=times, policy_prev_action_log=previous, policy_obs_log=obs, policy_phase_step_log=frames,
        policy_clock_log=clock, terminal_q=q[:, -1], terminal_v=v[:, -1], terminal_time=times[:, -1],
        terminal_prev_action=actions[:, -1], terminal_phase_step=terminal,
        terminal_clock=np.stack([np.sin(terminal_angle), np.cos(terminal_angle)], -1).astype(np.float32),
        terminal_control_aligned=np.ones(batch, bool))
    return result


def audit(data, policy):
    for key, value in data.items():
        if np.issubdtype(value.dtype, np.floating) and not np.isfinite(value).all():
            raise ValueError(f'Nonfinite log: {key}')
    expanded = expand_log(data)
    command = validate_commands(data['policy_cmd_log'])
    q, v = data['q_log'], data['v_log']
    np.testing.assert_allclose(np.linalg.norm(q[..., 3:7], axis=-1), 1., atol=2e-5)
    expected_phase = expanded['policy_clock_log']*(np.linalg.norm(command, axis=-1) >= .1)[..., None]
    np.testing.assert_allclose(data['policy_gait_phase_log'], expected_phase, atol=1e-6, rtol=0)
    queries = command.shape[1]
    if q.shape != (len(command), queries+1, 36) or v.shape != (len(command), queries+1, 35):
        raise ValueError('Physical states must include exactly one aligned terminal sample')
    for k in sorted({0, queries//3, 2*queries//3, queries-1}):
        replay = policy(expanded['policy_obs_log'][:, k].copy())
        np.testing.assert_array_equal(replay, data['policy_action_log'][:, k])
    qw, qx, qy, qz = np.moveaxis(q[..., 3:7], -1, 0)
    roll = np.arctan2(2*(qw*qx+qy*qz), 1-2*(qx*qx+qy*qy))
    pitch = np.arcsin(np.clip(2*(qw*qy-qz*qx), -1, 1))
    healthy = (q[..., 2] >= .5) & (abs(roll) <= .8) & (abs(pitch) <= .8)
    valid = np.logical_and.accumulate(healthy, axis=1)[:, :-1] & healthy[:, 1:]
    data['valid_transition_mask'] = valid
    modes = behavior(command)
    adjacent = valid[:, :-1] & valid[:, 1:]
    changed = adjacent & (modes[:, 1:] != modes[:, :-1])
    matrix = np.zeros((9, 9), np.int64)
    np.add.at(matrix, (modes[:, :-1][changed], modes[:, 1:][changed]), 1)
    starts = adjacent & (modes[:, :-1] == 0) & (modes[:, 1:] != 0)
    stops = adjacent & (modes[:, :-1] != 0) & (modes[:, 1:] == 0)
    speed = world_to_body(q[:, :-1, 3:7], v[:, :-1, :3])
    settled = (np.linalg.norm(speed[..., :2], axis=-1) < .1) & (abs(v[:, :-1, 5]) < .1)
    delta = abs(np.diff(command, axis=1))
    smooth = adjacent & (delta.max(-1) > 1e-7) & (delta.max(-1) <= .05)
    error = np.linalg.norm(data['waypoint_target_log']-q[:, :-1, :2], axis=-1)
    tracking = data['waypoint_target_valid'] & valid
    return dict(episodes=len(q), transitions=int(valid.size), valid_transitions=int(valid.sum()),
        failed_episodes=int((~valid.all(1)).sum()), height_falls=int((q[..., 2] < .45).any(1).sum()),
        profiles=dict(Counter(data['command_profile_labels'].tolist())), directed_transitions=matrix.tolist(),
        behavior_counts=np.bincount(modes[valid], minlength=9).tolist(), starts=int(starts.sum()), stops=int(stops.sum()),
        settled_restarts=int((starts & settled[:, 1:]).sum()), unsettled_restarts=int((starts & ~settled[:, 1:]).sum()),
        smooth_varying_pairs=int(smooth.sum()), initial_phase_counts=np.bincount(data['initial_phase_step'], minlength=30).tolist(),
        restart_phase_counts=np.bincount(expanded['policy_phase_step_log'][:, 1:][starts], minlength=30).tolist(),
        maximum_abs_commands=abs(command).max(axis=(0, 1)).tolist(), minimum_base_height=float(q[..., 2].min()),
        waypoint_targets_reached=int((data['waypoint_reached_log'] & valid).sum()),
        command_bin_counts=[np.histogram(command[..., axis][valid], bins=np.linspace(-limit, limit, 21))[0].tolist()
                            for axis, limit in enumerate([.5, .5, 1.])],
        tracking_samples=int(tracking.sum()), tracking_squared_error_sum=float((error[tracking]**2).sum()),
        below_threshold_nonzero_samples=int(((np.linalg.norm(command, axis=-1) < .1) & command.any(-1) & valid).sum()))


def aggregate(entries):
    stats = [entry['audit'] for entry in entries]
    sums = ['episodes', 'transitions', 'valid_transitions', 'failed_episodes', 'height_falls', 'starts', 'stops',
            'settled_restarts', 'unsettled_restarts', 'smooth_varying_pairs', 'waypoint_targets_reached',
            'tracking_samples', 'tracking_squared_error_sum', 'below_threshold_nonzero_samples']
    result = {key: sum(item[key] for item in stats) for key in sums}
    for key in ['directed_transitions', 'behavior_counts', 'initial_phase_counts', 'restart_phase_counts', 'command_bin_counts']:
        result[key] = np.sum([item[key] for item in stats], axis=0).tolist()
    result['profiles'] = dict(sum((Counter(item['profiles']) for item in stats), Counter()))
    result['maximum_abs_commands'] = np.max([item['maximum_abs_commands'] for item in stats], axis=0).tolist()
    result['minimum_base_height'] = min(item['minimum_base_height'] for item in stats)
    return result


def quality(stats, config, phase):
    errors = []
    if stats['failed_episodes']/stats['episodes'] > config['maximum_failure_fraction']: errors.append('Too many failed episodes')
    if stats['valid_transitions']/stats['transitions'] < config['minimum_valid_fraction']: errors.append('Too few valid transitions')
    if 'feedback' not in phase:
        if set(PROFILES)-stats['profiles'].keys(): errors.append('Missing motion profiles')
        for key in ['starts', 'stops', 'settled_restarts', 'unsettled_restarts', 'waypoint_targets_reached', 'below_threshold_nonzero_samples']:
            if not stats[key]: errors.append('Missing '+key)
        if stats['smooth_varying_pairs'] < .15*stats['transitions']: errors.append('Insufficient smooth excitation')
    if phase == 'full':
        if np.asarray(stats['directed_transitions'])[~np.eye(9, dtype=bool)].min() < config['minimum_directed_transition_count']:
            errors.append('Insufficient coverage of all 72 directed transitions')
        for key in ['initial_phase_counts', 'restart_phase_counts', 'behavior_counts']:
            if min(stats[key]) == 0: errors.append('Coverage gap: '+key)
    if 'feedback' in phase:
        rms = np.sqrt(stats['tracking_squared_error_sum']/max(1, stats['tracking_samples']))
        if rms > .5: errors.append(f'Feedback path RMS error too large: {rms:.3f} m')
    return dict(passed=not errors, failures=errors, valid_fraction=stats['valid_transitions']/stats['transitions'])


def worker(root, phase, index, config, provenance):
    physical = config['gpus'][index]
    if physical not in (1, 2) or os.getenv('CUDA_VISIBLE_DEVICES') != str(physical):
        raise ValueError('Worker must be isolated to physical GPU1 or GPU2')
    torch.set_num_threads(config['policy_threads'])
    feedback = 'feedback' in phase
    pilot = phase.startswith('pilot')
    batch = config['pilot_batch_size'] if pilot else config['feedback_batch_size'] if feedback else config['batch_size']
    queries = round((config['feedback_duration_s'] if feedback else config['duration_s'])/.02)
    count = 1 if pilot else config['feedback_shards'] if feedback else config['shards']
    indices = [0] if pilot else range(index, count, 2)
    directory = root/phase; directory.mkdir(exist_ok=True)
    fingerprint = hashlib.sha256(json.dumps(dict(config=config, provenance=provenance, phase=phase), sort_keys=True).encode()).hexdigest()
    sim = None
    for shard in indices:
        path = directory/f'g1_29dof_walk_data_{shard:05d}.npz'
        sidecar = path.with_suffix('.json')
        if path.exists() and sidecar.exists():
            entry = json.loads(sidecar.read_text())
            if entry['fingerprint'] != fingerprint or digest(path) != entry['sha256']: raise ValueError(f'Shard changed: {path}')
            continue
        if shutil.disk_usage(root).free < config['minimum_free_gb']*1e9+2*batch*queries*460:
            raise OSError('Insufficient disk space; completed shards are resumable')
        if sim is None: sim = ParallelSim(batch, config)
        offset = (2_000_000 if feedback else 1_000_000) if pilot else (100_000 if feedback else 0)+shard*batch
        program = make_program(batch, queries, seed=config['seed'], offset=offset, feedback=feedback)
        started = time.monotonic()
        print(f'{phase} shard {shard} starting on physical GPU{physical}', flush=True)
        data = sim.rollout(program, config['seed']+offset)
        data.update(trajectory_ids=np.array([f"{config['collection_id']}:{phase}:{identity}" for identity in program['episode_ids']]),
                    policy_sha256=np.array(provenance['policy_sha256']), model_sha256=np.array(provenance['model_sha256']),
                    physical_gpu_index=np.array(physical), rollout_seed=np.array(config['seed']+offset),
                    collection_fingerprint=np.array(fingerprint))
        stats = audit(data, sim.policy)
        save_archive(path, data)
        entry = dict(filename=path.name, sha256=digest(path), bytes=path.stat().st_size,
                     fingerprint=fingerprint, physical_gpu=physical, elapsed_s=time.monotonic()-started, audit=stats)
        atomic_json(sidecar, entry)
        print(f"SAVED {path.name}: {stats['valid_transitions']}/{stats['transitions']} valid, "
              f"{stats['failed_episodes']} failed episodes, {entry['bytes']} bytes", flush=True)
        del data, program
        gc.collect()


def provenance_snapshot(root):
    sources = ['policy/actor.py', 'policy/config.py', 'utils/walk_commands.py',
               'utils/math_utils.py', 'sim/parallel/parallel_sim.py']
    models = sorted((ROOT/'models/g1_29dof').rglob('*'))
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in models if path.is_file()}
    for name in sources:
        target = root/'source_snapshot'/name; target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and digest(target) != digest(ROOT/name): raise ValueError('Source snapshot changed: '+name)
        if not target.exists(): shutil.copyfile(ROOT/name, target)
    return dict(policy_sha256=digest(POLICY_PATH), model_sha256=digest(XML_PATH), model_files_sha256=hashes,
                source_sha256={name:digest(ROOT/name) for name in sources},
                upstream_commit='df89fe0464f470b27b3bda853ab3ecfec44b9727',
                command_limits=[.5, .5, 1.], deployment_cmd_scale=[.5, .5, 1.],
                command_convention='effective policy twist after upstream cmd_scale; no additional multiplication',
                model_description='Exact deployment MODE11 robot and scene; active 29 joints; no backpack',
                log_contract='Compact float32 physical states, actions, effective commands, exact IMU/phase policy inputs; '
                             'all repeated channels reconstructed by expand_log; no resampling or quantization')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'data/data/walk_kcf_corpus_v1')
    parser.add_argument('--phase', choices=['pilot', 'pilot_feedback', 'full', 'feedback', 'all'], default='all')
    parser.add_argument('--worker', type=int)
    args = parser.parse_args()
    root = args.output.resolve(); root.mkdir(parents=True, exist_ok=True)
    config_path = root/'collection_config.json'
    if not config_path.exists(): atomic_json(config_path, DEFAULT)
    config = json.loads(config_path.read_text())
    if config['gpus'] != [1, 2]: raise ValueError('Only GPUs1/2 are authorized')
    if args.worker is not None:
        provenance = json.loads((root/'provenance.json').read_text())
        worker(root, args.phase, args.worker, config, provenance)
        return
    lock = (root/'collection.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    preview = json.loads((ROOT/'reports/walk_policy_preview_v1.json').read_text())
    if preview['fell'] or preview['policy_sha256'] != digest(POLICY_PATH): raise ValueError('A successful matching preview is required')
    provenance = provenance_snapshot(root)
    atomic_json(root/'provenance.json', provenance)
    atomic_json(root/'runtime_environment.json', dict(python=sys.version, numpy=np.__version__, torch=torch.__version__,
        mujoco=mujoco.__version__, warp=wp.__version__, physical_gpus=[1, 2],
        onnx=__import__('onnx').__version__, onnxruntime=__import__('onnxruntime').__version__,
        inference_providers=['CPUExecutionProvider'],
        nvidia_smi=subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,uuid,driver_version', '--format=csv'], text=True)))
    phases = ['pilot', 'pilot_feedback', 'full', 'feedback'] if args.phase == 'all' else [args.phase]
    status = dict(status='running', config=config, provenance=provenance)
    jobs = []
    try:
        for phase in phases:
            if phase in ('full', 'feedback'):
                prerequisite = 'pilot_feedback' if phase == 'feedback' else 'pilot'
                if not json.loads((root/prerequisite/'manifest.json').read_text())['quality']['passed']:
                    raise ValueError('Matching pilot must pass before full collection')
            jobs = []
            for index in range(1 if phase.startswith('pilot') else 2):
                log = (root/f'{phase}_gpu{config["gpus"][index]}.log').open('a')
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(config['gpus'][index]), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
                job = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--output', str(root),
                    '--phase', phase, '--worker', str(index)], env=env, stdout=log, stderr=subprocess.STDOUT)
                jobs.append((job, log))
            status.update(phase=phase, workers=[job.pid for job, _ in jobs]); atomic_json(root/'run_status.json', status)
            codes = [job.wait() for job, _ in jobs]
            for _, log in jobs: log.close()
            if any(codes): raise RuntimeError(f'{phase} worker failed: {codes}; inspect worker logs')
            entries = [json.loads(path.read_text()) for path in sorted((root/phase).glob('g1_29dof_walk_data_*.json'))]
            expected = 1 if phase.startswith('pilot') else config['feedback_shards'] if phase == 'feedback' else config['shards']
            if len(entries) != expected: raise ValueError('Incomplete phase: '+phase)
            stats = aggregate(entries); result = quality(stats, config, phase)
            manifest = dict(status='complete' if result['passed'] else 'quality_failed', phase=phase, totals=stats,
                            quality=result, config=config, provenance=provenance, shards=entries,
                            bytes=sum(entry['bytes'] for entry in entries))
            atomic_json(root/phase/'manifest.json', manifest)
            status.update(totals=stats, quality=result); atomic_json(root/'run_status.json', status)
            if not result['passed']: raise RuntimeError(str(result['failures']))
            print(f"{phase} COMPLETE: {stats['episodes']} episodes, {stats['valid_transitions']} valid transitions", flush=True)
        status['status'] = 'complete' if args.phase == 'all' else args.phase+'_complete'
        atomic_json(root/'run_status.json', status)
    except BaseException as error:
        status.update(status='failed', error=str(error)); atomic_json(root/'run_status.json', status)
        for job, log in jobs:
            if job.poll() is None: job.terminate()
            log.close()
        raise


if __name__ == '__main__': main()
