"""Replay saved hardware iCEM solves without changing a deployment checkout.

Exports candidate commands, costs and predicted states. The source revision is
the obstacle controller; parameters, RNG and sampler memory come from the trace.
Candidate capture is offline only and its execution time is never reported as
deployment timing. Replayed plans and costs must match the original trace.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('TORCH_EXTENSIONS_DIR', '/tmp/rss-icem-torch-extensions')
import numpy as np
import torch
import jax

ROOT=Path(__file__).resolve().parents[3]
SOURCE_REVISION='21356deed10fc5f3518d0794a95397b9ea623041'


def import_recorded_source():
    temporary=tempfile.TemporaryDirectory(prefix='rss-icem-source-')
    path=Path(temporary.name)
    archive=subprocess.check_output(['git','-C',str(ROOT/'deploy_robot'),
                                    'archive',SOURCE_REVISION,'kcf_mpc'])
    with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
        for member in stream.getmembers():
            target=(path/member.name).resolve()
            if not target.is_relative_to(path) or member.issym() or member.islnk():
                raise ValueError('Unsafe archived source path')
        stream.extractall(path)
    sys.path.insert(0,str(path))
    return temporary

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--video-times',type=float,nargs='+',default=[95.,105.])
    parser.add_argument('--platform',default='gpu')
    parser.add_argument('--data-root',type=Path,default=Path.home()/'Desktop/RSS2027')
    parser.add_argument('--output',type=Path,default=ROOT/'data/data/paper_icem/_working')
    args=parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True,exist_ok=True)
    source_directory=import_recorded_source()
    from kcf_mpc.mpc.mpc import create_mpc_controller
    from kcf_mpc.reference import PlanarReference
    path=args.data_root/'live_traces/mpc_trace_9eqzdbio.npz'
    source_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path,allow_pickle=False) as loaded:
        a={key:loaded[key] for key in loaded.files}
    config=json.loads(str(a['metadata']))['settings']
    recorded_settings=json.loads(json.dumps(config))
    config['results_dir']=str(ROOT/'deploy_robot/policy/g1/kcf/walking')
    config['jax'].update(platform=args.platform,pinned_host_output=False,
        compilation_cache_dir='/tmp/rss-icem-jax-cache',compiler_options={})
    solver=create_mpc_controller(config)
    checkpoint=Path(config['results_dir'])/'model_final.pt'
    checkpoint_hash=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    reference_path=PlanarReference(recorded_settings)
    reference_path.set_initial_pose([*a['measured_observation'][0,:2],a['measured_heading_world'][0]])
    (args.output/'recorded_settings.json').write_text(json.dumps(recorded_settings,indent=2)+'\n')
    backend=solver._get_jax_backend()
    capture=[]
    evaluate=backend._optimizer_cost_function
    def save_candidates(controls,costs):
        capture.append((np.array(controls,copy=True),np.array(costs,copy=True)))
    def captured_evaluate(initial,controls,reference,preceding,parameters):
        costs=evaluate(initial,controls,reference,preceding,parameters)
        jax.debug.callback(save_candidates,controls,costs,ordered=True)
        return costs
    backend._optimizer_cost_function=captured_evaluate
    calibration=json.loads((ROOT/'data/data/paper_r2/_working/calibration.json').read_text())
    offset=calibration['video_minus_state_s']['kcf']
    reports=[]
    for vt in args.video_times:
        j=int(np.argmin(abs(a['state_time']-(vt-offset))))
        assert a['success'][j] and a['completed'][j]
        solver.rng.bit_generator.state=json.loads(str(a['rng_state'][j]))
        solver.previous_solution=a['previous_solution'][j].copy() if a['has_previous'][j] else None
        solver.restore_optimizer_state((a['sampler_mean'][j],a['sampler_elites'][j])
                                      if a['has_sampler_memory'][j] else None)
        capture.clear()
        obstacles=a['obstacle_positions'][j] if a['obstacle_present'][j] else None
        plan,result=solver.solve(a['observation'][j],a['reference'][j],
            preceding_command=a['preceding_command'][j],heading_world=float(a['heading_world'][j]),
            warm_start_steps=int(a['warm_start_steps'][j]),obstacle_positions=obstacles)
        jax.effects_barrier()
        assert len(capture)==1, 'This figure is scoped to the one-iteration hardware KCF controller'
        controls,costs=capture[0]
        state,frame=solver.observation_to_prediction_frame(a['observation'][j],
                                      heading_world=float(a['heading_world'][j]))
        states=np.asarray(backend._population_rollout(backend._array(state),
            backend._array(controls),backend.parameters))
        states=solver.prediction_from_prediction_frame(states,frame)
        # Include the common predicted initial state so every curve shares its origin.
        states=np.concatenate((np.broadcast_to(a['observation'][j],(len(states),1,103)),states),axis=1)
        comparison=float(np.max(abs(plan-a['optimized_controls'][j])))
        selected=int(np.argmin(np.max(abs(controls-plan),axis=(1,2))))
        report=dict(video_time_requested_s=vt,trace_row=j,
            aligned_video_time_s=float(a['state_time'][j]+offset),
            state_time_s=float(a['state_time'][j]),
            plan_start_time_s=float(a['plan_start_time'][j]),
            horizon_steps=int(config['horizon']),horizon_s=config['horizon']*solver.model.dt,
            cost=float(result.fun),recorded_cost=float(a['cost'][j]),
            cost_relative_difference=float(abs(result.fun-a['cost'][j])/max(1,abs(a['cost'][j]))),
            controls_max_abs_difference=comparison,
            selected_candidate_index=selected,candidate_count=len(costs),
            random_candidate_slots=config['icem']['population']-1,
            fitted_mean_slots=1,retained_previous_plan_slots=1,
            recorded_worker_ms=float(a['compute_seconds'][j]*1000),
            recorded_request_latency_ms=float(a['request_latency_seconds'][j]*1000),
            selected_matches_recorded=bool(comparison<1e-5),
            replay_platform=backend.device.platform,source_trace=str(path),
            source_revision=SOURCE_REVISION,checkpoint_sha256=checkpoint_hash,
            source_trace_sha256=source_hash,
            reference='Same-time recorded world-frame MPC horizon',
            scope='Offline reconstruction of recorded proposals and KCF predictions; replay timing is not a real-time measurement.')
        if not report['selected_matches_recorded'] or report['cost_relative_difference']>1e-5:
            raise RuntimeError('Replayed plan or cost does not match the recorded solve; no figure data exported')
        np.savez_compressed(args.output/f'candidates_{vt:g}.npz',
            controls=controls,costs=costs,states=states,selected_index=selected,
            reference=a['reference'][j],initial_state=a['observation'][j],
            global_reference_xy=reference_path.waypoint_poses[:,:2],
            obstacle_positions=a['obstacle_positions'][j],
            obstacle_sample_position=a['obstacle_sample_position'][j],
            metadata=json.dumps(report))
        reports.append(report)
        print(json.dumps(report),flush=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==source_hash
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==checkpoint_hash
    (args.output/'replay_validation.json').write_text(json.dumps(reports,indent=2)+'\n')
    source_directory.cleanup()

if __name__=='__main__': main()
