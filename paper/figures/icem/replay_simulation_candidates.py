"""Capture actual iCEM candidates at selected instants in the fresh simulation."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
os.environ.setdefault('TORCH_EXTENSIONS_DIR','/tmp/rss-icem-torch-extensions')
import numpy as np
import torch
import jax
from replay_candidates import ROOT,import_recorded_source


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'data/data/paper_icem/simulation_straight_v1')
    parser.add_argument('--times',type=float,nargs='+',default=[4.,5.2,6.4,7.6])
    args=parser.parse_args()
    torch.set_num_threads(4)
    source=import_recorded_source()
    from kcf_mpc.mpc.mpc import create_mpc_controller
    report=json.loads((args.run/'run_report.json').read_text())
    with np.load(args.run/'simulation.npz') as loaded:a={key:loaded[key] for key in loaded.files}
    config=report['mpc'];solver=create_mpc_controller(config)
    backend=solver._get_jax_backend();capture=[]
    evaluate=backend._optimizer_cost_function
    def save(controls,costs):capture.append((np.array(controls),np.array(costs)))
    def evaluate_capture(initial,controls,reference,preceding,parameters):
        costs=evaluate(initial,controls,reference,preceding,parameters)
        jax.debug.callback(save,controls,costs,ordered=True)
        return costs
    backend._optimizer_cost_function=evaluate_capture
    out=args.run/'candidates';out.mkdir(exist_ok=True)
    centers=np.broadcast_to(a['obstacle_center'],(solver.horizon,2)).copy()
    reports=[]
    for t in args.times:
        i=int(np.argmin(abs(a['time']-t)))
        solver.rng.bit_generator.state=json.loads(str(a['rng'][i]))
        solver.previous_solution=a['previous_solution'][i] if a['has_previous'][i] else None
        solver.restore_optimizer_state((a['mean'][i],a['elites'][i]) if a['has_memory'][i] else None)
        capture.clear()
        plan,result=solver.solve(a['observation'][i],a['reference'][i],
            preceding_command=a['preceding'][i],heading_world=float(a['heading'][i]),
            warm_start_steps=1,obstacle_positions=centers)
        jax.effects_barrier()
        assert len(capture)==1
        controls,costs=capture[0]
        command_error=float(np.max(abs(plan-a['controls'][i])))
        cost_error=float(abs(result.fun-a['cost'][i]))
        assert command_error==0. and cost_error==0.,(command_error,cost_error)
        initial,frame=solver.observation_to_prediction_frame(a['observation'][i],
                                             heading_world=float(a['heading'][i]))
        states=np.asarray(backend._population_rollout(backend._array(initial),
                          backend._array(controls),backend.parameters))
        states=solver.prediction_from_prediction_frame(states,frame)
        states=np.concatenate((np.broadcast_to(a['observation'][i],(len(states),1,103)),states),axis=1)
        selected=int(np.argmin(np.max(abs(controls-plan),axis=(1,2))))
        r=dict(time_s=float(a['time'][i]),simulation_row=i,
            commands_replay_max_abs_error=command_error,cost_replay_abs_error=cost_error,
            selected_candidate_index=selected,evaluated_candidates=len(costs),
            horizon_s=solver.horizon*solver.model.dt,
            selected_is_minimum_cost=bool(costs[selected]==min(costs)),
            scope='Exactly replayed simulation candidates; not executed alternative motions.')
        np.savez_compressed(out/f'candidates_{t:g}.npz',controls=controls,costs=costs,
             states=states,selected_index=selected,reference=a['reference'][i],
             metadata=json.dumps(r))
        reports.append(r);print(json.dumps(r),flush=True)
    (out/'replay_validation.json').write_text(json.dumps(reports,indent=2)+'\n')
    source.cleanup()


if __name__=='__main__':main()
