#!/usr/bin/env python3
"""Fresh full-physics obstacle scene for an explanatory iCEM figure.

Uses the unmodified frozen locomotion policy and the pinned hardware obstacle
controller. Simulation advances in lockstep with each MPC solve; timings here
must not be reported as asynchronous real-time deployment performance.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
os.environ.setdefault('TORCH_EXTENSIONS_DIR','/tmp/rss-icem-torch-extensions')
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import mujoco
from replay_candidates import import_recorded_source,SOURCE_REVISION


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'data/data/paper_icem/simulation_straight_v1')
    parser.add_argument('--duration',type=float,default=20.)
    parser.add_argument('--obstacle-x',type=float,default=1.2)
    parser.add_argument('--obstacle-y',type=float,default=-.08)
    parser.add_argument('--obstacle-radius',type=float,default=.12)
    parser.add_argument('--goal-x',type=float,default=2.4)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    source=import_recorded_source()
    from kcf_mpc.mpc.mpc import create_mpc_controller
    from sim.single import simulation
    from utils.g1_kcf_state import g1_closed_loop_state,g1_world_heading
    protected=[ROOT/'deploy_robot/policy/g1/g1_29dof_vel.onnx',
               ROOT/'deploy_robot/policy/g1/kcf/walking/model_final.pt',
               ROOT/'sim/single/simulation.py',ROOT/'utils/g1_kcf_state.py']
    hashes={str(p.relative_to(ROOT)):digest(p) for p in protected}
    config=json.loads((ROOT/'data/data/paper_icem/_working/recorded_settings.json').read_text())
    config['results_dir']=str(ROOT/'deploy_robot/policy/g1/kcf/walking')
    config['jax'].update(platform='gpu',pinned_host_output=False,
        compilation_cache_dir='/tmp/rss-icem-jax-cache',compiler_options={})
    solver=create_mpc_controller(config)
    center=np.array([args.obstacle_x,args.obstacle_y])
    original_load=simulation.load_model
    def load_scene(path):
        # Start from the identical training/deployment robot and floor assets.
        spec=mujoco.MjSpec.from_file(path)
        body=spec.worldbody.add_body(name='figure_obstacle')
        body.pos=[*center,.40]
        obstacle=body.add_geom(name='figure_obstacle_geom')
        obstacle.type=mujoco.mjtGeom.mjGEOM_CYLINDER
        obstacle.size=[args.obstacle_radius,.40,0]
        obstacle.rgba=[.43,.66,.51,1.]
        obstacle.contype=1
        obstacle.conaffinity=1
        return spec.compile()
    simulation.load_model=load_scene
    try:
        sim=simulation.Simulation(simulation.XML_PATH,simulation.POLICY_PATH,
                simulation.SIM_DT,headless=True,log_name=None)
    finally:simulation.load_model=original_load
    obstacle_id=sim.model.geom('figure_obstacle_geom').id
    dt=sim.cfg.control_dt;h=solver.horizon
    centers=np.broadcast_to(center,(h,2)).copy()
    times=np.arange(0,args.duration+dt*.5,dt)
    rows=[];contact_events=[];preceding=np.zeros(3,dtype=np.float32)
    previous_heading=None
    for tick,t in enumerate(times):
        measured=SimpleNamespace(t=float(sim.data.time),q=sim.data.qpos.copy(),
            v=sim.data.qvel.copy(),prev_action=sim.prev_action.copy())
        state=g1_closed_loop_state(measured,sim.cfg.gait_period)
        heading=g1_world_heading(measured,previous_heading)
        previous_heading=heading
        # A visible straight reference, with one second to settle at startup.
        future=t+dt*np.arange(1,h+1)
        px=np.clip(.3*(future-1.),0.,args.goal_x)
        target=np.zeros((h,10),np.float32)
        target[:,0]=px;target[:,3]=1.;target[:,9]=-1.
        target[:,4]=np.where((future>1.)&(.3*(future-1.)<args.goal_x),.3,0.)
        memory=solver.optimizer_state()
        row=dict(time=float(sim.data.time),q=measured.q,v=measured.v,
            observation=state,heading=heading,previous_policy_action=measured.prev_action,
            preceding=preceding.copy(),rng=json.dumps(solver.rng.bit_generator.state),
            has_previous=solver.previous_solution is not None,
            previous_solution=(solver.previous_solution.copy() if solver.previous_solution is not None
                               else np.full((h,3),np.nan)),
            has_memory=memory is not None,
            mean=memory[0] if memory is not None else np.full((h,3),np.nan),
            elites=memory[1] if memory is not None else np.empty((0,h,3)),reference=target)
        controls,result=solver.solve(state,target,preceding_command=preceding,
             heading_world=heading,warm_start_steps=1,obstacle_positions=centers)
        if not result.success:raise RuntimeError(f'iCEM failed at t={t:.2f}')
        command=controls[0].astype(np.float32)
        row.update(controls=controls,cost=float(result.fun),command=command)
        rows.append(row)
        sim.set_cmd(command);sim.policy_step()
        for _ in range(sim.decimation):
            sim.step()
            for contact in sim.data.contact:
                if obstacle_id in (contact.geom1,contact.geom2):
                    other=contact.geom2 if contact.geom1==obstacle_id else contact.geom1
                    contact_events.append((float(sim.data.time),int(other),float(contact.dist)))
        preceding=command
        if tick%100==0:
            print(f't={t:.1f}s base={sim.data.qpos[:3].round(3)} cmd={command.round(3)} '
                  f'contacts={len(contact_events)}',flush=True)
        if sim.data.qpos[2]<.5:break
    columns={k:np.array([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(args.output/'simulation.npz',**columns,
                        obstacle_center=center,obstacle_radius=args.obstacle_radius,
                        goal=np.array([args.goal_x,0.]),dt=dt)
    np.savez_compressed(args.output/'obstacle_contacts.npz',events=np.asarray(contact_events).reshape(-1,3))
    position=columns['q'][:,:2]
    report=dict(execution='synchronous_lockstep_full_mujoco_physics',
        scope='Qualitative planning illustration only; not a real-time timing benchmark or comparative evaluation.',
        source_revision=SOURCE_REVISION,source_hashes=hashes,
        sources_unchanged=all(digest(ROOT/p)==value for p,value in hashes.items()),
        seed=config['seed'],duration_s=float(sim.data.time),
        obstacle=dict(center_xy=center.tolist(),radius_m=args.obstacle_radius,height_m=.8),
        reference=dict(type='straight',start_xy=[0.,0.],goal_xy=[args.goal_x,0.],
                       speed_mps=.3,startup_hold_s=1.),
        final_position=position[-1].tolist(),
        final_goal_error_m=float(np.linalg.norm(position[-1]-[args.goal_x,0.])),
        minimum_base_height_m=float(columns['q'][:,2].min()),
        obstacle_contact_samples=len(contact_events),
        maximum_lateral_excursion_m=float(abs(position[:,1]).max()),
        all_solves_successful=True,mpc=config)
    (args.output/'run_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['source_hashes','mpc']},indent=2),flush=True)
    source.cleanup()


if __name__=='__main__':main()
