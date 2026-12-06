#!/usr/bin/env python3
"""Render actual MuJoCo humanoid poses, paths and iCEM predictions on the floor."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MUJOCO_GL','egl')
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import mujoco
import numpy as np
from PIL import Image

FIELD=np.array([3.4,1.5])
LOOKAT=np.array([1.2,.25,.6])
ANGLE=np.deg2rad(60.)
FORWARD=np.array([0,np.cos(ANGLE),-np.sin(ANGLE)])
UP=np.array([0,np.sin(ANGLE),np.cos(ANGLE)])


def rgb(value):return np.array([int(value[i:i+2],16)/255 for i in (1,3,5)])


def cost_color(rank):
    first,middle,last=rgb('#1F77B4'),rgb('#A7A7A7'),rgb('#D62728')
    return first+(middle-first)*rank*2 if rank<.5 else middle+(last-middle)*(rank-.5)*2


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'data/data/paper_icem/simulation_straight_v1')
    parser.add_argument('--output',type=Path,default=ROOT/'data/data/paper_icem/_working/humanoid_scene')
    parser.add_argument('--width',type=int,default=2400)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    with np.load(args.run/'simulation.npz') as z:a={key:z[key] for key in z.files}
    with np.load(args.run/'candidates/candidates_7.6.npz') as z:d={key:z[key] for key in z.files}
    report=json.loads((args.run/'run_report.json').read_text())
    spec=mujoco.MjSpec.from_file(str(ROOT/'deploy_robot/models/g1/g1_29dof_mode11_scene.xml'))
    body=spec.worldbody.add_body(name='figure_obstacle')
    body.pos=[*a['obstacle_center'],.4]
    obstacle=body.add_geom(name='figure_obstacle_geom')
    obstacle.type=mujoco.mjtGeom.mjGEOM_CYLINDER
    obstacle.size=[float(a['obstacle_radius']),.4,0]
    obstacle.rgba=[.43,.66,.51,1.]
    obstacle.contype=1;obstacle.conaffinity=1
    model=spec.compile();state=mujoco.MjData(model)
    width=args.width;height=round(width*FIELD[1]/FIELD[0])
    model.vis.global_.offwidth=width;model.vis.global_.offheight=height
    renderer=mujoco.Renderer(model,width=width,height=height,max_geom=10000)
    camera=mujoco.MjvCamera();mujoco.mjv_defaultCamera(camera)
    camera.lookat[:]=LOOKAT;camera.distance=6;camera.elevation=-60;camera.azimuth=90
    option=mujoco.MjvOption();option.geomgroup[:]=[1,0,1,0,0,0]
    robot_ids=np.flatnonzero(model.geom_group==2)
    rank=np.argsort(np.argsort(d['costs'],kind='stable'),kind='stable')/(len(d['costs'])-1)
    selected=int(d['selected_index'])

    def scene_geom(kind,size,position,rgba):
        scene=renderer.scene
        g=scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g,kind,np.asarray(size,float),np.asarray(position,float),
                          np.eye(3).ravel(),np.asarray(rgba,float))
        g.emission=.25
        scene.ngeom+=1
        return g

    def line(points,color,radius):
        for first,second in zip(points[:-1],points[1:]):
            if np.linalg.norm(second-first)<1e-8:continue
            g=scene_geom(mujoco.mjtGeom.mjGEOM_CAPSULE,[radius,0,0],[0,0,0],[*color,1.])
            mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_CAPSULE,radius,
                                [*first,.003],[*second,.003])

    def prepare(time,*,trail_end=None,predictions=True):
        i=int(np.argmin(abs(a['time']-time)))
        state.qpos[:]=a['q'][i];state.qvel[:]=a['v'][i]
        state.time=float(a['time'][i]);mujoco.mj_forward(model,state)
        renderer.update_scene(state,camera=camera,scene_option=option)
        for c in renderer.scene.camera:
            c.pos[:]=LOOKAT-FORWARD*6;c.forward[:]=FORWARD;c.up[:]=UP
            c.orthographic=1;c.frustum_near=.1;c.frustum_far=30
            c.frustum_top=FIELD[1]/2;c.frustum_bottom=-FIELD[1]/2
            c.frustum_width=FIELD[0]/2;c.frustum_center=0
        # Reference and decorations are depth-tested world geometry at the floor.
        reference=rgb('#F28E2B')
        for x in np.arange(0,2.401,.065):
            scene_geom(mujoco.mjtGeom.mjGEOM_CYLINDER,[.011,.001,0],[x,0,.002],[*reference,1])
        phase=np.linspace(0,2*np.pi,45)
        ring=np.array([np.cos(phase),np.sin(phase)]).T*.08
        line(ring,reference,.004)
        phases=np.pi/2+np.arange(11)*np.pi/5
        radii=np.where(np.arange(11)%2==0,.145,.065)
        star=a['goal']+radii[:,None]*np.c_[np.cos(phases),np.sin(phases)]
        line(star,reference,.006)
        end=time if trail_end is None else trail_end
        route=a['q'][a['time']<=end,:2][::3]
        line(route,rgb('#1F77B4'),.005)
        if predictions:
            for j in np.argsort(d['costs'])[::-1]:line(d['states'][j,:,:2],cost_color(rank[j]),.0022)
            line(d['states'][selected,:,:2],rgb('#1F77B4'),.0055)
        return i

    # Latest pose is opaque; older recorded poses are faded at their true locations.
    prepare(10.,trail_end=10.)
    composite=renderer.render().copy().astype(float)
    pose_times=[2.,5.2,7.6,10.]
    alphas=[.24,.48,.82,1.]
    pose_checks=[]
    for t,alpha in zip(pose_times[:-1],alphas[:-1]):
        i=prepare(t,trail_end=10.)
        image=renderer.render().copy()
        renderer.enable_segmentation_rendering()
        segmentation=renderer.render().copy()
        renderer.disable_segmentation_rendering()
        mask=(segmentation[:,:,1]==mujoco.mjtObj.mjOBJ_GEOM)&np.isin(segmentation[:,:,0],robot_ids)
        assert mask.any()
        composite[mask]=(1-alpha)*composite[mask]+alpha*image[mask]
        ys,xs=np.nonzero(mask)
        pose_checks.append(dict(time_s=float(a['time'][i]),alpha=alpha,
                               pixel_bounds=[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())]))
    Image.fromarray(np.uint8(np.clip(composite,0,255))).save(args.output/'humanoid_motion.png')
    # Actual moving humanoid frames for later video editing, with the same camera.
    frames=args.output/'animation';frames.mkdir(exist_ok=True)
    for i,t in enumerate(np.unique(np.r_[np.linspace(0,10,41),7.6])):
        prepare(float(t),predictions=7.6<=t<=8.6)
        Image.fromarray(renderer.render().copy()).save(frames/f'frame_{i:03d}.png')
    renderer.close()
    info=dict(width_px=width,height_px=height,field_m=FIELD.tolist(),lookat=LOOKAT.tolist(),
        camera_forward=FORWARD.tolist(),camera_up=UP.tolist(),pose_times_s=pose_times,
        pose_alphas=alphas,pose_bounds=pose_checks,prediction_time_s=7.6,
        prediction_horizon_s=1.,candidate_count=len(d['costs']),selected_index=selected,
        selected_endpoint=d['states'][selected,-1,:2].tolist(),
        body_positions=[a['q'][int(np.argmin(abs(a['time']-t))),:3].tolist() for t in pose_times],
        animation_times_s=np.unique(np.r_[np.linspace(0,10,41),7.6]).tolist(),
        simulation_data_sha256=hashlib.sha256((args.run/'simulation.npz').read_bytes()).hexdigest(),
        ground_overlay='Depth-tested 3D decorative geometry at z=0.002-0.003 m to prevent floor z-fighting; no elevation or camera fitting.',
        pose_method='Native MuJoCo RGB and segmentation masks at original logged qpos. Earlier robot pixels alpha-composited at identical camera coordinates; no pose translation, scaling or synthesis.',
        materials='Original MuJoCo robot, floor, lighting, and textures. The physical obstacle has its recorded green material.',
        simulation=report)
    (args.output/'scene.json').write_text(json.dumps(info,indent=2)+'\n')
    print(args.output,flush=True)


if __name__=='__main__':main()
