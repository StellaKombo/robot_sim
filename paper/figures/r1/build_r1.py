#!/usr/bin/env python3
"""Reproduce R1 from immutable hardware traces and source video frames.

Run with the system Python (numpy/scipy/cv2/matplotlib/Pillow available):
  MPLCONFIGDIR=/tmp/r1-mpl-cache python paper/figures/r1/build_r1.py

MuJoCo geometry is computed by --geometry-python. No controller code is changed.
Ground overlays use an estimated camera projection; all reported metrics use
measured world-frame feedback, independently of the video registration.
"""

import json
import os
from pathlib import Path
import re
import subprocess
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/r1-mpl-cache")
import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import PolyCollection
import numpy as np
from PIL import Image
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "paper/figures"))
from paper_style import COLORS, REFERENCE
sys.path.insert(0, str(ROOT / "deploy_robot"))
from kcf_mpc.reference import PlanarReference

BLUE, RED, TARGET = COLORS["kcf"], COLORS["si"], COLORS["reference"]
METHODS = {"kcf": ("gi5v7owx", "kcf_star.MOV", BLUE),
           "si": ("f81848i6", "SI_star.MOV", RED)}
# Start, each of the four other star vertices, then return after task completion.
# Chosen by reference progress, identically for both controllers.
TASK_SNAPSHOTS = [1., 17., 37., 57., 77., 100.]
CROP = [960, 520, 2600, 1880]  # original 3840x2160 pixels; identical for both videos
GEOMETRY_CODE = r'''
import sys,numpy as np,mujoco
from scipy.spatial.transform import Rotation
model=mujoco.MjModel.from_xml_path(sys.argv[1]); data=mujoco.MjData(model)
head=next(i for i in range(model.ngeom) if model.geom_dataid[i]>=0 and
 mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_MESH,int(model.geom_dataid[i]))=='head_link')
left=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'left_ankle_pitch_link')
right=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'right_ankle_pitch_link')
a=np.load(sys.argv[2],allow_pickle=False); s=a['measured_observation'].astype(float)
angles=np.c_[np.arctan2(-s[:,9],-s[:,10]),np.arcsin(np.clip(s[:,8],-1,1)),a['measured_heading_world']]
q=Rotation.from_euler('xyz',angles).as_quat()[:,[3,0,1,2]]; points=np.empty((len(s),2,3))
for i,row in enumerate(s):
 data.qpos[:3]=[*row[:2],row[7]];data.qpos[3:7]=q[i];data.qpos[7:]=row[11:40]
 mujoco.mj_forward(model,data)
 points[i]=[data.geom_xpos[head],(data.xpos[left]+data.xpos[right])/2]
np.savez_compressed(sys.argv[3],state_time=a['state_time'],points=points)
'''


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def extract(video, t, destination, width=None):
    """Decode the first source frame at/after t and retain its actual source PTS."""
    if destination.exists() and destination.with_suffix(".json").exists():
        cached=json.loads(destination.with_suffix(".json").read_text())
        if cached["source"]==str(video) and abs(cached["requested_video_s"]-t)<1e-6:
            return cached
    destination.parent.mkdir(parents=True, exist_ok=True)
    vf = "showinfo" if width is None else f"scale={width}:-1,showinfo"
    command = ["ffmpeg", "-hide_banner", "-loglevel", "info", "-threads", "2",
               "-ss", str(t), "-copyts", "-i", str(video), "-map", "0:v:0",
               "-an", "-sn", "-dn", "-vf", vf, "-filter_threads", "1",
               "-frames:v", "1", "-vsync", "0", "-y", str(destination)]
    p = subprocess.run(command, check=True, capture_output=True, text=True)
    record = {"source": str(video), "requested_video_s": float(t),
              "source_pts_s": float(re.search(r"pts_time:([\d.]+)", p.stderr).group(1)),
              "source_frame": str(destination)}
    write_json(destination.with_suffix(".json"), record)
    return record


def load_runs(data_root):
    runs = {}
    for key, (name, video, color) in METHODS.items():
        path = data_root / "live_traces" / f"mpc_trace_{name}.npz"
        a = np.load(path, allow_pickle=False)
        settings = json.loads(str(a["metadata"]))["settings"]
        s = a["measured_observation"].astype(float)
        p = PlanarReference(settings)
        p.set_initial_pose([*s[0, :2], a["measured_heading_world"][0]])
        origin = float(a["state_time"][0])
        task = a["state_time"] - origin - p.task_start
        pose = np.c_[s[:, :2], a["measured_heading_world"]]
        ref, _ = p.reference(task + p.task_start)
        err = pose - ref
        err[:, 2] = np.arctan2(np.sin(err[:, 2]), np.cos(err[:, 2]))
        queries = a["plan_start_time"][:, None] + settings["prediction_sample_period"] * np.arange(1, settings["horizon"] + 1) - origin
        horizon_error = float(np.max(np.abs(p.track(*p.reference(queries)) - a["reference"])))
        if horizon_error > 1e-10:
            raise ValueError(f"Cannot reconstruct the recorded reference clock: {path}")
        assert np.all(np.diff(a["state_time"]) > 0)
        runs[key] = dict(a=a, path=p, t=task, pose=pose, error=err, source=path,
                         video=data_root / "videos" / video, color=color,
                         task_start_state_s=origin+p.task_start,
                         horizon_max_error=horizon_error)
    return runs


def common_metrics(runs):
    duration = float(runs["kcf"]["path"].task_end - runs["kcf"]["path"].task_start)
    knots = np.unique(np.concatenate([[0., duration], np.arange(0., duration, .001)] +
                     [r["t"][(r["t"]>0)&(r["t"]<duration)] for r in runs.values()]))
    dt = np.diff(knots); mid = .5*(knots[:-1]+knots[1:]); valid = np.ones(len(dt), bool)
    errors = {}
    for key, r in runs.items():
        j = np.searchsorted(r["t"], mid, side="right")-1
        inside = (j>=0)&(j<len(r["t"])-1); j=np.clip(j,0,len(r["t"])-2)
        valid &= inside & (np.diff(r["t"])[j] <= .10000001)
        measured = np.column_stack([np.interp(knots,r["t"],r["pose"][:,i]) for i in range(3)])
        ref, _ = r["path"].reference(knots+r["path"].task_start)
        e = measured-ref; e[:,2]=np.arctan2(np.sin(e[:,2]),np.cos(e[:,2]))
        errors[key] = np.c_[np.sum(e[:,:2]**2,axis=1),e[:,2]**2]
    seconds = float(dt[valid].sum()); values = {}
    for key,e in errors.items():
        v=np.sqrt(np.sum(.5*(e[:-1]+e[1:])[valid]*dt[valid,None],axis=0)/seconds)
        values[key]={"position_rmse_cm":float(v[0]*100),"heading_rmse_deg":float(np.degrees(v[1]))}
    values["position_reduction_percent"] = 100*(1-values["kcf"]["position_rmse_cm"]/values["si"]["position_rmse_cm"])
    values["heading_reduction_percent"] = 100*(1-values["kcf"]["heading_rmse_deg"]/values["si"]["heading_rmse_deg"])
    return {"duration_s":duration,"common_valid_s":seconds,"coverage_percent":100*seconds/duration,
            "metrics":values,"n_per_controller":1,"max_interpolation_bracket_s":.1,
            "method":"Time integral of squared same-time Euclidean XY and wrapped heading errors; identical valid intervals; no extrapolation or time warp; startup staging and final hold excluded",
            "scope":"Separately tuned KCF and SI hardware controllers; gains and iCEM settings differ. Not an isolated predictor ablation."}


def project_xyz(xyz, z):
    K=np.array([[np.exp(z[6]),0,480.],[0,np.exp(z[6]),270.],[0,0,1.]])
    return cv2.projectPoints(np.asarray(xyz,float).reshape(-1,3),z[:3],z[3:6],K,None)[0][:,0]


def geometry_at(geometry, time):
    return np.stack([np.column_stack([np.interp(time,geometry["state_time"],geometry["points"][:,i,j])
                                     for j in range(3)]) for i in range(2)],axis=1)


def calibrate(runs, out, geometry_python):
    cv2.setRNGSeed(0)
    annotations=json.loads(Path(__file__).with_name("calibration_annotations.json").read_text())
    frames={}; geometries={}
    for key,r in runs.items():
        geometry_path=out/f"geometry_{key}.npz"
        if not geometry_path.exists():
            subprocess.run([geometry_python,"-c",GEOMETRY_CODE,
                            str(ROOT/"deploy_robot/models/g1/g1_29dof_mode11_scene.xml"),
                            str(r["source"]),str(geometry_path)],check=True)
        geometries[key]=np.load(geometry_path)
        rows=[]
        for row in annotations[key]:
            dst=out/"calibration_frames"/f"{key}_{row['video_s']:03d}.png"
            record=extract(r["video"],row["video_s"],dst,width=960)
            rows.append(record)
        frames[key]=rows
    # Register the cameras using only static background pixels. Robot and cable
    # locations are excluded; this never fits a controller's path to the target.
    mask=np.full((540,960),255,np.uint8);mask[140:435,200:780]=0
    orb=cv2.ORB_create(5000)
    gray={key:cv2.imread(rows[0]["source_frame"],0) for key,rows in frames.items()}
    k0,d0=orb.detectAndCompute(gray["kcf"],mask);k1,d1=orb.detectAndCompute(gray["si"],mask)
    pairs=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1,d0,k=2)
    pairs=[a for a,b in pairs if a.distance < .7*b.distance]
    si=np.float32([k1[a.queryIdx].pt for a in pairs]); kcf=np.float32([k0[a.trainIdx].pt for a in pairs])
    H,good=cv2.findHomography(si,kcf,cv2.RANSAC,1.5)
    if H is None or good.sum()<30:
        raise ValueError("Insufficient static background registration")
    Hi=np.linalg.inv(H)
    v=np.array([f["source_pts_s"] for f in frames["kcf"]])
    im=np.array([[r["head"],r["ankles"]] for r in annotations["kcf"]],float)
    train_frames=np.ones(len(v),bool);train_frames[[3,7]]=False
    train=np.repeat(train_frames,2)
    def pred(z):
        return project_xyz(geometry_at(geometries["kcf"],v-z[-1]),z).reshape(-1,2,2)
    candidates=[]
    for focal in [500.,700.,1000.,1400.]:
        K=np.array([[focal,0,480],[0,focal,270],[0,0,1.]])
        ok,rv,tv=cv2.solvePnP(geometry_at(geometries["kcf"],v-33).reshape(-1,3),im.reshape(-1,2),K,None)
        if not ok: continue
        initial=np.r_[rv.ravel(),tv.ravel(),np.log(focal),33.]
        fit=least_squares(lambda z:(pred(z)-im).reshape(-1,2)[train].ravel(),initial,
            bounds=(np.r_[np.full(6,-np.inf),np.log(250),31],np.r_[np.full(6,np.inf),np.log(2500),35]),
            loss="soft_l1",f_scale=2,max_nfev=1000)
        candidates.append(fit)
    z=min(candidates,key=lambda fit:fit.cost).x
    error=np.linalg.norm(pred(z)-im,axis=2)
    sv=np.array([f["source_pts_s"] for f in frames["si"]])
    sim=np.array([[r["head"],r["ankles"]] for r in annotations["si"]],float)
    def spred(delta):
        pts=project_xyz(geometry_at(geometries["si"],sv-delta),z)
        return cv2.perspectiveTransform(pts[:,None],Hi)[:,0].reshape(-1,2,2)
    si_fit=least_squares(lambda d:(spred(d[0])-sim).ravel(),[-8.5],bounds=([-11],[-5]),loss="soft_l1",f_scale=2)
    si_error=np.linalg.norm(spred(si_fit.x[0])-sim,axis=2)
    bg_error=np.linalg.norm(cv2.perspectiveTransform(si[:,None],H)[:,0]-kcf,axis=1)
    calibration={"camera_parameters":z.tolist(),"si_to_kcf_960":H.tolist(),
      "video_minus_state_s":{"kcf":float(z[-1]),"si":float(si_fit.x[0])},
      "kcf_fit_radial_rmse_px_960":float(np.sqrt(np.mean(error[train_frames]**2))),
      "kcf_held_out_radial_rmse_px_960":float(np.sqrt(np.mean(error[~train_frames]**2))),
      "si_cross_run_radial_rmse_px_960":float(np.sqrt(np.mean(si_error**2))),
      "static_background_inliers":int(good.sum()),
      "static_background_median_error_px_960":float(np.median(bg_error[good[:,0].astype(bool)])),
      "convention":annotations["coordinate_convention"],
      "scope":"Estimated pinhole projection from manually annotated robot head and ankle landmarks and logged joint geometry; not a surveyed floor calibration. Pose timestamps are approximate in photographs. Metrics are independent of this projection.",
      "held_out_kcf_video_s":[128,168]}
    if calibration["kcf_held_out_radial_rmse_px_960"]>10 or calibration["si_cross_run_radial_rmse_px_960"]>12:
        raise ValueError("Camera projection did not pass held-out checks")
    write_json(out/"calibration.json",calibration)
    # Preserve an explicit, separate internal residual overlay for auditing.
    for key, predictions in [("kcf",pred(z)),("si",spred(si_fit.x[0]))]:
        for i,(f,uv) in enumerate(zip(frames[key],predictions)):
            image=cv2.imread(f["source_frame"])
            for actual,estimated in zip([annotations[key][i]["head"],annotations[key][i]["ankles"]],uv):
                cv2.circle(image,tuple(np.rint(actual).astype(int)),4,(0,255,0),1)
                cv2.drawMarker(image,tuple(np.rint(estimated).astype(int)),(0,0,255),cv2.MARKER_CROSS,8,1)
            cv2.imwrite(str(out/"calibration_frames"/f"check_{key}_{i:02d}.jpg"),image)
    return calibration, frames


def floor_projection(xy,key,calibration):
    z=np.full(len(xy),REFERENCE["ground_z_m"])
    uv=project_xyz(np.c_[xy,z],np.array(calibration["camera_parameters"]))
    if key=="si":
        uv=cv2.perspectiveTransform(uv[:,None],np.linalg.inv(np.array(calibration["si_to_kcf_960"])))[:,0]
    return uv


def line_segments(t, values, mask):
    """Break curves at missing feedback and outside the declared task interval."""
    ids=np.flatnonzero(mask)
    cuts=np.flatnonzero((np.diff(ids)>1)|(np.diff(t[ids])>.10000001))+1
    for part in np.split(ids,cuts):
        if len(part)>1: yield values[part]


def visible_polyline(uv, foreground):
    dense=[]
    for first,second in zip(uv[:-1],uv[1:]):
        n=max(2,int(np.linalg.norm(second-first)*2)+1)
        dense.append(np.linspace(first,second,n))
    if not dense: return np.empty((0,2))
    points=np.concatenate(dense);i=np.rint(points).astype(int)
    inside=(i[:,0]>=0)&(i[:,0]<960)&(i[:,1]>=0)&(i[:,1]<540)
    hide=np.zeros(len(i),bool);hide[inside]=foreground[i[inside,1],i[inside,0]]>0
    points[hide]=np.nan
    return points


def ground_dots(vertices,key,calibration,foreground):
    """Project actual XY disks, giving each dot the floor's perspective shape."""
    centers=[]
    for first,second in zip(vertices[:-1],vertices[1:]):
        length=np.linalg.norm(second-first)
        step=REFERENCE["ground_dot_spacing_m"]
        distances=np.arange(0.,length,step)
        centers.extend(first[None,:]+distances[:,None]/length*(second-first))
    centers=np.asarray(centers)
    phase=np.linspace(0.,2*np.pi,16,endpoint=False)
    disks=centers[:,None,:]+REFERENCE["ground_dot_radius_m"]*np.c_[np.cos(phase),np.sin(phase)][None,:,:]
    projected=floor_projection(disks.reshape(-1,2),key,calibration).reshape(-1,len(phase),2)
    # Omit entire dots where foreground content covers the floor. Nothing in the
    # source photograph is edited, and dots never acquire an outline or shadow.
    pixels=np.rint(np.concatenate([projected,projected.mean(axis=1)[:,None]],axis=1)).astype(int)
    pixels[:,:,0]=np.clip(pixels[:,:,0],0,959);pixels[:,:,1]=np.clip(pixels[:,:,1],0,539)
    visible=~np.any(foreground[pixels[:,:,1],pixels[:,:,0]]>0,axis=1)
    return projected[visible]


def frame_graphics(ax,image,key,task_s,r,calibration,background):
    small=cv2.resize(image[:,:,::-1],(960,540))
    diff=cv2.cvtColor(cv2.absdiff(small,background),cv2.COLOR_BGR2GRAY)
    foreground=cv2.dilate((diff>28).astype(np.uint8)*255,np.ones((3,3),np.uint8))
    foreground[:325]=0
    vertices=r["path"].waypoint_poses[::4,:2]
    ax.imshow(image,extent=(0,960,540,0),interpolation="lanczos",rasterized=True)
    dots=PolyCollection(ground_dots(vertices,key,calibration,foreground),
                        facecolors=TARGET,edgecolors="none",alpha=REFERENCE["ground_alpha"],zorder=3)
    ax.add_collection(dots)
    active=(r["t"]>=0)&(r["t"]<=task_s)
    for xy in line_segments(r["t"],r["pose"][:,:2],active):
        history=visible_polyline(floor_projection(xy,key,calibration),foreground)
        ax.plot(history[:,0],history[:,1],color=r["color"],lw=.85,alpha=.88,zorder=4,
                solid_capstyle="round")
    x0,y0,x1,y1=np.array(CROP)/4
    ax.set(xlim=(x0,x1),ylim=(y1,y0));ax.set_axis_off()



if __name__=="__main__":
    from export_r1 import main
    main()
