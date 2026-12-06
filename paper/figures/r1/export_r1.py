#!/usr/bin/env python3
"""Export independent, consistently styled R1 panels and editing animations.

MPLCONFIGDIR=/tmp/r1-mpl-cache python paper/figures/r1/export_r1.py

Static PDFs use the RSS template's Times font. Animated raster frames use the
matching Nimbus Roman face. Source media and numerical measurements are unchanged.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

os.environ.setdefault("MPLCONFIGDIR", "/tmp/r1-mpl-cache")
import build_r1 as data
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from paper_style import STYLE, COLORS, REFERENCE, apply_style, reference_kwargs, legend_handles

PLOT_KINDS = ("trajectory_tracking", "position_error", "heading_error")


def panel_label(ax, text, photo=False):
    if text:
        return ax.text(.035,.965,text,transform=ax.transAxes,ha="left",va="top",
            fontsize=STYLE["fonts"]["panel_label_pt"],color="white" if photo else COLORS["text"],
            bbox=dict(facecolor="black",edgecolor="none",alpha=.40,pad=1.5) if photo else None,zorder=20)


def save_static(fig,name,out,*,png_height=None):
    """Export only the approved vector and raster version of each figure."""
    fig.savefig(out/f"{name}.pdf",backend="pgf",dpi=STYLE["exports"]["paper_dpi"])
    scale=["-scale-to",str(STYLE["exports"]["png_width_px"])] if png_height is None else ["-scale-to-x","-1","-scale-to-y",str(png_height)]
    subprocess.run(["pdftoppm","-singlefile",*scale,
                    "-png",str(out/f"{name}.pdf"),str(out/name)],check=True,stdout=subprocess.DEVNULL)


def nan_trace(r,metric,duration):
    active=(r["t"]>=0)&(r["t"]<=duration)
    if metric=="trajectory":values=r["pose"][:,:2]
    elif metric=="position":values=np.c_[r["t"],np.linalg.norm(r["error"][:,:2],axis=1)*100]
    else:values=np.c_[r["t"],np.abs(np.degrees(r["error"][:,2]))]
    times=[];points=[]
    for ids in np.split(np.flatnonzero(active),np.flatnonzero(np.diff(r["t"][active])>.10000001)+1):
        if not len(ids):continue
        if points:times.append(np.array([r["t"][ids[0]]-.000001]));points.append(np.full((1,2),np.nan))
        times.append(r["t"][ids]);points.append(values[ids])
    return np.concatenate(times),np.concatenate(points)


def make_plot(kind,runs,metrics):
    """Three independent plots, with compact upper-right legends and no letters."""
    if kind not in PLOT_KINDS:
        raise ValueError(f"Unknown quantitative plot: {kind}")
    trajectory=kind=="trajectory_tracking"
    fig=plt.figure(figsize=(3.45,3.15 if trajectory else 2.15))
    duration=metrics["duration_s"]
    if trajectory:
        ax=fig.add_axes([.18,.15,.78,.81]);ax.set_aspect("equal",adjustable="box")
        ax.set(xlim=(.02,1.98),ylim=(-.86,1.02),xlabel="$x$ (m)",ylabel="$y$ (m)")
        ax.set_xticks([.25,1.,1.75]);ax.set_yticks([-.75,0,.75])
        q,_=runs["kcf"]["path"].reference(np.linspace(0,duration,8000)+runs["kcf"]["path"].task_start)
        ax.plot(q[:,0],q[:,1],**reference_kwargs(),zorder=4)
        axes=[ax];types=["trajectory"]
    else:
        axes=[fig.add_axes([.19,.23,.78,.73])]
        types=["position" if kind=="position_error" else "heading"]
    records=[]
    for ax,metric in zip(axes,types):
        ax.grid(False)
        if metric!="trajectory":
            ax.set_xlim(0,duration);ax.set_xticks([0,20,40,60,80,100])
            if metric=="position":ax.set(ylim=(0,20),yticks=[0,10,20],ylabel="Position error (cm)")
            else:ax.set(ylim=(0,12),yticks=[0,5,10],ylabel=r"Heading error ($^\circ$)")
            ax.set_xlabel("Task time (s)")
        for key,r in runs.items():
            t,xy=nan_trace(r,metric,duration)
            line,=ax.plot(xy[:,0],xy[:,1],color=COLORS[key],lw=.85,zorder=3)
            marker,=ax.plot([],[],"o",color=COLORS[key],ms=3.,mew=0,zorder=5)
            records.append((line,marker,t,xy))
    handles,labels=legend_handles(include_reference=trajectory)
    if trajectory:
        # Matplotlib fills columns; this order displays KCF/SI on row one,
        # with Reference on row two.
        order=[0,2,1];handles=[handles[i] for i in order];labels=[labels[i] for i in order]
    legend=axes[0].legend(handles,labels,ncol=2 if trajectory else 1,loc="upper right")
    legend.get_frame().set_linewidth(STYLE["legend"]["border_linewidth_pt"])
    return fig,None,records


def write_frame(fig,path,width):
    # GIF labels and frame labels use the same Times-family face as the PDFs.
    fig.set_dpi(width/fig.get_figwidth());fig.canvas.draw()
    array=np.asarray(fig.canvas.buffer_rgba())[:,:,:3]
    Image.fromarray(array).save(path,compress_level=3)


def encode_gif(frames,gif,fps,*,height=None):
    """One shared palette avoids changing colors between animation frames."""
    palette=frames/"palette.png"
    common=["ffmpeg","-hide_banner","-loglevel","error","-threads","2",
            "-framerate",str(fps),"-i",str(frames/"frame_%04d.png")]
    width=STYLE["exports"]["gif_width_px"]
    scale=f"scale={width}:-2:flags=lanczos" if height is None else f"scale=-2:{height}:flags=lanczos"
    subprocess.run(common+["-vf",f"{scale},palettegen=stats_mode=diff",
        "-filter_threads","1","-frames:v","1","-y",str(palette)],check=True)
    subprocess.run(common+["-i",str(palette),"-lavfi",
        f"[0:v]{scale}[v];[v][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
        "-filter_complex_threads","1","-loop","0","-y",str(gif)],check=True)
    palette.unlink()


def animate_plot(fig,records,name,runs,metrics,out,*,frame_height=None,gif_height=None):
    frames=out/"frames"/name;frames.mkdir(parents=True,exist_ok=True)
    fps=STYLE["exports"]["gif_fps"];speed=STYLE["exports"]["plot_animation_speedup"]
    n=math.ceil(metrics["duration_s"]/speed*fps)+1
    clock=np.linspace(0,metrics["duration_s"],n)
    frame_width=STYLE["exports"]["animation_width_px"] if frame_height is None else round(frame_height*fig.get_figwidth()/fig.get_figheight())
    for i,t in enumerate(clock):
        for line,marker,times,xy in records:
            upto=np.searchsorted(times,t,side="right")
            line.set_data(xy[:upto,0],xy[:upto,1])
            if upto and np.isfinite(xy[upto-1]).all() and t-times[upto-1]<=.10000001:
                marker.set_data(xy[upto-1:upto,0],xy[upto-1:upto,1])
            else:marker.set_data([],[])
        write_frame(fig,frames/f"frame_{i:04d}.png",frame_width)
    encode_gif(frames,out/f"{name}.gif",fps,height=gif_height)
    data.write_json(frames/"timing.json",{"fps":fps,"task_time_s":clock.tolist(),
       "requested_speedup":speed,"source_task_duration_s":metrics["duration_s"],
       "no_interpolation_across_feedback_gaps":True})
    return {"gif":f"{name}.gif","frames":f"frames/{name}","frames_count":n,
            "fps":fps,"task_time_range_s":[0,metrics["duration_s"]],"speedup":speed}


def prepare_backgrounds(cache):
    annotations=json.loads(Path(__file__).with_name("calibration_annotations.json").read_text())
    result={}
    for key in ("kcf","si"):
        arrays=[data.cv2.imread(str(cache/"calibration_frames"/f"{key}_{r['video_s']:03d}.png")) for r in annotations[key]]
        result[key]=np.median(arrays,axis=0).astype(np.uint8)
    return result


def hardware_strip(key,r,calibration,background,cache,out):
    count=len(data.TASK_SNAPSHOTS)
    fig=plt.figure(figsize=(7.,1.0));left,gap=.006,.006;width=(1-2*left-(count-1)*gap)/count
    height=width*(data.CROP[3]-data.CROP[1])/(data.CROP[2]-data.CROP[0])*7/fig.get_figheight()
    source=[]
    for i,t in enumerate(data.TASK_SNAPSHOTS):
        requested=r["task_start_state_s"]+t+calibration["video_minus_state_s"][key]
        rec=data.extract(r["video"],requested,cache/"full_task_source_frames"/f"{key}_{t:03.0f}s.png")
        image=np.asarray(Image.open(rec["source_frame"]).convert("RGB"))
        ax=fig.add_axes([left+i*(width+gap),(1-height)/2,width,height])
        time=rec["source_pts_s"]-calibration["video_minus_state_s"][key]-r["task_start_state_s"]
        data.frame_graphics(ax,image,key,time,r,calibration,background)
        if i==0:panel_label(ax,"(a)" if key=="kcf" else "(b)",photo=True)
        ax.text(.965,.035,rf"$t\!\approx\!{t:.0f}$ s",transform=ax.transAxes,ha="right",va="bottom",
                color="white",fontsize=STYLE["fonts"]["tick_pt"],bbox=dict(facecolor="black",edgecolor="none",alpha=.4,pad=1.5),zorder=20)
        source.append(dict(rec,approximate_task_s=t,crop_original_pixels=data.CROP))
        # Individual snapshots let the manuscript arrange the six times freely.
        single=plt.figure(figsize=(3.45,3.45*(data.CROP[3]-data.CROP[1])/(data.CROP[2]-data.CROP[0])))
        single_ax=single.add_axes([0,0,1,1])
        data.frame_graphics(single_ax,image,key,time,r,calibration,background)
        single_ax.text(.965,.035,rf"$t\!\approx\!{t:.0f}$ s",transform=single_ax.transAxes,
            ha="right",va="bottom",color="white",fontsize=STYLE["fonts"]["tick_pt"],
            bbox=dict(facecolor="black",edgecolor="none",alpha=.4,pad=1.5),zorder=20)
        snapshots=out/"snapshots";snapshots.mkdir(exist_ok=True)
        save_static(single,f"hardware_{key}_t{t:03.0f}",snapshots)
        plt.close(single)
    save_static(fig,f"hardware_{key}",out)
    plt.close(fig)
    return source


def hardware_raster(image,key,t,r,calibration,background,width):
    """Native-source photo with the same flat graphics, without upsampling a preview."""
    small=data.cv2.resize(image[:,:,::-1],(960,540))
    diff=data.cv2.cvtColor(data.cv2.absdiff(small,background),data.cv2.COLOR_BGR2GRAY)
    foreground=data.cv2.dilate((diff>28).astype(np.uint8)*255,np.ones((3,3),np.uint8));foreground[:325]=0
    x0,y0,x1,y1=data.CROP;height=round(width*(y1-y0)/(x1-x0))
    canvas=np.array(Image.fromarray(image).crop(data.CROP).resize((width,height),Image.LANCZOS))
    def pixels(points):
        return np.rint((points*4-np.array([x0,y0]))*width/(x1-x0)).astype(np.int32)
    def rgb(color):return tuple(int(color[i:i+2],16) for i in (1,3,5))
    dots=data.ground_dots(r["path"].waypoint_poses[::4,:2],key,calibration,foreground)
    overlay=canvas.copy()
    data.cv2.fillPoly(overlay,[pixels(poly) for poly in dots],rgb(COLORS["reference"]),lineType=data.cv2.LINE_AA)
    canvas=data.cv2.addWeighted(overlay,REFERENCE["ground_alpha"],canvas,1-REFERENCE["ground_alpha"],0)
    overlay=canvas.copy()
    active=(r["t"]>=0)&(r["t"]<=t)
    for xy in data.line_segments(r["t"],r["pose"][:,:2],active):
        uv=data.visible_polyline(data.floor_projection(xy,key,calibration),foreground)
        valid=np.isfinite(uv).all(axis=1)
        indices=np.flatnonzero(valid)
        for part in np.split(indices,np.flatnonzero(np.diff(indices)>1)+1):
            if len(part)>1:
                data.cv2.polylines(overlay,[pixels(uv[part])],False,rgb(COLORS[key]),
                                  max(1,round(.85*width/3.45/72)),lineType=data.cv2.LINE_AA)
    canvas=data.cv2.addWeighted(overlay,.88,canvas,.12,0)
    im=Image.fromarray(canvas).convert("RGBA")
    text_layer=Image.new("RGBA",im.size,(0,0,0,0));draw=ImageDraw.Draw(text_layer)
    scale=width/3.45/72
    font_file=font_manager.findfont(font_manager.FontProperties(family=STYLE["fonts"]["raster_family"]))
    label_font=ImageFont.truetype(font_file,round(STYLE["fonts"]["panel_label_pt"]*scale))
    time_font=ImageFont.truetype(font_file,round(STYLE["fonts"]["tick_pt"]*scale))
    for text,font,right in [("(a)" if key=="kcf" else "(b)",label_font,False),(f"t \u2248 {t:.1f} s",time_font,True)]:
        box=draw.textbbox((0,0),text,font=font);tw=box[2]-box[0];th=box[3]-box[1]
        x=width*.965-tw if right else width*.035
        y=height*.965-th if right else height*.035
        pad=round(1.5*scale)
        draw.rectangle((x-pad,y-pad,x+tw+pad,y+th+pad),fill=(0,0,0,102))
        draw.text((x,y-box[1]),text,font=font,fill="white")
    return Image.alpha_composite(im,text_layer).convert("RGB")


def animate_hardware(key,r,calibration,background,out,cache):
    fps=STYLE["exports"]["gif_fps"];start,end=data.TASK_SNAPSHOTS[0],data.TASK_SNAPSHOTS[-1]
    speed=STYLE["exports"]["hardware_animation_speedup"]
    sources=cache/"video_samples"/f"{key}_full_task";sources.mkdir(parents=True,exist_ok=True)
    n=math.ceil((end-start)/speed*fps)+1;pattern=sources/"frame_%04d.jpg"
    step=(end-start)/(n-1)
    first=r["task_start_state_s"]+start+calibration["video_minus_state_s"][key]
    timing=sources/"timing.json"
    existing=sorted(sources.glob("frame_*.jpg"))
    native=bool(existing) and Image.open(existing[0]).size==(3840,2160)
    cache_info=json.loads(timing.read_text()) if timing.exists() else {}
    if len(existing)!=n or not native or cache_info.get("requested_source_start_s")!=first or cache_info.get("sample_step_s")!=step:
        # Preserve absolute source PTS, selecting the first decoded frame at/after
        # each requested time. This avoids an unrecorded resampling half-step.
        selected=f"select=gte(t\\,{first}+selected_n*{step}),showinfo"
        proc=subprocess.run(["ffmpeg","-hide_banner","-loglevel","info","-threads","2",
            "-ss",str(first),"-t",str(end-start+.1),"-copyts","-i",str(r["video"]),"-an","-sn","-dn",
            "-vf",selected,"-filter_threads","1","-frames:v",str(n),"-vsync","0",
            "-q:v","2","-start_number","0","-y",str(pattern)],check=True,capture_output=True,text=True)
        pts=[float(s) for s in re.findall(r"pts_time:([\d.]+)",proc.stderr)]
        if len(pts)!=n:raise RuntimeError(f"Expected {n} source PTS values, got {len(pts)}")
        data.write_json(timing,{"requested_source_start_s":first,"sample_step_s":step,"source_pts_s":pts})
    pts=json.loads(timing.read_text())["source_pts_s"]
    paths=sorted(sources.glob("frame_*.jpg"))
    if len(paths)!=n:raise RuntimeError(f"Expected {n} video frames, got {len(paths)}")
    # The physical footage is never synthesized. Only floor graphics and labels
    # are redrawn; task times below come from the decoded source PTS.
    frames=out/"frames"/f"hardware_{key}";frames.mkdir(parents=True,exist_ok=True)
    for path in frames.glob("frame_*.png"):path.unlink()
    clock=np.asarray(pts)-calibration["video_minus_state_s"][key]-r["task_start_state_s"]
    for i,path in enumerate(paths):
        t=float(clock[i])
        image=np.asarray(Image.open(path).convert("RGB"))
        im=hardware_raster(image,key,t,r,calibration,background,STYLE["exports"]["animation_width_px"])
        im.save(frames/f"frame_{i:04d}.png",compress_level=3)
    encode_gif(frames,out/f"hardware_{key}.gif",fps)
    data.write_json(frames/"timing.json",{"fps":fps,"approximate_task_time_s":clock.tolist(),
        "source_pts_s":pts,"speedup":speed,"video_minus_state_s_estimated":calibration["video_minus_state_s"][key]})
    # Full-frame samples for visual review retain the source scene boundaries.
    sheet=Image.new("RGB",(1920,1080),"white")
    for j,i in enumerate(np.linspace(0,n-1,12,dtype=int)):
        im=Image.open(paths[i]).resize((480,270),Image.LANCZOS)
        sheet.paste(im,((j%4)*480,(j//4)*270))
    reviews=cache/"reviews";reviews.mkdir(exist_ok=True)
    sheet.save(reviews/f"{key}_motion_source_review.jpg",quality=93)
    return {"gif":f"hardware_{key}.gif","frames":f"frames/hardware_{key}",
            "frames_count":n,"fps":fps,"approximate_task_time_range_s":[float(clock[0]),float(clock[-1])],"speedup":speed,
            "source_video":str(r["video"]),"decoded_source_dimensions_px":[3840,2160],
            "registration":"estimated, not synchronized ground truth"}


def bundle(out):
    # PNG frames are intentionally separate from the compact paper-panel bundle.
    with zipfile.ZipFile(out/"r1_panels.zip","w",compression=zipfile.ZIP_STORED) as z:
        for suffix in ("*.pdf","*.png","*.gif","README.txt"):
            for path in out.glob(suffix):
                if "review" not in path.name:z.write(path,path.name)
        for folder in ("snapshots","latex","metadata"):
            for path in sorted((out/folder).rglob("*")):
                if path.is_file():z.write(path,str(path.relative_to(out)))
    with zipfile.ZipFile(out/"r1_png_sequences.zip","w",compression=zipfile.ZIP_STORED) as z:
        for path in sorted((out/"frames").rglob("*")):
            if path.is_file() and path.name!="palette.png":z.write(path,str(path.relative_to(out)))


def organize_support(out):
    """Keep approved graphics visible, with documentation in separate folders."""
    for pattern in ("*.json","*.txt","*.tex"):
        for path in out.glob(pattern):
            if path.name=="README.txt":continue
            folder="latex" if path.suffix==".tex" or path.name=="caption_notes.txt" else "metadata"
            target=out/folder/path.name;target.parent.mkdir(exist_ok=True)
            path.replace(target)
    (out/"README.txt").write_text(
        "R1 FINAL FIGURES\n\n"
        "The five approved figures are in this folder as PDF, PNG, and GIF:\n"
        "  hardware_kcf       six hardware snapshots, panel (a)\n"
        "  hardware_si        six hardware snapshots, panel (b)\n"
        "  trajectory_tracking\n  position_error\n  heading_error\n\n"
        "Use the PDFs in Overleaf. The three quantitative plots have upper-right\n"
        "two-row legends and no panel letters. Hardware timestamps are bottom right.\n\n"
        "snapshots/  The 12 approved photographs, each as a separate PDF and PNG.\n"
        "frames/     Final numbered PNG sequences and timing for later video editing.\n"
        "latex/      Import snippets and caption notes.\n"
        "metadata/   Metrics, style, provenance, and validation records.\n\n"
        "r1_panels.zip         Figures, GIFs, individual snapshots, and documentation.\n"
        "r1_png_sequences.zip  Numbered PNG sequences and timing records.\n\n"
        "Animations play at approximately 10x speed.\n"
        "Calibration and reproduction inputs are kept separately in ../_working/.\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,default=Path.home()/"Desktop/RSS2027")
    parser.add_argument("--cache",type=Path,default=data.ROOT/"data/data/paper_r1/_working")
    parser.add_argument("--output",type=Path,default=data.ROOT/"data/data/paper_r1/final")
    parser.add_argument("--skip-animations",action="store_true")
    scope=parser.add_mutually_exclusive_group()
    scope.add_argument("--hardware-only",action="store_true",help="Refresh hardware media while retaining existing plot assets")
    scope.add_argument("--plots-only",action="store_true",help="Refresh the three plots while retaining existing hardware assets")
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    apply_style(plt);runs=data.load_runs(args.data_root);metrics=data.common_metrics(runs)
    data.write_json(out/"metrics.json",metrics);data.write_json(out/"style.json",STYLE)
    index_path=out/"metadata"/"asset_index.json"
    if not index_path.exists():index_path=out/"asset_index.json"
    previous=json.loads(index_path.read_text()) if index_path.exists() else {}
    animations=dict(previous.get("animations",{}));animations.pop("tracking_errors",None)
    sources=previous.get("snapshots",{}) if args.plots_only else {}
    calibration=json.loads((args.cache/"calibration.json").read_text())
    # Hardware animations use PIL/OpenCV, independently of the main-thread
    # Matplotlib figures. Decode the two source movies while static assets render.
    with ThreadPoolExecutor(max_workers=2) as workers:
        pending={}
        if not args.plots_only:
            backgrounds=prepare_backgrounds(args.cache)
            if not args.skip_animations:
                pending={workers.submit(animate_hardware,key,r,calibration,backgrounds[key],out,args.cache):key
                         for key,r in runs.items()}
            for key,r in runs.items():
                sources[key]=hardware_strip(key,r,calibration,backgrounds[key],args.cache,out)
                print("Static hardware panel:",key,flush=True)
        for kind in (() if args.hardware_only else PLOT_KINDS):
            fig,_,records=make_plot(kind,runs,metrics)
            save_static(fig,kind,out)
            print("Static plot:",kind,flush=True)
            if not args.skip_animations:
                animations[kind]=animate_plot(fig,records,kind,runs,metrics,out)
                print("GIF and PNG sequence:",kind,flush=True)
            plt.close(fig)
        for job in as_completed(pending):
            key=pending[job];animations[f"hardware_{key}"]=job.result()
            print("Hardware GIF and PNG sequence:",key,flush=True)
    for name in ("include_r1.tex","include_plots.tex","caption_notes.txt"):
        src=Path(__file__).with_name(name)
        if src.exists():shutil.copyfile(src,out/name)
    data.write_json(out/"asset_index.json",{
      "format":"three independent quantitative plots with legends and no panel letters; hardware strips retain letters and timestamps",
      "palette":STYLE["colors"],"style_source":str(data.ROOT/"paper/figures/style.json"),
      "font":"Times via pdflatex; matching Nimbus Roman in GIF/PNG animation frames",
      "labels":{"hardware_kcf":"(a)","hardware_si":"(b)",**{kind:None for kind in PLOT_KINDS}},
      "legends":{"trajectory_tracking":["KCF","SI","Reference"],
                 "position_error":["KCF","SI"],"heading_error":["KCF","SI"]},
      "legend_placement":"upper right, two rows, thin border; no data occlusion",
      "hardware_timestamp_placement":"bottom right, clear of robot",
      "snapshot_task_times_s":data.TASK_SNAPSHOTS,
      "snapshot_selection":"start, four subsequent star vertices, and return after the reference completes; same times for both controllers",
      "reference_completion_task_s":metrics["duration_s"],
      "asset_paths_relative_to":"parent of metadata/",
      "snapshots":sources,"animations":animations,"ground_plane_z_m":REFERENCE["ground_z_m"],
      "reference_graphics":"black dotted; photographs use projected flat XY disks without outline, glow, or shadow",
      "calibration_scope":calibration["scope"],"metrics_independent_of_camera":True,
      "source_script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      "visual_review":"required after regeneration"})
    organize_support(out);bundle(out)
    print("Independent R1 assets:",out,flush=True)


if __name__=="__main__":main()
