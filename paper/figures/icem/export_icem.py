#!/usr/bin/env python3
"""Export a compact iCEM hardware snapshot from validated replayed candidates.

The source photo is unmodified except for a rectangular crop. Projected paths
lie on the calibrated z=0 ground plane and are occluded by the robot silhouette.
The inset repeats the same world-coordinate paths in plan view at equal scale.
No human pixels, new trajectories, collision labels, or timing claims are added.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import zipfile

os.environ.setdefault('MPLCONFIGDIR','/tmp/rss-icem-mpl')
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'paper/figures/r1'))
import export_r1 as shared
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle,Rectangle
from PIL import Image

np,plt,cv2=shared.np,shared.plt,shared.data.cv2
CROP=(600,920,2520,1940)
COLOR_MAP=LinearSegmentedColormap.from_list('candidate_cost_rank',
                    [shared.COLORS['kcf'],'#A7A7A7',shared.COLORS['si']])
GREEN='#A5CFB4'


def read_inputs(path,video_time):
    with np.load(path,allow_pickle=False) as stored:
        d={key:stored[key] for key in stored.files}
    metadata=json.loads(str(d['metadata']))
    if not metadata['selected_matches_recorded']:
        raise ValueError('A validated replay is required')
    working=ROOT/'data/data/paper_r2/_working'
    photo=working/'source_frames'/f'kcf_{video_time:g}.png'
    record=json.loads(photo.with_suffix('.json').read_text())
    annotation=json.loads((ROOT/'paper/figures/r2/composite_annotations.json').read_text())['kcf'][f'{video_time:g}']
    calibration=json.loads((working/'calibration.json').read_text())
    with Image.open(photo) as original:
        image=np.asarray(original.convert('RGB'))
    mask=np.zeros((540,960),np.uint8)
    cv2.fillPoly(mask,[np.array(annotation['robot'],np.int32)],255)
    for line in annotation['obstacle_lines']:
        cv2.polylines(mask,[np.array(line,np.int32)],False,255,3)
    d.update(metadata=metadata,photo=image,photo_path=photo,photo_record=record,
             annotation=annotation,calibration=calibration,foreground=mask)
    d['rank']=np.argsort(np.argsort(d['costs'],kind='stable'),kind='stable')/(len(d['costs'])-1)
    return d


def floor_curve(path,d):
    projected=shared.data.floor_projection(path,'kcf',d['calibration'])
    # The exact same camera and z=0 projection as R2; no vertical offset.
    return shared.data.visible_polyline(projected,d['foreground'])*4


def reference_segments(vertices):
    seen=set()
    for first,second in zip(vertices[:-1],vertices[1:]):
        edge=tuple(sorted((tuple(first),tuple(second))))
        if np.linalg.norm(first-second)>1e-8 and edge not in seen:
            seen.add(edge)
            yield np.array([first,second])


def draw_plan_view(ax,d,steps):
    states=d['states']
    for path in reference_segments(d['global_reference_xy']):
        ax.plot(*path.T,color=shared.COLORS['reference'],ls=(0,(.6,2.0)),lw=.65,zorder=1)
    centers=d['obstacle_positions']
    present=d['obstacle_sample_position']
    ax.plot(*centers.T,color='#6D9D7F',ls=(0,(2.2,1.7)),lw=.65,zorder=2)
    ax.plot(*present,'o',color='#6D9D7F',ms=2.7,mew=0,zorder=3)
    for j in np.argsort(d['costs'])[::-1]:
        ax.plot(*states[j,:steps,:2].T,color=COLOR_MAP(d['rank'][j]),lw=.55,alpha=.85,zorder=3)
    selected=int(d['selected_index'])
    ax.plot(*states[selected,:steps,:2].T,color=shared.COLORS['kcf'],lw=1.05,zorder=4)
    ax.plot(*d['initial_state'][:2],'o',ms=2.5,color=shared.COLORS['reference'],mew=0,zorder=5)
    # Fixed limits include the sampled obstacle point and the whole candidate fan.
    ax.set(xlim=(.12,1.49),ylim=(-.42,.39),aspect='equal')
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_linewidth(.35)
    ax.text(.035,.96,'Plan view',transform=ax.transAxes,va='top',fontsize=7.5)
    ax.plot([1.15,1.35],[-.35,-.35],color=shared.COLORS['reference'],lw=.75)
    ax.text(1.25,-.325,'0.2 m',ha='center',va='bottom',fontsize=7)


def draw(d,video_time,*,steps=None,inset=True):
    steps=d['states'].shape[1] if steps is None else steps
    width=3.375
    height=width*(CROP[3]-CROP[1])/(CROP[2]-CROP[0])
    fig=plt.figure(figsize=(width,height))
    ax=fig.add_axes([.002,.003,.996,.994])
    ax.imshow(d['photo'][CROP[1]:CROP[3],CROP[0]:CROP[2]],
              extent=(CROP[0],CROP[2],CROP[3],CROP[1]),interpolation='none')
    for edge in reference_segments(d['global_reference_xy']):
        dots=shared.data.ground_dots(edge,'kcf',d['calibration'],d['foreground'])*4
        ax.add_collection(PolyCollection(dots,facecolors=shared.COLORS['reference'],
                                        edgecolors='none',zorder=3))
    for j in np.argsort(d['costs'])[::-1]:
        uv=floor_curve(d['states'][j,:steps,:2],d)
        if len(uv):ax.plot(*uv.T,color=COLOR_MAP(d['rank'][j]),lw=.55,alpha=.92,zorder=4)
    selected=int(d['selected_index'])
    uv=floor_curve(d['states'][selected,:steps,:2],d)
    if len(uv):ax.plot(*uv.T,color=shared.COLORS['kcf'],lw=1.15,zorder=5)
    center=np.array(d['annotation']['obstacle_center'])*4
    ax.add_patch(Circle(center,28*4,fill=False,edgecolor=GREEN,lw=.45,zorder=6))
    ax.text(.026,.96,rf'$t_v={video_time:g}\,\mathrm{{s}}$',transform=ax.transAxes,
            color='white',fontsize=8,ha='left',va='top',zorder=7)
    # A small, ordinal key avoids implying comparable absolute cost scales.
    key=ax.inset_axes([.755,.88,.21,.033])
    key.imshow(np.linspace(0,1,256)[None,:],aspect='auto',cmap=COLOR_MAP,origin='lower')
    key.set_axis_off()
    key.text(.5,1.55,'Cost rank',transform=key.transAxes,color='white',fontsize=7.5,
             ha='center',va='bottom')
    key.text(0,-.7,'Low',transform=key.transAxes,color='white',fontsize=7,ha='left',va='top')
    key.text(1,-.7,'High',transform=key.transAxes,color='white',fontsize=7,ha='right',va='top')
    if inset:
        plan=ax.inset_axes([.025,.045,.425,.50])
        draw_plan_view(plan,d,steps)
    ax.set(xlim=(CROP[0],CROP[2]),ylim=(CROP[3],CROP[1]))
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_linewidth(.45)
    return fig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video-time',type=float,default=95.)
    parser.add_argument('--candidates',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'data/data/paper_icem/draft')
    args=parser.parse_args()
    candidates=args.candidates or ROOT/f'data/data/paper_icem/_working/candidates_{args.video_time:g}.npz'
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    shared.apply_style(plt)
    d=read_inputs(candidates,args.video_time)
    for inset,name in [(True,'icem_deployment'),(False,'icem_ground_overlay')]:
        fig=draw(d,args.video_time,inset=inset)
        shared.save_static(fig,name,output)
        plt.close(fig)
    # Animation extends predictions within the SAME saved solve. It does not
    # depict additional iCEM iterations or measured future robot motion.
    frames=output/'frames'
    frames.mkdir(exist_ok=True)
    images=[]
    for i,steps in enumerate(range(1,d['states'].shape[1]+1,5)):
        fig=draw(d,args.video_time,steps=steps)
        path=frames/f'frame_{i:03d}.png'
        fig.savefig(path,dpi=300)
        plt.close(fig)
        with Image.open(path) as image:images.append(image.convert('RGB'))
    images[0].save(output/'icem_deployment.gif',save_all=True,append_images=images[1:],
                   duration=[130]*(len(images)-1)+[2000],loop=0,optimize=True)
    with zipfile.ZipFile(output/'icem_png_sequence.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(frames.glob('*.png')):archive.write(path,path.relative_to(output))
    # The ZIP is a lossless store for editing frames, avoiding duplicate files.
    shutil.rmtree(frames)
    caption=('Hardware KCF-iCEM-MPC planning snapshot. Predicted base trajectories over '
             'a 1 s horizon are colored '
             'by cost rank; the thick blue curve denotes the selected plan and black '
             'dots the reference. Green highlights the moving obstacle. The inset '
             'shows the same candidates in plan view. Ground projections and video '
             'synchronization are approximate.')
    (output/'include_icem.tex').write_text(
        '\\begin{figure}[!t]\n    \\centering\n'
        '    \\includegraphics[width=\\linewidth]{figures/icem/icem_deployment.pdf}\n'
        '    \\setlength{\\abovecaptionskip}{2pt}\n'
        f'    \\caption{{{caption}}}\n'
        '    \\label{fig:icem-deployment}\n\\end{figure}\n')
    validation=dict(replay=d['metadata'],photo=d['photo_record'],
        photo_sha256=hashlib.sha256(d['photo_path'].read_bytes()).hexdigest(),
        candidate_data_sha256=hashlib.sha256(candidates.read_bytes()).hexdigest(),
        crop_source_px=CROP,figure_width_in=3.375,
        figure_height_in=3.375*(CROP[3]-CROP[1])/(CROP[2]-CROP[0]),
        color_encoding='Ordinal cost rank over all 17 evaluated candidates: low blue, high red. '
            'One candidate is the fitted mean and one is the shifted previous plan; '
            'the other 15 are stochastic proposals.',
        overlay='Physical ground plane z=0, using the existing R2 camera fit. '
            'Robot and obstacle image masks occlude projected paths. No geometric '
            'warping, photo retouching or human pixels in the crop.',
        prediction_scope='The paths are KCF predicted base positions at one recorded solve, '
            'not measured paths, contact guarantees, or alternative executed motions.',
        timing_scope='Recorded worker and request latency are provenance only; no replay timing '
            'is used to support real-time claims.',
        animation_scope='Static source photograph; predictions extend over the same 1-second '
            'planning horizon. This is not an iCEM convergence movie or measured future video.',
        source_revision=d['metadata']['source_revision'])
    (output/'metadata.json').write_text(json.dumps(validation,indent=2)+'\n')
    (output/'README.txt').write_text(
        'Recommended: icem_deployment.pdf (single column, 3.375 x 1.793 inches).\n'
        'Alternative without inset: icem_ground_overlay.pdf.\n'
        'Both use Times/Nimbus Roman, existing R1/R2 colors, no grids, thin frames.\n'
        'Copy the preferred PDF to figures/icem/ in Overleaf; include_icem.tex is supplied.\n'
        'The PNG is the raster counterpart. The GIF extends the predicted paths at\n'
        'one fixed hardware instant; it does not show future measured robot motion.\n'
        'Lossless editing frames are in icem_png_sequence.zip.\n\n'
        'Candidate replay matches recorded commands and selected cost exactly on GPU.\n'
        'This hardware solve evaluates 17 candidates: 15 random, one fitted mean,\n'
        'one shifted previous plan. The prediction horizon is 50 x 0.02 s = 1 s.\n'
        'Only this deployment snapshot is represented; do not infer the Monte Carlo\n'
        'benchmark horizon, population, iteration count, or aggregate timing from it.\n\n'
        'Reproduce candidate data with the robot_sim Python environment:\n'
        '  python paper/figures/icem/replay_candidates.py --video-times 95 105\n'
        'Export with system Python:\n'
        '  python paper/figures/icem/export_icem.py\n\n'+caption+'\n')
    print(output,flush=True)


if __name__=='__main__':main()
