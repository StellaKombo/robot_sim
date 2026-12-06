#!/usr/bin/env python3
"""Compact, directly labeled planning illustration from fresh MuJoCo data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import zipfile

os.environ.setdefault('MPLCONFIGDIR','/tmp/rss-icem-compact-mpl')
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'paper/figures/r1'))
import export_r1 as shared
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
from PIL import Image

np,plt=shared.np,shared.plt
CMAP=LinearSegmentedColormap.from_list('cost_rank',
                [shared.COLORS['kcf'],'#A7A7A7',shared.COLORS['si']])
HEIGHT=1.15


def draw(a,d,*,end=10.):
    fig=plt.figure(figsize=(3.375,HEIGHT))
    ax=fig.add_axes([.006,.018,.988,.964])
    ax.set(xlim=(-.20,2.66),ylim=(-.23,.81),aspect='equal')
    # The visible reference connects labeled start and goal, through the obstacle.
    ax.plot([0,2.4],[0,0],color=shared.COLORS['reference'],ls=(0,(.6,2.0)),lw=.65,zorder=1)
    ax.add_patch(Circle(a['obstacle_center'],float(a['obstacle_radius']),
        facecolor='#A5CFB4',edgecolor='#6D9D7F',lw=.45,zorder=2))
    show=a['time']<=min(end,10.)
    path=a['q'][show,:2]
    ax.plot(*path.T,color=shared.COLORS['kcf'],lw=.9,alpha=.72,zorder=3)
    ax.plot(0,0,'o',ms=2.8,mew=0,color=shared.COLORS['reference'],zorder=5)
    ax.plot(2.4,0,'*',ms=6.5,mew=.2,color=shared.COLORS['reference'],zorder=5)
    ax.text(0,-.13,'Start',fontsize=7.5,ha='center',va='center')
    ax.text(2.4,-.13,'Goal',fontsize=7.5,ha='center',va='center')
    ax.text(1.2,.115,'Obstacle',fontsize=7.5,ha='center',va='bottom',color='#476C53')
    ax.annotate('Reference',xy=(1.8,0),xytext=(1.83,-.14),ha='center',va='center',
        fontsize=7.5,arrowprops=dict(arrowstyle='-',lw=.35,color=shared.COLORS['reference']))
    ax.annotate('Executed path',xy=(1.94,.32),xytext=(2.07,.68),ha='center',va='center',
        fontsize=7.5,color=shared.COLORS['kcf'],
        arrowprops=dict(arrowstyle='-',lw=.35,color=shared.COLORS['kcf']))
    # Arrowheads indicate actual motion, using measured successive positions.
    for time in (4.4,8.5):
        if time+.25>end:continue
        i=int(np.argmin(abs(a['time']-time)))
        j=int(np.argmin(abs(a['time']-(time+.25))))
        ax.annotate('',xy=a['q'][j,:2],xytext=a['q'][i,:2],
            arrowprops=dict(arrowstyle='-|>',mutation_scale=5.5,
                 color=shared.COLORS['kcf'],lw=.75),zorder=4)
    if end>=5.2-1e-5:
        rank=np.argsort(np.argsort(d['costs'],kind='stable'),kind='stable')/(len(d['costs'])-1)
        for j in np.argsort(d['costs'])[::-1]:
            ax.plot(*d['states'][j,:,:2].T,color=CMAP(rank[j]),lw=.55,alpha=.92,zorder=5)
        selected=int(d['selected_index'])
        ax.plot(*d['states'][selected,:,:2].T,color=shared.COLORS['kcf'],lw=1.15,zorder=6)
        initial=d['states'][selected,0,:2]
        ax.plot(*initial,'o',ms=2.8,mew=0,color=shared.COLORS['reference'],zorder=7)
        ax.annotate(r'$t=5.2\,\mathrm{s}$',xy=initial,xytext=(.34,.37),ha='center',va='center',
            fontsize=7.5,arrowprops=dict(arrowstyle='-',lw=.35,color=shared.COLORS['reference']))
        ax.annotate('Candidate predictions',xy=d['states'][selected,32,:2],xytext=(.30,.74),
            ha='left',va='center',fontsize=7.5,
            arrowprops=dict(arrowstyle='-',lw=.35,color=shared.COLORS['reference']))
        ax.annotate('Selected plan',xy=d['states'][selected,-1,:2],xytext=(1.35,.49),
            ha='center',va='center',fontsize=7.5,color=shared.COLORS['kcf'],
            arrowprops=dict(arrowstyle='-',lw=.35,color=shared.COLORS['kcf']))
    key=ax.inset_axes([.240,.070,.110,.035])
    key.imshow(np.linspace(0,1,256)[None,:],aspect='auto',cmap=CMAP,origin='lower')
    key.set_axis_off()
    key.text(.5,1.1,'Cost rank',transform=key.transAxes,fontsize=7,ha='center',va='bottom')
    key.text(-.06,.5,'Low',transform=key.transAxes,fontsize=7,ha='right',va='center')
    key.text(1.06,.5,'High',transform=key.transAxes,fontsize=7,ha='left',va='center')
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_linewidth(.4)
    return fig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'data/data/paper_icem/simulation_straight_v1')
    parser.add_argument('--output',type=Path,default=ROOT/'data/data/paper_icem/compact')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    with np.load(args.run/'simulation.npz') as z:a={k:z[k] for k in z.files}
    with np.load(args.run/'candidates/candidates_5.2.npz') as z:d={k:z[k] for k in z.files}
    validation=json.loads(str(d['metadata']))
    assert validation['commands_replay_max_abs_error']==0 and validation['cost_replay_abs_error']==0
    shared.apply_style(plt)
    fig=draw(a,d)
    shared.save_static(fig,'icem_planning',args.output)
    plt.close(fig)
    frames=args.output/'frames';frames.mkdir(exist_ok=True)
    images=[]
    for i,t in enumerate(np.linspace(0,10,41)):
        fig=draw(a,d,end=float(t));path=frames/f'frame_{i:03d}.png'
        fig.savefig(path,dpi=300);plt.close(fig)
        with Image.open(path) as image:images.append(image.convert('RGB'))
    images[0].save(args.output/'icem_planning.gif',save_all=True,append_images=images[1:],
                   duration=[100]*40+[2000],loop=0,optimize=True)
    with zipfile.ZipFile(args.output/'icem_png_sequence.zip','w',zipfile.ZIP_DEFLATED) as stream:
        for path in sorted(frames.glob('*.png')):stream.write(path,path.relative_to(args.output))
    shutil.rmtree(frames)
    caption=('Simulated KCF-iCEM-MPC. The executed path detours around the obstacle and '
             'rejoins the dotted reference. Colored curves show cost-ranked 1 s candidate predictions.')
    (args.output/'include_icem.tex').write_text(
        '\\begin{figure}[!t]\n    \\centering\n'
        '    \\includegraphics[width=\\linewidth]{figures/icem/icem_planning.pdf}\n'
        '    \\setlength{\\abovecaptionskip}{2pt}\n'
        f'    \\caption{{{caption}}}\n'
        '    \\label{fig:icem-planning}\n\\end{figure}\n')
    report=json.loads((args.run/'run_report.json').read_text())
    metadata=dict(figure_width_in=3.375,figure_height_in=HEIGHT,
        data_sha256=hashlib.sha256((args.run/'simulation.npz').read_bytes()).hexdigest(),
        display_interval_s=[0.,10.],candidate_time_s=validation['time_s'],
        replay_validation=validation,simulation_report=report,
        semantics=dict(blue='Actual executed base path; thicker blue is the selected prediction.',
            black_dots='Straight reference from labeled start to labeled goal.',
            green='Physical static cylinder, drawn at its true XY radius.',
            candidate_colors='Increasing cost rank from blue through gray to red, within this batch.'),
        limitations='Single synchronous full-physics simulation for explaining planning, not evidence '
            'of a controller comparison, a hard real-time guarantee, or overall collision-free reliability.',
        animation='Recorded executed motion over 0-10 s. The single prediction batch at 5.2 s '
            'appears at that instant and remains for context; its candidates are not actual alternative motions.')
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (args.output/'README.txt').write_text(
        'PRIMARY METHODS FIGURE: icem_planning.pdf\n'
        'One column, 3.375 x 1.15 inches (image alone about 2.9 cm high).\n'
        'Copy to figures/icem/icem_planning.pdf in Overleaf and use include_icem.tex.\n'
        'PNG and GIF are supplied; lossless editing frames are in icem_png_sequence.zip.\n\n'
        'This is a fresh full-physics MuJoCo simulation using the unchanged frozen\n'
        'locomotion policy, trained KCF checkpoint, and pinned hardware obstacle solver.\n'
        'The scene contains a physical static cylinder on a straight reference.\n'
        'It clearly shows departure from the reference, passing the obstacle and return.\n'
        'There is no unlabelled obstacle-forecast line.\n'
        'Candidate commands and cost replay exactly match the saved solve at 5.2 s.\n'
        'All 17 evaluated candidates are shown (15 random, fitted mean, previous plan).\n'
        'The cost colors do not label different controllers.\n'
        'Simulation runs in synchronous lockstep; do not use its timings as evidence\n'
        'of asynchronous real-time operation. Use the separate benchmark timing results.\n\n'
        'Reproduce:\n'
        '  robot_sim Python: paper/figures/icem/run_illustrative_simulation.py\n'
        '  robot_sim Python: paper/figures/icem/replay_simulation_candidates.py\n'
        '  system Python: paper/figures/icem/export_compact_simulation.py\n')
    print(args.output,flush=True)


if __name__=='__main__':main()
