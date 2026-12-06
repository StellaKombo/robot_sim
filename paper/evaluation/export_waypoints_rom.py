"""Export compare_rom_data plots for the recorded KCF/MLP waypoints video.

Uses saved measurements/references only. The shared comparison function supplies
the eight panels; presentation changes follow the existing paper style.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'data'))
sys.path.insert(0, str(ROOT / 'paper/figures'))
import compare_rom_data as comparison
from paper_style import apply_style, COLORS, reference_kwargs

OUTPUT = ROOT / 'data/data/mlp_waypoints_demo_v1/rom_plots'
STEMS = ('world_x','world_y','heading_sine','heading_cosine',
         'body_vx','body_vy','body_yaw_rate','position_error')
TITLES = (r'$p_x$ (m)',r'$p_y$ (m)',r'$\sin\theta$',r'$\cos\theta$',
          r'$v_x^B$ (m/s)',r'$v_y^B$ (m/s)',r'$\omega_z^B$ (rad/s)',
          'Position error (m)')


def legend(ax, index):
    handles = [Line2D([],[],color=COLORS['kcf'],lw=1.1,label='KCF'),
               Line2D([],[],color=COLORS['si'],lw=1.1,label='MLP')]
    if index != 7:
        handles.append(Line2D([],[],label='Reference',**reference_kwargs()))
    if 4 <= index <= 6:
        handles.append(Line2D([],[],color='#666666',lw=.8,ls='--',label='Command'))
    ax.legend(handles=handles,loc='lower right' if index==3 else 'upper right',
              ncol=2 if len(handles)>2 else 1,frameon=False,fontsize=7,
              handlelength=1.5,columnspacing=.8)


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    apply_style(plt)
    plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42})
    comparison.COLORS = (COLORS['kcf'], COLORS['si'])
    manifest = json.loads((OUTPUT.parent / 'comparison_manifest.json').read_text())
    start, end = manifest['scored_interval_s']
    runs = [replace(comparison.load_rom_run(path),label=label)
            for path,label in zip(manifest['runs'],('KCF','MLP'))]
    comparison.warn_if_unmatched(runs)
    fig = comparison.plot_rom_comparison(runs,start=start,end=end)
    fig.set_size_inches(14,7)
    fig.suptitle('Waypoints tracking: KCF and MLP',fontsize=12)
    animated = []
    for index, ax in enumerate(fig.axes):
        lines = list(ax.lines)
        # The two runs have the same saved reference; draw it once in black.
        if index < 4:
            np.testing.assert_array_equal(lines[1].get_ydata(),lines[3].get_ydata())
            reference, duplicate = lines[1], lines[3]
            measured = (lines[0],lines[2])
            commands = ()
        elif index < 7:
            np.testing.assert_array_equal(lines[2].get_ydata(),lines[5].get_ydata())
            reference, duplicate = lines[2], lines[5]
            measured = (lines[0],lines[3])
            commands = (lines[1],lines[4])
        else:
            reference = duplicate = None
            measured,commands = tuple(lines),()
        if reference is not None:
            reference.set(color=COLORS['reference'],linestyle=':',linewidth=1.,alpha=1.,zorder=2)
            duplicate.remove()
        for line in measured:
            line.set(linewidth=1.05,alpha=1.,zorder=3)
        for line in commands:
            line.set(linestyle='--',linewidth=.8,alpha=.65,zorder=1)
        for line in (*measured,*commands):
            animated.append((line,np.array(line.get_xdata()),np.array(line.get_ydata())))
        for text in list(ax.texts): text.remove()
        existing = ax.get_legend()
        if existing is not None: existing.remove()
        ax.set(title=TITLES[index],xlabel='Time (s)',xlim=(start,end))
        ax.grid(False)
        if index not in (2,3): ax.margins(y=.2)
        if index==7:
            ax.set_ylim(bottom=0.,top=ax.get_ylim()[1]*1.15)
        for spine in ax.spines.values(): spine.set_visible(True)
        legend(ax,index)
    fig.savefig(OUTPUT/'rom_comparison.png',dpi=2600/14)
    fig.savefig(OUTPUT/'rom_comparison.pdf')
    for index, source in enumerate(fig.axes):
        individual, ax = plt.subplots(figsize=(3.35,2.05),layout='constrained')
        for line in source.lines:
            ax.plot(line.get_xdata(),line.get_ydata(),color=line.get_color(),
                    linewidth=line.get_linewidth(),linestyle=line.get_linestyle(),
                    alpha=line.get_alpha(),zorder=line.get_zorder())
        ax.set(title=TITLES[index],xlabel='Time (s)',xlim=source.get_xlim(),ylim=source.get_ylim())
        ax.grid(False)
        legend(ax,index)
        individual.savefig(OUTPUT/(STEMS[index]+'.png'),dpi=600)
        individual.savefig(OUTPUT/(STEMS[index]+'.pdf'))
        plt.close(individual)
    # Reveal saved traces at4x, retaining the complete reference in every frame.
    fps,speed = 12,4
    times = np.linspace(start,end,int(np.ceil((end-start)*fps/speed))+1)
    cursors = [ax.axvline(start,color='#777777',lw=.6,alpha=.35) for ax in fig.axes]
    def update(t):
        for line,x,y in animated:
            last=np.searchsorted(x,t,side='right'); line.set_data(x[:last],y[:last])
        for line in cursors: line.set_xdata([t,t])
        fig._suptitle.set_text(f'Waypoints tracking: KCF and MLP — t = {t:.2f} s')
    animation=FuncAnimation(fig,update,frames=times,interval=1000/fps,repeat=True)
    animation.save(OUTPUT/'rom_comparison.gif',writer=PillowWriter(fps=fps),dpi=1000/14)
    plt.close(fig)
    # Preserve the exact sampled values for later independent editing.
    arrays = {}
    for run,label in zip(runs,('kcf','mlp')):
        mask=(run.times>=start)&(run.times<=end+1e-9)
        t=run.times[mask];qref,vref=run.reference(t)
        arrays.update({label+'_time_s':t,label+'_pose':run.pose[mask],
            label+'_body_velocity':run.velocity[mask],label+'_applied_command':run.command[mask],
            label+'_reference_pose':qref,label+'_reference_body_velocity':vref})
    np.savez_compressed(OUTPUT/'rom_plot_data.npz',**arrays)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    provenance=dict(runs=manifest['runs'],display_labels=['KCF','MLP'],
        predictor_note='MLP display label refers to the same MLP + physics-informed correction shown in the video.',
        time_interval_s=[start,end],source_script=str(Path(comparison.__file__).resolve()),
        source_script_sha256=sha(comparison.__file__),export_script_sha256=sha(__file__),
        paper_style_sha256=sha(ROOT/'paper/figures/style.json'),
        grids=False,reference='One shared black dotted reference; applied commands use dashed controller colors.',
        frames=len(times),gif_fps=fps,gif_speedup=speed,
        simulation_or_mpc_executed=False,
        source_data_sha256={str(Path(d)/name):sha(Path(d)/name)
            for d in manifest['runs'] for name in ('g1_rom_data.npz','trial_plan.json')})
    (OUTPUT/'plot_manifest.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(f'Saved ROM overview PNG/PDF/GIF and8 separate PNG/PDF panels: {OUTPUT}',flush=True)


if __name__=='__main__': main()
