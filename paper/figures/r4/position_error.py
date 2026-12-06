"""Independent, same-time XY tracking error for the two recorded running trials."""

import json
from pathlib import Path

from running_data import trace_with_gaps


def export(runs, out, media):
    plt, np, colors = media.plt, media.np, media.COLORS
    duration = 16.
    assert all(r["t"][-1] >= duration for r in runs.values())
    fig = plt.figure(figsize=(3.45, 1.85))
    ax = fig.add_axes([.16, .24, .81, .72])
    records = []
    labels = {"kcf": "KCF", "si": "Unicycle"}
    for key, run in runs.items():
        t, e = trace_with_gaps(run, duration)
        line, = ax.plot(t, e, color=colors[key], lw=.85, label=labels[key])
        marker, = ax.plot([], [], 'o', color=colors[key], ms=2.8, mew=0)
        records.append((line, marker, t, e))
    ax.set(xlim=(0, duration), ylim=(0, 110), xlabel="Task time (s)", ylabel="Position error (cm)")
    ax.set_xticks([0, 4, 8, 12, 16]); ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(False)
    ax.legend(loc="upper right", ncol=1, frameon=False, fontsize=10,
              bbox_to_anchor=(.90, 1), borderpad=.1, labelspacing=.1,
              borderaxespad=.2)
    name = "position_error"
    media.save_static(fig, name, out)
    frames = out / "frames" / name
    frames.mkdir(parents=True, exist_ok=True)
    for old in frames.glob("frame_*.png"):
        old.unlink()
    fps, speed = 12, 2.
    clock = np.linspace(0, duration, int(duration / speed * fps) + 1)
    for i, now in enumerate(clock):
        for line, marker, t, e in records:
            keep = t <= now
            line.set_data(t[keep], e[keep])
            ids = np.flatnonzero(keep & np.isfinite(e))
            if len(ids) and now - t[ids[-1]] <= .10000001:
                marker.set_data(t[ids[-1]:ids[-1] + 1], e[ids[-1]:ids[-1] + 1])
            else:
                marker.set_data([], [])
        media.write_frame(fig, frames / f"frame_{i:04d}.png", media.STYLE["exports"]["animation_width_px"])
    media.encode_gif(frames, out / f"{name}.gif", fps)
    (frames / "timing.json").write_text(json.dumps(dict(fps=fps, speedup=speed, task_time_s=clock.tolist()), indent=2) + '\n')
    plt.close(fig)
    numerical = out / "numerical"
    numerical.mkdir(exist_ok=True)
    details = {}
    for key, r in runs.items():
        active = (r["t"] >= 0) & (r["t"] <= duration)
        data = np.c_[r["t"][active], r["pose"][active], r["reference"][active], r["error"][active] * 100]
        np.savetxt(numerical / f"running_{key}_position_error.csv", data, delimiter=',',
                   header='task_time_s,measured_x_m,measured_y_m,reference_x_m,reference_y_m,position_error_cm', comments='')
        details[key] = dict(source_trace=str(r["source"]), sha256=r["source_sha256"],
            prediction_model=r["settings"]["prediction_model"], task_start_state_s=r["task_start_state_s"],
            reference_start_xy_m=r["reference_start_xy"].tolist(), reference_goal_xy_m=r["reference_goal_xy"].tolist(),
            transition_duration_s=r["transition_duration_s"],
            reproduced_horizon_max_abs_error=r["reference_horizon_max_abs_error"],
            reference_source_revision=r["reference_revision"], reference_source_sha256=r["reference_source_sha256"],
            largest_feedback_gap_in_plot_s=float(np.diff(r["t"][active]).max()))
    report = dict(definition="Euclidean XY distance between measured world position and the recorded commanded position reference at the same state time.",
        unit="cm", task_time_origin="Departure of the commanded reference from its start pose; staging/dwell excluded.",
        task_time_range_s=[0, duration], interpolation="Reference reconstructed and checked against every recorded prediction-horizon reference. No measured-pose time warping or smoothing. Lines break at feedback gaps >0.1s.",
        n_trials_per_controller=1, scope="Separately tuned controllers and separately anchored world references. Not a Monte Carlo summary or an isolated model ablation.",
        runs=details)
    (out / "metadata/position_error.json").write_text(json.dumps(report, indent=2) + '\n')
    (out / "include_position_error.tex").write_text(r"""\begin{figure}[!t]
    \centering
    \includegraphics[width=\linewidth]{figures/Running/position_error.pdf}
    \setlength{\abovecaptionskip}{2pt}
    \caption{Position tracking error during the hardware approach and
    target holding trials. Time is measured from commanded departure;
    one trial is shown per independently tuned controller.}
    \label{fig:running-position-error}
\end{figure}
""")
    return report
