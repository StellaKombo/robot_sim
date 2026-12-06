#!/usr/bin/env python3
"""Export R1 panels for a compact group within a single paper column.

The star is on the left; the two error panels are stacked on the right.
The star's outer axis box aligns with the combined error-stack axis boxes.
Original full-size exports remain available. Measurements, valid intervals,
colors and Times fonts use the existing R1 pipeline.
"""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import export_r1 as original
from export_r1 import data, plt, np, STYLE


def compact_plot(kind, runs, metrics):
    fig, _, records = original.make_plot(kind, runs, metrics)
    ax = fig.axes[0]
    trajectory = kind == "trajectory_tracking"
    # Native sizes match 54% / 42% of IEEEtran's 3.375-inch column.
    # The star and the two stacked errors have exactly equal total heights.
    width = 1.8225 if trajectory else 1.4175
    height = 2.02 if trajectory else 1.01
    fig.set_size_inches(width, height)
    left_pt, right_pt = (31.5, 2.5) if trajectory else (26., 5.5)
    bottom_pt, top_pt = 22., 3.
    axes_width_pt = width * 72 - left_pt - right_pt
    axes_height_pt = height * 72 - bottom_pt - top_pt
    ax.set_position([left_pt / (width * 72), bottom_pt / (height * 72),
                     axes_width_pt / (width * 72), axes_height_pt / (height * 72)])
    ax.xaxis.labelpad = 1.5
    ax.yaxis.labelpad = 1.5
    ax.tick_params(axis="both", pad=1.5)
    for spine in ax.spines.values():
        spine.set_visible(True)
    if not trajectory:
        ax.set_xticks([0, 50, 100])
        # Long rotated labels use the full panel height, including the x-label
        # margin, so retain the shared 8-point font without clipping them.
        ax.yaxis.label.set_y(.41)
        if kind == "position_error":
            ax.set(ylim=(0, 25), yticks=[0, 10, 20])
        else:
            ax.set(ylim=(0, 18), yticks=[0, 5, 10, 15])
    else:
        # Preserve equal physical x/y scales while using vertical headroom for
        # the internal legend. No trajectory coordinate is stretched.
        ymin = -.9
        yspan = 1.96 * axes_height_pt / axes_width_pt
        ax.set(ylim=(ymin, ymin + yspan), yticks=[-.75, 0, .75, 1.5])
        # Keep the dotted reference legible without obscuring the measured
        # KCF path at the smaller physical panel size.
        ax.lines[0].set_linewidth(.60)
        ax.lines[0].set_zorder(2)
    for line, _, _, _ in records:
        line.set_linewidth(.65)
    # Two-row legends sit inside the axis box without an additional border.
    old = ax.get_legend()
    handles = old.legendHandles
    labels = [item.get_text() for item in old.get_texts()]
    old.remove()
    legend = ax.legend(
        handles, labels, loc="upper right", frameon=False,
        ncol=2 if trajectory else 1, handlelength=.8, handletextpad=.35,
        columnspacing=.55, borderpad=.10, labelspacing=.15,
        borderaxespad=.25,
    )
    legend.get_frame().set_linewidth(STYLE["legend"]["border_linewidth_pt"])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    labels_to_check = [ax.xaxis.label, ax.yaxis.label, legend,
                       *ax.get_xticklabels(), *ax.get_yticklabels()]
    for item in labels_to_check:
        bounds = item.get_window_extent(renderer)
        if not (bounds.x0 >= canvas.x0 - 1 and bounds.y0 >= canvas.y0 - 1
                and bounds.x1 <= canvas.x1 + 1 and bounds.y1 <= canvas.y1 + 1):
            raise ValueError(f"Clipped compact label in {kind}: {item}; {bounds.bounds}, canvas={canvas.bounds}")
    legend_bounds = legend.get_window_extent(renderer)
    axes_bounds = ax.get_window_extent(renderer)
    if not (axes_bounds.contains(legend_bounds.x0, legend_bounds.y0)
            and axes_bounds.contains(legend_bounds.x1, legend_bounds.y1)):
        raise ValueError(f"Legend is not inside compact axes: {kind}")
    for line in ax.lines:
        xy = line.get_xydata()
        if len(xy):
            screen = ax.transData.transform(xy[np.isfinite(xy).all(axis=1)])
            if np.any((screen[:, 0] >= legend_bounds.x0) & (screen[:, 0] <= legend_bounds.x1)
                      & (screen[:, 1] >= legend_bounds.y0) & (screen[:, 1] <= legend_bounds.y1)):
                raise ValueError(f"Legend overlaps a measured/reference curve: {kind}")
    return fig, records


def latex_block():
    return r"""\begin{figure}[!t]
    \centering
    \begin{minipage}[c]{0.54\columnwidth}
        \centering
        \includegraphics[width=\linewidth]{figures/Star_traj/compact/trajectory_tracking.pdf}
    \end{minipage}\hfill
    \begin{minipage}[c]{0.42\columnwidth}
        \centering
        \includegraphics[width=\linewidth]{figures/Star_traj/compact/position_error.pdf}
        \par\nointerlineskip
        \includegraphics[width=\linewidth]{figures/Star_traj/compact/heading_error.pdf}
    \end{minipage}
    \par
    \setlength{\abovecaptionskip}{2pt}
    \caption{Hardware star tracking: measured trajectories (left), position
    error (upper right), and absolute wrapped heading error (lower right). Position and
    heading RMSE are 3.10\,cm and $1.76^\circ$ for KCF, versus 7.70\,cm and
    $4.21^\circ$ for SI, time-weighted over common valid feedback intervals.
    One trial is shown per independently tuned controller.}
    \label{fig:star-tracking-results}
\end{figure}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path.home()/"Desktop/RSS2027")
    parser.add_argument("--output", type=Path,
                        default=data.ROOT/"data/data/paper_r1/final/compact")
    parser.add_argument("--skip-animations", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    original.apply_style(plt)
    runs = data.load_runs(args.data_root)
    metrics = data.common_metrics(runs)
    approved = json.loads((data.ROOT/"data/data/paper_r1/final/metadata/metrics.json").read_text())
    for method in ("kcf", "si"):
        for metric in ("position_rmse_cm", "heading_rmse_deg"):
            np.testing.assert_allclose(metrics["metrics"][method][metric],
                                       approved["metrics"][method][metric], rtol=0, atol=1e-12)
    animations = {}
    for kind in original.PLOT_KINDS:
        fig, records = compact_plot(kind, runs, metrics)
        original.save_static(fig, kind, out,
                             png_height=STYLE["exports"]["compact_png_height_px"] // (1 if kind == "trajectory_tracking" else 2))
        print("Compact PDF/PNG:", kind, flush=True)
        if not args.skip_animations:
            animations[kind] = original.animate_plot(
                fig, records, kind, runs, metrics, out,
                frame_height=STYLE["exports"]["compact_animation_height_px"] // (1 if kind == "trajectory_tracking" else 2),
                gif_height=STYLE["exports"]["compact_gif_height_px"] // (1 if kind == "trajectory_tracking" else 2),
            )
            print("Compact GIF and frames:", kind, flush=True)
        plt.close(fig)
    (out/"include_compact.tex").write_text(latex_block())
    metadata = out/"metadata"
    metadata.mkdir(exist_ok=True)
    data.write_json(metadata/"metrics.json", metrics)
    data.write_json(metadata/"style.json", STYLE)
    data.write_json(metadata/"layout.json", {
        "layout": "one paper column: star on left; position and heading errors stacked on right; equal total heights",
        "column_width_in": 3.375,
        "column_width_fractions": {"trajectory_tracking": .54, "position_error": .42, "heading_error": .42},
        "native_panel_widths_in": {"trajectory_tracking": 1.8225, "position_error": 1.4175, "heading_error": 1.4175},
        "native_panel_heights_in": {"trajectory_tracking": 2.02, "position_error": 1.01, "heading_error": 1.01},
        "png_heights_px": {"trajectory_tracking": 2600, "position_error": 1300, "heading_error": 1300},
        "animation_frame_heights_px": {"trajectory_tracking": 1600, "position_error": 800, "heading_error": 800},
        "gif_heights_px": {"trajectory_tracking": 1000, "position_error": 500, "heading_error": 500},
        "fonts_pt": STYLE["fonts"], "legend_font_pt": STYLE["legend"]["fontsize_pt"],
        "legends": "inside upper right, two rows, no legend border or data occlusion",
        "grid": False, "panel_letters": False, "full_axis_box": True,
        "display_limits": "equal x/y scales for star; additional vertical headroom keeps internal legends clear of data",
        "measurement_check": "all four RMSE values agree with approved full-size exports to 1e-12",
        "raster_layout_check": "all labels inside canvas; legends inside axes; no reference/measured samples under legends",
        "animations": animations,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })
    (out/"README.txt").write_text(
        "Compact R1 quantitative panels within one paper column.\n"
        "Upload the three PDFs to figures/Star_traj/compact/ in Overleaf, then use include_compact.tex.\n"
        "The star is on the left (54% column width), with position above heading on the right (42%).\n"
        "The star and combined error stack have equal total heights and aligned axis-box extents.\n"
        "Legends are inside the axes, in two rows, with no legend borders.\n"
        "Each plot has a full thin axis box, with no panel letters or grids.\n"
        "Original full-size figures remain one directory above this folder.\n"
        "PNG and GIF versions are provided separately for editing. Source PNG sequences are in frames/.\n")
    with zipfile.ZipFile(out/"r1_compact.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(out.rglob("*")):
            if path.is_file() and path.suffix != ".zip" and "frames" not in path.relative_to(out).parts:
                bundle.write(path, path.relative_to(out))
    print("Compact assets:", out, flush=True)


if __name__ == "__main__":
    main()
