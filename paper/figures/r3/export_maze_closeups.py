#!/usr/bin/env python3
"""Export equal-size color close-ups and a compact 2x2 R3 LaTeX layout."""

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/r3-mpl-cache")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "paper/figures/r1"))
import export_r1 as media
from export_r1 import plt, np, COLORS, STYLE
from matplotlib.patches import Circle
from PIL import Image

PANEL_SIZE_IN = 3.375
CONTACT_LINEWIDTH_PT = 1.5
# Keep the complete visible robot and the neighboring maze corners. Remove
# only empty floor at the top/bottom, using the same window for both methods.
CLOSEUP_CROP_2200 = (0, 150, 2200, 1900)
LABEL_SIZE_PT = 14


def panel_size_inches():
    x0, y0, x1, y1 = CLOSEUP_CROP_2200
    return [PANEL_SIZE_IN, PANEL_SIZE_IN * (y1-y0)/(x1-x0)]


def annotations(ax, key, record, size):
    segment = np.asarray(record["nearest_segment_px"])
    field_m = record["field_width_m"]
    color = COLORS[key]
    if key == "si":
        if record["hand_wall_distance_m"] >= 0:
            return
        ax.add_patch(Circle(record["contact_center_px"], .075 / field_m * size,
                            fill=False, edgecolor=color, linewidth=CONTACT_LINEWIDTH_PT, zorder=6))
    else:
        # This is the actual closest segment between the logged hand collision
        # geometry and wall, in the shared camera, with perpendicular end caps.
        delta = segment[1] - segment[0]
        perpendicular = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
        half_cap = .012 / field_m * size
        pieces = [segment] + [np.array([p - perpendicular * half_cap, p + perpendicular * half_cap])
                              for p in segment]
        for points in pieces:
            ax.plot(*points.T, color="white", lw=2.5, solid_capstyle="butt", zorder=5)
        for points in pieces:
            ax.plot(*points.T, color=color, lw=1.5, solid_capstyle="butt", zorder=6)
        midpoint = segment.mean(axis=0)
        ax.text(midpoint[0] + .075 * size, midpoint[1],
                f"{record['hand_wall_distance_m'] * 100:.1f} cm", color=color,
                fontsize=14, ha="left", va="center", zorder=7,
                bbox=dict(facecolor="white", alpha=.9, edgecolor="none", pad=1.5))


def panel(key, image, record, label):
    x0, y0, x1, y1 = np.asarray(CLOSEUP_CROP_2200) * image.width / 2200
    fig = plt.figure(figsize=(PANEL_SIZE_IN, PANEL_SIZE_IN * (y1-y0)/(x1-x0)))
    ax = fig.add_axes([.002, .002, .996, .996])
    ax.imshow(image)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(COLORS["text"])
        spine.set_linewidth(.35)
    ax.text(.025, .975, label, transform=ax.transAxes,
            ha="left", va="top", color="white", fontsize=LABEL_SIZE_PT,
            bbox=dict(facecolor="black", alpha=.35, edgecolor="none", pad=1.5))
    annotations(ax, key, record, image.width)
    return fig


def latex():
    return r"""% Independent panels. Close-ups are shorter; total width is one column.
\begin{figure}[!t]
    \centering
    \includegraphics[width=0.49\linewidth]{figures/Maze/motion_kcf.pdf}\hfill
    \includegraphics[width=0.49\linewidth]{figures/Maze/motion_si.pdf}\par\vspace{2pt}
    \includegraphics[width=0.49\linewidth]{figures/Maze/closeup_kcf.pdf}\hfill
    \includegraphics[width=0.49\linewidth]{figures/Maze/closeup_si.pdf}\par
    \setlength{\abovecaptionskip}{2pt}
    \caption{Simulated maze navigation with KCF (a) and SI (b).
    Top: motion composites. Bottom: matched-turn close-ups.
    Red circles mark SI hand--wall contact regions; the blue bracket shows
    4.3\,cm hand-to-wall clearance at the matched KCF turn.
    Both reach the goal; one trial is shown per independently tuned controller.}
    \label{fig:maze-navigation}
\end{figure}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=ROOT / "data/data/paper_r3/_working/color_closeups")
    parser.add_argument("--output", type=Path, default=ROOT / "data/data/paper_r3/draft")
    parser.add_argument("--skip-animations", action="store_true")
    args = parser.parse_args()
    replay, output = args.replay.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((replay / "closeups.json").read_text())
    media.apply_style(plt)
    for key, label in (("kcf", "(a)"), ("si", "(b)")):
        record = metadata["models"][key]
        with Image.open(replay / f"{key}_closeup.png") as image:
            fig = panel(key, image.copy(), record["static"], label)
        media.save_static(fig, f"closeup_{key}", output)
        plt.close(fig)
        if not args.skip_animations:
            animation = record["animation"]
            directory = output / "frames" / f"closeup_{key}"
            directory.mkdir(parents=True, exist_ok=True)
            for old in directory.glob("frame_*.png"):
                old.unlink()
            for i, frame in enumerate(animation["frames"]):
                with Image.open(replay / f"{key}_frames/frame_{i:04d}.png") as image:
                    fig = panel(key, image.copy(), frame, label)
                media.write_frame(fig, directory / f"frame_{i:04d}.png", STYLE["exports"]["animation_width_px"])
                plt.close(fig)
            media.encode_gif(directory, output / f"closeup_{key}.gif", animation["fps"])
            (directory / "timing.json").write_text(json.dumps(animation, indent=2) + "\n")
        print(f"Color matched-turn close-up: {key}", flush=True)
    metadata["presentation"] = dict(panel_size_inches=panel_size_inches(),
                                    crop_source_2200_xyxy=CLOSEUP_CROP_2200,
                                    labels=dict(kcf="(a)", si="(b)"),
                                    label_size_pt=LABEL_SIZE_PT,
                                    si_contact_circle_linewidth_pt=CONTACT_LINEWIDTH_PT,
                                    kcf_marker="Projected closest-point segment with end caps; label is the 3D geometric clearance.")
    target = output / "metadata/color_turn_closeups.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(metadata, indent=2) + "\n")
    (output / "include_r3_2x2.tex").write_text(latex())


if __name__ == "__main__":
    main()
