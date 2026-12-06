#!/usr/bin/env python3
"""Publish full-color recorded-pose maze composites and editing storyboards."""

import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/r3-mpl-cache")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "paper/figures/r1"))
import export_r1 as media
from export_r1 import plt, COLORS, STYLE
from matplotlib.patches import Circle
from PIL import Image

CONTACT_LINEWIDTH_PT = 1.3


def make_panel(key, replay, metadata):
    # Each half of the wide figure is one column wide at its native size.
    fig = plt.figure(figsize=(3.375, 3.375))
    ax = fig.add_axes([.002, .002, .996, .996])
    ax.imshow(Image.open(replay / f"{key}_motion.png"))
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True); spine.set_color(COLORS["text"]); spine.set_linewidth(.35)
    ax.text(.025, .975, "(a)" if key == "kcf" else "(b)", transform=ax.transAxes,
            ha="left", va="top", color="white", fontsize=9,
            bbox=dict(facecolor="black", alpha=.35, edgecolor="none", pad=1.5))
    circles = {}
    if key == "si":
        for region in metadata["contact_regions"]:
            circle = Circle(region["center_px"], region["radius_px"], fill=False,
                            edgecolor=COLORS["si"], linewidth=CONTACT_LINEWIDTH_PT, zorder=6)
            ax.add_patch(circle); circles[region["number"]] = circle
    return fig, ax, circles


def export_motion(out, replay, animations=True):
    metadata = json.loads((replay / "motion.json").read_text())
    assert len(metadata["contact_regions"]) == 4
    assert sum(len(r["episodes"]) for r in metadata["contact_regions"]) == 8
    media.apply_style(plt)
    for key in ("kcf", "si"):
        fig, ax, circles = make_panel(key, replay, metadata)
        media.save_static(fig, f"motion_{key}", out)
        if animations:
            records = metadata["models"][key]["animation_frames"]
            frames = sorted((replay / f"{key}_frames").glob("frame_*.png"))
            if len(frames) != len(records) or not frames:
                raise ValueError("Render the progressive frames with build_maze_motion.py first")
            directory = out / "frames" / f"motion_{key}"
            directory.mkdir(parents=True, exist_ok=True)
            for i, (frame, record) in enumerate(zip(frames, records)):
                ax.images[0].set_data(Image.open(frame))
                for number, circle in circles.items():
                    circle.set_visible(number in record["contact_regions_visible"])
                media.write_frame(fig, directory / f"frame_{i:04d}.png",
                                  STYLE["exports"]["animation_width_px"])
            # Irregular exact source times stay in timing.json, off the image.
            fps = 2
            media.encode_gif(directory, out / f"motion_{key}.gif", fps)
            timing = dict(fps=fps, interpretation=metadata["models"][key]["animation_interpretation"],
                          frames=records)
            (directory / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
        plt.close(fig)
        print(f"Motion composite: {key}", flush=True)
    destination = out / "metadata" / "recorded_motion_composites.json"
    destination.parent.mkdir(exist_ok=True)
    metadata["presentation"] = dict(panel_size_inches=[3.375, 3.375],
                                    contact_circle_linewidth_pt=CONTACT_LINEWIDTH_PT)
    destination.write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=ROOT / "data/data/paper_r3/_working/motion")
    parser.add_argument("--output", type=Path, default=ROOT / "data/data/paper_r3/draft")
    parser.add_argument("--skip-animations", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    export_motion(args.output, args.replay, not args.skip_animations)
