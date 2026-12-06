#!/usr/bin/env python3
"""Compare time-lapse pose overlays with the existing R2 snapshot strips.

Actual robot and obstacle pixels are composited at their recorded image
coordinates. Earlier poses fade; the latest pose is opaque. No pose is moved,
warped, synthesized, or temporally interpolated. Canonical R2 assets are retained.
"""

import json
import os
from pathlib import Path
import shutil
import sys
import zipfile

os.environ.setdefault("MPLCONFIGDIR", "/tmp/r2-composite-mpl")
import export_r2 as r2
from PIL import Image, ImageDraw, ImageFont
from matplotlib.patches import Circle, Rectangle

np, cv2, plt = r2.np, r2.data.cv2, r2.plt
ROOT = r2.ROOT
CACHE = ROOT / "data/data/paper_r2/_working"
OUT = CACHE / "composite_evaluation"
SPECS = {
    "three_poses": {"kcf": [95, 105, 130], "si": [75, 85, 110]},
    "four_poses": {"kcf": [90, 95, 105, 130], "si": [70, 75, 85, 110]},
    "five_poses": {"kcf": [90, 95, 105, 115, 130], "si": [70, 75, 85, 95, 110]},
}


def load_inputs():
    runs = r2.load_runs(Path.home() / "Desktop/RSS2027")
    calibration = json.loads((CACHE / "calibration.json").read_text())
    scene = json.loads(Path(__file__).with_name("scene_annotations.json").read_text())
    annotations = json.loads(Path(__file__).with_name("composite_annotations.json").read_text())
    return runs, calibration, scene, annotations


def cutout_masks(annotation, shape):
    height, width = shape[:2]
    def native(points):
        return np.rint(np.asarray(points) * 4 - np.array(r2.CROP[:2])).astype(np.int32)
    body = np.zeros((height, width), np.uint8)
    cv2.fillPoly(body, [native(annotation["robot"])], 255)
    # Subpixel edge feathering prevents cutout borders; the body itself remains
    # sharp. This does not create motion blur or alter the recorded pose.
    body = cv2.GaussianBlur(body, (0, 0), 1.5).astype(float) / 255
    obstacle = np.zeros((height, width), np.uint8)
    for line in annotation["obstacle_lines"]:
        cv2.polylines(obstacle, [native(line)], False, 255, 16, lineType=cv2.LINE_AA)
    obstacle = cv2.GaussianBlur(obstacle, (0, 0), 1.).astype(float) / 255
    return body, obstacle


def source(key, time):
    path = CACHE / "source_frames" / f"{key}_{time}.png"
    with Image.open(path) as im:
        full = np.asarray(im.convert("RGB"))
    record = json.loads(path.with_suffix(".json").read_text())
    return full, full[r2.CROP[1]:r2.CROP[3], r2.CROP[0]:r2.CROP[2]].copy(), record


def background(key):
    annotations = json.loads(Path(__file__).with_name("calibration_annotations.json").read_text())
    return np.median([cv2.imread(str(CACHE / "calibration_frames" / f"{key}_{a['video_s']}.png"))
                      for a in annotations[key]], axis=0).astype(np.uint8)


def ground_graphics(base, key, run, calibration, scene, last_video_time, with_trace):
    """Render world-frame ground graphics before the historical robot cutouts."""
    original = base[r2.CROP[1]:r2.CROP[3], r2.CROP[0]:r2.CROP[2]].copy()
    canvas = original.copy()
    small = cv2.resize(base[:, :, ::-1], (960, 540))
    delta = cv2.cvtColor(cv2.absdiff(small, background(key)), cv2.COLOR_BGR2GRAY)
    foreground = cv2.dilate((delta > 28).astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    foreground[:325] = 0
    def native(points):
        return np.rint(np.asarray(points) * 4 - np.asarray(r2.CROP[:2])).astype(np.int32)
    def rgb(color):
        return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
    edges = set()
    for a, b in zip(run["path"].waypoint_poses[:-1, :2], run["path"].waypoint_poses[1:, :2]):
        if np.linalg.norm(b - a) < 1e-8:
            continue
        edge = tuple(sorted([tuple(np.round(a, 8)), tuple(np.round(b, 8))]))
        if edge in edges:
            continue
        edges.add(edge)
        polygons = r2.data.ground_dots(np.array([a, b]), key, calibration, foreground)
        if len(polygons):
            cv2.fillPoly(canvas, [native(p) for p in polygons], rgb(r2.COLORS["reference"]),
                         lineType=cv2.LINE_AA)
    end, _ = run["path"].reference(np.array([run["path"].task_end]))
    phase = np.pi / 2 + np.arange(10) * np.pi / 5
    radius = scene["reference_goal_outer_radius_m"] * np.where(
        np.arange(10) % 2 == 0, 1., scene["reference_goal_inner_radius_fraction"])
    world = end[0, :2] + radius[:, None] * np.c_[np.cos(phase), np.sin(phase)]
    star = r2.data.floor_projection(world, key, calibration)
    cv2.fillPoly(canvas, [native(star)], rgb(scene["reference_goal_color"]), lineType=cv2.LINE_AA)
    approximate_task_time = (last_video_time - calibration["video_minus_state_s"][key]
                             - run["origin"] - run["path"].task_start)
    if with_trace:
        active = (run["t"] >= 0) & (run["t"] <= approximate_task_time)
        for xy in r2.data.line_segments(run["t"], run["pose"][:, :2], active):
            uv = r2.data.visible_polyline(r2.data.floor_projection(xy, key, calibration), foreground)
            indices = np.flatnonzero(np.isfinite(uv).all(axis=1))
            for part in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
                if len(part) > 1:
                    cv2.polylines(canvas, [native(uv[part])], False, rgb(r2.COLORS[key]),
                                  6, lineType=cv2.LINE_AA)
    # Restore the actual cable and other foreground pixels over floor graphics.
    cropped_fg = foreground[r2.CROP[1] // 4:r2.CROP[3] // 4,
                            r2.CROP[0] // 4:r2.CROP[2] // 4]
    hidden = cv2.resize(cropped_fg, (canvas.shape[1], canvas.shape[0]),
                        interpolation=cv2.INTER_NEAREST) > 0
    canvas[hidden] = original[hidden]
    return canvas, approximate_task_time


def compose(key, times, runs, calibration, scene, annotations, with_trace=True):
    records, images, masks = [], [], []
    for time in times:
        full, image, record = source(key, time)
        images.append(image)
        records.append(record)
        masks.append(cutout_masks(annotations[key][str(time)], image.shape))
    last_full, _, _ = source(key, times[-1])
    canvas, task_time = ground_graphics(last_full, key, runs[key], calibration, scene,
                                      records[-1]["source_pts_s"], with_trace)
    opacity = np.linspace(.32, .76, len(times) - 1).tolist() + [1.]
    if len(times) == 3:
        opacity = [.38, .68, 1.]
    canvas = canvas.astype(float)
    for i, (image, (body, obstacle)) in enumerate(zip(images[:-1], masks[:-1])):
        alpha = np.maximum(body, obstacle) * opacity[i]
        canvas = canvas * (1 - alpha[:, :, None]) + image * alpha[:, :, None]
    # Put the latest recorded robot and pole back on top at full opacity.
    final_mask = np.maximum(*masks[-1])
    canvas = canvas * (1 - final_mask[:, :, None]) + images[-1] * final_mask[:, :, None]
    return np.rint(canvas).clip(0, 255).astype(np.uint8), opacity, records, task_time


def make_panel(key, times, runs, calibration, scene, annotations, with_trace=True):
    canvas, opacity, records, task_time = compose(
        key, times, runs, calibration, scene, annotations, with_trace=with_trace)
    width, image_height, key_height = 3.375, 3.375 * 1300 / 1920, .20
    fig = plt.figure(figsize=(width, image_height + key_height))
    ax = fig.add_axes([.002, key_height / (image_height + key_height), .996,
                       image_height / (image_height + key_height) - .003])
    x0, y0, x1, y1 = np.array(r2.CROP) / 4
    ax.imshow(canvas, extent=(x0, x1, y1, y0), interpolation="lanczos")
    latest_body = np.zeros((540, 960), np.uint8)
    cv2.fillPoly(latest_body, [np.asarray(annotations[key][str(times[-1])]["robot"],
                                        np.int32)], 255)
    for time, alpha in zip(times, opacity):
        center = np.asarray(annotations[key][str(time)]["obstacle_center"])
        radius = scene["obstacle_circle_radius_px"]
        circle = Circle(center, radius, fill=False,
                        edgecolor=r2.COLORS["obstacle_annotation"],
                        lw=scene["annotation_linewidth_pt"], alpha=alpha, zorder=4)
        ax.add_patch(circle)
        angle = np.linspace(0, 2 * np.pi, 64)
        polygon = center + radius * np.c_[np.cos(angle), np.sin(angle)]
        clip = r2.floor_visibility_clip(polygon, latest_body)
        if clip is not None:
            circle.set_clip_path(clip, ax.transData)
    ax.set(xlim=(x0, x1), ylim=(y1, y0))
    ax.set_axis_off()
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False,
                           edgecolor=r2.COLORS["text"], lw=.5, clip_on=False))
    ax.text(.025, .96, "(a)" if key == "kcf" else "(b)", transform=ax.transAxes,
            fontsize=7, color="white", ha="left", va="top",
            bbox=dict(facecolor="black", edgecolor="none", alpha=.5, pad=1.))
    time_text = r"$t_v: " + r"\rightarrow".join(str(t) for t in times) + r"$ s"
    fig.text(.025, .018, time_text, fontsize=7, ha="left", va="bottom")
    return fig, dict(video_times_s=[rec["source_pts_s"] for rec in records],
                     source_frames=records, pose_opacity=opacity, width_in=width,
                     height_in=image_height + key_height,
                     measured_history_shown=with_trace,
                     approximate_last_task_time_s=float(task_time))


def candidate_latex():
    return r"""\begin{figure}[!t]
    \centering
    \includegraphics[width=\columnwidth]{figures/Obstacle/composite/hardware_kcf.pdf}
    \par\nointerlineskip\vspace{2pt}
    \includegraphics[width=\columnwidth]{figures/Obstacle/composite/hardware_si.pdf}
    \par\nointerlineskip\vspace{3pt}
    \includegraphics[width=\columnwidth]{figures/Obstacle/composite/position_error.pdf}
    \par
    \setlength{\abovecaptionskip}{2pt}
    \caption{Hardware obstacle avoidance with (a) KCF MPC and (b) SI MPC
    using the same pretrained locomotion policy. Multiple-exposure composites
    overlay recorded robot and obstacle poses at their original image positions;
    earlier poses are more transparent. Time keys show video time. Black dots
    and red stars show approximate ground projections of the reference path
    and its shared start/end position. Both trials successfully avoided the
    obstacle. The position-error plot uses task time; the vertical dotted line
    marks the final goal hold. One independently tuned trial is shown per
    controller; obstacle motions differed.}
    \label{fig:hardware-obstacle-composite}
\end{figure}
"""


def export_candidate(runs, calibration, scene, annotations, metadata):
    out = ROOT / "data/data/paper_r2/composite_candidate"
    out.mkdir(parents=True, exist_ok=True)
    provenance = out / "metadata"
    provenance.mkdir(exist_ok=True)
    for key, times in SPECS["three_poses"].items():
        for ext in ("pdf", "png"):
            shutil.copy2(OUT / "three_poses" / f"hardware_{key}.{ext}", out)
        frames = out / "frames" / f"hardware_{key}"
        frames.mkdir(parents=True, exist_ok=True)
        for i in range(1, len(times) + 1):
            fig, _ = make_panel(key, times[:i], runs, calibration, scene, annotations,
                                with_trace=False)
            r2.shared.write_frame(fig, frames / f"frame_{i - 1:04d}.png", 1600)
            plt.close(fig)
        images = [Image.open(frames / f"frame_{i:04d}.png").convert("RGB")
                  for i in range(len(times))]
        images[0].save(out / f"hardware_{key}.gif", save_all=True,
                       append_images=images[1:], duration=1200, loop=0)
        (frames / "timing.json").write_text(json.dumps(dict(
            interpretation="Progressive multiple-exposure storyboard, not continuous or constant-speed video",
            selected_video_times_s=times, display_duration_per_stage_ms=1200), indent=2) + "\n")
    original = ROOT / "data/data/paper_r2/draft"
    for kind in ("position_error", "heading_error", "base_obstacle_distance"):
        for ext in ("pdf", "png", "gif"):
            shutil.copy2(original / f"{kind}.{ext}", out)
    for name in ("metrics.json", "style.json", "calibration.json", "log_validation.json"):
        shutil.copy2(original / "metadata" / name, provenance / name)
    shutil.copy2(Path(__file__).with_name("composite_annotations.json"), provenance)
    (provenance / "composite_provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (out / "include_composite.tex").write_text(candidate_latex())
    (out / "README.txt").write_text(
        "R2 SPARSE MOTION COMPOSITE — CANDIDATE\n\n"
        "Two separate hardware panels, (a)/(b), PDF/PNG/GIF. These are\n"
        "multiple-exposure composites of actual recorded robot and obstacle\n"
        "pixels; earlier poses fade and the final pose is opaque. No poses\n"
        "were repositioned, scaled, warped, generated or interpolated. Manual\n"
        "cutout masks only select actual source pixels. The last source\n"
        "frame provides the background. No people appear in the crops.\n\n"
        "Ground reference remains dark #222222; the red goal is projected\n"
        "at z=0. Green obstacle outlines use the approved 0.35-point stroke.\n"
        "Time keys are video times. The plot uses the independent task clock.\n"
        "Quantitative plots and metrics are copied unchanged from R2/draft.\n\n"
        "The GIFs progressively build the composite from three recorded\n"
        "moments. They are storyboards, not continuous or constant-speed video.\n"
        "Numbered PNG stages and timing are in frames/.\n\n"
        "Evaluation: 3, 4 and 5 poses were compared at the same 3.375-inch\n"
        "paper-column width. Sparse overlays best retain distinct poses;\n"
        "denser overlays merge limbs and obstacle histories. A composite\n"
        "makes spatial continuity clearer but time correspondence less direct.\n"
        "Each composite panel is 2.485 inches tall, versus about 0.755 inches\n"
        "for an original three-snapshot strip. The original draft is retained.\n\n"
        "One trial per independently tuned controller; manually moved obstacle\n"
        "motions differed. These pictures are illustrative, not simultaneous\n"
        "robot configurations or matched obstacle encounters.\n\n"
        "Reproduce: python paper/figures/r2/evaluate_composite.py\n")
    with zipfile.ZipFile(out / "r2_composite_candidate.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.rglob("*")):
            if path.is_file() and path.suffix != ".zip":
                archive.write(path, path.relative_to(out))
    print("Sparse composite candidate:", out, flush=True)


def comparison_preview():
    """All methods are shown at the same printed-column width, without stretching."""
    width, margin, title_h = 700, 24, 65
    styles = [("Snapshot sequence", ROOT / "data/data/paper_r2/draft"),
              ("Three recorded poses overlaid", OUT / "three_poses"),
              ("Four recorded poses overlaid", OUT / "four_poses"),
              ("Five recorded poses overlaid", OUT / "five_poses")]
    panels = []
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    for title, folder in styles:
        photos = []
        for key in ("kcf", "si"):
            image = Image.open(folder / f"hardware_{key}.png").convert("RGB")
            image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
            photos.append(image)
        plot = Image.open(ROOT / "data/data/paper_r2/draft/position_error.png").convert("RGB")
        plot = plot.resize((width, round(plot.height * width / plot.width)), Image.LANCZOS)
        height = title_h + sum(p.height for p in photos) + plot.height + 3 * margin
        column = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(column)
        draw.text((0, 0), title, font=font, fill="black")
        draw.text((0, 28), "Same 3.375-inch paper column width", font=font, fill="black")
        y = title_h
        for im in [*photos, plot]:
            column.paste(im, (0, y)); y += im.height + margin
        panels.append(column)
    sheet = Image.new("RGB", (len(panels) * width + (len(panels) - 1) * margin,
                              max(p.height for p in panels)), "white")
    for i, panel in enumerate(panels):
        sheet.paste(panel, (i * (width + margin), 0))
    sheet.save(OUT / "comparison.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    r2.shared.apply_style(plt)
    runs, calibration, scene, annotations = load_inputs()
    metadata = dict(
        scope="Multiple-exposure comparison drafts made from real source pixels; no robot positions shifted; different times are not simultaneous evidence.",
        background="The latest recorded frame; no generated, inpainted or reconstructed room background.",
        chronological_layers="Earlier robot/pole cutouts are translucent; the final robot/pole is opaque. Actual locations are retained.",
        reference="Exact dark R1 reference style and red z=0 endpoint star; approximate camera registration.",
        comparisons={},
    )
    for variant, spec in SPECS.items():
        out = OUT / variant
        out.mkdir(exist_ok=True)
        metadata["comparisons"][variant] = {}
        for key, times in spec.items():
            fig, source_metadata = make_panel(key, times, runs, calibration, scene, annotations,
                                              with_trace=False)
            r2.shared.save_static(fig, f"hardware_{key}", out)
            plt.close(fig)
            metadata["comparisons"][variant][key] = source_metadata
            print("Composite PDF/PNG:", variant, key, flush=True)
    (OUT / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    comparison_preview()
    export_candidate(runs, calibration, scene, annotations, metadata)
    print("Comparison:", OUT / "comparison.png", flush=True)


if __name__ == "__main__":
    main()
