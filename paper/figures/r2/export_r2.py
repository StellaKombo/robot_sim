#!/usr/bin/env python3
"""Build the R2 hardware-obstacle draft from original frames and measured traces.

No controller or source recording is modified. Snapshot labels use video time;
the quantitative plots use the reference task clock. Camera/clock registration
is approximate and checked on held-out landmarks. The manual obstacle motions
are different, so trial metrics are
descriptive comparisons, not a matched predictor ablation or safety guarantee.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

os.environ.setdefault("MPLCONFIGDIR", "/tmp/r2-mpl-cache")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "paper/figures/r1"))
import export_r1 as shared
from export_r1 import data, plt, np, STYLE, COLORS
from matplotlib.patches import Circle, Rectangle
from matplotlib.collections import PolyCollection
from matplotlib.path import Path as MplPath
from PIL import Image

METHODS = {
    "kcf": ("9eqzdbio", "kcf_obstacle.MOV", [95., 105., 130.]),
    "si": ("d4wqhq4h", "SI_obstacle.MOV", [75., 85., 110.]),
}
CROP = [600, 600, 2520, 1900]  # identical source-pixel crop for both cameras
MAX_GAP = .10000001


def load_runs(root):
    runs = {}
    for key, (ident, video, _) in METHODS.items():
        source = root / "live_traces" / f"mpc_trace_{ident}.npz"
        a = np.load(source, allow_pickle=False)
        settings = json.loads(str(a["metadata"]))["settings"]
        pose = np.c_[a["measured_observation"][:, :2], a["measured_heading_world"]]
        path = data.PlanarReference(settings)
        path.set_initial_pose(pose[0])
        origin = float(a["state_time"][0])
        t = a["state_time"] - origin - path.task_start
        reference, _ = path.reference(t + path.task_start)
        error = pose - reference
        error[:, 2] = np.arctan2(np.sin(error[:, 2]), np.cos(error[:, 2]))
        query = (a["plan_start_time"][:, None] - origin
                 + settings["prediction_sample_period"]
                 * np.arange(1, settings["horizon"] + 1))
        reference_difference = float(np.max(np.abs(
            path.track(*path.reference(query)) - a["reference"])))
        if reference_difference > 1e-10:
            raise ValueError(f"Stored reference reconstruction failed: {source}")
        if not np.all(np.diff(t) > 0):
            raise ValueError(f"Nonmonotonic feedback time: {source}")
        runs[key] = dict(a=a, settings=settings, path=path, pose=pose, t=t,
                         error=error, source=source, video=root / "videos" / video,
                         origin=origin, reference_max_difference=reference_difference)
    if runs["kcf"]["settings"]["reference_mode"] != "stop_turn_go":
        raise ValueError("Unexpected hardware reference")
    samples = np.linspace(0, min(r["t"][-1] for r in runs.values()), 10000)
    references = [r["path"].reference(samples + r["path"].task_start)[0]
                  for r in runs.values()]
    np.testing.assert_allclose(*references, rtol=0, atol=1e-10)
    return runs


def window_metrics(runs, start, end):
    """Time-weighted errors on identical valid feedback intervals, not row means."""
    knots = np.unique(np.concatenate(
        [np.array([start, end]), np.arange(start, end, .001)]
        + [r["t"][(r["t"] > start) & (r["t"] < end)] for r in runs.values()]
    ))
    dt = np.diff(knots)
    midpoint = .5 * (knots[:-1] + knots[1:])
    valid = np.ones(len(dt), bool)
    squared = {}
    for key, r in runs.items():
        j = np.searchsorted(r["t"], midpoint, side="right") - 1
        inside = (j >= 0) & (j < len(r["t"]) - 1)
        j = np.clip(j, 0, len(r["t"]) - 2)
        valid &= inside & (np.diff(r["t"])[j] <= MAX_GAP)
        measured = np.column_stack([np.interp(knots, r["t"], r["pose"][:, c])
                                    for c in range(3)])
        reference, _ = r["path"].reference(knots + r["path"].task_start)
        e = measured - reference
        e[:, 2] = np.arctan2(np.sin(e[:, 2]), np.cos(e[:, 2]))
        squared[key] = np.c_[np.sum(e[:, :2] ** 2, axis=1), e[:, 2] ** 2]
    seconds = float(dt[valid].sum())
    if not seconds:
        raise ValueError("No common valid feedback")
    values = {}
    for key, e in squared.items():
        rmse = np.sqrt(np.sum(.5 * (e[:-1] + e[1:])[valid]
                              * dt[valid, None], axis=0) / seconds)
        values[key] = dict(position_rmse_cm=float(rmse[0] * 100),
                           heading_rmse_degrees=float(np.degrees(rmse[1])))
    return dict(task_time_range_s=[float(start), float(end)],
                common_valid_s=seconds, metrics=values)


def obstacle_distance(r):
    """Base XY to recorded obstacle-point XY, evaluated at the sensor clock.

    A sensor sample is included once. Robot feedback is interpolated only within
    a bracket of at most 0.1 seconds; no extrapolation or stale samples are used.
    This is NOT robot-surface clearance or a physical collision detector.
    """
    a = r["a"]
    st = a["state_time"]
    ot = a["obstacle_sample_time"]
    op = a["obstacle_sample_position"]
    j = np.searchsorted(st, ot, side="right") - 1
    inside = (j >= 0) & (j < len(st) - 1)
    j = np.clip(j, 0, len(st) - 2)
    valid = (inside & (np.diff(st)[j] <= MAX_GAP)
             & a["obstacle_present"].astype(bool)
             & np.isfinite(op).all(axis=1) & np.isfinite(ot)
             & (st - ot >= 0) & (st - ot <= MAX_GAP))
    # Avoid counting repeated sensor samples as independent measurements.
    valid &= np.r_[True, np.diff(ot) > 0]
    robot = np.column_stack([np.interp(ot, st, r["pose"][:, c]) for c in range(2)])
    t = ot - r["origin"] - r["path"].task_start
    distance = np.linalg.norm(robot - op, axis=1)
    valid &= t >= 0
    return t[valid], distance[valid]


def summarize(runs):
    duration = float(min(r["t"][-1] for r in runs.values()))
    path_end = float(runs["kcf"]["path"].task_end - runs["kcf"]["path"].task_start)
    metrics = dict(
        duration_s=duration, n_per_controller=1,
        windows={
            "full_task_including_final_goal_hold": window_metrics(runs, 0, duration),
            "nominal_path": window_metrics(runs, 0, path_end),
            "final_goal_hold": window_metrics(runs, path_end, duration),
        },
        nominal_path_duration_s=path_end,
        max_feedback_interpolation_bracket_s=.1,
        method="Time integral of squared same-time XY and shortest-angle heading errors; identical valid feedback intervals; no extrapolation or time warp; startup excluded; final goal hold retained explicitly.",
        outcome="Both trials successfully avoided the obstacle, as reported by the experimenter.",
        scope="One trial per independently tuned controller with different manually generated obstacle motions. Tracking error includes intentional avoidance motion. Descriptive comparison; not an isolated predictor ablation or controlled safety benchmark.",
    )
    metrics["base_to_obstacle_point"] = {}
    for key, r in runs.items():
        t, distance = obstacle_distance(r)
        metrics["base_to_obstacle_point"][key] = dict(
            valid_unique_samples=len(t), minimum_distance_m=float(distance.min()),
            minimum_at_task_time_s=float(t[np.argmin(distance)]),
            definition="Planar distance from robot base center to the tracked obstacle point; not body clearance or contact evidence.",
        )
    return metrics


def broken_trace(t, values):
    times, points = [], []
    for ids in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > MAX_GAP) + 1):
        if not len(ids):
            continue
        if times:
            times.append(np.array([t[ids[0]] - 1e-6]))
            points.append(np.full((1, 2), np.nan))
        times.append(t[ids])
        points.append(np.c_[t[ids], values[ids]])
    return np.concatenate(times), np.concatenate(points)


def quantitative_plot(kind, runs, metrics):
    fig = plt.figure(figsize=(3.375, 1.25))
    ax = fig.add_axes([35 / 243, 22 / 90, 204 / 243, 64 / 90])
    duration = metrics["duration_s"]
    records = []
    for key, r in runs.items():
        if kind == "base_obstacle_distance":
            t, values = obstacle_distance(r)
        else:
            valid = (r["t"] >= 0) & (r["t"] <= duration)
            t = r["t"][valid]
            values = (np.linalg.norm(r["error"][valid, :2], axis=1) * 100
                      if kind == "position_error"
                      else np.abs(np.degrees(r["error"][valid, 2])))
        t, xy = broken_trace(t, values)
        line, = ax.plot(xy[:, 0], xy[:, 1], color=COLORS[key], lw=.65, zorder=3)
        marker, = ax.plot([], [], "o", color=COLORS[key], ms=2.5, mew=0, zorder=4)
        records.append((line, marker, t, xy))
    if kind == "position_error":
        ax.set(ylim=(0, 185), yticks=[0, 50, 100, 150], ylabel="Position error (cm)")
    elif kind == "heading_error":
        ax.set(ylim=(0, 40), yticks=[0, 10, 20, 30, 40], ylabel=r"Heading error ($^\circ$)")
    else:
        ax.set(ylim=(0, 4.2), yticks=[0, 1, 2, 3, 4],
               ylabel="Obstacle distance (m)")
    ax.set(xlim=(0, duration), xticks=[0, 40, 80, 120, 160], xlabel="Task time (s)")
    ax.axvline(metrics["nominal_path_duration_s"], color=COLORS["reference"],
               lw=.5, ls=":", alpha=.6, zorder=1)
    ax.grid(False)
    ax.tick_params(pad=1.5)
    ax.xaxis.labelpad = 1.5
    ax.yaxis.labelpad = 1.5
    handles, labels = shared.legend_handles(include_reference=False)
    ax.legend(handles, labels, ncol=1, loc="upper right", frameon=False,
              handlelength=.9, handletextpad=.4, borderaxespad=.3,
              labelspacing=.1)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for item in [ax.xaxis.label, ax.yaxis.label, ax.get_legend(),
                 *ax.get_xticklabels(), *ax.get_yticklabels()]:
        box = item.get_window_extent(renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.x1 + 1 or box.y1 > fig.bbox.y1 + 1:
            raise ValueError(f"Clipped label in {kind}: {item}")
    legend = ax.get_legend().get_window_extent(renderer)
    for line, _, _, xy in records:
        finite = xy[np.isfinite(xy).all(axis=1)]
        if np.any((finite[:, 1] < ax.get_ylim()[0]) | (finite[:, 1] > ax.get_ylim()[1])):
            raise ValueError(f"Clipped measurements: {kind}")
        points = ax.transData.transform(finite)
        if np.any((points[:, 0] >= legend.x0) & (points[:, 0] <= legend.x1)
                  & (points[:, 1] >= legend.y0) & (points[:, 1] <= legend.y1)):
            raise ValueError(f"Legend overlaps a measured curve: {kind}")
    return fig, records


def floor_reference(ax, image, key, r, calibration, background, annotation):
    """Project physical reference disks at z=0 and keep them behind the robot."""
    cv2 = data.cv2
    small = cv2.resize(image[:, :, ::-1], (960, 540))
    difference = cv2.cvtColor(cv2.absdiff(small, background), cv2.COLOR_BGR2GRAY)
    foreground = cv2.dilate((difference > 28).astype(np.uint8) * 255,
                            np.ones((3, 3), np.uint8))
    foreground[:325] = 0
    star_foreground = foreground.copy()
    x0, y0, x1, y1 = annotation["robot_bounds"]
    foreground[y0:y1 + 1, x0:x1 + 1] = 255
    # Turning and dwelling repeat poses; the return traverses the same L.
    # Draw each physical segment once, without inventing a closed polygon.
    seen, polygons = set(), []
    for first, second in zip(r["path"].waypoint_poses[:-1, :2],
                             r["path"].waypoint_poses[1:, :2]):
        if np.linalg.norm(second - first) < 1e-8:
            continue
        edge = tuple(sorted([tuple(np.round(first, 8)), tuple(np.round(second, 8))]))
        if edge in seen:
            continue
        seen.add(edge)
        polygons.extend(data.ground_dots(np.array([first, second]), key,
                                         calibration, foreground))
    if not polygons:
        raise ValueError("No visible ground-reference dots")
    ax.add_collection(PolyCollection(
        polygons, facecolors=COLORS["reference"], edgecolors="none",
        alpha=shared.REFERENCE["ground_alpha"], zorder=3))
    return star_foreground


def floor_visibility_clip(polygon, foreground):
    """Keep the floor star behind the cable using the reviewed foreground mask.

    Small floor-pixel rectangles form a vector clipping path only around the
    star. This preserves the original foreground photograph over the marker.
    """
    lower = np.maximum(np.floor(polygon.min(axis=0) - 1).astype(int), 0)
    upper = np.minimum(np.ceil(polygon.max(axis=0) + 1).astype(int), [959, 539])
    rectangles = []
    for y in range(lower[1], upper[1] + 1):
        xs = np.flatnonzero(foreground[y, lower[0]:upper[0] + 1] == 0) + lower[0]
        for run in np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1):
            if len(run):
                a, b = run[0] - .5, run[-1] + .5
                rectangles.append([[a, y - .5], [b, y - .5],
                                   [b, y + .5], [a, y + .5]])
    if not rectangles:
        return None
    return MplPath.make_compound_path_from_polys(np.asarray(rectangles))


def photo_axes(ax, image, timestamp, key, r, calibration, background, scene,
               requested_time, label=None):
    x0, y0, x1, y1 = np.array(CROP) / 4
    # Embed only the people-free crop in exported PDFs, rather than embedding
    # the full scene underneath an invisible clipping rectangle.
    ax.imshow(image[CROP[1]:CROP[3], CROP[0]:CROP[2]],
              extent=(x0, x1, y1, y0), interpolation="lanczos")
    annotation = scene[key][f"{requested_time:g}"]
    star_foreground = floor_reference(ax, image, key, r, calibration, background, annotation)
    final_reference, _ = r["path"].reference(np.array([r["path"].task_end]))
    goal = data.floor_projection(final_reference[:, :2], key, calibration)[0]
    # Project every star vertex at z=0 with the same camera as the floor dots.
    # Occlude individual foreground pixels, rather than suppressing the whole
    # marker when its center falls inside a conservative robot bounding box.
    phase = np.pi / 2 + np.arange(10) * np.pi / 5
    radius = scene["reference_goal_outer_radius_m"] * np.where(
        np.arange(10) % 2 == 0, 1., scene["reference_goal_inner_radius_fraction"])
    world_star = final_reference[0, :2] + radius[:, None] * np.c_[np.cos(phase), np.sin(phase)]
    projected_star = data.floor_projection(world_star, key, calibration)
    star = PolyCollection(
        [projected_star], facecolors=scene["reference_goal_color"],
        edgecolors="#FFF4EC", linewidths=.13, zorder=4)
    clip = floor_visibility_clip(projected_star, star_foreground)
    if clip is not None:
        ax.add_collection(star)
        star.set_clip_path(clip, ax.transData)
    ax.add_patch(Circle(
        annotation["obstacle_center"], scene["obstacle_circle_radius_px"],
        fill=False, edgecolor=COLORS["obstacle_annotation"],
        lw=scene["annotation_linewidth_pt"], alpha=.95, zorder=6))
    ax.set(xlim=(x0, x1), ylim=(y1, y0))
    ax.set_axis_off()
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False,
                           edgecolor=COLORS["text"], lw=.5, clip_on=False))
    box = dict(facecolor="black", edgecolor="none", alpha=.5, pad=1.)
    ax.text(.025, .04, rf"$t_v = {timestamp:.0f}$ s", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=7, color="white", bbox=box)
    if label:
        ax.text(.025, .96, label, transform=ax.transAxes, ha="left", va="top",
                fontsize=7, color="white", bbox=box)


def snapshots(key, r, cache, out, calibration, scene):
    images, sources = [], []
    for i, t in enumerate(METHODS[key][2]):
        destination = cache / f"{key}_{t:g}.png"
        record = data.extract(r["video"], t, destination)
        image = np.asarray(Image.open(destination).convert("RGB"))
        images.append(image)
        sources.append(record)
    width = 3.375
    gap = .006
    cell_width = (1 - 2 * .002 - 2 * gap) / 3
    aspect = (CROP[3] - CROP[1]) / (CROP[2] - CROP[0])
    height = width * cell_width * aspect + .005
    background = np.median([
        data.cv2.imread(str(cache.parent / "calibration_frames" / f"{key}_{row['video_s']}.png"))
        for row in json.loads(Path(__file__).with_name("calibration_annotations.json").read_text())[key]
    ], axis=0).astype(np.uint8)
    fig = plt.figure(figsize=(width, height))
    for i, (image, record) in enumerate(zip(images, sources)):
        ax = fig.add_axes([.002 + i * (cell_width + gap), .003, cell_width, .994])
        photo_axes(ax, image, record["source_pts_s"], key, r, calibration,
                   background, scene, METHODS[key][2][i],
                   ("(a)" if key == "kcf" else "(b)") if i == 0 else None)
    shared.save_static(fig, f"hardware_{key}", out)
    plt.close(fig)
    sequence = out / "frames" / f"hardware_{key}"
    sequence.mkdir(parents=True, exist_ok=True)
    snapshots_out = out / "snapshots"
    snapshots_out.mkdir(exist_ok=True)
    for i, (image, record) in enumerate(zip(images, sources)):
        fig = plt.figure(figsize=(width / 3, width / 3 * aspect))
        ax = fig.add_axes([.002, .003, .996, .994])
        photo_axes(ax, image, record["source_pts_s"], key, r, calibration,
                   background, scene, METHODS[key][2][i])
        shared.save_static(fig, f"{key}_{i + 1:02d}", snapshots_out, png_height=1300)
        shared.write_frame(fig, sequence / f"frame_{i:04d}.png", 1200)
        plt.close(fig)
    frames = [Image.open(sequence / f"frame_{i:04d}.png").convert("RGB")
              for i in range(len(images))]
    frames[0].save(out / f"hardware_{key}.gif", save_all=True,
                   append_images=frames[1:], duration=1200, loop=0)
    data.write_json(sequence / "timing.json", dict(
        type="Three-snapshot storyboard, not continuous or constant-speed playback",
        source_video_time_s=[record["source_pts_s"] for record in sources],
        display_duration_per_snapshot_ms=1200,
    ))
    return dict(source_frames=sources, crop_original_pixels=CROP,
                labels="Rounded video elapsed time; camera/clock registration is estimated, not hardware synchronized",
                obstacle_circles_960={f"{t:g}": scene[key][f"{t:g}"]["obstacle_center"]
                                      for t in METHODS[key][2]},
                reference="Original out-and-back L-shaped reference projected at z=0; dark #222222 disks match R1 exactly; dots are occluded by the robot/cable",
                reference_goal_marker=dict(
                    world_xy=r["path"].reference(np.array([r["path"].task_end]))[0][0, :2].tolist(),
                    marker="*", color=scene["reference_goal_color"],
                    outer_radius_m=scene["reference_goal_outer_radius_m"],
                    inner_radius_fraction=scene["reference_goal_inner_radius_fraction"],
                    ground_z_m=shared.REFERENCE["ground_z_m"],
                    interpretation="Red star polygon with every vertex projected at z=0, using the same camera projection as the path. This out-and-back path shares its start and goal. Hidden where the robot covers the point."),
                edits="Identical rectangular crop; thin frame; Times labels; vector obstacle circles and approximate floor reference. No image synthesis, background replacement, geometric warping, or photometric edits.",
                people="Only the six reviewed, people-free crops are exported; setup frames excluded.")


def latex_block(metrics):
    return r"""% Compact single-column layout; change 0.85 to adjust the graphic stack.
\begin{figure}[!t]
    \centering
    \begin{minipage}{0.85\columnwidth}
        \centering
        \includegraphics[width=\linewidth]{figures/Obstacle/hardware_kcf.pdf}
        \par\nointerlineskip\vspace{1pt}
        \includegraphics[width=\linewidth]{figures/Obstacle/hardware_si.pdf}
        \par\nointerlineskip\vspace{2pt}
        \includegraphics[width=\linewidth]{figures/Obstacle/position_error.pdf}
    \end{minipage}
    \par
    \setlength{\abovecaptionskip}{2pt}
    \caption{Hardware obstacle avoidance with (a) KCF MPC and (b) SI MPC
    using the same pretrained locomotion policy. Green circles mark the
    moving obstacle; dark dots show the approximate ground reference;
    red stars mark its shared start/end point. Both trials avoided the
    obstacle. Bottom: position tracking error, including avoidance
    deviations; the dotted line marks goal hold. Snapshots use video time;
    the plot uses task time. One trial per independently tuned controller;
    obstacle motions differed.}
    \label{fig:hardware-obstacle}
\end{figure}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path.home() / "Desktop/RSS2027")
    parser.add_argument("--output", type=Path, default=ROOT / "data/data/paper_r2/draft")
    parser.add_argument("--skip-animations", action="store_true")
    parser.add_argument("--hardware-only", action="store_true",
                        help="Update photo annotations and packages; retain existing quantitative plots")
    parser.add_argument("--geometry-python", type=Path,
                        default=Path.home() / "miniconda3/envs/robot_sim/bin/python")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "data/data/paper_r2/_working/source_frames"
    cache.mkdir(parents=True, exist_ok=True)
    shared.apply_style(plt)
    runs = load_runs(args.data_root)
    metrics = summarize(runs)
    metadata = out / "metadata"
    metadata.mkdir(exist_ok=True)
    data.write_json(metadata / "metrics.json", metrics)
    data.write_json(metadata / "style.json", STYLE)
    calibration_path = cache.parent / "calibration.json"
    annotations_path = Path(__file__).with_name("calibration_annotations.json")
    calibration = json.loads(calibration_path.read_text()) if calibration_path.exists() else {}
    if calibration.get("annotations_sha256") != hashlib.sha256(annotations_path.read_bytes()).hexdigest():
        from calibrate_r2 import calibrate
        calibration = calibrate(runs, cache.parent, data, args.geometry_python)
    scene = json.loads(Path(__file__).with_name("scene_annotations.json").read_text())
    data.write_json(metadata / "calibration.json", calibration)
    data.write_json(metadata / "scene_annotations.json", scene)
    sources = {}
    for key, r in runs.items():
        sources[key] = dict(
            trace=r["source"].name,
            trace_sha256=hashlib.sha256(r["source"].read_bytes()).hexdigest(),
            reference_reconstruction_max_abs_difference=r["reference_max_difference"],
            settings=r["settings"], video=r["video"].name,
            snapshots=snapshots(key, r, cache, out, calibration, scene),
        )
        print("Exported hardware snapshots:", key, flush=True)
    data.write_json(metadata / "sources.json", sources)
    animations_path = metadata / "animations.json"
    animations = json.loads(animations_path.read_text()) if args.hardware_only and animations_path.exists() else {}
    for kind in (() if args.hardware_only else ("position_error", "heading_error", "base_obstacle_distance")):
        fig, records = quantitative_plot(kind, runs, metrics)
        shared.save_static(fig, kind, out, png_height=1300)
        print("Exported PDF/PNG:", kind, flush=True)
        if not args.skip_animations:
            animations[kind] = shared.animate_plot(
                fig, records, kind, runs, metrics, out,
                frame_height=650, gif_height=400)
            print("Exported GIF and PNG sequence:", kind, flush=True)
        plt.close(fig)
    data.write_json(metadata / "animations.json", animations)
    (out / "include_r2.tex").write_text(latex_block(metrics))
    (out / "README.txt").write_text(
        "R2 HARDWARE OBSTACLE FIGURE — DRAFT\n\n"
        "hardware_kcf / hardware_si: separate three-snapshot rows, PDF/PNG;\n"
        "GIFs cycle the selected snapshots, not continuous video. Individual\n"
        "snapshots are in snapshots/. No people appear in these selected crops.\n"
        "Only (a)/(b) appear in the photo rows; controller names are in the\n"
        "plot legend and caption. Labels tv are rounded video timestamps.\n"
        "Light-green circles identify the physical movable obstacle end.\n"
        "Black dotted floor overlays show the recorded out-and-back L-shaped\n"
        "reference at z=0, using the exact dark #222222 reference style of R1.\n"
        "A red star marks the shared start/end reference point; it is hidden\n"
        "in snapshots where the robot covers that point. The star is a\n"
        "floor-plane polygon with every vertex at z=0, using the same\n"
        "perspective projection as the dotted reference path.\n"
        "Projection\n"
        "is estimated from logged robot geometry and checked against held-out\n"
        "landmarks. See metadata/calibration.json and scene_annotations.json.\n\n"
        "position_error / heading_error / base_obstacle_distance: separate\n"
        "Times-family, blue-KCF/red-SI, boxed plots with internal two-row\n"
        "borderless legends and no grids. PNG sequences are in frames/.\n"
        "The dotted vertical line marks the final goal hold. Distance is\n"
        "base-center to tracked obstacle point in XY, NOT body clearance.\n\n"
        "Evidence: both trials successfully avoided the obstacle (experimenter\n"
        "report). Independent tuning and different manually moved obstacle\n"
        "trajectories prevent a controlled predictor-only or safety claim.\n"
        "Tracking error includes intentional avoidance. KCF has lower overall\n"
        "position/heading RMSE; initial nominal-path position RMSE is slightly\n"
        "higher. All three time windows are retained in metadata/metrics.json.\n"
        "The full plot record is retained; snapshots are illustrative moments,\n"
        "not matched obstacle encounters or event-synchronized quantitative data.\n\n"
        "Suggested main-paper layout: two photo rows above position error,\n"
        "one column; see include_r2.tex. Heading and distance remain optional.\n"
        "Do not call 0.75 m a collision threshold; it is a cost activation radius.\n\n"
        "Reproduce: python paper/figures/r2/export_r2.py\n")
    bundle = out / "r2_panels.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.rglob("*")):
            if (path.is_file() and path.suffix != ".zip"
                    and "frames" not in path.relative_to(out).parts):
                archive.write(path, path.relative_to(out))
    if not args.skip_animations:
        with zipfile.ZipFile(out / "r2_png_sequences.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted((out / "frames").rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(out))
    print(json.dumps(metrics["windows"], indent=2), flush=True)
    print("Draft:", out, flush=True)


if __name__ == "__main__":
    main()
