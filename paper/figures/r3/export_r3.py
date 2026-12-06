#!/usr/bin/env python3
"""Paper maze figures from existing matched simulations, with no new trials.

All panels remain separate PDF/PNG/GIF assets. Original states, source video,
contact logs, and controllers are read only. Monte Carlo/table work is deferred.
"""

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

os.environ.setdefault("MPLCONFIGDIR", "/tmp/r3-mpl-cache")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "paper/figures/r1"))
sys.path.insert(0, str(ROOT))
import export_r1 as media
from export_maze_motion import export_motion
from export_r1 import plt, np, STYLE, COLORS
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from utils.path_planning import MazeGrid

MODELS = {"kcf": "kcf", "si": "single_integrator"}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_runs(source):
    runs = {}
    for key, directory in MODELS.items():
        p = source / directory
        report = json.loads((p / "run_report.json").read_text())
        plan = json.loads((p / "trial_plan.json").read_text())
        maze = json.loads((p / "maze.json").read_text())
        with np.load(p / "g1_rom_data.npz", allow_pickle=False) as a:
            pose, dt = a["q_rom_log"][0].copy(), float(a["log_dt"])
        with np.load(p / "reference_log.npz", allow_pickle=False) as a:
            rt, reference = a["time"].copy(), a["pose"].copy()
        with np.load(p / "initial_state.npz", allow_pickle=False) as a:
            initial = {k: a[k].copy() for k in a.files}
        with np.load(p / "wall_contacts.npz", allow_pickle=False) as a:
            contacts = a["records"].copy()
        t = np.arange(len(pose)) * dt
        if not np.isfinite(pose).all() or not np.isfinite(reference).all():
            raise ValueError("Nonfinite recorded state/reference")
        assert report["completed"] and report["first_fall_time_s"] is None
        assert len(contacts) == report["wall_contact_steps"]
        assert abs(len(contacts) * .002 - report["wall_contact_duration_s"]) < 1e-12
        for contact in contacts:
            assert sum(e["start_s"] - 1e-8 <= contact[0] <= e["end_s"] + 1e-8
                       for e in report["contact_episodes"]) == 1
            assert contact[1] <= 0
        initial_reference_xy = reference[1, :2]
        config = plan["mpc"]["maze_reference"]
        grid = MazeGrid(maze, resolution=config["resolution_m"],
                        robot_radius=config["robot_radius_m"], clearance=config["clearance_m"])
        route = grid.plan(initial_reference_xy, maze["goal_pose"][:2])
        runs[key] = dict(p=p, report=report, plan=plan, maze=maze, pose=pose,
                         t=t, rt=rt, reference=reference, initial=initial,
                         contacts=contacts, route=route)
    first, second = runs.values()
    assert first["maze"] == second["maze"]
    for key in first["initial"]:
        np.testing.assert_array_equal(first["initial"][key], second["initial"][key])
    np.testing.assert_allclose(first["route"], second["route"], atol=1e-10, rtol=0)
    for setting in ("horizon", "maze_reference", "reference_workspace", "reference_startup",
                    "input_lower_bounds", "input_upper_bounds", "seed"):
        assert first["plan"]["mpc"][setting] == second["plan"]["mpc"][setting], setting
    for name in ("utils/path_planning.py", "utils/kcf_reference.py"):
        assert sha256(ROOT / name) == first["report"]["source_sha256"][name]
        assert first["report"]["source_sha256"][name] == second["report"]["source_sha256"][name]
    return runs


def route_progress(pose, route):
    starts, delta = route[:-1], np.diff(route, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    fraction = np.clip(np.sum((pose[:, None, :2] - starts) * delta, axis=2)
                       / lengths ** 2, 0, 1)
    nearest = starts + fraction[:, :, None] * delta
    distance_squared = np.sum((pose[:, None, :2] - nearest) ** 2, axis=2)
    segment = np.argmin(distance_squared, axis=1)
    prefix = np.r_[0, np.cumsum(lengths)]
    return prefix[segment] + fraction[np.arange(len(pose)), segment] * lengths[segment]


def walls(ax, maze):
    for wall in maze["walls"]:
        center, size = np.asarray(wall["center_xy"]), np.asarray(wall["size_xy"])
        if abs(wall.get("yaw", 0)) > 1e-12:
            raise ValueError("This archived figure expects the recorded axis-aligned maze")
        ax.add_patch(Rectangle(center - size / 2, *size, facecolor="#D3D3D3",
                               edgecolor="#8A8A8A", linewidth=.3, zorder=1))


def make_map(key, run):
    # Compact half-column canvas, matching the reference Figure 6 bottom row.
    fig = plt.figure(figsize=(1.66, 1.40))
    ax = fig.add_axes([.24, .24, .74, .73])
    ax.set_aspect("equal", adjustable="box")
    ax.set(xlim=(-2.32, 2.32), ylim=(-2.32, 3.38), xlabel="$x$ (m)", ylabel="$y$ (m)")
    ax.xaxis.label.set_fontsize(6); ax.yaxis.label.set_fontsize(6)
    ax.tick_params(labelsize=5.5, length=2, pad=1.5)
    ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])
    walls(ax, run["maze"])
    route = run["route"]
    ax.plot(route[:, 0], route[:, 1], color=COLORS["reference"], ls=":", lw=.45, zorder=4)
    active = run["t"] <= run["report"]["goal_time_s"] + 1e-8
    line, = ax.plot(run["pose"][active, 0], run["pose"][active, 1],
                    color=COLORS[key], lw=.85, zorder=3)
    cursor, = ax.plot([], [], "o", color=COLORS[key], ms=2.8, zorder=6)
    spawn, goal = run["maze"]["spawn_pose"], run["maze"]["goal_pose"]
    ax.plot(*spawn[:2], "o", mfc="white", mec=COLORS["reference"], mew=.65, ms=3, zorder=6)
    ax.plot(*goal[:2], "*", color=COLORS["si"], ms=5, mew=.3, zorder=6)
    labels = ["KCF" if key == "kcf" else "SI", "Reference"]
    ax.legend([Line2D([0], [0], color=COLORS[key], lw=.85),
               Line2D([0], [0], color=COLORS["reference"], ls=":", lw=.45)],
              labels, loc="upper right", ncol=1, frameon=False, fontsize=5.5)
    contact_artists = []
    for event in run["report"]["contact_episodes"]:
        xy = [np.interp(event["start_s"], run["t"], run["pose"][:, j]) for j in range(2)]
        cross, = ax.plot(*xy, "x", color=COLORS["si"], ms=3.4, mew=.65, zorder=7)
        contact_artists.append((cross, event["start_s"]))
    clock = ax.text(.03, .88, "", transform=ax.transAxes, va="top", fontsize=6)
    return fig, dict(line=line, cursor=cursor, active=active, clock=clock, contacts=contact_artists)


def make_progress(runs):
    fig = plt.figure(figsize=(3.375, 1.35))
    ax = fig.add_axes([.16, .28, .81, .68])
    total = float(np.linalg.norm(np.diff(runs["kcf"]["route"], axis=0), axis=1).sum())
    ax.set(xlim=(0, 226.18), ylim=(0, 24.5), xlabel="Simulation time (s)", ylabel="Route progress (m)")
    ax.set_xticks([0, 50, 100, 150, 200]); ax.set_yticks([0, 5, 10, 15])
    ax.axhline(total, color=COLORS["reference"], lw=.65, ls=":", zorder=1)
    artists = {}
    for key, run in runs.items():
        progress = route_progress(run["pose"], run["route"])
        line, = ax.plot(run["t"], progress, color=COLORS[key], lw=.85, zorder=3)
        cursor, = ax.plot([], [], "o", color=COLORS[key], ms=2.5, zorder=4)
        goal = run["report"]["goal_time_s"]
        goal_y = float(np.interp(goal, run["t"], progress))
        point, = ax.plot(goal, goal_y, "o", color=COLORS[key], ms=2.5, zorder=4)
        label = ax.text(goal - 1, goal_y + .8 if key == "kcf" else goal_y - 3.5,
                        f"{goal:.1f} s", color=COLORS[key], ha="right",
                        va="bottom" if key == "kcf" else "top", fontsize=7)
        artists[key] = dict(line=line, cursor=cursor, progress=progress, point=point, label=label)
    handles, labels = media.legend_handles(include_reference=False)
    ax.legend(handles, labels, loc="upper right", ncol=1, frameon=False)
    return fig, artists


def animate_map(fig, artists, key, run, out, clock):
    directory = out / "frames" / f"maze_{key}"
    directory.mkdir(parents=True, exist_ok=True)
    active = artists["active"]
    times, xy = run["t"][active], run["pose"][active, :2]
    for i, t in enumerate(clock):
        upto = np.searchsorted(times, t, side="right")
        artists["line"].set_data(xy[:upto, 0], xy[:upto, 1])
        current = min(np.searchsorted(run["t"], t), len(run["t"]) - 1)
        artists["cursor"].set_data(run["pose"][current:current + 1, 0], run["pose"][current:current + 1, 1])
        artists["clock"].set_text(f"$t={t:.1f}$ s")
        for cross, start in artists["contacts"]: cross.set_visible(t >= start)
        media.write_frame(fig, directory / f"frame_{i:04d}.png", STYLE["exports"]["animation_width_px"])
    media.encode_gif(directory, out / f"maze_{key}.gif", STYLE["exports"]["gif_fps"])
    write_json(directory / "timing.json", {"simulation_time_s": clock.tolist(), "fps": STYLE["exports"]["gif_fps"],
                                          "speedup": float(clock[-1] / ((len(clock) - 1) / STYLE["exports"]["gif_fps"]))})


def export_animations(runs, out, maps, progress, clock):
    for key, run in runs.items():
        animate_map(*maps[key], key, run, out, clock)
        print(f"Animation: maze_{key}", flush=True)
    fig, artists = progress
    directory = out / "frames/route_progress"; directory.mkdir(parents=True, exist_ok=True)
    for i, t in enumerate(clock):
        for key, a in artists.items():
            times = runs[key]["t"]; upto = np.searchsorted(times, t, side="right")
            a["line"].set_data(times[:upto], a["progress"][:upto])
            a["cursor"].set_data(times[upto - 1:upto], a["progress"][upto - 1:upto])
            visible = t >= runs[key]["report"]["goal_time_s"]
            a["point"].set_visible(visible); a["label"].set_visible(visible)
        media.write_frame(fig, directory / f"frame_{i:04d}.png", STYLE["exports"]["animation_width_px"])
    media.encode_gif(directory, out / "route_progress.gif", STYLE["exports"]["gif_fps"])
    write_json(directory / "timing.json", {"simulation_time_s": clock.tolist(), "fps": STYLE["exports"]["gif_fps"]})
    print("Animation: route_progress", flush=True)


def archive_turn_closeups(out):
    """Reversibly remove superseded derived images from the deliverables."""
    paths = [p for p in out.glob("turn_*") if p.is_file()]
    paths += [p for p in (out / "frames").glob("turn_*") if p.is_dir()]
    legacy = out / "metadata/recorded_pose_replay.json"
    if legacy.exists(): paths.append(legacy)
    archive = out.parent / "_working/historical_turn_closeups"
    for p in paths:
        destination = archive / p.relative_to(out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(f"Archive already exists: {destination}")
        shutil.move(str(p), str(destination))


def latex_block():
    return r"""% Across both columns. Each panel remains an independent PDF.
\begin{figure*}[!t]
    \centering
    \includegraphics[width=0.49\textwidth]{figures/Maze/motion_kcf.pdf}\hfill
    \includegraphics[width=0.49\textwidth]{figures/Maze/motion_si.pdf}
    \par
    \setlength{\abovecaptionskip}{2pt}
    \caption{Simulated maze navigation with (a) KCF and (b) SI MPC.
    Faded recorded poses show motion along the shared dotted reference;
    blue and red curves show measured base trajectories. Red circles mark
    four regions containing eight brief SI hand--wall contact episodes;
    KCF recorded none. Both reached the goal. One trial per tuned controller.}
    \label{fig:maze-navigation}
\end{figure*}
"""


def map_latex_block():
    return r"""% Two compact plots in one paper column, each about half a column wide.
\begin{figure}[!t]
    \centering
    \includegraphics[width=0.49\linewidth]{figures/Maze/maze_kcf.pdf}\hfill
    \includegraphics[width=0.49\linewidth]{figures/Maze/maze_si.pdf}
    \par
    \setlength{\abovecaptionskip}{2pt}
    \caption{Recorded base trajectories in the maze trials. Dots denote the
    shared geometric reference; crosses mark SI base positions during
    hand--wall contact episodes.}
    \label{fig:maze-base-trajectories}
\end{figure}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/data/maze_async_continue_20261127")
    parser.add_argument("--output", type=Path, default=ROOT / "data/data/paper_r3/draft")
    parser.add_argument("--motion", type=Path, default=ROOT / "data/data/paper_r3/_working/motion")
    parser.add_argument("--skip-animations", action="store_true")
    parser.add_argument("--motion-only", action="store_true",
                        help="Retain existing quantitative plots and their animations")
    parser.add_argument("--render-motion", action="store_true",
                        help="Rebuild recorded-pose renders before exporting")
    args = parser.parse_args()
    source, out, motion = args.source.resolve(), args.output.resolve(), args.motion.resolve()
    out.mkdir(parents=True, exist_ok=True)
    media.apply_style(plt)
    runs = load_runs(source)
    if not args.motion_only:
        maps = {}
        for key, run in runs.items():
            maps[key] = make_map(key, run)
            media.save_static(maps[key][0], f"maze_{key}", out)
            print(f"PDF/PNG: maze_{key}", flush=True)
        progress = make_progress(runs)
        media.save_static(progress[0], "route_progress", out)
    if args.render_motion or not (motion / "motion.json").exists():
        renderer_python = Path("/home/subuntu/miniconda3/envs/robot_sim/bin/python")
        command = [str(renderer_python), str(Path(__file__).with_name("build_maze_motion.py")),
                   "--source", str(source), "--output", str(motion)]
        if args.skip_animations: command.append("--static-only")
        subprocess.run(command, check=True, cwd=ROOT)
    archive_turn_closeups(out)
    export_motion(out, motion, animations=not args.skip_animations)
    (out / "include_r3.tex").write_text(latex_block())
    (out / "include_r3_maps.tex").write_text(map_latex_block())
    metadata = out / "metadata"; metadata.mkdir(exist_ok=True)
    source_names = ["comparison.json"] + [f"{m}/{n}" for m in MODELS.values() for n in (
        "g1_rom_data.npz", "g1_29dof_data.npz", "reference_log.npz", "wall_contacts.npz",
        "run_report.json", "trial_plan.json", "initial_state.npz", "maze.json")]
    write_json(metadata / "sources.json", {
        "source_root": str(source), "source_files": {n: sha256(source / n) for n in source_names},
        "new_simulations": False, "monte_carlo_or_tables": False,
        "shared": "Initial qpos, qvel and previous action identical; same maze, geometric route, horizon, reference configuration, bounds, and seed.",
        "scope": "One recorded asynchronous trial per independently tuned controller. Gains, standing-hold heading gain, iCEM iterations and warm spread differ. This is not a predictor-only ablation.",
        "reference": "Same geometric route; each trial's reference clock is feedback gated, so time histories differ.",
        "contacts": "500 Hz simulated robot/wall contacts. All logged pairs involve left_hand_collision. Eight grouped episodes occupy 109 physics steps (0.218 s); they are brief contacts, not a fall or failed goal arrival.",
    })
    write_json(metadata / "validation.json", {
        "initial_states_identical": True, "maze_identical": True, "geometric_route_identical": True,
        "finite_saved_states_and_references": True, "source_planner_hashes_match_saved_runs": True,
        "all_contact_records_covered_by_one_reported_episode": True,
        "contact_duration_matches_saved_physics_steps": True,
        "route": runs["kcf"]["route"].tolist(),
        "route_length_m": float(np.linalg.norm(np.diff(runs["kcf"]["route"], axis=0), axis=1).sum()),
        "progress_definition": "Nearest-point projection of recorded base XY onto the shared polyline, including any backward fluctuations; no forced monotonicity or retiming.",
        "outcomes": {k: {field: r["report"][field] for field in (
            "completed", "goal_time_s", "wall_contact_steps", "wall_contact_duration_s", "first_fall_time_s")}
                     for k, r in runs.items()},
    })
    shutil.copyfile(ROOT / "paper/figures/style.json", metadata / "style.json")
    write_json(metadata / "contact_events.json", {k: r["report"]["contact_episodes"] for k, r in runs.items()})
    if not args.motion_only and not args.skip_animations:
        end = min(r["t"][-1] for r in runs.values())
        fps = STYLE["exports"]["gif_fps"]
        clock = np.linspace(0, end, math.ceil(end / 10 * fps) + 1)
        export_animations(runs, out, maps, progress, clock)
    plt.close("all")
    (out / "README.txt").write_text(
        "R3 maze figure draft: all assets are independent PDF/PNG/GIF files.\n"
        "Recommended wide layout: motion_kcf (a) and motion_si (b) side by side across both columns.\n"
        "Earlier single-pose turn close-ups were archived under ../_working/historical_turn_closeups/.\n"
        "maze_kcf, maze_si and route_progress remain available as separate quantitative plots.\n"
        "Use include_r3.tex and copy the chosen PDFs to figures/Maze/ in Overleaf.\n"
        "include_r3_maps.tex arranges the two compact maps side by side within one column.\n"
        "Open the accompanying IEEEtran layout proof at ../_working/reviews/layout.pdf.\n"
        "Motion composites use a shared true-scale overhead camera, original MuJoCo materials and unchanged logged poses.\n"
        "Earlier robot-only layers are blurred and faded; the latest robot keeps its original silver/black color and sharpness.\n"
        "Environment, paths, labels and contact circles remain sharp. No method tint is applied to robot materials.\n"
        "Compact maze maps are 1.66 x 1.40 inches, matching half-column bottom-row proportions in reference Figure 6.\n"
        "Nineteen poses per method: common route-distance targets, start, goal and four matched contact turns.\n"
        "Four red SI contact-region circles account for all eight logged contact episodes.\n"
        "Counts come from original 500 Hz contact logs; circle positions are estimated from original 100 Hz saved poses.\n"
        "Matching turn poses share route stage and heading, not simulation time. No pose was translated or rotated.\n"
        "GIFs are progressive multiple-exposure storyboards at 2 fps with irregular exact source times, not constant-speed playback.\n"
        "PNG sequences and timing.json retain exact source times for editing; motion panels have no time footers.\n"
        "KCF reached the goal at 165.30 s without wall contacts; SI reached it at 221.18 s with eight brief hand/wall contact episodes.\n"
        "The geometric route is shared, but reference progression is feedback gated separately. Each tuned profile was retained.\n"
        "No new simulation, Monte Carlo, aggregate table, controller edit, or source-video edit was performed.\n"
    )
    for filename, include_frames in (("r3_panels.zip", False), ("r3_png_sequences.zip", True)):
        with zipfile.ZipFile(out / filename, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for p in sorted(out.rglob("*")):
                if not p.is_file() or p.suffix == ".zip": continue
                is_frame = "frames" in p.relative_to(out).parts
                if is_frame != include_frames: continue
                archive.write(p, p.relative_to(out))
    print(f"Maze assets: {out}", flush=True)


if __name__ == "__main__":
    main()
