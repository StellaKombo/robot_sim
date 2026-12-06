#!/usr/bin/env python3
"""Render full-maze motion composites directly from recorded robot poses.

Original logged poses are rendered in MuJoCo with one shared camera. Robot-only
depth-tested image layers are blurred/faded for earlier poses and composited as
a multiple-exposure illustration. No dynamics, controller, pose alignment, or
new experiment is involved.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import mujoco
import numpy as np
from PIL import Image, ImageFilter
from utils.path_planning import MazeGrid

METHODS = {"kcf": "kcf", "si": "single_integrator"}
COLORS = {"kcf": np.array([31, 119, 180]) / 255,
          "si": np.array([214, 39, 40]) / 255}
FIELD_M = 5.0


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def load(source):
    runs = {}
    for key, directory in METHODS.items():
        p = source / directory
        with np.load(p / "g1_29dof_data.npz", allow_pickle=False) as a:
            q, dt = a["q_log"][0].copy(), float(a["log_dt"])
        with np.load(p / "g1_rom_data.npz", allow_pickle=False) as a:
            pose, velocity = a["q_rom_log"][0].copy(), a["v_rom_log"][0].copy()
        with np.load(p / "reference_log.npz", allow_pickle=False) as a:
            initial_xy = a["pose"][1, :2].copy()
        report = json.loads((p / "run_report.json").read_text())
        plan = json.loads((p / "trial_plan.json").read_text())
        maze = json.loads((p / "maze.json").read_text())
        c = plan["mpc"]["maze_reference"]
        route = MazeGrid(maze, resolution=c["resolution_m"], robot_radius=c["robot_radius_m"],
                         clearance=c["clearance_m"]).plan(initial_xy, maze["goal_pose"][:2])
        runs[key] = dict(q=q, dt=dt, pose=pose, velocity=velocity, report=report, route=route, maze=maze)
    np.testing.assert_array_equal(runs["kcf"]["q"][0], runs["si"]["q"][0])
    np.testing.assert_allclose(runs["kcf"]["route"], runs["si"]["route"], atol=1e-10, rtol=0)
    assert runs["kcf"]["maze"] == runs["si"]["maze"]
    return runs


def stage_at(report, time):
    return max(i for i, stage in enumerate(report["stages"]) if stage["time_s"] <= time)


def contact_regions(model, data, runs):
    grouped = {}
    for number, episode in enumerate(runs["si"]["report"]["contact_episodes"]):
        stage = stage_at(runs["si"]["report"], episode["start_s"])
        grouped.setdefault(stage, []).append((number, episode))
    regions = []
    for stage, episodes in grouped.items():
        names = episodes[0][1]["pairs"][0]
        pair = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in names]
        assert min(pair) >= 0
        dt = runs["si"]["dt"]
        candidates = sorted({i for _, e in episodes for i in range(
            int(np.ceil((e["start_s"] - .0021) / dt)), int(np.floor((e["end_s"] + .0021) / dt)) + 1)})
        checked = []
        for index in candidates:
            data.qpos[:] = runs["si"]["q"][index]
            mujoco.mj_forward(model, data)
            segment = np.zeros(6)
            distance = float(mujoco.mj_geomDistance(model, data, *pair, .1, segment))
            checked.append((index, distance, segment.copy()))
        reproduced = [item for item in checked if item[1] < 0]
        selected = reproduced[0] if reproduced else min(checked, key=lambda item: abs(item[1]))
        si_index, distance, segment = selected
        target_heading = runs["si"]["pose"][si_index, 2]
        kstages = runs["kcf"]["report"]["stages"]
        indices = np.arange(int(np.ceil(kstages[stage]["time_s"] / dt)),
                            int(np.floor(kstages[stage + 1]["time_s"] / dt)) + 1)
        difference = runs["kcf"]["pose"][indices, 2] - target_heading
        error = np.abs(np.arctan2(np.sin(difference), np.cos(difference)))
        kcf_index = int(indices[np.argmin(error)])
        assert float(np.degrees(error.min())) < .3
        data.qpos[:] = runs["kcf"]["q"][kcf_index]
        mujoco.mj_forward(model, data)
        kcf_gap = float(mujoco.mj_geomDistance(model, data, *pair, .2, None))
        assert kcf_gap > 0
        # Circle the region occupied by the recorded wall-side contact pair,
        # including both episodes. Positions come from the nearest saved poses.
        points = np.array([item[2][3:] for item in checked])
        center = points.mean(axis=0)
        radius = max(.12, float(np.linalg.norm(points[:, :2] - center[:2], axis=1).max()) + .07)
        regions.append(dict(number=len(regions) + 1, route_stage=stage,
                            source_episode_indices=[n for n, _ in episodes],
                            episodes=[e for _, e in episodes], pair_names=names,
                            selected_indices={"si": si_index, "kcf": kcf_index},
                            selected_si_time_s=si_index * dt, replay_pair_distance_m=distance,
                            replay_contact_reproduced=bool(distance < 0),
                            matched_kcf_pair_clearance_m=kcf_gap,
                            heading_match_error_degrees=float(np.degrees(error.min())),
                            contact_center_world_xyz=center.tolist(), circle_radius_world_m=radius,
                            position_method="Wall-side nearest points at original 100 Hz saved poses during each authoritative 500 Hz contact episode; region circle includes both episodes."))
    assert sum(len(r["episodes"]) for r in regions) == 8
    assert len(regions) == 4
    return regions


def choose_poses(runs, regions):
    route = runs["kcf"]["route"]
    lengths = np.linalg.norm(np.diff(route, axis=0), axis=1)
    arc = np.r_[0, np.cumsum(lengths)]
    anchors = np.array([route[0], route[-1]] + [
        runs["si"]["pose"][r["selected_indices"]["si"], :2] for r in regions])
    targets = []
    for distance in np.arange(.65, arc[-1], .85):
        i = min(np.searchsorted(arc, distance, side="right") - 1, len(lengths) - 1)
        xy = route[i] + (distance - arc[i]) / lengths[i] * (route[i + 1] - route[i])
        if np.min(np.linalg.norm(anchors - xy, axis=1)) < .58:
            continue
        if targets and min(np.linalg.norm(t[1] - xy) for t in targets) < .60:
            continue
        targets.append((float(distance), xy))
    for key, run in runs.items():
        poses = [dict(index=0, role="start", source_time_s=0.)]
        end = int(round(run["report"]["goal_time_s"] / run["dt"]))
        moving = np.flatnonzero((np.arange(len(run["q"])) <= end)
                               & (np.linalg.norm(run["velocity"][:, :2], axis=1) > .04))
        for distance, xy in targets:
            index = int(moving[np.argmin(np.linalg.norm(run["pose"][moving, :2] - xy, axis=1))])
            poses.append(dict(index=index, role="route_sample", target_route_distance_m=distance,
                              source_time_s=index * run["dt"]))
        for region in regions:
            index = region["selected_indices"][key]
            poses.append(dict(index=index, role="matched_contact_turn", region_number=region["number"],
                              source_time_s=index * run["dt"]))
        poses.append(dict(index=end, role="goal", source_time_s=end * run["dt"]))
        poses.sort(key=lambda p: p["index"])
        assert len({p["index"] for p in poses}) == len(poses)
        run["selected_poses"] = poses
    assert len(runs["kcf"]["selected_poses"]) == len(runs["si"]["selected_poses"])


def simplify(points, tolerance=.002):
    """RDP for a rendering-only trail; original measured data are untouched."""
    keep = {0, len(points) - 1}; stack = [(0, len(points) - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi <= lo + 1: continue
        delta = points[hi] - points[lo]
        norm = float(delta @ delta)
        part = points[lo + 1:hi]
        fraction = np.clip(((part - points[lo]) @ delta) / norm, 0, 1) if norm else np.zeros(len(part))
        distance = np.linalg.norm(part - points[lo] - fraction[:, None] * delta, axis=1)
        j = int(np.argmax(distance))
        if distance[j] > tolerance:
            index = lo + 1 + j; keep.add(index); stack.extend([(lo, index), (index, hi)])
    return points[sorted(keep)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/data/maze_async_continue_20261127")
    parser.add_argument("--output", type=Path, default=ROOT / "data/data/paper_r3/_working/motion")
    parser.add_argument("--size", type=int, default=2200)
    parser.add_argument("--static-only", action="store_true")
    args = parser.parse_args()
    source, out = args.source.resolve(), args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    runs = load(source)
    for name in ("sim/single/simulation.py", "utils/path_planning.py"):
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == runs["kcf"]["report"]["source_sha256"][name]
    from sim.single.simulation import load_model, XML_PATH
    model = load_model(XML_PATH, maze=runs["kcf"]["maze"])
    state = mujoco.MjData(model)
    regions = contact_regions(model, state, runs)
    choose_poses(runs, regions)

    # Keep the scene's original floor texture, wall/robot materials and lights.
    # Hide only decorative world axes, which are unrelated to the experiment.
    for i in range(model.ngeom):
        if model.geom_bodyid[i] == mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "world_axes"):
            model.geom_rgba[i, 3] = 0
    model.vis.global_.offwidth = args.size; model.vis.global_.offheight = args.size
    renderer = mujoco.Renderer(model, width=args.size, height=args.size)
    option = mujoco.MjvOption(); option.geomgroup[:] = [1, 0, 1, 0, 0, 0]
    camera = mujoco.MjvCamera(); mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [0, 0, .4]; camera.distance = 6; camera.elevation = -90; camera.azimuth = 90
    axes_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "world_axes")
    robot_geom_ids = np.flatnonzero((model.geom_bodyid > 0) & (model.geom_bodyid != axes_body))

    def add_geom(kind, size, pos, matrix, color):
        scene = renderer.scene
        if scene.ngeom >= scene.maxgeom: raise ValueError("Composite scene capacity exhausted")
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], kind, np.asarray(size, float),
                           np.asarray(pos, float), np.asarray(matrix, float).ravel(), np.asarray(color, float))
        scene.ngeom += 1

    def force_camera():
        # Explicit orthographic OpenGL cameras avoid perspective enlargement at
        # different robot/wall heights. North is up in both rendered panels.
        for c in renderer.scene.camera:
            c.pos[:] = [0, 0, 7]; c.forward[:] = [0, 0, -1]; c.up[:] = [0, 1, 0]
            c.orthographic = 1; c.frustum_near = .1; c.frustum_far = 30
            c.frustum_top = FIELD_M / 2; c.frustum_bottom = -FIELD_M / 2
            c.frustum_width = FIELD_M / 2; c.frustum_center = 0
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = True
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = True

    def original_pose_layer(key, index):
        """Native RGB plus a depth-tested robot-only segmentation mask."""
        state.qpos[:] = runs[key]["q"][index]; mujoco.mj_forward(model, state)
        renderer.update_scene(state, camera=camera, scene_option=option)
        force_camera()
        rgb = renderer.render().copy()
        renderer.enable_segmentation_rendering()
        segmentation = renderer.render().copy()
        renderer.disable_segmentation_rendering()
        mask = ((segmentation[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM)
                & np.isin(segmentation[:, :, 0], robot_geom_ids))
        ys, xs = np.nonzero(mask)
        assert len(xs), "Recorded robot is outside the shared camera"
        padding = int(np.ceil(args.size / FIELD_M * .045))
        box = (max(0, int(xs.min()) - padding), max(0, int(ys.min()) - padding),
               min(args.size, int(xs.max()) + padding + 1), min(args.size, int(ys.max()) + padding + 1))
        x0, y0, x1, y1 = box
        rgba = np.dstack((rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1].astype(np.uint8) * 255))
        return Image.fromarray(rgba, "RGBA"), box

    def faded_layer(layer, age):
        # Blur premultiplied RGB and alpha together: no checkerboard or wall
        # pixels are dragged into the robot outline. No pose is repositioned.
        pixels = np.array(layer).astype(float)
        pixels[:, :, :3] *= pixels[:, :, 3:4] / 255
        radius = (.0025 + .0065 * age) * args.size / FIELD_M
        blurred = np.array(Image.fromarray(pixels.astype(np.uint8), "RGBA").filter(
            ImageFilter.GaussianBlur(radius))).astype(float)
        alpha = blurred[:, :, 3:4] / 255
        blurred[:, :, :3] = np.divide(blurred[:, :, :3], alpha,
                                      out=np.zeros_like(blurred[:, :, :3]), where=alpha > 0)
        blurred[:, :, 3] *= .55 + .25 * (1 - age)
        return Image.fromarray(np.clip(blurred, 0, 255).astype(np.uint8), "RGBA")

    def render(key, count, destination):
        run = runs[key]; selected = run["selected_poses"][:count]
        latest = selected[-1]
        state.qpos[:] = run["q"][latest["index"]]; mujoco.mj_forward(model, state)
        renderer.update_scene(state, camera=camera, scene_option=option)
        trail = simplify(run["pose"][:latest["index"] + 1, :2])
        for a, b in zip(trail[:-1], trail[1:]):
            delta = b - a; length = np.linalg.norm(delta)
            if length < 1e-6: continue
            co, si = delta / length
            add_geom(mujoco.mjtGeom.mjGEOM_BOX, [length / 2, .005, .00015],
                     [*((a + b) / 2), .0004], [[co, -si, 0], [si, co, 0], [0, 0, 1]], [*COLORS[key], .9])
        route = run["route"]
        for a, b in zip(route[:-1], route[1:]):
            length = np.linalg.norm(b - a)
            for fraction in np.arange(0, length, .055) / length:
                xy = a + fraction * (b - a)
                add_geom(mujoco.mjtGeom.mjGEOM_CYLINDER, [.008, .0001, 0], [*xy, .0008], np.eye(3), [.13, .13, .13, .9])
        force_camera()
        composite = Image.fromarray(renderer.render()).convert("RGBA")
        for pose in selected[:-1]:
            age = (latest["source_time_s"] - pose["source_time_s"]) / max(latest["source_time_s"], run["dt"])
            layer, box = pose_layers[pose["index"]]
            composite.alpha_composite(faded_layer(layer, age), dest=box[:2])
        # The newest pose is the unmodified native MuJoCo robot, fully opaque.
        layer, box = pose_layers[latest["index"]]
        composite.alpha_composite(layer, dest=box[:2])
        x0, y0, x1, y1 = box
        newest = np.array(layer)
        opaque = newest[:, :, 3] == 255
        np.testing.assert_array_equal(np.array(composite)[y0:y1, x0:x1, :3][opaque], newest[:, :, :3][opaque])
        composite.convert("RGB").save(destination)
        return dict(source_time_s=latest["source_time_s"], poses_visible=count,
                    latest_native_robot_rgb_preserved=True,
                    latest_native_robot_pixels=int(opaque.sum()),
                    contact_regions_visible=[r["number"] for r in regions if key == "si"
                                             and r["episodes"][0]["start_s"] <= latest["source_time_s"]])

    for region in regions:
        center = np.asarray(region["contact_center_world_xyz"])
        region["center_px"] = [(center[0] / FIELD_M + .5) * args.size,
                               (.5 - center[1] / FIELD_M) * args.size]
        region["radius_px"] = region["circle_radius_world_m"] / FIELD_M * args.size
    meta = dict(method="Recorded-pose multiple exposure: native MuJoCo RGB with depth-tested robot segmentation; blur/fade earlier robot layers only. No new physics/MPC, pose warping or generated robot appearances.",
                replay_software=dict(mujoco=mujoco.__version__),
                robot_scene_xml=dict(path=str(XML_PATH), sha256=hashlib.sha256(Path(XML_PATH).read_bytes()).hexdigest()),
                camera=dict(type="orthographic", field_width_m=FIELD_M, field_height_m=FIELD_M,
                            image_width_px=args.size, image_height_px=args.size, north_up=True, shared=True),
                appearance="Original scene checkerboard floor, wall and robot materials, lights, shadows and reflections. No method tint on any robot; newest pose is sharp and opaque. Shared overhead camera retained for full-route visibility.",
                older_pose_effect=dict(gaussian_radius_world_m="0.0025 + 0.0065 * normalized_age",
                                       opacity="0.55 + 0.25 * (1 - normalized_age)",
                                       normalized_age="(current_source_time - pose_source_time) / current_source_time",
                                       scope="Robot-only depth-tested masks, blurred in premultiplied alpha; maze and trajectory annotations remain sharp."),
                ground_annotations=dict(reference="dark dotted shared geometric route", measured="method-colored recorded base XY", surface_offset_m=[.0004, .0008], trail_rendering_simplification_tolerance_m=.002),
                contact_regions=regions,
                scope="Eight brief SI hand-wall episodes at four route locations; KCF has zero recorded wall contacts. Both reached the goal in one independently tuned trial each.",
                selection="Common path-distance targets away from contact corners, start and goal; four contact-turn poses paired by route stage and heading; chronological ordering. No robot pose was translated or rotated for the composite.",
                models={})
    for key, run in runs.items():
        poses = run["selected_poses"]
        pose_layers = {p["index"]: original_pose_layer(key, p["index"]) for p in poses}
        final = render(key, len(poses), out / f"{key}_motion.png")
        records = []
        if not args.static_only:
            directory = out / f"{key}_frames"; directory.mkdir(exist_ok=True)
            for j in range(len(poses)):
                records.append(render(key, j + 1, directory / f"frame_{j:04d}.png"))
        meta["models"][key] = dict(selected_poses=poses, goal_time_s=run["report"]["goal_time_s"],
                                  final=final, animation_frames=records,
                                  animation_interpretation="Progressive multiple-exposure storyboard with irregular actual source timestamps; not constant-speed playback.")
        print(f"{key}: {len(poses)} recorded poses, full-maze color composite", flush=True)
    renderer.close()
    write_json(out / "motion.json", meta)


if __name__ == "__main__":
    main()
