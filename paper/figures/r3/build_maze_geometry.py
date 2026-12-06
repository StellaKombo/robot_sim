#!/usr/bin/env python3
"""Replay recorded maze poses for paper images; no physics or MPC is rerun."""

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
from PIL import Image
from scipy.spatial import ConvexHull


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--animation", action="store_true")
    parser.add_argument("--elevation", type=float, default=-90)
    parser.add_argument("--azimuth", type=float, default=90)
    args = parser.parse_args()
    source, out = args.source.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    # Import the exact scene constructor only after checking it against the run.
    report = json.loads((source / "kcf/run_report.json").read_text())
    for name in ("sim/single/simulation.py", "policy/config.py"):
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != report["source_sha256"][name]:
            raise ValueError(f"Recorded scene source changed: {name}")
    from sim.single.simulation import load_model, XML_PATH

    maze = json.loads((source / "kcf/maze.json").read_text())
    model = load_model(XML_PATH, maze=maze)
    state = mujoco.MjData(model)
    arrays, reports = {}, {}
    for key, directory in (("kcf", "kcf"), ("si", "single_integrator")):
        p = source / directory
        with np.load(p / "g1_29dof_data.npz", allow_pickle=False) as a:
            arrays[key] = {"q": a["q_log"][0].copy(), "dt": float(a["log_dt"])}
        with np.load(p / "g1_rom_data.npz", allow_pickle=False) as a:
            arrays[key]["heading"] = a["q_rom_log"][0, :, 2].copy()
        reports[key] = json.loads((p / "run_report.json").read_text())

    # Use the earliest 100 Hz saved pose in the first contact turn whose
    # recorded hand/wall pair also has contact in a forward-kinematic replay.
    # The 500 Hz contact log is authoritative for episode counts and duration.
    # Downsampled, post-step states need not retain every brief pre-step contact.
    first = reports["si"]["contact_episodes"][0]
    pair_names = first["pairs"][0]
    pair = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in pair_names]
    if min(pair) < 0:
        raise ValueError("Recorded contact geometry is missing")
    stages = reports["si"]["stages"]
    turn = next(i for i in range(len(stages) - 1)
                if stages[i]["time_s"] <= first["start_s"] < stages[i + 1]["time_s"])
    begin, end = stages[turn]["time_s"], stages[turn + 1]["time_s"]
    dt = arrays["si"]["dt"]
    si_index = None
    replay_distance, fromto = None, np.zeros(6)
    for index in range(int(np.ceil(first["start_s"] / dt)), int(np.floor(end / dt)) + 1):
        t = index * dt
        if not any(e["start_s"] <= t + .0021 and t - .0021 <= e["end_s"]
                   for e in reports["si"]["contact_episodes"]):
            continue
        state.qpos[:] = arrays["si"]["q"][index]
        mujoco.mj_forward(model, state)
        distance = mujoco.mj_geomDistance(model, state, *pair, .05, fromto)
        if distance < 0:
            si_index, replay_distance = index, float(distance)
            break
    if si_index is None:
        raise ValueError("No saved contact pose reproduces the first contact turn")

    # Compare the same route stage and almost the same measured base heading.
    # Do not translate, rotate, or otherwise align the robot poses.
    kstages = reports["kcf"]["stages"]
    kt = np.arange(len(arrays["kcf"]["q"])) * arrays["kcf"]["dt"]
    candidates = np.flatnonzero((kt >= kstages[turn]["time_s"])
                               & (kt <= kstages[turn + 1]["time_s"]))
    target_heading = arrays["si"]["heading"][si_index]
    delta = arrays["kcf"]["heading"][candidates] - target_heading
    kcf_index = int(candidates[np.argmin(np.abs(np.arctan2(np.sin(delta), np.cos(delta))))])
    indices = {"kcf": kcf_index, "si": si_index}
    matching_error = float(np.degrees(np.arctan2(
        np.sin(arrays["kcf"]["heading"][kcf_index] - target_heading),
        np.cos(arrays["kcf"]["heading"][kcf_index] - target_heading))))
    if abs(matching_error) > .2:
        raise ValueError("The selected turn headings do not match closely enough")

    # Neutral materials affect the replay's appearance only, not its geometry.
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE:
            model.geom_matid[i] = -1
            model.geom_rgba[i] = [.98, .98, .98, 1]
        elif name.startswith("maze_"):
            model.geom_rgba[i] = [.72, .73, .74, 1]
        elif name.startswith("world_axes") or model.geom_bodyid[i] == mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, "world_axes"):
            model.geom_rgba[i, 3] = 0

    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 960
    renderer = mujoco.Renderer(model, height=960, width=1280)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.orthographic = 1
    camera.lookat[:] = [-.84, -.72, .65]
    camera.distance = 1.3
    camera.azimuth = args.azimuth
    camera.elevation = args.elevation

    def render(key, index, path):
        state.qpos[:] = arrays[key]["q"][index]
        mujoco.mj_forward(model, state)
        renderer.update_scene(state, camera=camera)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = False
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        Image.fromarray(renderer.render()).save(path)
        cameras = renderer.scene.camera
        position = .5 * (cameras[0].pos + cameras[1].pos)
        forward = cameras[0].forward / np.linalg.norm(cameras[0].forward)
        up = cameras[0].up / np.linalg.norm(cameras[0].up)
        right = np.cross(forward, up)
        gl_camera = cameras[0]
        height = gl_camera.frustum_top - gl_camera.frustum_bottom
        width = gl_camera.frustum_width or height * 1280 / 960
        center = .5 * (cameras[0].frustum_center + cameras[1].frustum_center)

        def project(points):
            relative = np.asarray(points) - position
            scale = (np.ones(len(relative)) if gl_camera.orthographic
                     else gl_camera.frustum_near / (relative @ forward))
            x = ((relative @ right) * scale - center) / width + .5
            y = ((relative @ up) * scale - gl_camera.frustum_bottom) / height
            return np.c_[x * 1280, (1 - y) * 960]

        np.testing.assert_allclose(project([camera.lookat])[0], [640, 480], atol=.05)

        hand = pair[0]
        assert model.geom_type[hand] == mujoco.mjtGeom.mjGEOM_CAPSULE
        theta = np.linspace(0, np.pi, 17)
        phi = np.linspace(0, 2 * np.pi, 33)[:-1]
        unit = np.stack(np.broadcast_arrays(
            np.sin(theta)[:, None] * np.cos(phi),
            np.sin(theta)[:, None] * np.sin(phi),
            np.cos(theta)[:, None]), axis=-1).reshape(-1, 3)
        local = np.concatenate([unit * model.geom_size[hand, 0] + [0, 0, sign * model.geom_size[hand, 1]]
                                for sign in (-1, 1)])
        world = local @ state.geom_xmat[hand].reshape(3, 3).T + state.geom_xpos[hand]
        projected = project(world)
        outline = projected[ConvexHull(projected).vertices]
        segment = np.zeros(6)
        distance = mujoco.mj_geomDistance(model, state, *pair, .1, segment)
        return {"hand_collision_outline_px": outline.tolist(),
                "nearest_segment_px": project(segment.reshape(2, 3)).tolist(),
                "hand_wall_distance_m": float(distance)}

    meta = {
        "method": "Forward-kinematic replay of unmodified 100 Hz logged qpos; no new physics or MPC.",
        "selection": "First saved pose in the first SI contact turn that reproduces a logged hand/wall pair, with KCF matched by route stage and measured heading.",
        "route_stage": int(stages[turn]["stage"]),
        "heading_difference_degrees": matching_error,
        "camera": {"lookat": camera.lookat.tolist(), "distance": camera.distance,
                   "azimuth": camera.azimuth, "elevation": camera.elevation,
                   "orthographic": bool(camera.orthographic),
                   "identical_for_both_controllers": True},
        "appearance": "Neutral ground and wall materials with cast shadows disabled to make the wall boundaries clear; original robot meshes, camera shared; no pose transformations. Hand-collision outlines and nearest segments are projected with the replay camera for vector annotation.",
        "contact_source": "Original 500 Hz wall_contacts.npz and run_report.json; counts and durations never inferred from downsampled replay images.",
        "replayed_si_pair": pair_names,
        "replayed_si_pair_distance_m": replay_distance,
        "replayed_contact_segment": fromto.tolist(),
        "models": {},
        "xml": {"path": str(XML_PATH), "sha256": hashlib.sha256(Path(XML_PATH).read_bytes()).hexdigest()},
    }
    for key, index in indices.items():
        overlay = render(key, index, out / f"{key}_contact.png")
        state.qpos[:] = arrays[key]["q"][index]
        mujoco.mj_forward(model, state)
        segment = np.zeros(6)
        distance = mujoco.mj_geomDistance(model, state, *pair, .1, segment)
        meta["models"][key] = {
            "sample_index": index, "simulation_time_s": index * arrays[key]["dt"],
            "heading_rad": float(arrays[key]["heading"][index]),
            "qpos": arrays[key]["q"][index].tolist(),
            "replayed_hand_wall_distance_m": float(distance),
            "nearest_segment": segment.tolist(),
            "overlay": overlay,
        }
        if args.animation:
            directory = out / f"{key}_frames"
            directory.mkdir(exist_ok=True)
            requested = index * arrays[key]["dt"] + np.arange(-12, 13) / 12
            frame_indices = np.rint(requested / arrays[key]["dt"]).astype(int)
            overlays = []
            for j, i in enumerate(frame_indices):
                overlays.append(render(key, i, directory / f"frame_{j:04d}.png"))
            meta["models"][key]["animation"] = {
                "fps": 12, "time_s": (frame_indices * arrays[key]["dt"]).tolist(),
                "sample_indices": frame_indices.tolist(), "speedup": 1,
                "overlays": overlays,
            }
        print(f"{key}: recorded t={index * arrays[key]['dt']:.2f} s", flush=True)
    renderer.close()
    write_json(out / "geometry.json", meta)


if __name__ == "__main__":
    main()
