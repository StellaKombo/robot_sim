#!/usr/bin/env python3
"""Replay the matched maze turn with original materials, using CPU rendering.

Read the hash-verified scene constructor from the recorded maze branch without
switching the checkout or importing a controller. Only forward kinematics runs;
no physics, policy inference, or MPC is executed.
"""

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

# Keep the GPU free for the active solve-time experiment. These variables apply
# to this rendering process only; Mesa's vendor file excludes the NVIDIA driver.
os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
os.environ["LIBGL_ALWAYS_SOFTWARE"] = "true"
os.environ["MESA_LOADER_DRIVER_OVERRIDE"] = "llvmpipe"
os.environ["LP_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import mujoco
import numpy as np
from OpenGL import EGL
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
METHODS = {"kcf": "kcf", "si": "single_integrator"}
FIELD_M = 1.2
CENTER_XY = np.array([-.80, -.80])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def recorded_scene(source, motion, revision, output):
    """Execute only the exact recorded model builder and its axis constants."""
    reports = {key: json.loads((source / folder / "run_report.json").read_text())
               for key, folder in METHODS.items()}
    name = "sim/single/simulation.py"
    code = subprocess.run(["git", "-C", str(ROOT), "show", f"{revision}:{name}"],
                          check=True, capture_output=True).stdout
    source_hash = hashlib.sha256(code).hexdigest()
    assert all(r["source_sha256"][name] == source_hash for r in reports.values())
    (output / "recorded_scene_snapshot.py").write_bytes(code)
    tree = ast.parse(code, filename=f"{revision}:{name}")
    constants = {"AXIS_LEN", "AXIS_RADIUS", "AXIS_ALPHA"}
    nodes = [node for node in tree.body
             if (isinstance(node, ast.FunctionDef) and node.name in {"add_maze", "load_model"})
             or (isinstance(node, ast.Assign) and any(
                 isinstance(target, ast.Name) and target.id in constants for target in node.targets))]
    assert len(nodes) == 5
    namespace = dict(mujoco=mujoco, np=np, math=math)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), f"{revision}:{name}", "exec"), namespace)
    xml = Path(motion["robot_scene_xml"]["path"])
    assert digest(xml) == motion["robot_scene_xml"]["sha256"]
    maze = json.loads((source / "kcf/maze.json").read_text())
    assert maze == json.loads((source / "single_integrator/maze.json").read_text())
    return namespace["load_model"](str(xml), maze=maze), reports, source_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/data/maze_async_continue_20261127")
    parser.add_argument("--motion", type=Path, default=ROOT / "data/data/paper_r3/_working/motion")
    parser.add_argument("--output", type=Path, default=ROOT / "data/data/paper_r3/_working/color_closeups")
    parser.add_argument("--scene-revision", default="feature/icem-mpc-maze")
    parser.add_argument("--size", type=int, default=2200)
    parser.add_argument("--animation-size", type=int, default=1200)
    parser.add_argument("--static-only", action="store_true")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    motion = json.loads((args.motion / "motion.json").read_text())
    region = motion["contact_regions"][0]
    assert region["number"] == 1 and region["replay_contact_reproduced"]
    provenance = json.loads((ROOT / "data/data/paper_r3/draft/metadata/sources.json").read_text())
    inputs = [source / folder / name for folder in METHODS.values()
              for name in ("g1_29dof_data.npz", "g1_rom_data.npz", "run_report.json", "maze.json", "wall_contacts.npz")]
    before = {str(p.relative_to(source)): digest(p) for p in inputs}
    assert all(provenance["source_files"][name] == value for name, value in before.items())
    model, reports, scene_hash = recorded_scene(source, motion, args.scene_revision, output)
    state = mujoco.MjData(model)
    arrays = {}
    for key, directory in METHODS.items():
        with np.load(source / directory / "g1_29dof_data.npz", allow_pickle=False) as stored:
            q, dt = stored["q_log"][0].copy(), float(stored["log_dt"])
        with np.load(source / directory / "g1_rom_data.npz", allow_pickle=False) as stored:
            heading = stored["q_rom_log"][0, :, 2].copy()
        assert q.shape[1] == model.nq and dt == .01
        arrays[key] = dict(q=q, dt=dt, heading=heading)
    pair = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in region["pair_names"]]
    assert min(pair) >= 0
    axes_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "world_axes")
    model.geom_rgba[model.geom_bodyid == axes_body, 3] = 0
    option = mujoco.MjvOption()
    option.geomgroup[:] = [1, 0, 1, 0, 0, 0]
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [*CENTER_XY, .4]
    camera.distance = 6
    camera.elevation = -90
    camera.azimuth = 90
    model.vis.global_.offwidth = max(args.size, args.animation_size)
    model.vis.global_.offheight = max(args.size, args.animation_size)

    def project(points, size):
        points = np.asarray(points).reshape(-1, 3)
        return np.c_[((points[:, 0] - CENTER_XY[0]) / FIELD_M + .5) * size,
                     (.5 - (points[:, 1] - CENTER_XY[1]) / FIELD_M) * size]

    def render(renderer, key, index, path, size):
        state.qpos[:] = arrays[key]["q"][index]
        mujoco.mj_forward(model, state)
        segment = np.zeros(6)
        distance = float(mujoco.mj_geomDistance(model, state, *pair, 1., segment))
        renderer.update_scene(state, camera=camera, scene_option=option)
        for c in renderer.scene.camera:
            c.pos[:] = [*CENTER_XY, 7]
            c.forward[:] = [0, 0, -1]
            c.up[:] = [0, 1, 0]
            c.orthographic = 1
            c.frustum_near = .1
            c.frustum_far = 30
            c.frustum_top = FIELD_M / 2
            c.frustum_bottom = -FIELD_M / 2
            c.frustum_width = FIELD_M / 2
            c.frustum_center = 0
        for flag in (mujoco.mjtRndFlag.mjRND_SKYBOX, mujoco.mjtRndFlag.mjRND_SHADOW,
                     mujoco.mjtRndFlag.mjRND_REFLECTION):
            renderer.scene.flags[flag] = True
        Image.fromarray(renderer.render().copy()).save(path)
        vendor = EGL.eglQueryString(mujoco.egl.EGL_DISPLAY, EGL.EGL_VENDOR).decode()
        assert "Mesa" in vendor
        xy = project(segment.reshape(2, 3), size)
        assert np.all((xy >= 0) & (xy < size))
        return dict(sample_index=int(index), source_time_s=index * arrays[key]["dt"],
                    field_width_m=FIELD_M,
                    heading_rad=float(arrays[key]["heading"][index]),
                    hand_wall_distance_m=distance, nearest_segment_world_xyz=segment.reshape(2, 3).tolist(),
                    nearest_segment_px=xy.tolist(), contact_center_px=xy.mean(axis=0).tolist(),
                    egl_vendor=vendor)

    meta = dict(method="Forward-kinematic replay of original saved qpos; no physics, policy or controller execution.",
                selection="First contact region from the motion composite; SI saved pose reproduces a logged contact, KCF is matched by route stage and heading.",
                appearance="Original MuJoCo floor checkerboard, robot/wall materials, lights, shadows and reflections. Only decorative world axes hidden.",
                camera=dict(type="orthographic", center_xy_m=CENTER_XY.tolist(), field_width_m=FIELD_M,
                            field_height_m=FIELD_M, north_up=True, shared_for_both_controllers=True),
                source_root=str(source), source_files_sha256=before, recorded_scene_sha256=scene_hash,
                scene_revision=args.scene_revision, robot_scene_xml=motion["robot_scene_xml"],
                contact_region_number=region["number"], pair_names=region["pair_names"],
                scope="One independently tuned trial per method. Positive KCF gap is local to this selected pose; both trials reached the goal.",
                heading_match_error_degrees=region["heading_match_error_degrees"],
                static_image_size_px=[args.size, args.size], models={})
    with mujoco.Renderer(model, height=args.size, width=args.size) as renderer:
        for key in METHODS:
            index = region["selected_indices"][key]
            record = render(renderer, key, index, output / f"{key}_closeup.png", args.size)
            if key == "si":
                assert record["hand_wall_distance_m"] < 0
                assert any(e["start_s"] <= record["source_time_s"] <= e["end_s"]
                           for e in reports[key]["contact_episodes"])
            else:
                assert record["hand_wall_distance_m"] > 0 and not reports[key]["contact_episodes"]
            meta["models"][key] = dict(static=record)
            print(f"{key}: t={record['source_time_s']:.2f}s, hand/wall distance={record['hand_wall_distance_m']:.9f}m", flush=True)
    if not args.static_only:
        with mujoco.Renderer(model, height=args.animation_size, width=args.animation_size) as renderer:
            for key in METHODS:
                directory = output / f"{key}_frames"
                directory.mkdir(exist_ok=True)
                center_time = meta["models"][key]["static"]["source_time_s"]
                indices = np.rint((center_time + np.arange(-12, 13) / 12) / arrays[key]["dt"]).astype(int)
                records = [render(renderer, key, int(index), directory / f"frame_{i:04d}.png", args.animation_size)
                           for i, index in enumerate(indices)]
                assert records[12]["sample_index"] == region["selected_indices"][key]
                meta["models"][key]["animation"] = dict(fps=12, speedup=1,
                    interpretation="Each clip shows saved states over two seconds around its own matched turn pose; trial clocks differ.",
                    image_size_px=[args.animation_size, args.animation_size], frames=records)
                print(f"{key}: {len(records)} recorded animation frames", flush=True)
    assert {str(p.relative_to(source)): digest(p) for p in inputs} == before
    write_json(output / "closeups.json", meta)


if __name__ == "__main__":
    main()
