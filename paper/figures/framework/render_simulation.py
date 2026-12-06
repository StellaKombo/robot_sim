"""Render an illustrative nominal pose of the actual simulator model."""

import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import mujoco
from PIL import Image
from policy.config import G1Config


def main():
    model = mujoco.MjModel.from_xml_path(str(ROOT / "deploy_robot/models/g1/g1_29dof_mode11_scene.xml"))
    model.vis.global_.offheight = 1024
    model.vis.global_.offwidth = 768
    data = mujoco.MjData(model)
    config = G1Config()
    data.qpos[:7] = config.default_base_pos
    data.qpos[7:] = config.default_joint_pos
    mujoco.mj_forward(model, data)
    # This is a nominal model illustration, not a replayed experimental pose.
    # Place its sole collision geometry on the floor before rendering it.
    feet = [i for i in range(model.ngeom)
            if "foot" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "")
            and "collision" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "")]
    clearance = min(data.geom_xpos[i, 2] - model.geom_size[i, 0]
        - model.geom_size[i, 1] * abs(data.geom_xmat[i].reshape(3, 3)[2, 2]) for i in feet)
    data.qpos[2] -= clearance - .002
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, 900, 600)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0, 0, .66]
    camera.distance, camera.azimuth, camera.elevation = 2.15, 15., -10.
    renderer.update_scene(data, camera=camera)
    image = Image.fromarray(renderer.render())
    renderer.close()
    out = ROOT / "data/data/paper_framework/draft/assets/simulation.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)


if __name__ == "__main__":
    main()
