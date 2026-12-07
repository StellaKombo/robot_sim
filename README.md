# G1 29-DoF walking simulation and data collection

This environment runs `policy/g1_29dof_vel.onnx` with its matching MODE11 robot,
active waist and wrist joints, and no backpack. The policy and model come from
`deploy_robot` commit `df89fe0464f470b27b3bda853ab3ecfec44b9727`.
The ONNX metadata supplies the joint order, PD gains, action scales and policy
joint offsets. The deployment home pose is separate from those offsets.

Use the `robot_sim` environment. `ffmpeg` is needed to encode previews.

```bash
conda activate robot_sim
```

## Preview

```bash
CUDA_VISIBLE_DEVICES=1,2 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 \
python sim/single/simulation.py --demo --headless
```

The scripted preview includes standing, forward/backward walking, sideways
walking, curves, both pivots, stopping, restarting, and commands on both sides
of the standing threshold. It saves a video, poster, raw trajectory and summary
to `reports/walk_policy_preview_v1.*`. A fall stops the preview with an error.
To run the interactive simulator, omit `--demo --headless` and use a keyboard or
joystick command source from `sim/single`.

The network receives 98 observations and returns 29 actions. Its gait clock
runs continuously at 50 Hz with a 0.6-second period. The observed phase is zero
when the effective command norm is below 0.1, while the underlying clock keeps
advancing.

Commands at the simulator interface are **effective body-frame policy twists**
`[vx, vy, yaw_rate]`. The upstream deployment multiplies joystick commands by
`[0.5, 0.5, 1.0]` before observation construction; that scaling has already been
applied here. For example, upstream joystick `[1, 0, 0]` corresponds to simulator
command `[0.5, 0, 0]`. The collection bounds are ±0.5 m/s in x/y and ±1 rad/s yaw.

## Collect and verify

```bash
CUDA_VISIBLE_DEVICES=1,2 python sim/parallel/parallel_sim.py --phase all
CUDA_VISIBLE_DEVICES=1,2 MPLBACKEND=Agg python data/report_walk_corpus.py
```

The collector requires a matching successful preview. It runs separate pilots
for general motion and measured-pose path feedback, then checks their quality
before launching the full collection. Workers are isolated to physical GPU1
and GPU2. Repeating the command verifies and skips completed shards; changed
sources or mismatched shard checksums stop the run.

The full corpus contains 8,192 independent 60-second trajectories and 512
120-second feedback paths: 27,648,000 candidate transitions at 50 Hz. The
18 general profiles cover standing, steady walking, changing speeds, curves,
pivots, starts/stops, rapid restarts, all 72 directed motion transitions,
slalom, multisines, smooth waypoint inputs, threshold crossings, figure-eights,
ovals, random spatial waypoint feedback, sharp turns, lateral motion and
reversals. The supplement follows complete figure-eight and oval paths using
measured pose. Initial yaw, planar position, joint positions, joint velocities
and clock phase vary across episodes.

Outputs are under `data/data/walk_kcf_corpus_v1/`, with runtime versions,
source snapshots, model/mesh hashes, per-shard checksums, audits and resumable
status. The report verifies every shard, replays sampled ONNX queries, checks
valid state prefixes and creates a disjoint 70/15/15 trajectory split stratified
by motion profile. Preview and pilot trajectories are excluded. Reports and
coverage/path/command plots are under `reports/walk_kcf_corpus_v1/`.

## Compact log contract

Each shard stores full floating-base poses (36 channels), velocities
(35 channels), 29 joint actions, effective commands, the exact six IMU inputs,
the observed phase, initial clock index, validity mask, spatial targets and
provenance. Each state/action is stored once in float32 without quantization;
repeated controller channels are reconstructed rather than duplicated on disk:

```python
import numpy as np
from sim.parallel.parallel_sim import expand_log

with np.load(shard_path, allow_pickle=False) as archive:
    log = expand_log({name: archive[name] for name in archive.files})
```

The result includes complete pre-query observations, previous actions,
physical states, query times, raw clock indices and terminal controller state.
Reconstruction does not rerun the policy. State `k` and command `k` precede the
transition to state `k+1`; the final state is recorded on the same control grid.
Positions and orientations remain in the world frame; linear velocity is world
frame and angular velocity is body frame. Downstream KCF processing must anchor
each window to its initial xy/yaw and fit normalization on training data only.

The retained 23-DoF model, checkpoint and KCF controller belong to the previous
experiment. New 29-DoF KCF training uses this walking corpus and its recorded
previous action and clock. Coverage checks establish the dataset contract;
held-out prediction errors determine whether more data is needed.
