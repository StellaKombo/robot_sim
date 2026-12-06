"""Load R4 without changing deployment code or switching its branch."""

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
REVISION = "bdeea36f381f8e0382c585b6a639155105829b79"
RUNS = {"kcf": ("ts9tqb3s", "kcf_running.MOV"), "si": ("xjbqyfty", "SI_running.MOV")}


def load_runs(data_root, cache):
    snapshot = cache / "reference_snapshot/reference.py"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    code = subprocess.run(["git", "-C", str(ROOT / "deploy_robot"), "show",
                           f"{REVISION}:kcf_mpc/reference.py"], check=True, capture_output=True).stdout
    if not snapshot.exists() or snapshot.read_bytes() != code:
        snapshot.write_bytes(code)
    sys.path.insert(0, str(ROOT / "deploy_robot"))
    spec = importlib.util.spec_from_file_location("r4_recorded_reference", snapshot)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    runs = {}
    for key, (name, video) in RUNS.items():
        path = data_root / "live_traces" / f"mpc_trace_{name}.npz"
        with np.load(path, allow_pickle=False) as stored:
            a = {k: stored[k] for k in stored.files}
        settings = json.loads(str(a["metadata"]))["settings"]
        state = a["measured_observation"].astype(float)
        origin = float(a["state_time"][0])
        p = module.PlanarReference(settings)
        p.set_initial_pose([*state[0, :2], a["measured_heading_world"][0]])
        query = a["plan_start_time"][:, None] + settings["prediction_sample_period"] * np.arange(1, settings["horizon"] + 1) - origin
        relative = settings["reference_startup"].get("relative_start", False)
        if relative:
            # First solve is before the hold expires. The next solve records
            # the measured anchor after the controller's standing hold.
            before = query[:, 0] < settings["reference_startup"]["hold_seconds"]
            before_reference = p.track(*p.reference(query[before]))
            anchor_index = int(np.flatnonzero(~before)[0])
            anchor = [*state[anchor_index, :2], a["measured_heading_world"][anchor_index]]
            # Application time is one control tick after measured state time.
            anchor_time = a["plan_start_time"][anchor_index] - settings["prediction_sample_period"] - origin
            p.anchor_start(anchor, anchor_time)
        prediction = p.track(*p.reference(query))
        if relative:
            prediction[before] = before_reference
        mismatch = float(np.max(np.abs(prediction - a["reference"])))
        if mismatch > 1e-10:
            raise ValueError(f"Recorded reference cannot be reproduced: {key}, {mismatch}")
        task = a["state_time"] - origin - p.task_start
        reference, _ = p.reference(task + p.task_start)
        error = np.linalg.norm(state[:, :2] - reference[:, :2], axis=1)
        assert np.all(np.diff(task) > 0)
        runs[key] = dict(source=path, video=data_root / "videos" / video, settings=settings,
            a=a, path=p, t=task, pose=state[:, :2], reference=reference[:, :2], error=error,
            task_start_state_s=origin + p.task_start, transition_duration_s=p.task_end-p.task_start,
            reference_horizon_max_abs_error=mismatch,
            reference_start_xy=p.reference(p.task_start)[0][:2],
            reference_goal_xy=p.reference(p.task_end)[0][:2],
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            reference_revision=REVISION, reference_source_sha256=hashlib.sha256(code).hexdigest())
    return runs


def trace_with_gaps(run, duration):
    active = (run["t"] >= 0) & (run["t"] <= duration)
    indices = np.flatnonzero(active)
    chunks = np.split(indices, np.flatnonzero(np.diff(run["t"][indices]) > .10000001) + 1)
    t, e = [], []
    for chunk in chunks:
        if not len(chunk):
            continue
        if t:
            t.append(np.array([run["t"][chunk[0]] - 1e-6])); e.append(np.array([np.nan]))
        t.append(run["t"][chunk]); e.append(run["error"][chunk] * 100)
    return np.concatenate(t), np.concatenate(e)
