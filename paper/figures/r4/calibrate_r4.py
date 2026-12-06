"""Fit an approximate camera/clock using recorded 3D robot landmarks only."""

import json
import hashlib
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "paper/figures/r1"))
import build_r1 as source
from running_data import RUNS


def calibrate(cache):
    annotation_path = Path(__file__).with_name("calibration_annotations.json")
    annotations = json.loads(annotation_path.read_text())
    report = {"scope": annotations["scope"], "landmark_resolution_px": [720, 405],
              "ground_z_m": 0., "annotations_sha256": hashlib.sha256(annotation_path.read_bytes()).hexdigest(), "runs": {}}
    data_root = Path.home() / "Desktop/RSS2027"
    for key, bounds in (("kcf", (-36., -30.)), ("si", (4., 10.))):
        trace, video = RUNS[key]
        geometry_path = cache / f"geometry_{key}.npz"
        if not geometry_path.exists():
            subprocess.run([str(Path.home() / "miniconda3/envs/robot_sim/bin/python"), "-c", source.GEOMETRY_CODE,
                str(ROOT / "deploy_robot/models/g1/g1_29dof_mode11_scene.xml"),
                str(data_root / f"live_traces/mpc_trace_{trace}.npz"), str(geometry_path)], check=True)
        geometry = np.load(cache / f"geometry_{key}.npz")
        rows = annotations[key]
        files = [cache / "calibration_frames" / (f"{key}_{r['video_s']:g}".replace('.', 'p') + ".png") for r in rows]
        for row, path in zip(rows, files):
            source.extract(data_root / "videos" / video, row["video_s"], path, width=720)
        time = np.array([json.loads(p.with_suffix('.json').read_text())["source_pts_s"] for p in files])
        targets = np.array([[r["head"], r["ankles"]] for r in rows]) * (960 / 720)
        train = np.repeat([not r.get("held_out", False) for r in rows], 2)
        # All queried times must be inside recorded feedback. Do not clamp.
        lower = max(bounds[0], time.max() - geometry["state_time"][-1])
        upper = min(bounds[1], time.min() - geometry["state_time"][0])

        def pred(z):
            points = source.geometry_at(geometry, time - z[7])
            return source.project_xyz(points, z).reshape(-1, 2, 2)

        def residual(z):
            return (pred(z) - targets).reshape(-1, 2)[train].ravel()

        candidates = []
        for delta in np.arange(lower + .02, upper, .35):
            for focal in [700., 1100.]:
                K = np.array([[focal, 0, 480.], [0, focal, 270.], [0, 0, 1.]])
                xyz = source.geometry_at(geometry, time - delta).reshape(-1, 3)[train]
                ok, rv, tv = cv2.solvePnP(xyz, targets.reshape(-1, 2)[train], K, None)
                if not ok:
                    continue
                z0 = np.r_[rv.ravel(), tv.ravel(), np.log(focal), delta]
                fit = least_squares(residual, z0,
                    bounds=(np.r_[np.full(6, -np.inf), np.log(350.), lower],
                            np.r_[np.full(6, np.inf), np.log(2500.), upper]),
                    loss="soft_l1", f_scale=2., max_nfev=220)
                rot = cv2.Rodrigues(fit.x[:3])[0]
                camera = -rot.T @ fit.x[3:6]
                # Reject mirrored/under-floor solutions of the nearly planar fit.
                if camera[2] > .5 and camera[2] < 4:
                    candidates.append(fit)
        if not candidates:
            raise ValueError(f"No physical camera fit for {key}")
        fit = min(candidates, key=lambda f: f.cost)
        z = fit.x
        errors = np.linalg.norm((pred(z) - targets).reshape(-1, 2), axis=1) * .75
        train_rmse = float(np.sqrt(np.mean(errors[train] ** 2)))
        hold_rmse = float(np.sqrt(np.mean(errors[~train] ** 2)))
        print(key, 'landmark residuals', np.round(errors.reshape(-1, 2), 2).tolist(), flush=True)
        if train_rmse > 7.5 or hold_rmse > 9.:
            raise ValueError(f"Failed held-out landmark check: {key}: fit={train_rmse:.2f}, held-out={hold_rmse:.2f} px")
        report["runs"][key] = dict(camera_parameters=z[:7].tolist(), video_minus_state_s=float(z[7]),
            fit_radial_rmse_px_720=train_rmse, held_out_radial_rmse_px_720=hold_rmse,
            held_out_video_s=[r["video_s"] for r in rows if r.get("held_out")],
            fitted_camera_world_xyz_m=(-cv2.Rodrigues(z[:3])[0].T @ z[3:6]).tolist(),
            offsets_searched_s=[lower, upper], candidates=len(candidates))
        for i, (file, actual, estimate) in enumerate(zip(files, targets * .75, pred(z) * .75)):
            im = cv2.imread(str(file))
            for a, p in zip(actual, estimate):
                cv2.circle(im, tuple(np.rint(a).astype(int)), 4, (0, 255, 0), 1)
                cv2.drawMarker(im, tuple(np.rint(p).astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 9, 1)
            cv2.imwrite(str(cache / "calibration_frames" / f"check_{key}_{i:02d}.jpg"), im)
        print(key, report["runs"][key], flush=True)
    (cache / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    calibrate(ROOT / "data/data/paper_r4/_working")
