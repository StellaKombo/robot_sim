"""Estimate and check R2's pinhole floor projection using logged robot geometry."""

import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import least_squares


def calibrate(runs, cache, data, geometry_python):
    annotations_path = Path(__file__).with_name("calibration_annotations.json")
    annotations = json.loads(annotations_path.read_text())
    cv2 = data.cv2
    images, geometry, clock, landmarks, train = {}, {}, {}, {}, {}
    for key, r in runs.items():
        path = cache / f"geometry_{key}.npz"
        if not path.exists():
            subprocess.run([str(geometry_python), "-c", data.GEOMETRY_CODE,
                            str(data.ROOT / "deploy_robot/models/g1/g1_29dof_mode11_scene.xml"),
                            str(r["source"]), str(path)], check=True)
        with np.load(path) as stored:
            geometry[key] = {name: stored[name] for name in ("state_time", "points")}
        records = [data.extract(r["video"], row["video_s"],
                               cache / "calibration_frames" / f"{key}_{row['video_s']}.png",
                               width=960) for row in annotations[key]]
        images[key] = records
        clock[key] = np.array([row["source_pts_s"] for row in records])
        landmarks[key] = np.array([[row["head"], row["ankles"]]
                                   for row in annotations[key]], float)
        train[key] = np.repeat([not row.get("held_out", False)
                                for row in annotations[key]], 2)

    # The cameras remain fixed; register static room features independently of
    # the robot or trajectory. SI points are transformed to the KCF camera.
    mask = np.full((540, 960), 255, np.uint8)
    mask[180:510, :680] = 0
    orb = cv2.ORB_create(5000)
    gray = {key: cv2.imread(records[0]["source_frame"], 0)
            for key, records in images.items()}
    k0, d0 = orb.detectAndCompute(gray["kcf"], mask)
    k1, d1 = orb.detectAndCompute(gray["si"], mask)
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d0, k=2)
    pairs = [first for first, second in pairs if first.distance < .7 * second.distance]
    si = np.float32([k1[p.queryIdx].pt for p in pairs])
    kcf = np.float32([k0[p.trainIdx].pt for p in pairs])
    cv2.setRNGSeed(0)
    H, inliers = cv2.findHomography(si, kcf, cv2.RANSAC, 1.5)
    if H is None or inliers.sum() < 30:
        raise ValueError("Insufficient static background registration")
    inverse = np.linalg.inv(H)
    targets = {"kcf": landmarks["kcf"], "si": cv2.perspectiveTransform(
        landmarks["si"].reshape(-1, 1, 2), H).reshape(-1, 2, 2)}

    def predictions(z, key):
        delta = z[7] if key == "kcf" else z[8]
        points = data.geometry_at(geometry[key], clock[key] - delta)
        return data.project_xyz(points, z).reshape(-1, 2, 2)

    def residual(z):
        return np.concatenate([(predictions(z, key) - targets[key]).reshape(-1, 2)[train[key]].ravel()
                               for key in runs])

    candidates = []
    lower = np.r_[np.full(6, -np.inf), np.log(250.), 0., -45.]
    upper = np.r_[np.full(6, np.inf), np.log(2500.), 30., -5.]
    for offset in np.arange(6., 25., 3.):
        for focal in [500., 750., 1100.]:
            K = np.array([[focal, 0, 480.], [0, focal, 270.], [0, 0, 1.]])
            points = data.geometry_at(geometry["kcf"], clock["kcf"] - offset).reshape(-1, 3)
            ok, rv, tv = cv2.solvePnP(points, targets["kcf"].reshape(-1, 2), K, None)
            if not ok:
                continue
            initial = np.r_[rv.ravel(), tv.ravel(), np.log(focal), offset, offset - 36.]
            fit = least_squares(residual, initial, bounds=(lower, upper),
                                loss="soft_l1", f_scale=2., max_nfev=600)
            candidates.append(fit)
            print(f"Camera fit start {offset:g} s / {focal:g} px: cost {fit.cost:.2f}", flush=True)
    z = min(candidates, key=lambda fit: fit.cost).x
    report = dict(
        camera_parameters=z[:7].tolist(), si_to_kcf_960=H.tolist(),
        video_minus_state_s={"kcf": float(z[7]), "si": float(z[8])},
        static_background_inliers=int(inliers.sum()),
        static_background_median_error_px_960=float(np.median(np.linalg.norm(
            cv2.perspectiveTransform(si[:, None], H)[:, 0] - kcf, axis=1)[inliers[:, 0].astype(bool)])),
        annotations_sha256=hashlib.sha256(annotations_path.read_bytes()).hexdigest(),
        coordinate_convention=annotations["coordinate_convention"],
        scope=annotations["scope"], validation={},
    )
    for key in runs:
        predicted = predictions(z, key)
        if key == "si":
            predicted = cv2.perspectiveTransform(predicted.reshape(-1, 1, 2), inverse).reshape(-1, 2, 2)
        errors = np.linalg.norm(predicted - landmarks[key], axis=2).ravel()
        fit_rmse = float(np.sqrt(np.mean(errors[train[key]] ** 2)))
        held_out_rmse = float(np.sqrt(np.mean(errors[~train[key]] ** 2)))
        report["validation"][key] = dict(fit_radial_rmse_px_960=fit_rmse,
                                          held_out_radial_rmse_px_960=held_out_rmse,
                                          held_out_video_s=[row["video_s"] for row in annotations[key]
                                                            if row.get("held_out", False)])
        if fit_rmse > 10 or held_out_rmse > 12:
            raise ValueError(f"Projection failed landmark checks for {key}: {fit_rmse}, {held_out_rmse}")
        for i, (record, uv, measured) in enumerate(zip(images[key], predicted, landmarks[key])):
            image = cv2.imread(record["source_frame"])
            for actual, estimate in zip(measured, uv):
                cv2.circle(image, tuple(np.rint(actual).astype(int)), 4, (0, 255, 0), 1)
                cv2.drawMarker(image, tuple(np.rint(estimate).astype(int)), (0, 0, 255),
                               cv2.MARKER_CROSS, 9, 1)
            cv2.imwrite(str(cache / "calibration_frames" / f"check_{key}_{i:02d}.jpg"), image)
    data.write_json(cache / "calibration.json", report)
    return report
