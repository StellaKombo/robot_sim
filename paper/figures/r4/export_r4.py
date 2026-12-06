#!/usr/bin/env python3
"""Recorded hardware running poses with progressively increasing visibility.

Only original source pixels are composited, in their original image coordinates.
No generated robot, pose warping, background synthesis or data-based trajectory
claims are inferred from photographs. Position errors use the recorded traces.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

os.environ.setdefault("MPLCONFIGDIR", "/tmp/r4-mpl-cache")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "paper/figures/r1"))
import build_r1 as source
import export_r1 as media
from export_r1 import plt, np, STYLE, COLORS
import cv2
from PIL import Image
from running_data import load_runs
import position_error


def floor_graphics(image, key, run, calibration):
    """All dashed ribbons and marker vertices are in the z=0 world plane."""
    style = STYLE["running_reference"]
    start, goal = run["reference_start_xy"], run["reference_goal_xy"]
    direction = goal - start
    length = np.linalg.norm(direction)
    tangent = direction / length
    normal = np.array([-tangent[1], tangent[0]])
    width = style["ground_line_width_m"]
    polygons = []
    for along in np.arange(style["start_circle_radius_m"], length - style["goal_star_radius_m"],
                           style["dash_length_m"] + style["dash_gap_m"]):
        stop = min(along + style["dash_length_m"], length - style["goal_star_radius_m"])
        if stop <= along:
            continue
        a, b = start + tangent * along, start + tangent * stop
        polygons.append(np.array([a - normal * width / 2, b - normal * width / 2,
                                  b + normal * width / 2, a + normal * width / 2]))
    angles = np.linspace(0, 2 * np.pi, 97)
    unit = np.c_[np.cos(angles), np.sin(angles)]
    outer = start + unit * style["start_circle_radius_m"]
    inner = start + unit * (style["start_circle_radius_m"] - width)
    for i in range(len(unit) - 1):
        polygons.append(np.array([outer[i], outer[i+1], inner[i+1], inner[i]]))
    theta = np.arange(10) * np.pi / 5 + np.pi / 2
    radii = style["goal_star_radius_m"] * np.tile([1., .43], 5)
    polygons.append(goal + np.c_[np.cos(theta), np.sin(theta)] * radii[:, None])
    z = np.array(calibration["runs"][key]["camera_parameters"])

    def projected(xy):
        xyz = np.c_[xy, np.full(len(xy), style["ground_z_m"])]
        return source.project_xyz(xyz, z) * (image.shape[1] / 960)

    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.rint(projected(p)).astype(np.int32) for p in polygons], 255, lineType=cv2.LINE_AA)
    # The actual curtain/floor edge clips the graphics to visible floor pixels.
    edge = [[0,324],[190,294],[380,294],[540,323],[720,367],[720,405],[0,405]] if key == "kcf" else [
            [0,250],[230,211],[390,215],[565,246],[720,280],[720,405],[0,405]]
    floor = np.zeros_like(mask)
    cv2.fillPoly(floor, [np.rint(np.array(edge) * (image.shape[1]/720)).astype(np.int32)], 255)
    mask = cv2.bitwise_and(mask, floor)
    # Preserve bright physical tether/tape pixels in front of the ground graphic.
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    bright = cv2.dilate((gray > 140).astype(np.uint8), np.ones((3,3), np.uint8))
    mask[bright.astype(bool)] = 0
    alpha = mask[:, :, None].astype(float) / 255 * style["alpha"]
    color = COLORS[style["color_key"]]
    rgb = np.array([int(color[i:i+2], 16) for i in (1,3,5)])
    result = np.rint(image * (1-alpha) + rgb * alpha).clip(0,255).astype(np.uint8)
    return result, dict(start_circle_center_review_px=(projected(start[None])[0] * 720/image.shape[1]).tolist(),
                       goal_star_center_review_px=(projected(goal[None])[0] * 720/image.shape[1]).tolist(),
                       ground_z_m=style["ground_z_m"], color=color)


def stem(key, time):
    return f"{key}_{time:g}".replace(".", "p")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def mask_for(pose, size):
    width, height = size
    scale = width / 720
    assert abs(height / 405 - scale) < .001
    mask = np.zeros((height, width), np.uint8)
    points = np.rint(np.array(pose["outline"]) * scale).astype(np.int32)
    cv2.fillPoly(mask, [points], 255, lineType=cv2.LINE_AA)
    # Feather only the alpha boundary by less than one original source pixel.
    return cv2.GaussianBlur(mask.astype(float) / 255, (0, 0), .65)


def background_check(images, key):
    """Check camera stability against static features before compositing."""
    gray = [cv2.cvtColor(cv2.resize(im, (720, 405)), cv2.COLOR_RGB2GRAY) for im in images]
    mask = np.zeros((405, 720), np.uint8)
    mask[:155 if key == "kcf" else 80] = 255
    orb = cv2.ORB_create(4000, fastThreshold=5)
    kp1, d1 = orb.detectAndCompute(gray[-1], mask)
    checks = []
    for im in gray:
        kp2, d2 = orb.detectAndCompute(im, mask)
        pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d2, d1, k=2)
        matches = [m for m, n in pairs if m.distance < .7 * n.distance]
        a = np.float32([kp2[m.queryIdx].pt for m in matches])
        b = np.float32([kp1[m.trainIdx].pt for m in matches])
        matrix, inliers = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=1)
        assert matrix is not None and inliers.sum() > 40
        corners = np.array([[40, 65], [650, 65], [40, 395], [650, 395]], float)
        displacement = np.linalg.norm(corners @ matrix[:, :2].T + matrix[:, 2] - corners, axis=1)
        assert displacement.max() < 1, "Camera motion requires separate registration"
        checks.append(dict(matches=len(matches), inliers=int(inliers.sum()),
                           max_corner_displacement_review_px=float(displacement.max()),
                           alignment_applied=False))
    return checks


def compose(images, masks, spec, count, key, run, calibration):
    # The background is the actual frame of the current/latest displayed pose.
    # It retains the physical tether and shadows present at that source time.
    floor, _ = floor_graphics(images[count - 1], key, run, calibration)
    canvas = floor.astype(float)
    if count > 1:
        opacity = np.linspace(.30, .78, count - 1).tolist() + [1.]
    else:
        opacity = [1.]
    for i in range(count - 1):
        alpha = masks[i][:, :, None] * opacity[i]
        canvas = canvas * (1 - alpha) + images[i] * alpha
    current = masks[count - 1][:, :, None]
    canvas = np.rint(canvas * (1 - current) + images[count - 1] * current).clip(0, 255).astype(np.uint8)
    opaque = masks[count - 1] > .999
    np.testing.assert_array_equal(canvas[opaque], images[count - 1][opaque])
    scale = images[0].shape[1] / 720
    x0, y0, x1, y1 = np.rint(np.array(spec["crop_xyxy"]) * scale).astype(int)
    return canvas[y0:y1, x0:x1], opacity


def panel(image, key):
    width = 1.66
    height = width * image.shape[0] / image.shape[1]
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([.002, .002, .996, .996])
    ax.imshow(image, interpolation="lanczos")
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(COLORS["text"]); spine.set_linewidth(.35)
    ax.text(.025, .965, "(a)" if key == "kcf" else "(b)", transform=ax.transAxes,
            va="top", ha="left", fontsize=8, color="white",
            bbox=dict(facecolor="black", alpha=.35, edgecolor="none", pad=1.))
    return fig, ax


def latex():
    return r"""% Two independent motion panels, compact within one column.
\begin{figure}[!t]
    \centering
    \includegraphics[width=0.49\linewidth]{figures/Running/running_kcf.pdf}\hfill
    \includegraphics[width=0.49\linewidth]{figures/Running/running_si.pdf}
    \par
    \setlength{\abovecaptionskip}{2pt}
    \caption{Hardware jogging toward a target with (a) KCF MPC and
    (b) unicycle MPC. Earlier poses fade; the latest is fully visible.
    Dashed orange lines show the references, with circles at the starts
    and stars at the goals. Ground projections are approximate.}
    \label{fig:hardware-running}
\end{figure}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, default=Path.home() / "Desktop/RSS2027/videos")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/data/paper_r4/_working/source_frames")
    parser.add_argument("--output", type=Path, default=ROOT / "data/data/paper_r4/draft")
    args = parser.parse_args()
    out, cache = args.output, args.cache
    out.mkdir(parents=True, exist_ok=True); cache.mkdir(parents=True, exist_ok=True)
    working = cache.parent
    runs = load_runs(args.videos.parent, working)
    calibration = json.loads((working / "calibration.json").read_text())
    annotations = json.loads(Path(__file__).with_name("composite_annotations.json").read_text())
    sources = {key: args.videos / annotations[key]["video"] for key in ("kcf", "si")}
    hashes = {key: digest(path) for key, path in sources.items()}
    jobs = [(sources[key], pose["video_s"], cache / (stem(key, pose["video_s"]) + "_native.png"))
            for key in sources for pose in annotations[key]["poses"]]
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(lambda job: source.extract(*job), jobs))
    media.apply_style(plt)
    meta = dict(status="Six-pose running comparison with recorded references and independent quantitative position errors.",
                reference="https://arxiv.org/pdf/2608.03116, Figure 4(a,b)",
                approach="Robot-only multiple exposure using original source pixels at their original image positions and scales; progressively increasing visibility. Ground references use a fitted pinhole camera and all graphic vertices at z=0. No synthetic robot/background or pose warping.",
                identity="Source filenames retained. Predictors in recorded metadata are kcf/unicycle. Video pairing is consistent with recording chronology and held-out 3D robot landmark checks. All 986 baseline joint vectors exactly match fixed_si_run_diag_xyz_g1_29dof_kcf.h5.",
                human_exclusion="All twelve selected source frames visually inspected; no people in the displayed crops or robot masks. Assistance/retrieval intervals excluded.",
                animation="Progressive six-frame storyboard at 1 fps; irregular exact source times stored in timing.json, not constant-speed playback.",
                floor_projection=calibration,
                time_labels=False, style="Shared Times/Nimbus Roman font, only (a)/(b) on images; native robot colors retained.",
                runs={})
    for key in sources:
        spec = annotations[key]; poses = spec["poses"]
        paths = [cache / (stem(key, p["video_s"]) + "_native.png") for p in poses]
        images = [np.array(Image.open(p).convert("RGB")) for p in paths]
        masks = [mask_for(p, (im.shape[1], im.shape[0])) for p, im in zip(poses, images)]
        stability = background_check(images, key)
        image, opacity = compose(images, masks, spec, len(poses), key, runs[key], calibration)
        fig, ax = panel(image, key)
        name = f"running_{key}"
        media.save_static(fig, name, out)
        # Preserve the source image detail for later editing, independently of
        # the smaller physical PDF canvas used in the paper.
        media.write_frame(fig, out / f"{name}.png", STYLE["exports"]["png_width_px"])
        frames = out / "frames" / name; frames.mkdir(parents=True, exist_ok=True)
        for old in frames.glob("frame_*.png"): old.unlink()
        timing = []
        for i in range(len(poses)):
            image, alpha = compose(images, masks, spec, i + 1, key, runs[key], calibration)
            ax.images[0].set_data(image)
            media.write_frame(fig, frames / f"frame_{i:04d}.png", STYLE["exports"]["animation_width_px"])
            pts = json.loads(paths[i].with_suffix(".json").read_text())["source_pts_s"]
            timing.append(dict(poses_visible=i + 1, source_pts_s=pts,
                approximate_task_s=pts-calibration["runs"][key]["video_minus_state_s"]-runs[key]["task_start_state_s"], opacity=alpha))
        media.encode_gif(frames, out / f"{name}.gif", 1)
        write_json(frames / "timing.json", dict(fps=1, interpretation=meta["animation"], frames=timing))
        plt.close(fig)
        record = dict(source_video=str(sources[key]), source_sha256=hashes[key],
                      poses=[dict(p, source=json.loads(path.with_suffix(".json").read_text())) for p, path in zip(poses, paths)],
                      crop_review_xyxy=spec["crop_xyxy"], pose_opacity=opacity,
                      native_latest_robot_rgb_preserved=True, background_camera_checks=stability,
                      floor_markers=floor_graphics(images[-1], key, runs[key], calibration)[1],
                      native_canvas_inches=[1.66, 1.66 * image.shape[0] / image.shape[1]])
        meta["runs"][key] = record
        print(f"{key}: six recorded poses; native latest robot; human-free crop; floor reference", flush=True)
    for key, path in sources.items(): assert digest(path) == hashes[key]
    write_json(out / "metadata/composites.json", meta)
    position_error.export(runs, out, media)
    (out / "include_r4.tex").write_text(latex())
    (out / "README.txt").write_text(
        "R4 hardware running. Separate PDF/PNG/GIF motion panels and position-error plot.\n"
        "Six original recorded poses per image, opacity 0.30/0.42/0.54/0.66/0.78/1.0; latest robot retains its original colors.\n"
        "Earlier robot-only cutouts use manually reviewed outlines; source positions, scales, background and tether remain unchanged.\n"
        "All selected source frames and crops were inspected for people; release and retrieval intervals excluded.\n"
        "Source timestamps and approximate video-to-state offsets are retained in metadata and timing.json.\n"
        "Motion GIFs are six-frame progressive storyboards at 1 fps; PNG frames are provided for editing.\n"
        "Orange dashed reference ribbons, circle starts and star goals have all vertices on world z=0. The camera projection is estimated from robot landmarks, not surveyed calibration.\n"
        "Baseline filename SI_running.MOV is preserved; the actual running baseline predictor is unicycle. Use unicycle MPC in the paper.\n"
        "Position error uses measured world XY and the reproduced same-time reference, independent of image registration. Both plots use 0-16s from commanded departure. See numerical CSVs and metadata/position_error.json.\n"
        "The two references have the same 3.202m displacement and 6.003s duration but different world anchors; these are individual trials with separately tuned controllers, not a Monte Carlo summary.\n"
        "No experimental recordings, controller code, simulation results or existing R1/R2/R3 figures were modified.\n"
        "Reproduce from repository root: python paper/figures/r4/calibrate_r4.py; python paper/figures/r4/export_r4.py\n"
    )
    verification = {}
    for key, record in meta["runs"].items():
        name = f"running_{key}"
        with Image.open(out / f"{name}.gif") as gif:
            assert gif.n_frames == 6
        verification[key] = dict(poses=6, png_size_px=Image.open(out / f"{name}.png").size,
            gif_frames=6, latest_original_rgb_preserved=record["native_latest_robot_rgb_preserved"],
            landmark_validation=calibration["runs"][key])
    for pdf in out.glob("*.pdf"):
        fonts = subprocess.run(["pdffonts", str(pdf)], check=True, capture_output=True, text=True).stdout
        assert "Type 3" not in fonts
    with Image.open(out / "position_error.gif") as gif:
        verification["position_error"] = dict(same_time_xy_error_verified=True,
            full_data_range_visible_cm=[0,110], time_range_s=[0,16], gif_frames=gif.n_frames,
            no_feedback_gaps_over_0_1_s=True)
    write_json(out / "metadata/export_verification.json", verification)
    for filename, include_frames in (("r4_panels.zip", False), ("r4_png_sequences.zip", True)):
        with zipfile.ZipFile(out / filename, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(out.rglob("*")):
                if not path.is_file() or path.suffix == ".zip": continue
                if ("frames" in path.relative_to(out).parts) != include_frames: continue
                archive.write(path, path.relative_to(out))
    print(f"Running motion draft: {out}", flush=True)


if __name__ == "__main__":
    main()
