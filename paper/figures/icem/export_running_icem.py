#!/usr/bin/env python3
"""Hardware running photograph with verified iCEM predictions on the floor.

Robot pixels retain their original positions and scale. Historical poses precede
the displayed solve; colored paths are model predictions from that solve only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"paper/figures/r4"))
import export_r4 as running
from export_icem import COLOR_MAP
from PIL import Image
from matplotlib.patches import Rectangle

np, plt, cv2, shared = running.np, running.plt, running.cv2, running.media
CROP = (70, 165, 640, 380)  # Original 720 x 405 review coordinates.
WIDTH_IN = 2.75
WORKFLOW_HEIGHT_IN = .34


def workflow(fig, height):
    """A compact execution loop; the photograph remains the main visual."""
    ax = fig.add_axes([.002, .002, .996, WORKFLOW_HEIGHT_IN/height-.006])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    boxes = [( .012, "Predict to application", "Committed commands"),
             ( .348, "KCF + iCEM", "Batched rollouts"),
             ( .684, "Accepted plan", "Fixed policy")]
    for x, top, bottom in boxes:
        ax.add_patch(Rectangle((x, .33), .304, .64, facecolor="white",
                              edgecolor=shared.COLORS["text"], linewidth=.35))
        ax.text(x+.152, .79, top, fontsize=6.5, ha="center", va="center")
        ax.text(x+.152, .48, bottom, fontsize=6.5, ha="center", va="center")
    for x0, x1 in [(.316, .348), (.652, .684)]:
        ax.annotate("", xy=(x1, .65), xytext=(x0, .65),
                    arrowprops=dict(arrowstyle="->", lw=.45, color=shared.COLORS["text"],
                                    mutation_scale=4, shrinkA=0, shrinkB=0))
    # Feedback closes the loop at the next measured state, before prediction
    # through the commands already committed to the robot.
    ax.plot([.836, .836, .164], [.33, .14, .14], color=shared.COLORS["text"], lw=.4)
    ax.annotate("", xy=(.164, .33), xytext=(.164, .14),
                arrowprops=dict(arrowstyle="->", lw=.4, color=shared.COLORS["text"],
                                mutation_scale=4, shrinkA=0, shrinkB=0))
    ax.text(.5, .15, "Updated measurements", ha="center", va="center", fontsize=6.3,
            bbox=dict(facecolor="white", edgecolor="none", pad=.3))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(video_time):
    working = ROOT/"data/data/paper_r4/_working"
    runs = running.load_runs(Path.home()/"Desktop/RSS2027", working)
    calibration = json.loads((working/"calibration.json").read_text())
    spec = json.loads((ROOT/"paper/figures/r4/composite_annotations.json").read_text())["kcf"]
    poses = [p for p in spec["poses"] if p["video_s"] <= video_time]
    assert poses[-1]["video_s"] == video_time
    source_files = [working/"source_frames"/(running.stem("kcf", p["video_s"])+"_native.png")
                    for p in poses]
    images = [np.asarray(Image.open(p).convert("RGB")) for p in source_files]
    masks = [running.mask_for(p, (im.shape[1], im.shape[0])) for p, im in zip(poses, images)]
    # Use the exact current photograph for the background, with recorded earlier
    # robot-only cutouts. No future photographed poses appear in this image.
    canvas, marker_info = running.floor_graphics(images[-1], "kcf", runs["kcf"], calibration)
    canvas = canvas.astype(float)
    alphas = np.linspace(.25, .48, len(poses)-1).tolist()+[1.]
    for image, mask, alpha in zip(images[:-1], masks[:-1], alphas[:-1]):
        weight = alpha*mask[:, :, None]
        canvas = canvas*(1-weight)+image*weight
    weight = masks[-1][:, :, None]
    canvas = np.rint(canvas*(1-weight)+images[-1]*weight).clip(0, 255).astype(np.uint8)
    np.testing.assert_array_equal(canvas[masks[-1]>.999], images[-1][masks[-1]>.999])
    native_scale = images[-1].shape[1]/720
    foreground = np.maximum.reduce(masks) > .1
    # The physical tether and floor tape remain in front of drawn ground paths.
    bright = cv2.cvtColor(images[-1], cv2.COLOR_RGB2GRAY)>140
    foreground |= cv2.dilate(bright.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    path = ROOT/f"data/data/paper_icem/_working/running_candidates/candidates_{video_time:g}.npz"
    with np.load(path, allow_pickle=False) as z:
        data = {key: z[key] for key in z.files}
    report = json.loads(str(data["metadata"]))
    assert report["selected_matches_recorded"]
    data.update(photo=canvas, masks=foreground, photo_scale=native_scale,
        camera=np.array(calibration["runs"]["kcf"]["camera_parameters"]),
        report=report, calibration=calibration["runs"]["kcf"],
        source_files=source_files, marker_info=marker_info,
        source_photo_records=[json.loads(p.with_suffix(".json").read_text()) for p in source_files],
        pose_times=[p["video_s"] for p in poses], pose_opacities=alphas,
        candidate_file=path, task_time=report["state_time_s"]-runs["kcf"]["task_start_state_s"])
    data["rank"] = np.argsort(np.argsort(data["costs"], kind="stable"), kind="stable")/(len(data["costs"])-1)
    return data


def floor_curve(xy, data):
    """Project at z=0; dense visibility sampling avoids drawing over the robot."""
    uv = running.source.project_xyz(np.c_[xy, np.zeros(len(xy))], data["camera"])*.75
    dense = []
    for a, b in zip(uv[:-1], uv[1:]):
        dense.append(np.linspace(a, b, max(2, int(np.ceil(np.linalg.norm(b-a)*4))), endpoint=False))
    uv = np.concatenate(dense+[uv[-1:]])
    pixels = np.rint(uv*data["photo_scale"]).astype(int)
    inside = ((pixels[:, 0]>=0)&(pixels[:, 0]<data["masks"].shape[1])
              &(pixels[:, 1]>=0)&(pixels[:, 1]<data["masks"].shape[0]))
    visible = inside.copy()
    visible[inside] &= ~data["masks"][pixels[inside, 1], pixels[inside, 0]]
    uv[~visible] = np.nan
    return uv


def draw(data, steps=None):
    width = WIDTH_IN
    photo_height = width*(CROP[3]-CROP[1])/(CROP[2]-CROP[0])
    height = photo_height+WORKFLOW_HEIGHT_IN
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([.002, WORKFLOW_HEIGHT_IN/height+.002, .996, photo_height/height-.004])
    scale = data["photo_scale"]
    x0, y0, x1, y1 = CROP
    ax.imshow(data["photo"][round(y0*scale):round(y1*scale), round(x0*scale):round(x1*scale)],
              extent=(x0, x1, y1, y0), interpolation="none")
    steps = data["states"].shape[1] if steps is None else steps
    if steps > 1:
        for j in np.argsort(data["costs"])[::-1]:
            uv = floor_curve(data["states"][j, :steps, :2], data)
            ax.plot(*uv.T, color=COLOR_MAP(data["rank"][j]), lw=.48, alpha=.96,
                    solid_capstyle="round", zorder=4)
        selected = int(data["selected_index"])
        uv = floor_curve(data["states"][selected, :steps, :2], data)
        ax.plot(*uv.T, color=shared.COLORS["kcf"], lw=.95,
                solid_capstyle="round", zorder=5)
    # Blank curtain region; neither the bar nor the time covers a robot.
    key = ax.inset_axes([.73, .81, .23, .035])
    key.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=COLOR_MAP)
    key.set_axis_off()
    key.text(.5, 1.55, "Cost rank", transform=key.transAxes, color="white", fontsize=7.5,
             ha="center", va="bottom")
    key.text(0, -.65, "Low", transform=key.transAxes, color="white", fontsize=7,
             ha="left", va="top")
    key.text(1, -.65, "High", transform=key.transAxes, color="white", fontsize=7,
             ha="right", va="top")
    ax.text(.025, .045, rf"$t\approx {data['task_time']:.1f}\,\mathrm{{s}}$",
            transform=ax.transAxes, color="white", fontsize=7.5, va="bottom")
    ax.set(xlim=(x0, x1), ylim=(y1, y0), xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_linewidth(.4)
        spine.set_color(shared.COLORS["text"])
    workflow(fig, height)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-time", type=float, default=52.)
    parser.add_argument("--output", type=Path, default=ROOT/"data/data/paper_icem/running")
    parser.add_argument("--no-animation", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    shared.apply_style(plt)
    data = inputs(args.video_time)
    fig = draw(data)
    shared.save_static(fig, "icem_running", args.output)
    plt.close(fig)
    if not args.no_animation:
        folder = args.output/"frames"
        folder.mkdir(exist_ok=True)
        animation = []
        for i, steps in enumerate(np.unique(np.r_[1, np.arange(6, 52, 5), 51])):
            fig = draw(data, int(steps))
            path = folder/f"frame_{i:04d}.png"
            shared.write_frame(fig, path, 1600)
            plt.close(fig)
            with Image.open(path) as im:
                animation.append(im.convert("RGB"))
        animation[0].save(args.output/"icem_running.gif", save_all=True,
            append_images=animation[1:], duration=[140]*(len(animation)-1)+[2000],
            loop=0, optimize=True)
        with zipfile.ZipFile(args.output/"icem_running_png_sequence.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(folder.glob("frame_*.png")):
                archive.write(path, path.relative_to(args.output))
        shutil.rmtree(folder)
    caption = ("KCF-iCEM-MPC deployment illustrated during hardware running. "
        "Candidate predictions (1 s) are colored by cost rank; thick blue denotes "
        "the selected plan and dashed orange the reference. Earlier poses fade. "
        "The lower strip shows the feedback cycle. Ground registration is approximate.")
    (args.output/"include_icem_running.tex").write_text(
        "\\begin{figure}[!t]\n    \\centering\n"
        "    \\includegraphics[width=0.8\\linewidth]{figures/icem/icem_running.pdf}\n"
        "    \\setlength{\\abovecaptionskip}{2pt}\n"
        f"    \\caption{{{caption}}}\n"
        "    \\label{fig:icem-running}\n\\end{figure}\n")
    meta = dict(replay=data["report"],
        source_photographs=[dict(path=str(p), sha256=digest(p), record=r)
            for p, r in zip(data["source_files"], data["source_photo_records"])],
        candidate_data_sha256=digest(data["candidate_file"]),
        crop_review_xyxy=CROP, figure_width_in=WIDTH_IN,
        figure_height_in=WIDTH_IN*(CROP[3]-CROP[1])/(CROP[2]-CROP[0])+WORKFLOW_HEIGHT_IN,
        photograph_height_in=WIDTH_IN*(CROP[3]-CROP[1])/(CROP[2]-CROP[0]),
        workflow_height_in=WORKFLOW_HEIGHT_IN,
        recommended_latex_width="0.8\\linewidth",
        calibration=data["calibration"], historical_pose_video_s=data["pose_times"],
        historical_pose_opacities=data["pose_opacities"],
        task_time_s=data["task_time"], floor_markers=data["marker_info"],
        ground_projection="All paths and marker vertices on z=0. Estimated R4 pinhole camera. Robot cutouts and bright physical tether/tape occlude the paths.",
        photograph="Original RGB robot poses in their original locations and scales. Latest robot pixels preserved. No humans in displayed crop; no future robot poses composited.",
        cost_key="Ordinal rank of all 12 evaluated candidate trajectories in this single recorded solve; blue low, grey middle, red high. This is not a KCF versus baseline color encoding.",
        animation="Fixed photograph and historical poses; predictions extend across the same 1 s horizon. This is not additional iCEM iterations or measured future motion.",
        workflow="Updated measurements -> predict the application-time state through committed commands -> sample, predict and rank with batched KCF/iCEM -> execute accepted plan via fixed policy -> updated measurements. This is an explanatory schematic, not measured latency or a timing diagram.",
        scientific_scope="One real hardware running solve for deployment illustration. The walking R1 experiment uses the same planning/execution structure but a different frozen policy, checkpoint and tuning. Obstacle costs and slew-rate constraints are conditional; they are not active in this running snapshot. Use aggregate timing and tracking evaluations as performance evidence.")
    (args.output/"metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
    (args.output/"README.txt").write_text(
        "Hardware running iCEM planning illustration.\n"
        f"Use icem_running.pdf at 0.8 column width. Native size {WIDTH_IN:.3f} x "
        f"{WIDTH_IN*(CROP[3]-CROP[1])/(CROP[2]-CROP[0])+WORKFLOW_HEIGHT_IN:.3f} inches.\n"
        "The photograph remains compact; a 0.34-inch vector strip summarizes the feedback loop.\n"
        "PNG, GIF and lossless PNG sequence ZIP accompany the PDF.\n"
        "Two faded earlier poses and the current opaque robot at video 52 s.\n"
        "All 12 candidate predictions are from the same recorded solve, reconstructed\n"
        "using the original controller, checkpoint, settings, RNG and warm memory.\n"
        "Replayed optimized controls and cost match the stored values exactly.\n"
        "No synthetic trajectories, robots, backgrounds or pose warping.\n"
        "The 1 s predictions are future model outputs, not measured future positions.\n"
        "Color denotes within-solve cost rank, not controller identity.\n"
        "The estimated ground projection and video synchronization are approximate.\n"
        "Only original source photographs and generated figure files are read/written.\n\n"
        "Reproduce candidates with the robot_sim environment:\n"
        "python paper/figures/icem/replay_running_candidates.py\n"
        "Export figures with system Python:\n"
        "python paper/figures/icem/export_running_icem.py\n\n"+caption+"\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
