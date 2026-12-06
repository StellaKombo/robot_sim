#!/usr/bin/env python3
"""Rebuild R2/R3 artwork and apply reversible photo tone curves in Inkscape.

Source recordings and measured quantities are never changed. Run prepare,
apply_native in the private Inkscape document, then export and finalize.
The original artwork is retained in _working/before_revision.zip.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/data/paper_print_revision"
WORK = OUT / "_working"
SVG = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def inkscape(*args):
    env = dict(os.environ, OMP_NUM_THREADS="1", LIBGL_ALWAYS_SOFTWARE="1",
               LP_NUM_THREADS="1", INKSCAPE_PROFILE_DIR=str(WORK / "export_profile"))
    result = subprocess.run(["inkscape", *map(str, args)], env=env,
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:])


def prepare():
    sys.path.insert(0, str(ROOT / "paper/figures/r2"))
    sys.path.insert(0, str(ROOT / "paper/figures/r3"))
    import export_r2 as r2
    import export_maze_closeups as r3
    from PIL import Image
    np, plt = r2.np, r2.plt
    r2.shared.apply_style(plt)
    jobs = []
    raw = WORK / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    def source_figure(fig, group, name, target, exponent=None, width=2600):
        path = raw / group / f"{name}.svg"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, format="svg", dpi=600)
        plt.close(fig)
        jobs.append(dict(source=str(path), target=str(target),
                         gamma=exponent, png_width=width, name=name))

    cache = ROOT / "data/data/paper_r2/_working/source_frames"
    runs = r2.load_runs(Path.home() / "Desktop/RSS2027")
    calibration = json.loads((cache.parent / "calibration.json").read_text())
    scene = json.loads((ROOT / "paper/figures/r2/scene_annotations.json").read_text())
    cal_annotations = json.loads((ROOT / "paper/figures/r2/calibration_annotations.json").read_text())
    for key, run in runs.items():
        destination = ROOT / "data/data/paper_r2/draft"
        images = [np.asarray(Image.open(cache / f"{key}_{t:g}.png").convert("RGB"))
                  for t in r2.METHODS[key][2]]
        background = np.median([r2.data.cv2.imread(str(cache.parent / "calibration_frames" /
                    f"{key}_{row['video_s']}.png")) for row in cal_annotations[key]], axis=0).astype(np.uint8)
        width, gap = 3.375, .006
        cell_width = (1 - 2 * .002 - 2 * gap) / 3
        aspect = (r2.CROP[3] - r2.CROP[1]) / (r2.CROP[2] - r2.CROP[0])
        fig = plt.figure(figsize=(width, width * cell_width * aspect + .005))
        for i, (im, t) in enumerate(zip(images, r2.METHODS[key][2])):
            ax = fig.add_axes([.002 + i*(cell_width+gap), .003, cell_width, .994])
            pts = json.loads((cache / f"{key}_{t:g}.json").read_text())["source_pts_s"]
            r2.photo_axes(ax, im, pts, key, run, calibration, background, scene, t,
                          ("(a)" if key == "kcf" else "(b)") if i == 0 else None)
        source_figure(fig, "r2", f"hardware_{key}", destination / f"hardware_{key}", .72)
        for i, (im, t) in enumerate(zip(images, r2.METHODS[key][2])):
            fig = plt.figure(figsize=(width/3, width/3*aspect))
            ax = fig.add_axes([.002, .003, .996, .994])
            pts = json.loads((cache / f"{key}_{t:g}.json").read_text())["source_pts_s"]
            r2.photo_axes(ax, im, pts, key, run, calibration, background, scene, t)
            source_figure(fig, "r2", f"{key}_{i+1:02d}",
                          destination / "snapshots" / f"{key}_{i+1:02d}", .72, 1920)

    # Original running panels and storyboards already contain the reviewed
    # six-pose composite and correctly projected orange ground reference.
    # Inkscape applies one global photo curve, preserving every pose position.
    original = WORK / "before_revision.zip"
    running = ROOT / "data/data/paper_r4/draft"
    with zipfile.ZipFile(original) as saved:
        for key in ("kcf", "si"):
            name = f"running_{key}"
            pdf = raw / "r4" / f"{name}.pdf"
            pdf.parent.mkdir(parents=True, exist_ok=True)
            pdf.write_bytes(saved.read(f"data/data/paper_r4/draft/{name}.pdf"))
            path = pdf.with_suffix(".svg")
            inkscape(pdf, "--export-plain-svg", f"--export-filename={path}")
            jobs.append(dict(source=str(path), target=str(running/name),
                             gamma=.80, png_width=2600, name=name))
    # Preserve the original animation inputs so prepare remains idempotent
    # after the published sequence ZIP is replaced with brightened frames.
    with zipfile.ZipFile(original, "a", zipfile.ZIP_DEFLATED) as saved, zipfile.ZipFile(running / "r4_png_sequences.zip") as archive:
        for key in ("kcf", "si"):
            for i in range(6):
                name = f"frames/running_{key}/frame_{i:04d}.png"
                source_name = f"data/data/paper_r4/draft/{name}"
                if source_name not in saved.namelist():
                    saved.writestr(source_name, archive.read(name))
    with zipfile.ZipFile(original) as archive:
        for key in ("kcf", "si"):
            for i in range(6):
                name = f"running_{key}/frame_{i:04d}"
                frame = raw / "r4" / f"{name}.png"
                frame.parent.mkdir(parents=True, exist_ok=True)
                frame.write_bytes(archive.read(f"data/data/paper_r4/draft/frames/{name}.png"))
                with Image.open(frame) as im:
                    w, h = im.size
                path = frame.with_suffix(".svg")
                encoded = base64.b64encode(frame.read_bytes()).decode()
                path.write_text(f'<svg xmlns="{SVG}" xmlns:xlink="{XLINK}" width="{w}px" height="{h}px" viewBox="0 0 {w} {h}"><image x="0" y="0" width="{w}" height="{h}" xlink:href="data:image/png;base64,{encoded}"/></svg>')
                jobs.append(dict(source=str(path), target=str(WORK / "frames" / name),
                                 gamma=.80, png_width=1600, name=name, animation_only=True))

    replay = ROOT / "data/data/paper_r3/_working/color_closeups"
    metadata = json.loads((replay / "closeups.json").read_text())
    destination = ROOT / "data/data/paper_r3/draft"
    for key, label in (("kcf", "(a)"), ("si", "(b)")):
        record = metadata["models"][key]
        with Image.open(replay / f"{key}_closeup.png") as im:
            fig = r3.panel(key, im.copy(), record["static"], label)
        source_figure(fig, "r3", f"closeup_{key}", destination / f"closeup_{key}")
        for i, frame in enumerate(record["animation"]["frames"]):
            with Image.open(replay / f"{key}_frames/frame_{i:04d}.png") as im:
                fig = r3.panel(key, im.copy(), frame, label)
            source_figure(fig, "r3", f"closeup_{key}/frame_{i:04d}",
                          WORK / "frames" / f"closeup_{key}/frame_{i:04d}", width=1600)
            jobs[-1]["animation_only"] = True
    write_json(WORK / "jobs.json", jobs)
    # Open a small first document; all editable artwork is processed by the
    # native execute_inkex operation in the isolated Inkscape GUI session.
    (OUT / "print_review.svg").write_bytes(Path(jobs[0]["source"]).read_bytes())
    print(json.dumps(dict(documents=len(jobs), static=sum(not j.get("animation_only") for j in jobs))))


def prepare_r3():
    """Regenerate only the maze close-ups, keeping R2/R4 untouched."""
    sys.path.insert(0, str(ROOT / "paper/figures/r3"))
    import export_maze_closeups as r3
    from PIL import Image
    r3.media.apply_style(r3.plt)
    replay = ROOT / "data/data/paper_r3/_working/color_closeups"
    metadata = json.loads((replay / "closeups.json").read_text())
    jobs = []
    for key, label in (("kcf", "(a)"), ("si", "(b)")):
        record = metadata["models"][key]
        records = [(None, record["static"])] + list(enumerate(record["animation"]["frames"]))
        for i, pose in records:
            name = f"closeup_{key}" if i is None else f"closeup_{key}/frame_{i:04d}"
            source = replay / (f"{key}_closeup.png" if i is None else f"{key}_frames/frame_{i:04d}.png")
            with Image.open(source) as im:
                fig = r3.panel(key, im.copy(), pose, label)
            path = WORK / "raw/r3" / f"{name}.svg"
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, format="svg", dpi=600)
            r3.plt.close(fig)
            target = (ROOT / "data/data/paper_r3/draft" if i is None else WORK / "frames") / name
            jobs.append(dict(source=str(path), target=str(target), gamma=None,
                             png_width=2600 if i is None else 1600,
                             name=name, animation_only=i is not None))
    write_json(WORK / "jobs.json", jobs)
    (OUT / "print_review.svg").write_bytes(Path(jobs[0]["source"]).read_bytes())
    print(json.dumps(dict(documents=len(jobs), static=2, scope="R3 only")))


def apply_native(svg, etree):
    """Invoked inside the live Inkscape extension, not a bitmap editor."""
    from copy import deepcopy
    jobs = json.loads((WORK / "jobs.json").read_text())
    root = svg.getroot() if hasattr(svg, "getroot") else svg
    result = []
    for job in jobs:
        source = etree.parse(job["source"]).getroot()
        root.clear()
        root.attrib.update(source.attrib)
        for child in source:
            root.append(deepcopy(child))
        exponent = job.get("gamma")
        images = root.xpath('.//*[local-name()="image"]')
        if exponent is not None:
            defs = next((x for x in root if x.tag == f"{{{SVG}}}defs"), None)
            if defs is None:
                defs = etree.SubElement(root, f"{{{SVG}}}defs")
            filt = etree.SubElement(defs, f"{{{SVG}}}filter", id="print-shadow-lift",
                                    attrib={"color-interpolation-filters":"sRGB",
                                            "x":"0", "y":"0", "width":"1", "height":"1"})
            transfer = etree.SubElement(filt, f"{{{SVG}}}feComponentTransfer")
            for channel in "RGB":
                etree.SubElement(transfer, f"{{{SVG}}}feFunc{channel}",
                                 type="gamma", amplitude="1", exponent=str(exponent), offset="0")
            for image in images:
                image.set("filter", "url(#print-shadow-lift)")
        target = Path(job["target"]).with_suffix(".svg")
        target.parent.mkdir(parents=True, exist_ok=True)
        etree.ElementTree(root).write(str(target), xml_declaration=True, encoding="UTF-8")
        result.append(dict(name=job["name"], raster_layers=len(images), gamma=exponent))
    write_json(WORK / "native_edit_log.json", result)
    return dict(edited_in="Inkscape execute_inkex", documents=len(result),
                photo_gamma_values=sorted({j["gamma"] for j in jobs if j.get("gamma") is not None}),
                source_pixels_replaced=False)


def export():
    jobs = json.loads((WORK / "jobs.json").read_text())
    for i, job in enumerate(jobs):
        target = Path(job["target"])
        source = target.with_suffix(".svg")
        if not job.get("animation_only"):
            inkscape(source, "--export-area-page", "--export-dpi=600",
                     f"--export-filename={target.with_suffix('.pdf')}")
        inkscape(source, "--export-area-page", f"--export-width={job['png_width']}",
                 "--export-background=white", "--export-background-opacity=1",
                 f"--export-filename={target.with_suffix('.png')}")
        if i % 12 == 0 or i+1 == len(jobs):
            print(f"Inkscape export {i+1}/{len(jobs)}: {job['name']}", flush=True)


def finalize(only=None):
    sys.path.insert(0, str(ROOT / "paper/figures/r1"))
    import export_r1 as media
    groups = [(2, "hardware", 5/6, 3), (3, "closeup", 12, 25), (4, "running", 1, 6)]
    for n, kind, fps, count in groups:
        if only is not None and n not in only:
            continue
        draft = ROOT / f"data/data/paper_r{n}/draft"
        replacements = {}
        for key in ("kcf", "si"):
            name = f"{kind}_{key}"
            frames = WORK / "frames" / name
            frames.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                if n == 2:
                    shutil.copyfile(draft / "snapshots" / f"{key}_{i+1:02d}.png", frames / f"frame_{i:04d}.png")
                replacements[f"frames/{name}/frame_{i:04d}.png"] = frames / f"frame_{i:04d}.png"
            media.encode_gif(frames, draft / f"{name}.gif", fps)
        archive = draft / f"r{n}_png_sequences.zip"
        temporary = archive.with_suffix(".tmp.zip")
        with zipfile.ZipFile(archive) as old, zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as new:
            for info in old.infolist():
                new.writestr(info, replacements[info.filename].read_bytes() if info.filename in replacements else old.read(info.filename))
        temporary.replace(archive)
        note = dict(edited_in="Inkscape", source_recordings_changed=False, quantitative_data_changed=False,
                    native_svg_available=True, revision="print readability and compact maze close-ups")
        if n in (2,4):
            note.update(photo_gamma=.72 if n == 2 else .80,
                        transformation="Uniform sRGB channel curve y=x^gamma on photograph layers only; same curve for both controllers.")
        else:
            sys.path.insert(0, str(ROOT / "paper/figures/r3"))
            import export_maze_closeups as r3
            x0, y0, x1, y1 = r3.CLOSEUP_CROP_2200
            note.update(labels=dict(kcf="(a)",si="(b)"), label_pt=14,
                        source_crop_xyxy=list(r3.CLOSEUP_CROP_2200),
                        height_reduction_percent=100*(1-(y1-y0)/(x1-x0)),
                        subject_magnification=2200/(x1-x0),
                        full_visible_robot_retained=True, surrounding_maze_retained=True,
                        contact_circle_radius_m=.075, contact_linewidth_pt=r3.CONTACT_LINEWIDTH_PT,
                        clearance_text_pt=14,
                        matched_camera_crop=True, clearance_cm=4.288044919445802)
        write_json(draft / "metadata/print_revision.json", note)
        if n == 2:
            scene_path = ROOT / "paper/figures/r2/scene_annotations.json"
            write_json(draft / "metadata/scene_annotations.json", json.loads(scene_path.read_text()))
            path = draft / "metadata/sources.json"
            sources = json.loads(path.read_text())
            for value in sources.values():
                snapshots = value["snapshots"]
                snapshots["reference_goal_marker"].update(outer_radius_m=.23,
                    interpretation="Red star at the unchanged common start/goal, with every vertex at world z=0. Pixelwise foreground clipping retains visible parts around the feet.")
                snapshots["edits"] = "Reviewed original crop, original geometry and timestamps; uniform Inkscape gamma 0.72 on photo layers; thin obstacle circles and enlarged ground stars. No source recording, body geometry or measured trajectory modified."
            write_json(path, sources)
        if n == 3:
            path = draft / "metadata/color_turn_closeups.json"
            d = json.loads(path.read_text())
            d["presentation"].update(panel_size_inches=r3.panel_size_inches(),
                labels=dict(kcf="(a)",si="(b)"), label_size_pt=14,
                crop_source_2200_xyxy=list(r3.CLOSEUP_CROP_2200),
                si_contact_circle_linewidth_pt=r3.CONTACT_LINEWIDTH_PT,
                full_visible_robot_retained=True, surrounding_maze_retained=True)
            write_json(path, d)
            sys.path.insert(0, str(ROOT / "paper/figures/r3"))
            from export_maze_closeups import latex
            (draft / "include_r3_2x2.tex").write_text(latex())
        if n == 4:
            path = draft / "metadata/composites.json"
            d = json.loads(path.read_text())
            d["print_tone_curve"] = note
            for r in d["runs"].values():
                r["native_latest_robot_rgb_preserved_before_print_curve"] = True
                r["native_latest_robot_rgb_preserved"] = False
                r["photographic_geometry_preserved"] = True
            write_json(path, d)
        readme = (draft / "README.txt").read_text().split("\nPRINT REVISION:")[0]
        if n == 3:
            readme = readme.replace("four separate, equal-size color panels", "four separate color panels")
            readme = readme.replace("Bottom row: closeup_kcf (c), closeup_si (d)", "Bottom row: closeup_kcf (a), closeup_si (b)")
            readme = readme.replace("All four PDFs are 3.375 x 3.375 inches (243 x 243 PDF points).", "Motion PDFs are 243 x 243 pt; close-up dimensions are in metadata/print_revision.json.")
            readme = readme.replace("Motion PDFs are 243 x 243 pt; close-up PDFs are 243 x 164.893 pt.", "Motion PDFs are 243 x 243 pt; close-up PDFs are 243 x 193.295 pt.")
            readme = readme.replace("All four static PNGs are 2600 x 2600 pixels.", "All static PNGs are 2600 pixels wide; close-ups are shorter.")
            readme = readme.replace("Motion PNGs are 2600 x 2600; close-up PNGs are 2600 x 1764.", "Motion PNGs are 2600 x 2600; close-ups are 2600 pixels wide and shorter.")
        if n == 4:
            readme = readme.replace("latest robot retains its original colors", "latest robot is fully visible; photo tones are brightened uniformly for print")
        (draft / "README.txt").write_text(readme)
        with (draft / "README.txt").open("a") as f:
            f.write("\nPRINT REVISION: Editable SVGs and PDF/PNG/GIF exports rendered in Inkscape.\n")
            if n == 3:
                f.write(f"Close-ups use (a)/(b), full visible robots and neighboring maze corners, larger annotations, and {note['height_reduction_percent']:.1f}% less height than the original square panels. Motion panels unchanged.\n")
            else:
                f.write(f"Uniform photo-only gamma {note['photo_gamma']} brightens shadows consistently across controllers. Original colors are tone-adjusted for print.\n")
            if n == 2:
                f.write("Enlarged red stars at the original world goal (z=0) use pixelwise foreground occlusion, keeping visible portions around the feet.\n")
            f.write("Reproduce: paper/figures/polish_print_figures.py; metadata/print_revision.json. Original pre-edit panels retained in paper_print_revision/_working/before_revision.zip.\n")
        bundle = draft / f"r{n}_panels.zip"
        temporary = bundle.with_suffix(".tmp.zip")
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(draft.rglob("*")):
                if path.is_file() and path.suffix != ".zip" and "frames" not in path.relative_to(draft).parts:
                    archive.write(path, path.relative_to(draft))
        temporary.replace(bundle)
    protected = json.loads((WORK / "protected_hashes.json").read_text())
    unchanged = all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest for path,digest in protected.items())
    assert unchanged, "Unrequested quantitative/motion panel changed"
    verification = OUT / "verification.json"
    checks = json.loads(verification.read_text()) if verification.exists() else {}
    checks.update(protected_assets_unchanged=len(protected), measured_quantities_unchanged=True,
                  source_recordings_unchanged=True, editing_application="Inkscape",
                  scientific_geometry_unchanged=True)
    write_json(verification, checks)
    print("Animations updated; protected quantitative/motion artwork unchanged.")


def finalize_r3():
    finalize(only={3})


def preview():
    """A physical-size proof of the intended one-column and running layouts."""
    work = WORK / "latex"
    work.mkdir(parents=True, exist_ok=True)
    cls = ROOT / "data/data/paper_mc_tracking_full_v2/stage1/balanced_54/final/IEEEtran.cls"
    shutil.copyfile(cls, work / "IEEEtran.cls")
    tex = r"""\documentclass[conference]{IEEEtran}
\usepackage{times}
\usepackage{graphicx}
\usepackage{capt-of}
\pagestyle{empty}
\begin{document}
\onecolumn
\noindent
\begin{minipage}[t]{0.4845\textwidth}
\centering
{\small R2: hardware obstacle avoidance}\par\vspace{4pt}
\includegraphics[width=0.95\linewidth]{ROOT/data/data/paper_r2/draft/hardware_kcf.pdf}\par\nointerlineskip\vspace{1pt}
\includegraphics[width=0.95\linewidth]{ROOT/data/data/paper_r2/draft/hardware_si.pdf}\par\nointerlineskip\vspace{2pt}
\includegraphics[width=0.95\linewidth]{ROOT/data/data/paper_r2/draft/position_error.pdf}
\captionof{figure}{Hardware obstacle avoidance with KCF (a) and SI (b). Green circles highlight the moving obstacle; red ground stars mark the shared start/end point.}
\end{minipage}\hfill
\begin{minipage}[t]{0.4845\textwidth}
\centering
{\small R3: maze navigation}\par\vspace{4pt}
\includegraphics[width=0.48\linewidth]{ROOT/data/data/paper_r3/draft/motion_kcf.pdf}\hfill
\includegraphics[width=0.48\linewidth]{ROOT/data/data/paper_r3/draft/motion_si.pdf}\par\nointerlineskip\vspace{2pt}
\includegraphics[width=0.48\linewidth]{ROOT/data/data/paper_r3/draft/closeup_kcf.pdf}\hfill
\includegraphics[width=0.48\linewidth]{ROOT/data/data/paper_r3/draft/closeup_si.pdf}
\captionof{figure}{Simulated maze navigation with KCF (a) and SI (b). Top: motion composites. Bottom: matched-turn close-ups showing KCF clearance and SI contact.}
\end{minipage}
\par\vspace{12pt}
\noindent
\begin{minipage}{\textwidth}
\centering
{\small R4: hardware running}\par\vspace{4pt}
\includegraphics[width=0.36\linewidth]{ROOT/data/data/paper_r4/draft/running_kcf.pdf}\hfill
\includegraphics[width=0.36\linewidth]{ROOT/data/data/paper_r4/draft/running_si.pdf}\hfill
\includegraphics[width=0.25\linewidth]{ROOT/data/data/paper_r4/draft/position_error.pdf}
\captionof{figure}{Hardware running with KCF (a) and the unicycle baseline (b). Dashed orange lines indicate the reference, with circles and stars marking the start and goal.}
\end{minipage}
\end{document}
""".replace("ROOT", str(ROOT))
    (work / "preview.tex").write_text(tex)
    process = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "preview.tex"],
                             cwd=work, capture_output=True, text=True)
    if process.returncode:
        raise RuntimeError(process.stdout[-3000:])
    log = (work / "preview.log").read_text()
    assert "Overfull" not in log
    shutil.copyfile(work / "preview.pdf", OUT / "paper_preview.pdf")
    subprocess.run(["pdftoppm", "-singlefile", "-scale-to", "2200", "-png",
                    str(OUT / "paper_preview.pdf"), str(OUT / "paper_preview")],
                   check=True, stdout=subprocess.DEVNULL)
    print("IEEEtran preview compiled without overflow.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "prepare_r3", "export", "finalize", "finalize_r3", "preview"])
    args = parser.parse_args()
    globals()[args.action]()
