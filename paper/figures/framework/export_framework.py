#!/usr/bin/env python3
"""Export the clean KCF framework vector master and presentation assets.

This is an algorithm diagram. Its model illustration and symbols are not
additional experimental evidence. Source hardware pixels are only cropped.
"""

import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "data/data/paper_framework/draft"
WORK = OUT.parent / "_working"
sys.path.insert(0, str(ROOT / "paper/figures/r1"))
import export_r1 as media


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def caption():
    return r"""Overview of the Koopman Control Family planning framework.
(a) Transitions from a frozen policy and simulator train (b) a state-inclusive
lift $H_\theta$ and command-dependent KCF operator $A_\phi(u)$.
Rollouts include state readout $\mathcal C$, physical projection $\mathcal P$,
and re-lifting. (c) iCEM-MPC scores command sequences against reference and
obstacle costs; (d) selected commands drive the same frozen policy through
joint targets and PD control. The augmented state $x_k$ contains robot and
controller state."""


def build_animation():
    """A presentation build, not a recording of training or controller timing."""
    im = Image.open(OUT / "framework.png").convert("RGB")
    width = 1600
    im = im.resize((width, round(width * im.height / im.width)), Image.LANCZOS)
    sx, sy = im.width / 515, im.height / 250
    panels = {"collection": (0,17,166,113), "learning": (166,17,515,113),
              "transfer": (0,113,515,144), "inputs": (0,155,90,218),
              "planning": (89,142,305,224), "execution": (305,142,515,228),
              "state_feedback": (95,228,400,250)}
    stages = [dict(name="Collect policy-conditioned data", visible=["collection"]),
              dict(name="Learn KCF dynamics", visible=["collection","learning"]),
              dict(name="Use the model inside MPC", visible=["collection","learning","transfer","inputs","planning"]),
              dict(name="Execute through the same frozen policy", visible=["collection","learning","transfer","inputs","planning","execution"]),
              dict(name="Close the augmented-state feedback loop", visible=list(panels)),
              dict(name="Complete framework", visible=list(panels))]
    frames = OUT / "frames/framework"
    frames.mkdir(parents=True, exist_ok=True)
    for old in frames.glob("frame_*.png"):
        old.unlink()
    for i, stage in enumerate(stages):
        mask = Image.new("L", im.size, 0)
        draw = ImageDraw.Draw(mask)
        for key, bounds in panels.items():
            if key not in stage["visible"]:
                draw.rectangle(tuple(round(v * (sx if n % 2 == 0 else sy)) for n, v in enumerate(bounds)), fill=215)
        Image.composite(Image.new("RGB", im.size, "white"), im, mask).save(frames / f"frame_{i:04d}.png")
    media.encode_gif(frames, OUT / "framework.gif", 1)
    write_json(frames / "timing.json", dict(fps=1, interpretation="Illustrative diagram build; not experimental/training/control timing.", frames=stages))


def main():
    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    originals = [Path.home() / "Downloads" / n for n in ("hero(1).svg", "hero.pdf", "hero.png")]
    original_hashes = {str(p): sha(p) for p in originals if p.exists()}
    photo = ROOT / "data/data/paper_r1/_working/full_task_source_frames/kcf_017s.png"
    crop = (965, 605, 1435, 1610)
    Image.open(photo).convert("RGB").crop(crop).save(OUT / "assets/hardware.png")
    subprocess.run([str(Path.home() / "miniconda3/envs/robot_sim/bin/python"), str(HERE / "render_simulation.py")], check=True)
    style = json.loads((ROOT / "paper/figures/style.json").read_text())
    tex = (HERE / "framework.tex").read_text()
    colors = dict(style["framework"]["colors"], kcf=style["colors"]["kcf"])
    for name, value in colors.items():
        pattern = r"(\\definecolor\{" + re.escape(name) + r"\}\{HTML\}\{)[^}]+(\})"
        tex = re.sub(pattern, lambda m: m[1] + value.lstrip('#') + m[2], tex)
    (OUT / "framework.tex").write_text(tex)
    with (WORK / "tex_build.log").open("w") as log:
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "framework.tex"], cwd=OUT, stdout=log, stderr=subprocess.STDOUT, check=True)
    subprocess.run(["pdftoppm", "-singlefile", "-scale-to", "2600", "-png", str(OUT / "framework.pdf"), str(OUT / "framework")], check=True)
    with (WORK / "svg_export.log").open("w") as log:
        # Poppler preserves all TeX mathematical symbols as glyph outlines.
        # Inkscape's internal text importer drops some math font characters.
        subprocess.run(["inkscape", str(OUT / "framework.pdf"), "--pdf-poppler", "--export-type=svg", "--export-plain-svg", f"--export-filename={OUT / 'framework.svg'}"], stdout=log, stderr=subprocess.STDOUT, check=True)
    for suffix in (".aux", ".log"):
        path = OUT / ("framework" + suffix)
        if path.exists():
            shutil.move(path, WORK / path.name)
    build_animation()
    (OUT / "caption.tex").write_text(caption() + "\n")
    (OUT / "include_framework.tex").write_text(r"""% Full-width framework figure; graphicx is required.
\begin{figure*}[!t]
    \centering
    \includegraphics[width=\textwidth]{figures/framework/framework.pdf}
    \setlength{\abovecaptionskip}{2pt}
    \caption{
""" + caption() + r"""
    }
    \label{fig:kcf-framework}
\end{figure*}
""")
    (OUT / "README.txt").write_text(
        "KCF framework diagram draft. Designed for two-column width (about 7.13 x 3.46 inches).\n"
        "Use framework.pdf for LaTeX; framework.png for preview. All PDF fonts are embedded vector Type 1 fonts.\n"
        "framework.svg is a self-contained vector with outlined glyphs for reliable mathematical typography.\n"
        "Edit wording, equations, and layout in framework.tex (TikZ); assets/ contains its two native image inputs.\n"
        "The simulator illustration is a nominal pose of the actual model with its foot collision geometry placed on the floor; it is not a new experiment or rollout.\n"
        "Hardware is an unretouched crop of a human-free R1 source frame. Original robot colors and pixels are retained.\n"
        "Blue emphasizes learned KCF components; frozen policy/PD/robot are neutral. Fonts follow the paper's Times style.\n"
        "x is the augmented robot/controller state. H includes fixed normalization; the calligraphic C readout extracts the physical state and undoes normalization.\n"
        "P is the implemented geometric/kinematic projection. Predictions are re-lifted after projection; the pure matrix product in the original draft is not the complete deployed rollout.\n"
        "q^des denotes the joint target after policy action scaling; PD generates torques. No online policy training or parameter adaptation is implied.\n"
        "Obstacle information enters the planning objective (optional by task), not the learned transition. No hard collision-free guarantee is shown.\n"
        "The matrix cells and latent-vector bars are schematic, not measured weights or evaluation results.\n"
        "framework.gif and frames/ are an illustrative 1 fps diagram build for presentation editing, not physical/control/training time.\n"
        "The original draft files in Downloads were read only and retain their original hashes. No hidden material from the old SVG was copied.\n"
        "Reproduce: python paper/figures/framework/export_framework.py\n"
    )
    fonts = subprocess.run(["pdffonts", str(OUT / "framework.pdf")], check=True, capture_output=True, text=True).stdout
    assert "Type 3" not in fonts
    text = subprocess.run(["pdftotext", str(OUT / "framework.pdf"), "-"], check=True, capture_output=True, text=True).stdout
    for label in ("OFFLINE", "ONLINE", "Koopman Control Family", "Physical projection", "PD", "Obstacles"):
        assert label in text, label
    svg = ET.parse(OUT / "framework.svg").getroot()
    images = svg.findall(".//{http://www.w3.org/2000/svg}image")
    assert len(images) == 2
    assert all(im.get("{http://www.w3.org/1999/xlink}href", "").startswith("data:image/png;base64,") for im in images)
    with Image.open(OUT / "framework.gif") as gif:
        assert gif.n_frames == 6
    for path, expected in original_hashes.items():
        assert sha(Path(path)) == expected
    provenance = dict(status="Reviewable framework draft; notation can be synchronized with the paper during writing.",
        reference_layout="https://arxiv.org/html/2508.11129v1/figures/HeroFigure4.png (layout inspiration only; no third-party image included)",
        original_draft_sha256=original_hashes, source_photo=str(photo), source_photo_sha256=sha(photo), source_crop_xyxy=list(crop),
        simulator_model=str(ROOT / "deploy_robot/models/g1/g1_29dof_mode11_scene.xml"),
        simulator_model_sha256=sha(ROOT / "deploy_robot/models/g1/g1_29dof_mode11_scene.xml"),
        simulator_illustration="Nominal joint configuration, translated vertically to sole collision clearance 0.002m; no dynamics run.",
        code_evidence=["KCF_MPC/models/lifting.py", "KCF_MPC/models/transition.py", "deploy_robot/kcf_mpc/models/projected.py",
                       "deploy_robot/kcf_mpc/mpc/projected_jax.py", "deploy_robot/deploy/hardware/g1/control_29dof_walkjog_unicycle.py", "sim/single/simulation.py"],
        svg_embedded_images=2, svg_fonts_outlined=True, source_equations_editable_in="framework.tex",
        font_check="Embedded Type 1 fonts; no Type 3 fonts", minimum_supporting_font_pt=6.5,
        human_free_assets_visually_reviewed=True, quantitative_or_new_experiment_claims=False)
    write_json(OUT / "metadata/provenance.json", provenance)
    with zipfile.ZipFile(OUT / "framework_bundle.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(OUT.rglob('*')):
            if path.is_file() and path.suffix != '.zip':
                z.write(path, path.relative_to(OUT))
    print(f"Framework exported: {OUT}")


if __name__ == "__main__":
    main()
