"""Shared RSS figure style. Import this for every subsequent paper figure."""

import json
from pathlib import Path

from matplotlib.lines import Line2D

STYLE = json.loads(Path(__file__).with_name("style.json").read_text())
COLORS = STYLE["colors"]
REFERENCE = STYLE["reference"]


def apply_style(plt):
    """Times in LaTeX PDFs and matching Nimbus Roman in raster animations."""
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [STYLE["fonts"]["raster_family"]],
        "font.size": STYLE["fonts"]["body_pt"],
        "mathtext.fontset": "cm",
        "axes.labelsize": STYLE["fonts"]["body_pt"],
        "xtick.labelsize": STYLE["fonts"]["tick_pt"],
        "ytick.labelsize": STYLE["fonts"]["tick_pt"],
        "text.color": COLORS["text"], "axes.labelcolor": COLORS["text"],
        "xtick.color": COLORS["text"], "ytick.color": COLORS["text"],
        "axes.edgecolor": COLORS["text"], "axes.linewidth": .5,
        "xtick.major.width": .5, "ytick.major.width": .5,
        "xtick.major.size": 2, "ytick.major.size": 2,
        "axes.spines.top": STYLE["axes"]["top_spine"],
        "axes.spines.right": STYLE["axes"]["right_spine"],
        "axes.grid": False, "lines.dash_capstyle": "round",
        "legend.fontsize": STYLE["legend"]["fontsize_pt"],
        "legend.frameon": STYLE["legend"]["frameon"],
        "legend.handlelength": STYLE["legend"]["handlelength"],
        "legend.columnspacing": STYLE["legend"]["columnspacing"],
        "legend.borderpad": STYLE["legend"]["borderpad"],
        "legend.labelspacing": STYLE["legend"]["labelspacing"],
        "legend.borderaxespad": STYLE["legend"]["borderaxespad"],
        "legend.edgecolor": STYLE["legend"]["edgecolor"],
        "legend.framealpha": 1., "legend.fancybox": False,
        "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
        "pgf.preamble": r"\usepackage{times}",
        "savefig.facecolor": COLORS["background"],
    })


def reference_kwargs():
    return dict(color=COLORS["reference"], ls=REFERENCE["linestyle"],
                lw=REFERENCE["linewidth_pt"],
                dash_capstyle=REFERENCE["dash_capstyle"])


def legend_handles(include_reference=True):
    handles = [Line2D([0], [0], color=COLORS[key], lw=1.) for key in ("kcf", "si")]
    labels = ["KCF", "SI"]
    if include_reference:
        handles.append(Line2D([0], [0], **reference_kwargs()))
        labels.append("Reference")
    return handles, labels
