"""Figure of the error terms of the recovered section loss at theta = 0.20.

One row per error source, in percent of the intact bar area, for the full
in-plane strain over the cut (filled circle) and for axial strain along the
tie (open diamond); ranges are drawn as segments. Random, systematic and
model-form terms are grouped and colored.

Writes figures/error_terms.pdf.

Run:  python scripts/make_error_terms_figure.py
"""
from __future__ import annotations

import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as F
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FIG = HERE.parent / "figures"
F.apply()

# (label, group, full field, axial strain); a tuple is a range
ROWS = [
    ("Strain noise, 5 %", "random", 2.3, 0.09),
    ("Strain noise, with baseline", "random", 3.2, 0.13),
    ("Steel constant, $\\pm$5 %", "systematic", 4.2, 4.2),
    ("Reaction arm, $\\pm$20 mm", "systematic", 5.1, 5.1),
    ("Tension outside the band", "systematic", (7.2, 8.4), (7.2, 8.4)),
    ("Compression centroid", "systematic", None, (1.4, 4.3)),
    ("Applied load, $\\pm$10 %", "systematic", (6.8, 9.7), (7.5, 12.0)),
    ("Crack position", "systematic", 1.6, 1.6),
    ("Constitutive model", "form", (34.4, 35.0), (34.4, 35.0)),
    ("Constitutive model, with baseline", "form", (5.2, 6.0), (5.2, 6.0)),
]
COL = {"random": F.SKY, "systematic": F.VERM, "form": F.BLACK}
HEAD = {"random": "Random", "systematic": "Systematic",
        "form": "Model form"}


def draw(ax, y, v, col, filled, dy, label=True, ylab=None):
    """One deployment's value (marker) or range (segment) on row y."""
    if v is None:
        return
    mk = "o" if filled else "D"
    kw = dict(color=col, ms=6.4 if filled else 5.8, zorder=6,
              mfc=col if filled else "white", mec=col,
              mew=1.0 if filled else 1.4, ls="none")
    if isinstance(v, tuple):
        ax.plot([v[0], v[1]], [y + dy, y + dy], color=col, lw=1.8,
                solid_capstyle="butt", zorder=4)
        ax.plot([v[0], v[1]], [y + dy, y + dy], marker=mk, **kw)
        txt, xt = f"{v[0]:g} to {v[1]:g}", v[1]
    else:
        ax.plot([v], [y + dy], marker=mk, **kw)
        txt, xt = f"{v:g}", v
    if label == "left" and isinstance(v, tuple):
        ax.text(v[0] - 0.85, y + dy, txt, fontsize=F.FS_SMALL, color=col,
                ha="right", va="center", zorder=6)
    elif label:
        ax.text(xt + 0.85, y + dy if ylab is None else ylab, txt,
                fontsize=F.FS_SMALL, color=col, ha="left", va="center",
                zorder=6)


def main() -> None:
    fig = plt.figure(figsize=(F.FIG_W, 4.1))
    ax = fig.add_axes([0.245, 0.13, 0.750, 0.80])
    ys, labels, groups = [], [], []
    y = 0.0
    last = None
    for lab, grp, full, axial in ROWS:
        if grp != last:
            if last is not None:
                y -= 0.55
            ax.text(-0.02, y + 0.42, HEAD[grp], transform=ax.get_yaxis_transform(),
                    fontsize=F.FS_ANNOT, fontweight="bold", color=COL[grp],
                    ha="right", va="bottom")
            last = grp
        same = full == axial
        left = (not same and isinstance(full, tuple)
                and isinstance(axial, tuple) and axial[1] > full[1])
        draw(ax, y, full, COL[grp], True, +0.19,
             label="left" if left else True, ylab=y if same else None)
        draw(ax, y, axial, COL[grp], False, -0.19, label=not same)
        ys.append(y); labels.append(lab); groups.append(grp)
        y -= 1.0
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=F.FS_TICK)
    for t, g in zip(ax.get_yticklabels(), groups):
        t.set_color("0.15")
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.9, 41.5)
    ax.set_ylim(y + 0.35, 1.05)
    ax.set_xlabel("error  (% of section)")
    F.clean(ax)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    h = [Line2D([], [], ls="none", marker="o", ms=6.4, color=F.INK,
                mfc=F.INK, mec=F.INK, label="full field"),
         Line2D([], [], ls="none", marker="D", ms=5.8, mfc="white",
                mew=1.4, color=F.INK, mec=F.INK, label="axial strain")]
    ax.legend(handles=h, fontsize=F.FS_SMALL, loc="upper right")
    F.save(fig, FIG / "error_terms.pdf")
    plt.close(fig)
    print("  wrote error_terms.pdf:", len(ROWS), "rows")


if __name__ == "__main__":
    main()
