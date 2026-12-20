"""Figure of the error terms of the recovered section loss at theta = 0.20.

One row per error source, in percent of the intact bar area, for the full
in-plane strain over the cut (dark bar) and for axial strain along the tie
(light bar). A range is drawn as a bar to its middle with a whisker over it.
Random, systematic and model-form terms are grouped and colored.

Writes figures/error_terms.pdf.

Run:  python scripts/make_error_terms_figure.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as F
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FIG = HERE.parent / "figures"
F.apply()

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
COL = {"random": F.C[0], "systematic": F.KEY, "form": F.INK}
HEAD = {"random": "Random", "systematic": "Systematic",
        "form": "Model form"}
BAR_H = 0.34


def tint(hex_color, f):
    """The color mixed with white, f = 0 white, f = 1 the color itself."""
    from matplotlib.colors import to_rgb
    r = np.array(to_rgb(hex_color))
    return tuple(1.0 - f * (1.0 - r))


def bar(ax, y, v, col, dark, label=True, ylab=None):
    """One deployment on row y: a bar to the value, or to the middle of a
    range with a whisker over the range; the value is printed at the end."""
    if v is None:
        return None
    fc = col if dark else tint(col, 0.35)
    lo, hi = (v, v) if not isinstance(v, tuple) else v
    mid = 0.5 * (lo + hi)
    ax.barh(y, mid, height=BAR_H, color=fc, ec=col, lw=0.6, zorder=3)
    if hi > lo:
        ax.errorbar(mid, y, xerr=[[mid - lo], [hi - mid]], fmt="none",
                    ecolor=F.INK, elinewidth=0.9, capsize=2.2, capthick=0.9,
                    zorder=4)
    if label:
        txt = f"{lo:g} to {hi:g}" if hi > lo else f"{lo:g}"
        ax.text(hi + 0.6, y if ylab is None else ylab, txt,
                fontsize=F.FS_SMALL, color=F.INK, ha="left", va="center",
                zorder=5)
    return hi


def main() -> None:
    fig = plt.figure(figsize=(F.FIG_W, 4.3))
    ax = fig.add_axes([0.245, 0.17, 0.735, 0.80])
    ys, labels, heads = [], [], []
    y = 0.0
    last = None
    for lab, grp, full, axial in ROWS:
        if grp != last:
            if last is not None:
                ax.axhline(y + 0.62, color=F.GRID, lw=0.8, zorder=2)
                y -= 0.45
            heads.append((y + 0.55, grp))
            last = grp
        same = full == axial
        bar(ax, y + 0.19, full, COL[grp], True, ylab=y if same else None)
        bar(ax, y - 0.19, axial, COL[grp], False, label=not same)
        ys.append(y); labels.append(lab)
        y -= 1.0
    for yh, grp in heads:
        ax.text(-0.012, yh, HEAD[grp], transform=ax.get_yaxis_transform(),
                fontsize=F.FS_ANNOT, fontweight="bold", color=COL[grp],
                ha="right", va="center")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=F.FS_TICK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.0, 40.0)
    ax.set_ylim(y + 0.45, 0.95)
    ax.set_xlabel("error  (% of section)")
    F.clean(ax)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    from matplotlib.patches import Patch
    h = [Patch(fc=F.INK, ec=F.INK, lw=0.6, label="full-field measurement"),
         Patch(fc=tint(F.INK, 0.35), ec=F.INK, lw=0.6,
               label="axial-strain measurement"),
         Line2D([], [], color=F.INK, lw=0.9, marker="|", ms=6,
                label="range over the imposed states")]
    F.fig_legend_below(fig, h, ncol=3, axes=[ax])
    F.save(fig, FIG / "error_terms.pdf")
    plt.close(fig)
    print("  wrote error_terms.pdf:", len(ROWS), "rows")


if __name__ == "__main__":
    main()
