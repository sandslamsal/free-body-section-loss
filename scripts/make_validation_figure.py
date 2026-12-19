"""Figure comparing the method with published tests.

Panel (a) plots recovered against known section loss for the tension
prisms, the wall piers and the corroded beams; panel (b) plots predicted
against measured capacity ratio for the milled dapped end, the piers and
the beams; panel (c) plots the elasticity of capacity to the reinforcement
ratio against the imposed pier deformation. The values are constants taken
from the sources and from the scripts in validation/.

Writes figures/validation.pdf.

Run:  python scripts/make_validation_figure.py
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

PRISM = np.array([
    (0.0, 4.97), (0.0, -6.53), (0.0, 0.06), (0.0, 1.51),
    (0.9, -2.74), (0.6, 3.41), (0.5, 0.61), (6.1, 11.78),
    (7.1, 19.60), (3.4, 14.57), (12.3, 23.17), (13.0, 33.56),
])
FLOOR_BATCH = 4.8
PIERS = (33.3, 25.9)
PIER_CAP = (0.839, 0.805)
DAVIS_STRAIN = {"BS-01": (1.2, -25.2, -15.0), "BS-05": (4.0, -29.4, -15.7)}
DAVIS_CAP = {"BS-01": (136.1, 155.2, 156.9), "BL-01": (94.0, 149.6, 151.5),
             "BS-05": (108.2, 151.2, 156.9), "BL-05": (94.7, 146.3, 151.5)}
REF, MEASURED, FB_LO, FB_HI, STM = 402.3, 261.9, 248.5, 269.8, 187.0
DEF = np.array([10.5, 15.75, 21.0, 31.5, 42.0])
ELAS = np.array([0.111, 0.285, 0.434, 0.435, 0.312])
PEAK = 31.5

C_PRI, C_DAP, C_PIER, C_BEAM = F.C[0], F.KEY, F.C[2], F.C[4]
MS = 6.2


def _f(c, m, ms=MS):
    return dict(ls="none", marker=m, ms=ms, mfc=c, mec=c, mew=1.0)


def _o(c, m, ms=MS):
    return dict(ls="none", marker=m, ms=ms, mfc="white", mec=c, mew=1.3)


def _parity(ax, lo, hi, band):
    """1:1 line, a tolerance band of +-band and equal limits lo to hi."""
    d = np.array([lo, hi])
    if band is not None:
        ax.fill_between(d, d - band, d + band, color=F.GREY, alpha=0.18,
                        lw=0, zorder=1)
    ax.plot(d, d, color=F.INK, lw=1.0, zorder=2)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")


def panel_a(ax):
    """Section loss, recovered against known, in percent."""
    lo, hi = -32.0, 40.0
    _parity(ax, lo, hi, 5.0)
    ctrl = PRISM[:, 0] == 0.0
    ax.plot(PRISM[~ctrl, 0], PRISM[~ctrl, 1], zorder=5, **_f(C_PRI, "o"))
    ax.plot(PRISM[ctrl, 0], PRISM[ctrl, 1], zorder=5, **_o(C_PRI, "o"))
    ax.text(-29.0, 25.0, "slope 2.31", fontsize=F.FS_ANNOT,
            color=C_PRI, ha="left", va="top")
    ax.plot([PIERS[0]], [PIERS[1]], zorder=6, **_f(C_PIER, "^", MS + 1.2))
    for name, (xk, lo_, hi_) in DAVIS_STRAIN.items():
        ax.plot([xk, xk], [lo_, hi_], color=C_BEAM, lw=1.6,
                solid_capstyle="butt", zorder=4)
        for yv in (lo_, hi_):
            ax.plot([xk - 1.2, xk + 1.2], [yv, yv], color=C_BEAM, lw=1.2,
                    zorder=4)
        ax.plot([xk], [0.5 * (lo_ + hi_)], zorder=5, **_f(C_BEAM, "D",
                                                           MS - 0.8))
    ax.set_xticks([-30, 0, 30])
    ax.set_yticks([-30, 0, 30])
    ax.set_xlabel("known  (%)")
    ax.set_ylabel("recovered  (%)")
    F.clean(ax)


def panel_b(ax):
    """Capacity ratio, predicted against measured."""
    lo, hi = 0.42, 1.04
    _parity(ax, lo, hi, 0.05)
    xm = MEASURED / REF
    ax.plot([xm, xm], [FB_LO / REF, FB_HI / REF], color=C_DAP, lw=1.6,
            zorder=4)
    for yv in (FB_LO / REF, FB_HI / REF):
        ax.plot([xm - 0.012, xm + 0.012], [yv, yv], color=C_DAP, lw=1.2,
                zorder=4)
    ax.plot([xm], [FB_LO / REF], zorder=5, **_f(C_DAP, "s"))
    ax.plot([xm], [STM / REF], zorder=5, **_o(C_DAP, "s"))
    ax.text(xm + 0.03, STM / REF, "source strut and\ntie model",
            fontsize=F.FS_ANNOT, color=C_DAP, ha="left", va="center")
    ax.plot([PIER_CAP[0]], [PIER_CAP[1]], zorder=6,
            **_f(C_PIER, "^", MS + 1.2))
    for name, (pm, pp, pc) in DAVIS_CAP.items():
        ax.plot([pm / pc], [pp / pc], zorder=5, **_f(C_BEAM, "D", MS - 0.8))
    ax.set_xticks([0.5, 0.75, 1.0])
    ax.set_yticks([0.5, 0.75, 1.0])
    ax.set_xlabel("measured")
    ax.set_ylabel("predicted")
    F.clean(ax)


def panel_c(ax):
    """Elasticity of capacity to the reinforcement ratio against the imposed
    pier deformation."""
    ax.plot(DEF, ELAS, color=C_PIER, lw=1.6, zorder=4)
    ax.plot(DEF, ELAS, zorder=5, **_f(C_PIER, "^", MS + 0.6))
    ax.plot([PEAK], [ELAS[DEF == PEAK][0]], ls="none", marker="o", ms=12.0,
            mfc="none", mec=F.INK, mew=1.0, zorder=6)
    ax.text(PEAK, ELAS[3] + 0.05, "peak load", fontsize=F.FS_ANNOT,
            color=F.INK, ha="center", va="bottom")
    ax.text(DEF[0] + 1.4, ELAS[0], "first yield",
            fontsize=F.FS_ANNOT, color=F.INK, ha="left", va="center")
    ax.set_xlim(6.0, 46.0)
    ax.set_ylim(0.0, 0.62)
    ax.set_xticks([10, 20, 30, 40])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax.set_xlabel("imposed deformation  (mm)")
    ax.set_ylabel("elasticity")
    ax.set_box_aspect(1.0)
    F.clean(ax, grid=True)


def main() -> None:
    fig = plt.figure(figsize=(F.FIG_W, 3.10))
    gs = fig.add_gridspec(1, 3, wspace=0.32, left=0.060, right=0.985,
                          top=0.985, bottom=0.320)
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1])
    c = fig.add_subplot(gs[0, 2])
    panel_a(a)
    panel_b(b)
    panel_c(c)

    handles = [
        Line2D([], [], label="tension prisms, pitted", **_f(C_PRI, "o")),
        Line2D([], [], label="dapped end, milled", **_f(C_DAP, "s")),
        Line2D([], [], label="wall piers", **_f(C_PIER, "^", MS + 1.0)),
        Line2D([], [], label="beams, bond degraded",
               **_f(C_BEAM, "D", MS - 0.8)),
        Line2D([], [], color=F.INK, lw=1.0, label="equality"),
        Line2D([], [], color=F.GREY, alpha=0.35, lw=6.0,
               label="tolerance band"),
    ]
    F.fig_legend_below(fig, handles, ncol=3, handletextpad=0.5,
                       columnspacing=1.6)

    F.panel(a, "a"); F.panel(b, "b"); F.panel(c, "c")
    F.save(fig, FIG / "validation.pdf")
    plt.close(fig)
    print(f"  dapped end ratio measured {MEASURED/REF:.3f}, free body "
          f"{FB_LO/REF:.3f} to {FB_HI/REF:.3f}, strut and tie {STM/REF:.3f}")


if __name__ == "__main__":
    main()
