"""Figure of the instrumented wall: gauge layout, measured strain and response.

Panels show the gauge positions relative to the tie band, the measured
horizontal strain, the strain profile at the cut x = 240 mm, and the tension
resultants of the tie band and of the grid reinforcement at the cut against
section loss theta.

Reads data/wall_strain_gauges.csv, built from the public wall dataset by
scripts/wall_strain.py.
Writes figures/wall.pdf.

Run:  python scripts/make_wall_figure.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "oracle"))
import figstyle as F
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from csfm_constitutive import CsfmMaterial, membrane

DATA = HERE.parent / "data" / "wall_strain_gauges.csv"
FIG = HERE.parent / "figures"
L, H, T_THK = 800.0, 500.0, 100.0
BAND = 50.0
AS_TIE = 2.0 * np.pi * 6.0 ** 2
RHO_TIE = AS_TIE / (BAND * T_THK)
RHO_GRID = 2.0 * np.pi * 3.0 ** 2 / (100.0 * T_THK)
MAT = CsfmMaterial(fc=32.0, fy=500.0)
X_CUT, STRIP = 240.0, 40.0
F.apply()


def sigma_x(y, ex, ey, gxy, rho_x):
    t = lambda v: torch.tensor(np.asarray(v, float)).unsqueeze(-1)
    st = membrane(t(ex), t(ey), t(gxy), t(rho_x),
                  torch.full_like(t(ex), RHO_GRID), MAT, soften=True)
    return st["sigma_x"].squeeze().numpy()


def main() -> None:
    a = np.loadtxt(DATA, delimiter=",", skiprows=1)
    x, y, ex, ey, gxy = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4]

    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    HATCH = dict(fc="white", ec=F.GREY, hatch="////", lw=0.0)
    W = F.FIG_W
    PW, PH = 2.70, 1.70
    LM, GX = 0.55, 0.75
    YB, GY = 1.00, 1.05
    YT = YB + PH + GY
    HF = YT + PH + 0.12
    fig = plt.figure(figsize=(W, HF))

    def at(l_, b_, w_, h_):
        return fig.add_axes([l_ / W, b_ / HF, w_ / W, h_ / HF])

    XR = LM + PW + GX
    ax = at(LM, YT, PW, PH)
    b = at(XR, YT, PW, PH)
    c = at(LM, YB, PW, PH)
    d = at(XR, YB, PW, PH)
    cax = at(XR + 0.35, YT - 0.60, PW - 0.70, 0.085)
    yr = (-45.0, H + 80.0)
    xr_half = 0.5 * (yr[1] - yr[0]) * PW / PH
    XA = (L / 2 - xr_half, L / 2 + xr_half)
    YA = yr
    XB, YB_ = XA, YA

    ax.add_patch(plt.Rectangle((0, 0), L, H, fc="white", ec=F.INK, lw=1.0,
                               zorder=1))
    ax.add_patch(plt.Rectangle((0, 0), L, BAND, zorder=2, **HATCH))
    for gy in np.arange(BAND + 71, H, 100.0):
        ax.plot([12, L - 12], [gy, gy], color=F.INK, lw=0.45, zorder=3)
    for gx in np.arange(70, L, 100.0):
        ax.plot([gx, gx], [12, H - 12], color=F.INK, lw=0.45, zorder=3)
    for by in (21.0, 33.0):
        ax.plot([10, L - 10], [by, by], color=F.INK, lw=1.6, zorder=4)
    ax.scatter(x, y, s=1.6, color=F.INK, lw=0, zorder=5)
    for xs in (62.5, 737.5):
        ax.add_patch(plt.Rectangle((xs - 25, -34), 50, 34, fc="0.35",
                                   ec="none", zorder=6))
    ax.add_patch(plt.Rectangle((370, H), 60, 30, fc="0.35", ec="none",
                               zorder=6))
    ax.plot([X_CUT, X_CUT], [-30, H + 45], color=F.INK, lw=1.0, ls="--",
            zorder=7)
    ax.set_xlim(*XA)
    ax.set_ylim(*YA)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([0, 200, 400, 600, 800])
    ax.set_yticks([0, 250, 500])
    ax.set_xlabel("$x$  (mm)", labelpad=1)
    ax.set_ylabel("$y$  (mm)")
    F.no_grid(ax)

    tri = mtri.Triangulation(x, y)
    e3 = ex * 1e3
    lim = 0.10
    cf = b.tricontourf(tri, e3, levels=np.linspace(-lim, lim, 41),
                       cmap="RdBu_r", norm=Normalize(-lim, lim), zorder=2)
    b.add_patch(plt.Rectangle((0, 0), L, BAND, zorder=4, **HATCH))
    b.add_patch(plt.Rectangle((0, 0), L, H, fill=False, ec=F.INK, lw=1.0,
                              zorder=6))
    b.axvline(X_CUT, color=F.INK, lw=1.0, ls="--", zorder=5)
    b.set_xlim(*XB)
    b.set_ylim(*YB_)
    b.set_aspect("equal", adjustable="box")
    b.set_xticks([0, 200, 400, 600, 800])
    b.set_yticks([0, 250, 500])
    b.set_xlabel("$x$  (mm)", labelpad=1)
    b.set_ylabel("$y$  (mm)")
    F.clean(b, grid=False)
    F.no_grid(b)

    cb = fig.colorbar(cf, cax=cax, orientation="horizontal",
                      ticks=[-0.10, -0.05, 0.0, 0.05, 0.10])
    cb.ax.tick_params(labelsize=F.FS_ANNOT, direction="in", length=2.5)
    cb.outline.set_linewidth(0.6)
    cb.solids.set_rasterized(False)
    cb.set_label("$\\varepsilon_x$  (millistrain)", fontsize=F.FS_LABEL,
                 labelpad=2)

    sel = np.abs(x - X_CUT) < STRIP
    o = np.argsort(y[sel])
    ys, exs = y[sel][o], ex[sel][o] * 1e3
    yu = np.unique(ys)
    em = np.array([exs[ys == v].mean() for v in yu])
    c.axhspan(0, BAND, zorder=1, **HATCH)
    c.axvline(0, color=F.INK, lw=0.8, zorder=2)
    c.axhline(y.min(), color=F.INK, lw=0.9, ls=":", zorder=3)
    c.plot(exs, ys, **F.mk(F.C[0], "o", ls="none", open_=True, ms=3.6),
           zorder=4)
    c.plot(em, yu, color=F.KEY, lw=1.4, zorder=5)
    xa = exs.min() * 0.78
    c.annotate("", xy=(xa, BAND), xytext=(xa, y.min()),
               arrowprops=dict(arrowstyle="|-|", lw=0.9, color=F.INK,
                               mutation_scale=3.0, shrinkA=0, shrinkB=0),
               zorder=6)
    c.text(xa + 0.003, 0.5 * (BAND + y.min()), f"{y.min()-BAND:.0f} mm",
           fontsize=F.FS_ANNOT, color=F.INK, ha="left", va="center",
           zorder=7, bbox=dict(fc="white", ec="none", pad=1.0))
    c.text(exs.min() * 0.96, H * 0.95, "compression", fontsize=F.FS_ANNOT,
           color=F.INK, ha="left", va="top")
    c.text(exs.max() * 0.96, H * 0.42, "tension", fontsize=F.FS_ANNOT,
           color=F.INK, ha="right", va="center")
    c.set_xlabel("measured $\\varepsilon_x$  (millistrain)")
    c.set_ylabel("$y$  (mm)")
    c.set_ylim(0, H)
    c.set_xticks([-0.04, -0.02, 0.0, 0.02, 0.04, 0.06])
    F.clean(c, grid=True)

    eys, gss = ey[sel][o], gxy[sel][o]
    edg = np.concatenate(([0.0], 0.5 * (ys[1:] + ys[:-1]), [H]))
    dA = np.diff(edg) * T_THK
    grid = np.linspace(0.0, 0.70, 71)
    tie, gr = [], []
    for q in grid:
        rho = np.where(ys < BAND, RHO_TIE * (1.0 - q), RHO_GRID)
        tie.append(abs(float((sigma_x(ys, exs * 1e-3, eys, gss, rho) * dA).sum())))
        gr.append(abs(float((sigma_x(ys, exs * 1e-3, eys, gss,
                                     np.full(ys.size,
                                             RHO_GRID * (1 - q))) * dA).sum())))
    tie, gr = np.array(tie), np.array(gr)
    bench = 1.0 - 1.081 * grid / 0.70
    d_tie = 100 * abs(tie[-1] / tie[0] - 1)
    d_gr = 100 * (gr.max() - gr.min()) / gr.mean()
    d.plot(grid, bench, **F.mk(F.INK, "s", ls="--", open_=True, ms=4.6,
                               lw=1.3, markevery=10),
           label="deep beam, tie band", zorder=3)
    d.plot(grid, tie / tie[0], **F.mk(F.KEY, "o", ms=4.8, lw=1.8,
                                      markevery=(0, 10)),
           label=f"wall, tie band ({d_tie:.2f} % change)", zorder=5)
    d.plot(grid, gr / gr[0], **F.mk(F.C[0], "^", ls="-.", open_=True,
                                    ms=5.0, lw=1.3, markevery=(5, 10)),
           label=f"wall, grid ({d_gr:.2f} % change)", zorder=6)
    leg = d.legend(loc="lower left", fontsize=F.FS_LEGEND, frameon=True,
                   handlelength=2.0, borderpad=0.35, labelspacing=0.3)
    leg.get_frame().set_linewidth(0.6)
    d.set_xlabel(r"section loss  $\theta$")
    d.set_ylabel("normalized resultant")
    d.set_ylim(-0.06, 1.15)
    F.clean(d, grid=True)

    hd = [Line2D([], [], ls="none", marker="o", ms=2.6, mfc=F.INK,
                 mec=F.INK, label=f"gauge ({x.size})"),
          Line2D([], [], color=F.INK, lw=1.6, label="tie, 2 bars of 12 mm"),
          Line2D([], [], color=F.INK, lw=0.45, label="grid, 6 mm at 100 mm"),
          Patch(fc="white", ec=F.GREY, hatch="////", lw=0.0,
                label="tie band, no gauges"),
          Line2D([], [], color=F.INK, lw=1.0, ls="--", label="cut"),
          Line2D([], [], ls="none", marker="o", ms=3.6, mfc="white",
                 mec=F.C[0], mew=1.1, label="gauge on the cut"),
          Line2D([], [], color=F.KEY, lw=1.4, label="mean per height")]
    hd = [hd[i] for i in (0, 4, 1, 5, 2, 6, 3)]
    F.fig_legend_below(fig, hd, ncol=4, axes=[c, d])

    F.panel(ax, "a"); F.panel(b, "b")
    F.panel(c, "c", where="upper right"); F.panel(d, "d")
    F.save(fig, FIG / "wall.pdf")
    plt.close(fig)
    print(f"  tie varies {100*(tie.max()-tie.min())/tie.mean():.3f} %, "
          f"grid {d_gr:.2f} %")


if __name__ == "__main__":
    main()
