"""Probability-of-detection figure.

Panel a: probability that a deteriorated tie is flagged at a 5 % false-alarm
rate on the sound tie, under three noise models; panel b: the sound-tie
distributions of recovered theta with the detection thresholds; panel c: the
share of samples with a solution.

Reads figures/pod.json (from scripts/detection_three_models.py).
Writes figures/pod.pdf.

Run:  python scripts/make_pod_figure.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "oracle"))

import figstyle as F
import matplotlib.pyplot as plt

FIELDS = HERE.parent / "oracle" / "fields_theta.npz"
FIG = HERE.parent / "figures"
POD = FIG / "pod.json"
MODELS = ("independent", "gauge length", "isotropic")
STYLE = {"independent": (F.C[0], "--", "s"),
         "gauge length": (F.C[4], "-", "o"),
         "isotropic": (F.KEY, "-.", "^")}
OPEN = {"independent": True, "gauge length": False, "isotropic": True}


def _mk(m, ms=5.6):
    col, ls, mk = STYLE[m]
    return dict(color=col, ls=ls, marker=mk, ms=ms, mec=col, mew=1.2,
                mfc="white" if OPEN[m] else col,
                lw=2.0 if not OPEN[m] else 1.5)
NAME = {"independent": "independent (bound)",
        "gauge length": "gauge length, 260 mm",
        "isotropic": "correlated 150 mm (bound)"}
DELTA, N_REAL, NOISE, PFA = "3.5", 200, 0.05, 0.05
F.apply()


def sound_distributions(pod):
    """Sound-tie recovered theta for each noise model, from pod.json."""
    return {m: np.array(pod[m]["sound"]) for m in MODELS}


def main() -> None:
    pod = json.load(open(POD))
    sound = sound_distributions(pod)
    thr = {m: float(pod[m]["threshold"]) for m in MODELS}

    fig = plt.figure(figsize=(F.FIG_W, 3.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.25, 1.0], wspace=0.42,
                          left=0.075, right=0.985, top=0.985, bottom=0.275)

    a = fig.add_subplot(gs[0, 0])
    th_pct = {m: 100.0 * np.array([float(t) for t in pod[m]["pod"]])
              for m in MODELS}
    pd_ = {m: np.array(list(pod[m]["pod"].values())) for m in MODELS}
    a.axhline(0.90, color=F.INK, lw=0.9, ls=":", zorder=2)
    a.text(44.0, 0.875, "target POD 0.90", fontsize=F.FS_ANNOT, color=F.INK,
           va="top", ha="right")
    for m in MODELS:
        a.plot(th_pct[m], pd_[m], zorder=5 if not OPEN[m] else 4,
               label=f"{NAME[m]}, threshold {100*thr[m]:.1f} %", **_mk(m))
    offs = {"independent": (-1.4, 0.0), "gauge length": (-1.4, 0.0),
            "isotropic": (-1.4, 0.0)}
    for m in MODELS:
        col = STYLE[m][0]
        p10 = float(np.interp(10.0, th_pct[m], pd_[m]))
        lab = f"{np.floor(100.0 * p10 + 0.5 + 1e-9) / 100.0:.2f}"
        a.text(10.0 + offs[m][0], p10 + offs[m][1], lab,
               fontsize=F.FS_ANNOT, color=col, ha="right", va="center",
               zorder=7)
    a.set_xlabel("imposed section loss  (%)")
    a.set_ylabel("detection probability")
    a.set_xlim(2, 45)
    a.set_ylim(0.0, 1.05)
    a.set_xticks([10, 20, 30, 40])
    F.clean(a, grid=True)
    handles, labels = a.get_legend_handles_labels()
    F.fig_legend_below(fig, handles, ncol=3, handlelength=2.2,
                       columnspacing=1.4)

    b = fig.add_subplot(gs[0, 1])
    hi = max(float(sound[m].max()) for m in MODELS)
    bins = np.linspace(0.0, max(hi, 1.25 * thr["isotropic"]), 31)
    order = ("independent", "gauge length", "isotropic")
    for row, m in enumerate(order):
        col = STYLE[m][0]
        x = sound[m]
        nz = x[x > 1e-9]
        dens, edges = np.histogram(nz, bins=bins, density=True)
        top = 0.62 * dens / max(dens.max(), 1e-12)
        yb = len(order) - 1 - row
        b.stairs(yb + top, edges, baseline=yb, fill=True, color=col,
                 alpha=0.22, lw=0, zorder=2)
        b.stairs(yb + top, edges, baseline=yb, color=col, lw=1.3, zorder=3)
        b.axhline(yb, color=F.INK, lw=0.6, zorder=2)
        b.text(0.0, yb + 0.69, f"infeasible samples: {100*(1 - nz.size/x.size):.1f} %",
               fontsize=F.FS_ANNOT, color=F.INK, ha="left", va="bottom",
               zorder=6)
        b.plot([thr[m], thr[m]], [yb, yb + 0.64], color=col, lw=2.0,
               ls=STYLE[m][1], zorder=5)
        b.text(bins[-1], yb + 0.45, f"detection threshold {100*thr[m]:.1f} %",
               fontsize=F.FS_ANNOT, color=col, ha="right", va="center",
               zorder=6, bbox=dict(fc="white", ec="none", pad=0.8))
    b.set_yticks([len(order) - 1 - r + 0.35 for r in range(len(order))])
    b.set_yticklabels(["independent", "gauge length\n260 mm",
                       "correlated\n150 mm"], fontsize=F.FS_ANNOT)
    b.set_ylim(-0.08, len(order) + 0.02)
    b.set_xlabel(r"recovered $\hat\theta$, sound tie")
    F.no_grid(b)

    c = fig.add_subplot(gs[0, 2])
    for m in MODELS:
        col, ls, mk = STYLE[m]
        rooted = pod[m]["rooted"]
        xs = 100.0 * np.array([float(t) for t in rooted])
        ys = np.array(list(rooted.values()))
        c.plot(xs, ys, zorder=5 if not OPEN[m] else 4, **_mk(m))
    c.set_xlabel("imposed section loss  (%)")
    c.set_ylabel("feasible fraction of samples")
    c.set_xlim(-3, 43)
    c.set_ylim(0.0, 1.05)
    c.set_xticks([0, 10, 20, 30, 40])
    F.clean(c, grid=True)

    F.panel(a, "a"); F.panel(b, "b", where="upper right"); F.panel(c, "c")
    F.save(fig, FIG / "pod.pdf")
    plt.close(fig)
    print("  thresholds, points of section: "
          + ", ".join(f"{m} {100*thr[m]:.1f}" for m in MODELS))


if __name__ == "__main__":
    main()
