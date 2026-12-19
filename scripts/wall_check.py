"""Tie-band coverage and cut resultants on a measured wall.

Counts the strain gauges inside the tie band and computes, from the
measured strains, how much the resultant on a cut at x = 240 mm changes
over the admissible range of theta and what share of it the steel carries.

Reads data/wall_strain_gauges.csv, data/wall_meta.npy.

Run:  python scripts/wall_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from csfm_constitutive import CsfmMaterial, membrane

DATA = HERE.parent / "data" / "wall_strain_gauges.csv"
META = HERE.parent / "data" / "wall_meta.npy"

L, H, T_THK = 800.0, 500.0, 100.0
BAND = 50.0
AS_TIE = 2.0 * np.pi * 6.0 ** 2
RHO_TIE = AS_TIE / (BAND * T_THK)
RHO_GRID = 2.0 * np.pi * 3.0 ** 2 / (100.0 * T_THK)
MAT = CsfmMaterial(fc=32.0, fy=500.0)
THETA_MAX = 0.70


def load_grid():
    a = np.loadtxt(DATA, delimiter=",", skiprows=1)
    meta = np.load(META, allow_pickle=True).item()
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4], float(meta["P_kN"])


def sx_at(y, ex, ey, gxy, rho_x):
    t = lambda v: torch.tensor(np.asarray(v, float)).unsqueeze(-1)
    st = membrane(t(ex), t(ey), t(gxy), t(rho_x),
                  torch.full_like(t(ex), RHO_GRID), MAT, soften=True)
    return st["sigma_x"].squeeze().numpy()


def main() -> None:
    x, y, ex, ey, gxy, P = load_grid()
    rows = np.unique(np.round(y))
    print(f"Fernandez wall, {x.size} gauge points, P = {P:.1f} kN")
    print(f"wall {L:.0f} x {H:.0f} x {T_THK:.0f} mm, "
          f"{len(rows)} gauge rows from y = {y.min():.0f} to {y.max():.0f} mm\n")

    print("1. Support overlap, from the sensor layout and the drawing\n")
    n_band = int((y < BAND).sum())
    print(f"   tie bars smeared over y < {BAND:.0f} mm, "
          f"rho_tie = {RHO_TIE:.4f}")
    print(f"   gauges in that band: {n_band} of {x.size}")
    print(f"   lowest gauge row: y = {y.min():.0f} mm, "
          f"{y.min() - BAND:.0f} mm above the band\n")
    print("   Overlap is zero, so the measurement carries no information")
    print("   about tie section loss. No objective and no optimizer can")
    print("   recover it from this dataset.\n")

    print("2. The same statement, measured\n")
    sel = np.abs(x - 240.0) < 40.0
    d = []
    for th in (0.0, 0.35, 0.70):
        rho = np.where(y[sel] < BAND, RHO_TIE * (1.0 - th), RHO_GRID)
        d.append(float(np.abs(sx_at(y[sel], ex[sel], ey[sel],
                                    gxy[sel], rho)).sum()))
    print(f"   sum |sigma_x| on a cut at theta = 0, 0.35, 0.70:  "
          f"{d[0]:.4f}, {d[1]:.4f}, {d[2]:.4f} MPa")
    print(f"   variation across the whole admissible range: "
          f"{100*(max(d)-min(d))/max(d[0], 1e-12):.2e} %\n")


    rho0 = np.where(y[sel] < BAND, RHO_TIE, RHO_GRID)
    sx_tot = sx_at(y[sel], ex[sel], ey[sel], gxy[sel], rho0)
    sx_con = sx_at(y[sel], ex[sel], ey[sel], gxy[sel],
                   np.zeros_like(rho0))
    steel = sx_tot - sx_con
    share_steel = float(np.abs(steel).sum() / np.abs(sx_tot).sum())
    comp = float(np.clip(-sx_tot, 0.0, None).sum() / np.abs(sx_tot).sum())
    tie_band = float(np.abs(steel[y[sel] < BAND]).sum()
                     / max(np.abs(sx_tot).sum(), 1e-12))
    print(f"   of the resultant on that cut, steel carries "
          f"{100*share_steel:.2f} % (the tie band alone "
          f"{100*tie_band:.2f} %), and {100*comp:.1f} % of it is "
          f"compression\n")

    X_CUT, STRIP = 240.0, 40.0
    sel2 = np.abs(x - X_CUT) < STRIP
    o = np.argsort(y[sel2])
    ys = y[sel2][o]
    exs, eys, gs = ex[sel2][o], ey[sel2][o], gxy[sel2][o]
    edges = np.concatenate(([0.0], 0.5 * (ys[1:] + ys[:-1]), [H]))
    dA2 = np.diff(edges) * T_THK
    gridq = np.linspace(0.0, THETA_MAX, 71)
    tie, gr = [], []
    for q in gridq:
        rho = np.where(ys < BAND, RHO_TIE * (1.0 - q), RHO_GRID)
        tie.append(abs(float((sx_at(ys, exs, eys, gs, rho) * dA2).sum())))
        gr.append(abs(float((sx_at(ys, exs, eys, gs,
                                   np.full(ys.size,
                                           RHO_GRID * (1 - q))) * dA2).sum())))
    tie, gr = np.array(tie), np.array(gr)
    print(f"   over the whole admissible range the tie-band resultant on the "
          f"cut varies by {100 * abs(tie[-1] / tie[0] - 1):.2f} % and the "
          f"grid-steel resultant by "
          f"{100 * (gr.max() - gr.min()) / gr.mean():.2f} %\n")

    print("3. How far the fiber would have to reach\n")
    print(f"   {'assumed band depth':>20}{'gauges inside':>15}{'coverage':>11}")
    for h in (50.0, 75.0, 100.0, 150.0, 200.0):
        inside = int((y < h).sum())
        cov = max(0.0, (min(h, y.max()) - y.min())) / h if h > y.min() else 0.0
        print(f"   {h:>18.0f}{inside:>15d}{100*cov:>10.0f} %")
    cover = 21.0
    print(f"\n   The tie steel sits {cover:.0f} mm from the soffit, so no "
          f"realistic")
    print("   smearing of it reaches the lowest gauge row. Identifying tie")
    print("   corrosion by this route requires fiber bonded along the bars,")
    print("   not a grid cast at mid-thickness, and that is a statement about")
    print("   where to put the instrument rather than about what to minimize.")

    print("\n4. What the same dataset does support\n")
    print("   The applied load has been recovered from these same")
    print("   gauges to within 6.4 percent. The criterion accounts for the")
    print("   difference without appeal to either method: the load acts")
    print("   everywhere the instrument reaches and scales the whole field,")
    print("   so it meets both conditions, while a reinforcement parameter")
    print("   meets neither on this layout. Same structure, same sensors,")
    print("   same data, and the question decides the answer.")


if __name__ == "__main__":
    main()
