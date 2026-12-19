"""Sectional moment shortfall under mesh refinement.

Compares the moment of the element stresses on the cut at x = 700 mm with
the moment statics requires, at theta = 0 and 0.40 and delta = 3.5 mm, on
the stored 40x20 fields and on new 60x30 solves.

Reads oracle/fields_theta.npz.

Run:  python scripts/refine_test.py
"""
from __future__ import annotations

import dataclasses
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "oracle"))

from arclength_oracle import build_mesh
from csfm_constitutive import membrane
from identify import rho_x_of_theta
from oracle_rho_sweep import deepbeam_rho, RHO_NOM
from problem import DeepBeam
from recover_utils import (element_strains, state_arm, reaction_centroid,
                           fields_path)
import fast_solve as FS

X_CUT, BAND, DELTA = 700.0, 150.0, 3.5


def shortfall(prob_t, xy, u, theta, lam, nx, ny, arm):
    """|M_int| of the element stresses and M_req from statics (kN m), and
    the shortfall in percent."""
    cx, cy, ex, ey, gxy = element_strains(xy, u, nx, ny)
    col = np.abs(cx - X_CUT) < (2000.0 / nx)
    X = torch.tensor(cx[col]).unsqueeze(-1)
    Y = torch.tensor(cy[col]).unsqueeze(-1)
    st = membrane(torch.tensor(ex[col]).unsqueeze(-1),
                  torch.tensor(ey[col]).unsqueeze(-1),
                  torch.tensor(gxy[col]).unsqueeze(-1),
                  rho_x_of_theta(prob_t, X, Y, torch.tensor(float(theta))),
                  prob_t.rho_y(X, Y), prob_t.mat, soften=True)
    sx = st["sigma_x"].squeeze().numpy()
    ys = cy[col]
    dy = 1000.0 / ny
    n_col = max(1, int(round(col.sum() / ny)))
    wT = np.clip(sx * (ys < BAND), 0.0, None)
    yT = float((wT * ys).sum() / max(wT.sum(), 1e-9))
    M_int = float((sx * (ys - yT) * dy * prob_t.t).sum()) / n_col / 1e6
    M_req = lam * prob_t.P / 2.0 * (X_CUT - arm) / 1e6
    return abs(M_int), M_req, 100.0 * (abs(M_int) - M_req) / M_req


def main() -> None:
    prob_t = DeepBeam()
    base = np.load(fields_path(HERE.parent / "oracle" / "fields_theta.npz"))
    print(f"{'mesh':>9}{'theta':>7}{'|M_int|':>10}{'M_req':>9}{'shortfall':>11}"
          f"{'arm (mm)':>11}")
    for th in (0.0, 0.40):
        lam = float(base[f"lam_{th:.2f}_{DELTA}"][0])
        arm = state_arm(base, f"{th:.2f}_{DELTA}")
        Mi, Mr, sh = shortfall(prob_t, base["xy"], base[f"u_{th:.2f}_{DELTA}"],
                               th, lam, 40, 20, arm)
        print(f"{'40x20':>9}{th:>7.2f}{Mi:>10.1f}{Mr:>9.1f}{sh:>10.1f} %"
              f"{arm:>11.2f}", flush=True)

    for th in (0.0, 0.40):
        p = dataclasses.replace(deepbeam_rho(RHO_NOM * (1.0 - th)),
                                nx=60, ny=30)
        mesh = build_mesh(p)
        t0 = time.time()
        u, lam, resid, cv = FS.solve_dc(p, mesh, DELTA, max(6, int(DELTA * 8)))
        assert cv, (th, resid)
        arm = reaction_centroid(mesh.xy, u, th, lam)
        Mi, Mr, sh = shortfall(prob_t, mesh.xy, u.reshape(-1, 2), th, lam,
                               60, 30, arm)
        print(f"{'60x30':>9}{th:>7.2f}{Mi:>10.1f}{Mr:>9.1f}{sh:>10.1f} %"
              f"{arm:>11.2f}   [{time.time()-t0:.0f} s, residual "
              f"{resid:.2f} N, lambda {lam:.4f}]", flush=True)
    print("\nIf the shortfall is unchanged under refinement the recovery")
    print("operation is implicated, not the element. If it shrinks, it is")
    print("discretization after all and the text must say so.")


if __name__ == "__main__":
    main()
