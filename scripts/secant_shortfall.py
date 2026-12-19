"""Moment shortfall and equilibrium residual of the secant fixed point.

Solves one state with the clipped-secant Picard iteration under displacement
control (28 steps) and compares it with the stored Newton field: the moment of
the element stresses on the cut about the tie centroid against the moment
statics requires, and the norm of the internal force over the free degrees of
freedom.

Reads oracle/fields_theta.npz (or --fields).
Writes figures/secant_shortfall.json (or --out).

Run:  python scripts/secant_shortfall.py [--theta 0.20] [--delta 3.5]
          [--arm mm]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "oracle"))

from arclength_oracle import (build_mesh,
                              picard_displacement_controlled)
from csfm_constitutive import membrane
from identify import rho_x_of_theta
from oracle_rho_sweep import deepbeam_rho, RHO_NOM
from problem import DeepBeam
from recover_utils import (element_strains, reaction_centroid,
                           out_path)
import fast_solve as FS

X_CUT, BAND, P_REF = 700.0, 150.0, 800.0e3
N_STEPS = 28


def sectional_moment(prob_t, xy, u, theta, nx, ny):
    """Moment (kN m) of the element stresses on the cut, about the tie
    centroid."""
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
    return abs(float((sx * (ys - yT) * dy * prob_t.t).sum()) / n_col / 1e6)


def report(tag, prob, mesh, prob_t, u, lam, theta, arm, seconds=None):
    kern = FS.Kernels(prob, mesh)
    fixed = np.asarray(mesh.fixed, bool)
    pres = fixed.copy()
    pres[FS._patch(mesh)] = True
    F = kern.internal(np.asarray(u, float).ravel())
    resid = float(np.linalg.norm(F[~pres]))
    a = arm if arm is not None else reaction_centroid(
        mesh.xy, np.asarray(u).reshape(-1, 2), theta, lam)
    M_int = sectional_moment(prob_t, mesh.xy, np.asarray(u).reshape(-1, 2),
                             theta, prob.nx, prob.ny)
    M_req = lam * P_REF / 2.0 * (X_CUT - a) / 1e6
    short = 100.0 * (M_int - M_req) / M_req
    print(f"  {tag:<24} lam {lam:.5f}   arm {a:7.2f} mm   "
          f"|M_int| {M_int:7.1f} kN m   M_req {M_req:7.1f} kN m   "
          f"shortfall {short:+6.1f} %   residual {resid:9.1f} N "
          f"({100.0 * resid / (lam * P_REF):.2e} % of the applied load)"
          + ("" if seconds is None else f"   [{seconds:.0f} s]"))
    return {"lam": lam, "arm_mm": a, "M_int_kNm": M_int, "M_req_kNm": M_req,
            "shortfall_pct": short, "resid_N": resid,
            "resid_pct_of_applied_load": 100.0 * resid / (lam * P_REF),
            "seconds": seconds}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields",
                    default=str(HERE.parent / "oracle" / "fields_theta.npz"))
    ap.add_argument("--theta", type=float, default=0.20)
    ap.add_argument("--delta", type=float, default=3.5)
    ap.add_argument("--arm", type=float, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    d = np.load(a.fields)
    prob_t = DeepBeam()
    prob = deepbeam_rho(RHO_NOM * (1.0 - a.theta))
    mesh = build_mesh(prob)
    key = f"{a.theta:.2f}_{a.delta:.1f}"

    print("The secant fixed point against the Newton field, "
          f"theta = {a.theta:.2f}, delta = {a.delta} mm")
    print("=" * 78)
    rows = {}

    u_n = d[f"u_{key}"]
    lam_n = float(np.ravel(d[f"lam_{key}"])[0])
    rows["newton_stored"] = report("Newton (stored field)", prob, mesh,
                                   prob_t, u_n, lam_n, a.theta, a.arm)

    t0 = time.time()
    u = np.zeros(mesh.ndof)
    conv = None
    for delta in np.linspace(0.0, a.delta, N_STEPS + 1)[1:]:
        conv, lam_s, u = picard_displacement_controlled(u, float(delta),
                                                        prob, mesh)
    secs = time.time() - t0
    rows["secant"] = report("secant Picard", prob, mesh, prob_t, u, lam_s,
                            a.theta, a.arm, secs)
    rows["secant"]["converged_by_its_own_test"] = bool(conv)
    print(f"  the secant iteration reports convergence by its own "
          f"displacement test: {bool(conv)}")

    delta_short = rows["secant"]["shortfall_pct"] - \
        rows["newton_stored"]["shortfall_pct"]
    print(f"\n  the secant fixed point falls "
          f"{abs(rows['secant']['shortfall_pct']):.0f} % short of the applied "
          f"moment, against {abs(rows['newton_stored']['shortfall_pct']):.0f} "
          f"% for the Newton field ({delta_short:+.1f} points of difference)")
    print(f"  its free-DOF residual is "
          f"{rows['secant']['resid_N'] / max(rows['newton_stored']['resid_N'], 1e-9):.0f}"
          f" times the Newton field's")

    out = {"what": "the sectional shortfall and the equilibrium residual of "
                   "the secant fixed point, against the Newton field",
           "fields": Path(a.fields).name, "theta": a.theta, "delta_mm": a.delta,
           "arm": "own reaction centroid" if a.arm is None else a.arm,
           "n_steps": N_STEPS, "rows": rows}
    dst = Path(a.out) if a.out else out_path(HERE.parent / "figures"
                                             / "secant_shortfall.json")
    dst.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
