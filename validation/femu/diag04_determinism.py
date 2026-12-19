"""Reproducibility of the stored theta = 0.00 and 0.40 fields.

Re-solves both states to 3.5 mm with newton_displacement_control on the
element loops and with the vectorized kernels, and compares the load
factor, residual and displacements with the stored fields and with each
other.

Reads oracle/fields_theta.npz.
Writes validation/femu/diag04_determinism.json.

Run:  P4_STRESS_FLOOR=0 python validation/femu/diag04_determinism.py
"""
from __future__ import annotations

import json
import time
from multiprocessing import Pool

import numpy as np

import femu_forward as FF
from arclength_oracle import build_mesh
from arclength_oracle_crisfield import newton_displacement_control
from oracle_rho_sweep import deepbeam_rho, RHO_NOM

D = np.load(FF.P4 / "oracle" / "fields_theta.npz")


def job(args):
    th, which = args
    t = time.time()
    if which == "oracle":
        prob = deepbeam_rho(RHO_NOM * (1.0 - th))
        mesh = build_mesh(prob)
        hist = newton_displacement_control(prob, mesh, delta_max=3.5,
                                           n_steps=28, verbose=False)
        last = hist[-1]
        u, lam, rn = np.asarray(last.u), last.lam, last.resid
        iters = [h.newton_iters for h in hist]
    else:
        p = FF.trace(th, 3.5)
        u, lam, rn = p[-1]["u"], p[-1]["lam"], p[-1]["resid"]
        iters = [q["iters"] for q in p]
    return th, which, time.time() - t, u, lam, rn, iters


def main():
    jobs = [(th, w) for th in (0.0, 0.40) for w in ("oracle", "vectorized")]
    with Pool(len(jobs)) as pool:
        res = pool.map(job, jobs)
    out = {}
    for th, which, dt, u, lam, rn, iters in res:
        us = D[f"u_{th:.2f}_3.5"].ravel()
        ls = float(D[f"lam_{th:.2f}_3.5"][0])
        du = float(np.abs(u - us).max())
        print(f"theta {th:.2f} {which:>10}: {dt:6.0f} s, lam {lam:.6f} "
              f"(stored {ls:.6f}), residual {rn:.0f} N (stored "
              f"{float(D[f'resid_{th:.2f}_3.5'][0]):.0f}), max|du| from "
              f"stored {du:.1e} mm; Newton iterations per step "
              f"{iters}")
        out[f"{th:.2f}_{which}"] = dict(time_s=dt, lam=lam, lam_stored=ls,
                                        resid=rn, max_du=du, iters=iters)
    for th in (0.0, 0.40):
        a = [r for r in res if r[0] == th]
        uo = [r[3] for r in a if r[1] == "oracle"][0]
        uv = [r[3] for r in a if r[1] == "vectorized"][0]
        print(f"theta {th:.2f}: oracle loops against vectorized, max|du| "
              f"{np.abs(uo - uv).max():.1e} mm")
        out[f"{th:.2f}_oracle_vs_vectorized_max_du"] = float(
            np.abs(uo - uv).max())
    (FF.HERE / "diag04_determinism.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
