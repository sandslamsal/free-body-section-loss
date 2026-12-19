"""Vectorized forward model checks and convergence of the stored fields.

Compares the vectorized internal force and tangent with the element loops,
times one assembly and one 0.125 mm Newton step, re-runs the generating
schedule (28 steps to 3.5 mm, tolerance 5e-4 P_ref) at theta = 0.20 against the
stored field, and re-converges stored fields at 3.5 mm to tighter tolerances to
measure the change of strain on the cut strip.

Reads oracle/fields_theta.npz.
Writes validation/femu/diag01_solver.json.

Run:  python validation/femu/diag01_solver.py
"""
from __future__ import annotations

import json
import time

import numpy as np

import femu_forward as FF
from arclength_oracle_crisfield import assemble_internal, assemble_tangent
from measure import strip_masks, strains_of

D = np.load(FF.P4 / "oracle" / "fields_theta.npz")


def main():
    out = {}
    print("1. vectorized kernels against the oracle's element loops")
    for th, dl in [(0.20, "3.5"), (0.00, "1.0"), (0.40, "7.0")]:
        prob, mesh, kern = FF.make(th)
        u = D[f"u_{th:.2f}_{dl}"].ravel()
        F0 = assemble_internal(u, prob, mesh)
        F1 = kern.internal(u)
        K0, _ = assemble_tangent(u, prob, mesh)
        K1, _ = kern.tangent(u)
        dF = float(np.abs(F1 - F0).max() / np.abs(F0).max())
        dK = float(abs(K1 - K0).max() / abs(K0).max())
        print(f"   theta {th:.2f} delta {dl}: max|dF|/max|F| = {dF:.2e}, "
              f"max|dK|/max|K| = {dK:.2e}")
        out[f"kernel_{th:.2f}_{dl}"] = dict(dF_rel=dF, dK_rel=dK)

    print("\n2. cost")
    prob, mesh, kern = FF.make(0.20)
    u = D["u_0.20_3.5"].ravel()
    t = time.time(); assemble_tangent(u, prob, mesh); t_ot = time.time() - t
    t = time.time(); assemble_internal(u, prob, mesh); t_oi = time.time() - t
    t = time.time()
    for _ in range(10):
        kern.tangent(u)
    t_ft = (time.time() - t) / 10
    t = time.time()
    for _ in range(10):
        kern.internal(u)
    t_fi = (time.time() - t) / 10
    print(f"   tangent assembly: oracle {t_ot:.3f} s, vectorized {t_ft:.4f} s")
    print(f"   internal force:   oracle {t_oi:.3f} s, vectorized {t_fi:.4f} s")
    t = time.time()
    r_o = FF.solve_at(0.20, np.zeros(mesh.ndof), 0.125, oracle_loops=True)
    t_os = time.time() - t
    t = time.time()
    r_f = FF.solve_at(0.20, np.zeros(mesh.ndof), 0.125)
    t_fs = time.time() - t
    print(f"   first 0.125 mm step: oracle loops {t_os:.1f} s "
          f"({r_o[4]} Newton iterations, lam {r_o[1]:.6f}); vectorized "
          f"{t_fs:.2f} s ({r_f[4]} iterations, lam {r_f[1]:.6f})")
    out["cost"] = dict(tangent_oracle_s=t_ot, tangent_fast_s=t_ft,
                       internal_oracle_s=t_oi, internal_fast_s=t_fi,
                       step_oracle_s=t_os, step_oracle_iters=r_o[4],
                       step_fast_s=t_fs, step_fast_iters=r_f[4],
                       step_lam_oracle=r_o[1], step_lam_fast=r_f[1])

    print("\n3. generator schedule re-run, theta = 0.20 to 3.5 mm")
    masks = strip_masks(D["xy"])
    t = time.time()
    path = FF.trace(0.20, 3.5)
    t_path = time.time() - t
    us = D["u_0.20_3.5"].ravel()
    ur = path[-1]["u"]
    e_s = strains_of(D["xy"], us)
    e_r = strains_of(D["xy"], ur)
    sel = masks["strip_all"]
    scale = float(np.abs(e_s[0][masks["strip_band"]]).mean())
    de = max(float(np.abs(e_r[i][sel] - e_s[i][sel]).max()) for i in range(3))
    lam_s = float(D["lam_0.20_3.5"][0])
    print(f"   {len(path)} steps in {t_path:.0f} s "
          f"({t_path / len(path):.2f} s per step, Newton iterations per step "
          f"{np.mean([p['iters'] for p in path]):.0f})")
    print(f"   lam re-run {path[-1]['lam']:.6f} against stored {lam_s:.6f}; "
          f"residual {path[-1]['resid']:.0f} N against stored "
          f"{float(D['resid_0.20_3.5'][0]):.0f} N")
    print(f"   max |du| {np.abs(ur - us).max():.2e} mm; max strain difference "
          f"on the strip {de:.2e} = {100 * de / scale:.2f} % of the mean band "
          f"strain {scale:.3e}")
    out["rerun"] = dict(steps=len(path), time_s=t_path, lam_rerun=path[-1]["lam"],
                        lam_stored=lam_s, max_du=float(np.abs(ur - us).max()),
                        max_de_strip=de, band_scale=scale,
                        iters=[p["iters"] for p in path],
                        lam_path=[p["lam"] for p in path])

    print("\n4. the stored field re-converged at 3.5 mm to tighter tolerances")
    rows = []
    for th in (0.0, 0.20, 0.40):
        us = D[f"u_{th:.2f}_3.5"].ravel()
        e_s = strains_of(D["xy"], us)
        scale = float(np.abs(e_s[0][masks["strip_band"]]).mean())
        lam_s = float(D[f"lam_{th:.2f}_3.5"][0])
        for tol in (1e-4, 2e-5, 5e-6):
            t = time.time()
            u, lam, rn, conv, nit = FF.solve_at(th, us, 3.5, tol_rel=tol,
                                                newton_max_iter=2000)
            e_t = strains_of(D["xy"], u)
            de = max(float(np.abs(e_t[i][sel] - e_s[i][sel]).max())
                     for i in range(3))
            rms = float(np.sqrt(np.mean(np.concatenate(
                [(e_t[i][sel] - e_s[i][sel]) ** 2 for i in range(3)]))))
            print(f"   theta {th:.2f} tol {tol * FF.P_REF:6.0f} N: residual "
                  f"{rn:7.1f} N conv {conv} iters {nit:4d} "
                  f"({time.time() - t:.0f} s); lam {lam:.6f} (stored "
                  f"{lam_s:.6f}); strip strain change max {100 * de / scale:.2f} "
                  f"%, rms {100 * rms / scale:.3f} % of mean band strain")
            rows.append(dict(theta=th, tol_N=tol * FF.P_REF, resid=rn,
                             conv=conv, iters=nit, lam=lam, lam_stored=lam_s,
                             de_max_pct=100 * de / scale,
                             de_rms_pct=100 * rms / scale))
    out["reconverge"] = rows
    (FF.HERE / "diag01_solver.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
