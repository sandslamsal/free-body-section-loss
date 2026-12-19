"""Finite element model updating on the reference fields with the same solver.

Recovers theta from the 3.5 mm reference fields for every measurement variant:
without noise for three ways of reading the model (at the measured load, at the
measured deflection, load level free), and on the stored draws of the three
noise models at the measured load. The best variant has the smallest mean
absolute error over all noisy realizations on [0, 0.70]. Grids 'loose' and
'tight' read the 400 N data set, 'r4N', 'point4N' and 'uni4N' the 4 N set.

Reads oracle/fields_theta.npz, validation/femu/noise4N_draws.npz and
validation/femu/grid/<grid>/*.npz (400 N set: oracle/fields_theta_400N.npz and
validation/femu/noise_draws.npz).
Writes validation/femu/femu_same_solver_<grid>.json.

Run:  python validation/femu/femu_same_solver.py [grid] [--variants=A,B]
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import femu_core as FC
import femu_forward as FF
from measure import VARIANTS, strip_masks, strains_of
import noise_study as NS

DELTA = "3.5"
RANGES = {"paper": (0.0, 0.70), "wide": (-0.70, 0.70)}


def main():
    import dataset as DS
    tol = sys.argv[1] if len(sys.argv) > 1 else "loose"
    variants = list(VARIANTS)
    for a in sys.argv[2:]:
        if a.startswith("--variants="):
            variants = a.split("=", 1)[1].split(",")
    ds = DS.for_grid(tol)
    t0 = time.time()
    d = np.load(DS.oracle("fields_theta.npz", ds))
    z = np.load(DS.draws("3.5", ds))
    P = FC.paths_for(tol)
    RANGES["wide"] = (min(-0.70, float(P.theta[0])),
                      max(0.70, float(P.theta[-1])))
    print(f"forward paths ({tol}): {P.theta.size} trial values "
          f"{P.theta[0]:+.3f}..{P.theta[-1]:+.3f}, {P.delta.size} states each; "
          f"loaded in {time.time() - t0:.0f} s")
    masks = strip_masks(d["xy"])
    thetas = [float(t) for t in d["theta_true"]]

    _, _, kern = FF.make(0.0)
    u = d["u_0.20_3.5"]
    e1 = np.array(strains_of(d["xy"], u))
    e2 = kern.strains(u.ravel()).T
    print(f"element_strains against B-matrix strains: max diff "
          f"{np.abs(e1 - e2).max():.1e}\n")

    out = {"tol": tol, "data_set": ds, "variants": variants, "theta_grid": [float(P.theta[0]), float(P.theta[-1]),
                                      int(P.theta.size)],
           "noise_free": {}, "noise": {}}

    cands, lam_meas, meas = {}, {}, {}
    for th in thetas:
        lam = float(d[f"lam_{th:.2f}_{DELTA}"][0])
        lam_meas[th] = lam
        meas[th] = np.array(strains_of(d["xy"], d[f"u_{th:.2f}_{DELTA}"]))
        cands[th] = P.at_load(lam)
    P_defl = P.at_deflection(float(DELTA))

    print("NO NOISE: recovered theta (paper range [0, 0.70] / wide range)")
    print(f"{'variant':>16}{'reading':>11}" + "".join(
        f"{f'imp {t:.2f}':>16}" for t in thetas))
    for v in variants:
        sel = FC.sel_mask(masks, v)
        for reading in ("load", "deflection", "free"):
            cells, rec = [], {}
            for th in thetas:
                m = meas[th]
                if reading == "load":
                    J, dl = cands[th].misfit(m, sel)
                elif reading == "deflection":
                    J = FC.misfit(P_defl, m, sel)
                else:
                    J, _ = P.free_misfit(m, sel)
                r = {k: FC.argmin_refined(P.theta, J, *rg)
                     for k, rg in RANGES.items()}
                rec[f"{th:.2f}"] = r
                cells.append(f"{r['paper']:.4f}/{r['wide']:+.4f}")
            out["noise_free"][f"{v}|{reading}"] = rec
            print(f"{v:>16}{reading:>11}" + "".join(f"{c:>16}" for c in cells))

    print("\nlargest trial value whose path reaches the measured load, and "
          "the deflection of the fitted crossing (variant C, load)")
    selC = FC.sel_mask(masks, "C_strip_all")
    feas = {}
    for th in thetas:
        idx = np.unique(cands[th].idx)
        tmax = float(P.theta[idx].max()) if idx.size else np.nan
        J, dl = cands[th].misfit(meas[th], selC)
        i = int(np.argmin(J))
        feas[f"{th:.2f}"] = dict(lam=lam_meas[th], theta_max_feasible=tmax,
                                 delta_at_best=float(dl[i]))
        print(f"   imposed {th:.2f}: lam {lam_meas[th]:.4f}, feasible up to "
              f"theta {tmax:+.3f}; best crossing at {dl[i]:.3f} mm")
    out["feasibility"] = feas

    print(f"\nNOISE: {NS.N_REAL} realizations per model and state, the draws "
          f"of noise_study ({DS.draws('3.5', ds).name}), load-matched model, range "
          f"[0, 0.70]")
    ti_of = {th: i for i, th in enumerate(thetas)}
    for v in variants:
        rec = np.full((3, len(thetas), NS.N_REAL), np.nan)
        recw = np.full((3, len(thetas), NS.N_REAL), np.nan)
        for mi in range(3):
            for th in thetas:
                ti = ti_of[th]
                for j in range(NS.N_REAL):
                    kp = z["keep"][mi, ti, j]
                    sel = FC.sel_mask(masks, v, keep=kp)
                    J, _ = cands[th].misfit(z["eps"][mi, ti, j], sel)
                    rec[mi, ti, j] = FC.argmin_refined(P.theta, J,
                                                       *RANGES["paper"])
                    recw[mi, ti, j] = FC.argmin_refined(P.theta, J,
                                                        *RANGES["wide"])
        imposed = np.array(thetas)[None, :, None]
        err = np.abs(rec - imposed) * 100
        out["noise"][v] = dict(rec=rec.tolist(), rec_wide=recw.tolist(),
                               mean_abs_err_pp=float(np.nanmean(err)),
                               mean_abs_err_wide_pp=float(np.nanmean(
                                   np.abs(recw - imposed) * 100)),
                               n_nan=int(np.isnan(rec).sum()),
                               n_nan_wide=int(np.isnan(recw).sum()))
        print(f"   {v:>16}: mean |error| over all realizations "
              f"{np.nanmean(err):6.2f} pp  (no estimate in "
              f"{int(np.isnan(rec).sum())})  [{(time.time() - t0) / 60:.1f} min]",
              flush=True)
    best = min(variants, key=lambda v: out["noise"][v]["mean_abs_err_pp"])
    out["best_variant"] = best
    print(f"\nbest of the variants run, by the pre-set criterion: {best}")

    tables = [(v, "paper") for v in dict.fromkeys([best, "C_strip_all"])]
    if tol not in ("loose", "tight"):
        tables += [(v, "wide") for v in dict.fromkeys([best, "C_strip_all"])]
    for v, rk in tables:
        rec = np.array(out["noise"][v]["rec" if rk == "paper" else "rec_wide"])
        nf = [out["noise_free"][f"{v}|load"][f"{th:.2f}"][rk]
              for th in thetas]
        print(f"\nRecovery-table layout, FEMU variant {v}, load-matched, range "
              f"[{RANGES[rk][0]:.2f}, {RANGES[rk][1]:.2f}]")
        print(f"{'imposed':>8}{'no noise':>10}" + "".join(
            f"{m:>22}" for m in NS.MODELS))
        tab = []
        for ti, th in enumerate(thetas):
            cells = []
            for mi in range(3):
                g = rec[mi, ti][np.isfinite(rec[mi, ti])]
                cells.append(f"{g.mean():.3f}+-{g.std():.3f} ({g.size})"
                             if g.size else "no estimate")
            print(f"{th:>8.2f}"
                  f"{'none' if not np.isfinite(nf[ti]) else f'{nf[ti]:.3f}':>10}"
                  + "".join(f"{c:>22}" for c in cells))
            tab.append(dict(theta=th, no_noise=nf[ti], cells=cells))
        cost = {}
        with np.errstate(all="ignore"):
            import warnings
            warnings.simplefilter("ignore")
            for mi, mdl in enumerate(NS.MODELS):
                mad = [float(np.nanmean(np.abs(rec[mi, ti] - nf[ti])) * 100)
                       for ti in range(1, len(thetas))]
                bias = [float((np.nanmean(rec[mi, ti]) - th) * 100)
                        for ti, th in enumerate(thetas)]
                cost[mdl] = dict(mean_abs_disp_from_noise_free_pp=mad,
                                 max_pp=float(np.nanmax(mad)) if
                                 np.isfinite(mad).any() else None,
                                 bias_pp=bias)
                print(f"   {mdl:>11}: mean |noisy - noise-free| by state "
                      f"(0.10..0.40) " + " ".join(f"{x:4.1f}" for x in mad)
                      + ";  bias of mean (0.00..0.40) "
                      + " ".join(f"{x:+5.1f}" for x in bias))
        out[f"table_{v}" + ("" if rk == "paper" else "_wide")] = dict(
            rows=tab, noise_cost=cost)
    out["runtime_s"] = time.time() - t0
    (FF.HERE / f"femu_same_solver_{tol}.json").write_text(
        json.dumps(out, indent=1))
    print(f"\nruntime {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
