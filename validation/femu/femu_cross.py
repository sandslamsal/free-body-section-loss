"""FEMU on fixed smeared-crack fields with the membrane model as forward model.

Recovers theta by strain misfit for four fixed-crack families (regularized
and unregularized at 3.5 mm, unregularized at 2.0 and 1.0 mm), for every
measurement variant and three readings of the model (at the measured load,
at the measured deflection, load free), over [-0.70, 0.70] and [0, 0.70].
Also calibrates on the sound state by a theta offset, a load-factor scale
and subtraction of the strain residual.

Reads oracle/fields_crossmodel_reg.npz, oracle/fields_crossmodel.npz,
oracle/fields_crossmodel_prepeak.npz, oracle/fields_crossmodel_low.npz and
validation/femu/grid/r4N/theta_*.npz (from validation/femu/phaseB_grid.py).
Writes validation/femu/femu_cross_r4N.json.

Run:  P4_STRESS_FLOOR=0 python validation/femu/femu_cross.py r4N
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import femu_core as FC
import femu_forward as FF
from measure import VARIANTS, strip_masks, strains_of

THETA = [0.0, 0.10, 0.20, 0.30, 0.40]
FAMILIES = [("regularized fixed crack, Q4 40x20, 3.5 mm",
             "fields_crossmodel_reg.npz", 3.5),
            ("unregularized fixed crack, Q4 40x20, 3.5 mm",
             "fields_crossmodel.npz", 3.5),
            ("unregularized fixed crack, Q4 40x20, 2.0 mm",
             "fields_crossmodel_prepeak.npz", 2.0),
            ("unregularized fixed crack, Q4 40x20, 1.0 mm",
             "fields_crossmodel_low.npz", 1.0)]
RANGES = {"wide": (-0.70, 0.70), "paper": (0.0, 0.70)}


def load_family(fname, delta, tag="40x20", ds="4N"):
    import dataset as DS
    d = np.load(DS.oracle(fname, ds))
    st = []
    for th in THETA:
        k = f"{tag}_{th:.2f}_{delta:.1f}"
        st.append(dict(theta=th, u=d[f"u_{k}"],
                       lam=float(d[f"lam_{k}"][0]),
                       arm=float(d[f"chk_x_reaction_mm_{k}"][0])))
    return d["xy"], st


def estimate(P, reading, m, sel, lam, rg, cands=None, P_defl=None):
    """Refined misfit minimizer over trial theta in range rg, and the misfit;
    reading is 'load', 'deflection' or 'free'."""
    if reading == "load":
        c = cands if cands is not None else P.at_load(lam)
        J, _ = c.misfit(m, sel)
    elif reading == "deflection":
        J = FC.misfit(P_defl, m, sel)
    else:
        J, _ = P.free_misfit(m, sel)
    return FC.argmin_refined(P.theta, J, *rg), J


def main():
    tol = sys.argv[1] if len(sys.argv) > 1 else "loose"
    t0 = time.time()
    import dataset as DS
    ds = DS.for_grid(tol)
    P = FC.paths_for(tol)
    capacity = np.nanmax(P.lam, axis=1)
    print(f"forward paths ({tol}): {P.theta.size} trial values; model "
          f"capacity (peak load factor on the path to 7 mm) at theta "
          + ", ".join(f"{t:+.2f}: {capacity[np.argmin(abs(P.theta - t))]:.3f}"
                      for t in (-0.70, -0.50, -0.30, -0.10, 0.0, 0.2, 0.4))
          + "\n")
    out = {"tol": tol, "data_set": ds, "families": {}}

    for name, fname, delta in FAMILIES:
        xy, st = load_family(fname, delta, ds=ds)
        P_defl = P.at_deflection(delta)
        masks = strip_masks(xy)
        meas = [np.array(strains_of(xy, s["u"])) for s in st]
        lams = [s["lam"] for s in st]
        cands = [P.at_load(l) for l in lams]
        print("=" * 78)
        print(f"{name}: measured load factors "
              + ", ".join(f"{l:.3f}" for l in lams))
        feas = [float(P.theta[np.unique(c.idx)].max()) if len(c.idx)
                else np.nan for c in cands]
        print("   largest trial value whose path reaches that load: "
              + ", ".join(f"{f:+.3f}" for f in feas))
        fam = {"lam": lams, "max_feasible_theta": feas, "uncal": {},
               "cal": {}}
        print(f"\n   uncalibrated FEMU, recovered theta at imposed "
              f"0.00..0.40 and mean |error| over 0.10..0.40 (pp)")
        for v in VARIANTS:
            sel = FC.sel_mask(masks, v)
            for reading in ("load", "deflection", "free"):
                for rk, rg in RANGES.items():
                    rec = [estimate(P, reading, meas[i], sel, lams[i], rg,
                                    cands[i], P_defl)[0]
                           for i in range(len(THETA))]
                    err = [abs(r - t) * 100 for r, t in zip(rec[1:], THETA[1:])]
                    mae = float(np.mean(err)) if np.all(np.isfinite(err)) \
                        else float("nan")
                    fam["uncal"][f"{v}|{reading}|{rk}"] = dict(
                        rec=rec, mae_pp=mae)
                    if rk == "wide":
                        print(f"   {v:>16} {reading:>10} {rk:>5}: "
                              + " ".join("  none" if not np.isfinite(r)
                                         else f"{r:+.3f}" for r in rec)
                              + f"   {mae:6.1f}")

        print(f"\n   calibrated FEMU (one sound-state reading), wide range, "
              f"recovered theta at 0.10..0.40 and mean |error| (pp)")
        for v in VARIANTS:
            sel = FC.sel_mask(masks, v)
            m0 = meas[0]
            Jf0, lam_at0 = P.free_misfit(m0, sel)
            i0 = int(np.argmin(np.abs(P.theta - 0.0)))
            lam_fit = float(lam_at0[i0])
            c_load = lam_fit / lams[0]
            vi = np.where(np.r_[True, np.isfinite(P.lam[i0])])[0]
            E = np.concatenate([np.zeros((1, 3, FC.NE)), P.eps[i0]],
                               axis=0)[vi]
            A, B = E[:-1][:, sel], E[1:][:, sel]
            Dd = B - A
            w = np.clip(((m0[sel] - A) * Dd).sum(1)
                        / np.maximum((Dd * Dd).sum(1), 1e-300), 0, 1)
            jj = ((m0[sel] - A - w[:, None] * Dd) ** 2).sum(1)
            k = int(jj.argmin())
            p0_free = (1 - w[k]) * E[k] + w[k] * E[k + 1]
            for reading in ("load", "deflection", "free"):
                rg = RANGES["wide"]
                th0 = estimate(P, reading, m0, sel, lams[0], rg, cands[0],
                               P_defl)[0]
                rec_off = [estimate(P, reading, meas[i], sel, lams[i], rg,
                                    cands[i], P_defl)[0] - th0
                           for i in range(1, 5)]
                if reading == "deflection":
                    p0 = P_defl[i0]
                else:
                    p0 = p0_free
                r0 = m0 - p0
                rec_str = [estimate(P, reading, meas[i] - r0, sel, lams[i], rg,
                                    cands[i], P_defl)[0] for i in range(1, 5)]
                res = {"offset": rec_off, "strain": rec_str}
                if reading == "load":
                    res["load"] = [estimate(P, "load", meas[i], sel,
                                            c_load * lams[i], rg)[0]
                                   for i in range(1, 5)]
                for cal, rec in res.items():
                    err = [abs(r - t) * 100 for r, t in zip(rec, THETA[1:])]
                    mae = float(np.mean(err)) if np.all(np.isfinite(err)) \
                        else float("nan")
                    fam["cal"][f"{v}|{reading}|{cal}"] = dict(
                        rec=rec, mae_pp=mae,
                        sound_theta_hat=th0 if cal == "offset" else None,
                        c_load=c_load if cal == "load" else None)
                    print(f"   {v:>16} {reading:>10} {cal:>7}: "
                          + " ".join("  none" if not np.isfinite(r)
                                     else f"{r:+.3f}" for r in rec)
                          + f"   {mae:6.1f}"
                          + (f"   (c = {c_load:.4f})" if cal == "load" else "")
                          + (f"   (sound reads {th0:+.3f})"
                             if cal == "offset" else ""))
        def best(dct, pred=lambda k: True):
            ok = {k: x for k, x in dct.items()
                  if np.isfinite(x["mae_pp"]) and pred(k)}
            k = min(ok, key=lambda kk: ok[kk]["mae_pp"])
            return k, ok[k]["mae_pp"]
        b_un = best(fam["uncal"], lambda k: k.endswith("|wide"))
        b_un_load = best(fam["uncal"], lambda k: "|load|wide" in k)
        b_cal = best(fam["cal"])
        b_cal_load = best(fam["cal"], lambda k: "|load|" in k)
        fam["best"] = dict(uncal_any=b_un, uncal_load=b_un_load,
                           cal_any=b_cal, cal_load=b_cal_load)
        print(f"\n   best uncalibrated, any reading:   {b_un[0]}  {b_un[1]:.1f} pp")
        print(f"   best uncalibrated, load-matched:  {b_un_load[0]}  "
              f"{b_un_load[1]:.1f} pp")
        print(f"   best calibrated, any reading:     {b_cal[0]}  {b_cal[1]:.1f} pp")
        print(f"   best calibrated, load-matched:    {b_cal_load[0]}  "
              f"{b_cal_load[1]:.1f} pp")
        print("   summary, load-matched reading (the free-body method's data "
              "type), wide range:")
        summ = {}
        for v, why in (("G_member_all", "pre-set best variant"),
                       ("C_strip_all", "the method's own points"),
                       ("E_band_ex", "fiber along the whole tie")):
            row = dict(
                uncal=fam["uncal"][f"{v}|load|wide"]["mae_pp"],
                uncal_paper_range=fam["uncal"][f"{v}|load|paper"]["mae_pp"],
                cal_offset=fam["cal"][f"{v}|load|offset"]["mae_pp"],
                cal_load=fam["cal"][f"{v}|load|load"]["mae_pp"],
                cal_strain=fam["cal"][f"{v}|load|strain"]["mae_pp"])
            summ[v] = row
            print(f"   {v:>16} ({why}): uncalibrated {row['uncal']:.1f} "
                  f"(range [0, 0.70]: {row['uncal_paper_range']:.1f}); "
                  f"calibrated offset {row['cal_offset']:.1f}, load "
                  f"{row['cal_load']:.1f}, strain {row['cal_strain']:.1f}")
        fam["summary"] = summ
        out["families"][name] = fam
        print()
    out["runtime_s"] = time.time() - t0
    (FF.HERE / f"femu_cross_{tol}.json").write_text(json.dumps(out, indent=1))
    print(f"runtime {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
