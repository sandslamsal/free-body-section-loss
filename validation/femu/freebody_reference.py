"""Free-body recoveries that the FEMU comparison is set against.

Repeats the noise study on the stored draws at every deflection station,
with each field's own reaction centroid and with one fixed at 370 mm,
runs model_family_calibration on the four cross-model families, and, on
the 400 N data only, compares the stored 3.5 mm fields with the same fields
re-converged to 4 N. P4_STRESS_FLOOR must be set to 0 or 1: 1 keeps the
small concrete tensile stress of scripts/csfm_constitutive.py, 0 removes
it so that the identification uses the same map as the field generator.

Reads oracle/fields_theta.npz and oracle/fields_crossmodel*.npz (their
*_400N.npz versions with 400N), validation/femu/noise4N_draws*.npz
(noise_draws*.npz with 400N), validation/femu/grid/tight/*.npz (400N).
Writes validation/femu/freebody_floor<0|1>[_4N][_cross].json.

Run:  P4_STRESS_FLOOR=0 python validation/femu/freebody_reference.py [4N|400N]
      (add --cross for the cross-model part only; P4_STRESS_FLOOR=1 for the
      run with the stress floor)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

FLOOR = os.environ.get("P4_STRESS_FLOOR")
if FLOOR not in ("0", "1"):
    sys.exit("set P4_STRESS_FLOOR=0 or 1 explicitly")

import femu_forward as FF
import noise_draws as ND
from measure import FD, element_strains
import csfm_constitutive as CC
import noise_study as NS
from problem import DeepBeam

ARM = 370.0
THETA = [0.0, 0.10, 0.20, 0.30, 0.40]


def own_arms(d, delta):
    """Reaction centroid x (mm) of the left support of each field, from its
    nodal vertical reactions."""
    from recover_utils import reaction_centroid
    return [float(reaction_centroid(d["xy"], d[f"u_{th:.2f}_{delta}"], th,
                                    float(d[f"lam_{th:.2f}_{delta}"][0])))
            for th in THETA]


def table(prob, area, d, delta, check=False, arms=None):
    """Noise-study recoveries at one station; arms holds one reaction centroid
    (mm) per imposed state, None for 370 mm."""
    arms = [ARM] * 5 if arms is None else arms
    z = np.load(ND.path_for(delta))
    cx, cy, *_ = element_strains(d["xy"], d[f"u_0.00_{delta}"], FD.NX, FD.NY)
    rec = np.full((3, 5, NS.N_REAL), np.nan)
    for mi in range(3):
        for ti in range(5):
            for j in range(NS.N_REAL):
                kp = z["keep"][mi, ti, j]
                e = z["eps"][mi, ti, j]
                rec[mi, ti, j] = FD.recover_band(
                    prob, cx[kp], cy[kp], e[0][kp], e[1][kp], e[2][kp],
                    area, float(z["lam"][ti]), arms[ti])[0]
    out = {}
    if check:
        _, ref = NS.run_models(d)
        same = bool(np.array_equal(np.isnan(rec), np.isnan(ref)) and
                    np.array_equal(rec[np.isfinite(rec)], ref[np.isfinite(ref)]))
        out["identical_to_noise_study_run_models"] = same
        print(f"   stored draws give the recoveries of noise_study.run_models "
              f"exactly: {same}")
    nn = []
    for ti, th in enumerate(THETA):
        c = element_strains(d["xy"], d[f"u_{th:.2f}_{delta}"], FD.NX, FD.NY)
        nn.append(FD.recover_band(prob, *c, area,
                                  float(d[f"lam_{th:.2f}_{delta}"][0]),
                                  arms[ti])[0])
    print(f"   {'imposed':>8}{'no noise':>10}" + "".join(
        f"{m:>22}" for m in NS.MODELS))
    rows = []
    for ti, th in enumerate(THETA):
        cells = []
        for mi in range(3):
            g = rec[mi, ti][np.isfinite(rec[mi, ti])]
            cells.append(f"{g.mean():.3f}+-{g.std():.3f} ({g.size})"
                         if g.size else "no root")
        v = nn[ti]
        print(f"   {th:>8.2f}"
              f"{'no root' if not np.isfinite(v) else f'{v:.4f}':>10}"
              + "".join(f"{c:>22}" for c in cells))
        rows.append(dict(theta=th, no_noise=None if not np.isfinite(v)
                         else float(v), cells=cells))
    cost = {}
    for mi, m in enumerate(NS.MODELS):
        mad = []
        for ti in range(5):
            g = rec[mi, ti][np.isfinite(rec[mi, ti])]
            if np.isfinite(nn[ti]) and g.size:
                mad.append(float(np.mean(np.abs(g - nn[ti])) * 100))
        cost[m] = dict(by_state_pp=mad, max_pp=float(max(mad)) if mad
                       else None)
    print("   noise effect (mean |noisy - noise-free|, max over states with a "
          "noise-free root): " + ", ".join(
              f"{m} {c['max_pp']:.1f}" if c["max_pp"] is not None
              else f"{m} n/a" for m, c in cost.items()))
    ok = [(t, v) for t, v in zip(THETA, nn) if np.isfinite(v)]
    bias = [abs(v - t) * 100 for t, v in ok if t > 0]
    fit = np.polyfit([t for t, _ in ok], [v for _, v in ok], 1) \
        if len(ok) >= 2 else [np.nan, np.nan]
    print(f"   no-noise bias at the deteriorated states {min(bias):.1f} to "
          f"{max(bias):.1f} pp (mean {np.mean(bias):.1f}); fit "
          f"{fit[0]:.3f} theta {fit[1]:+.4f}")
    errs = np.abs(rec - np.array(THETA)[None, :, None]) * 100
    out.update(arms_mm=[float(a) for a in arms], rows=rows,
               noise_cost=cost, rec=rec.tolist(),
               no_noise=[None if not np.isfinite(v) else float(v) for v in nn],
               bias_range_pp=[float(min(bias)), float(max(bias))],
               fit=[float(fit[0]), float(fit[1])],
               mae_noisy_pp=float(np.nanmean(errs)),
               n_estimates=int(np.isfinite(rec).sum()))
    print(f"   mean |error| over the {out['n_estimates']} noisy estimates "
          f"(of 750): {out['mae_noisy_pp']:.2f} pp")
    return out


def cross():
    import model_family_calibration as MFC
    import femu_cross as FCX
    out = {}
    for name, fname, delta in FCX.FAMILIES:
        xy, fam = FCX.load_family(fname, delta, ds=ND.SET)
        st = [(s["theta"], xy, s["u"], s["lam"]) for s in fam]
        arms = [s["arm"] for s in fam]
        r370 = MFC.run(name, st, [ARM] * len(arms))
        m370 = [abs(x["err_raw_pp"]) for x in r370["rows"][1:]]
        c370 = [abs(x["err_cal_pp"]) for x in r370["rows"][1:]]
        r = MFC.run(name, st, arms)
        raw = [x["theta_raw"] for x in r["rows"]]
        cal = [x["theta_cal"] for x in r["rows"]]
        e0 = [abs(x["err_raw_pp"]) for x in r["rows"][1:]]
        e1 = [abs(x["err_cal_pp"]) for x in r["rows"][1:]]
        m0 = float(np.mean(e0)) if np.all(np.isfinite(e0)) else float("nan")
        m1 = float(np.mean(e1)) if np.all(np.isfinite(e1)) else float("nan")
        f = lambda v: "  none" if not np.isfinite(v) else f"{v:+.3f}"
        print(f"   {name}")
        print(f"      uncalibrated: " + " ".join(f(v) for v in raw)
              + f"   mean |error| 0.10..0.40: {m0:.1f} pp")
        print(f"      calibrated:   " + " ".join(f(v) for v in cal)
              + f"   mean |error| 0.10..0.40: {m1:.1f} pp   "
              f"(T_c {r['Tc_from_sound_kN']:.1f} kN)")
        m370u = float(np.mean(m370)) if np.all(np.isfinite(m370)) \
            else float("nan")
        m370c = float(np.mean(c370)) if np.all(np.isfinite(c370)) \
            else float("nan")
        print(f"      own centroids {', '.join(f'{a:.1f}' for a in arms)} mm; "
              f"at the constant 370 mm instead: uncalibrated {m370u:.1f}, "
              f"calibrated {m370c:.1f} pp")
        out[name] = dict(raw=raw, cal=cal, mae_raw_pp=m0, mae_cal_pp=m1,
                         Tc_kN=r["Tc_from_sound_kN"],
                         arms_mm=[float(a) for a in arms],
                         mae_raw_pp_arm370=m370u, mae_cal_pp_arm370=m370c)
    return out


def tight(prob, area, d):
    from femu_grid import fname
    out = {}
    print(f"   {'imposed':>8}{'lam stored':>12}{'rec stored':>12}"
          f"{'lam 4 N':>10}{'rec 4 N':>10}{'resid N':>9}{'shift pp':>10}")
    for th in THETA:
        us = d[f"u_{th:.2f}_3.5"]
        ls = float(d[f"lam_{th:.2f}_3.5"][0])
        z = np.load(fname("tight", th))
        k = int(np.argmin(np.abs(z["delta"] - 3.5)))
        ut, lt, rt = z["u"][k].reshape(-1, 2), float(z["lam"][k]), \
            float(z["resid"][k])
        r = [FD.recover_band(prob, *element_strains(d["xy"], u, FD.NX, FD.NY),
                             area, lam, ARM)[0] for u, lam in ((us, ls), (ut, lt))]
        sh = (r[1] - r[0]) * 100 if np.all(np.isfinite(r)) else float("nan")
        f = lambda v: "no root" if not np.isfinite(v) else f"{v:.4f}"
        print(f"   {th:>8.2f}{ls:>12.4f}{f(r[0]):>12}{lt:>10.4f}{f(r[1]):>10}"
              f"{rt:>9.1f}{sh:>+10.2f}")
        out[f"{th:.2f}"] = dict(lam_stored=ls, rec_stored=r[0], lam_tight=lt,
                                rec_tight=r[1], resid_tight_N=rt)
    return out


def main():
    print(f"P4_STRESS_FLOOR={FLOOR} (csfm_constitutive.STRESS_FLOOR = "
          f"{CC.STRESS_FLOOR})\n")
    prob = DeepBeam()
    area = (prob.L / FD.NX) * (prob.H / FD.NY) / 2.0
    d = np.load(ND.FIELDS)
    out = {"P4_STRESS_FLOOR": FLOOR, "data_set": ND.SET, "arm_mm": ARM,
           "stations": {}}
    only_cross = "--cross" in sys.argv
    for delta in ([] if only_cross else ND.STATIONS):
        arms = own_arms(d, delta)
        out["stations"][delta] = {}
        for rule, a in (("own", arms), ("370", None)):
            label = ("each field's own reaction centroid, "
                     + ", ".join(f"{x:.1f}" for x in arms) + " mm"
                     if rule == "own" else f"constant arm {ARM:.0f} mm")
            print(f"station {delta} mm, {label} (recovery-table layout, range "
                  f"[0, 0.70])")
            out["stations"][delta][rule] = table(
                prob, area, d, delta, check=(delta == "3.5" and rule == "370"),
                arms=a)
            print()
    print("model form: model_family_calibration.run, unchanged")
    out["cross"] = cross()
    if ND.SET == "400N":
        print("\nstored fields against the same fields converged to 4 N, "
              "3.5 mm")
        out["tight"] = tight(prob, area, d)
    sfx = ("" if ND.SET == "400N" else "_4N") + ("_cross" if only_cross
                                                   else "")
    (FF.HERE / f"freebody_floor{FLOOR}{sfx}.json").write_text(
        json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
