"""Sensitivity of the recovered section loss to the compression centroid y_C.

The band couple is C(theta) = T(theta) (y_C - y_T), with T from the tie strain
and y_C from the forward model. The script computes y_C at every state, the
change of the recovered theta per mm of y_C, the first-order and sampled spread
of the couple under strain noise split between the tie band and the compression
side, and the shift of the recovered theta when y_C is taken from another
element or model. Without --crossmodel the fixed-crack families are skipped.

Reads oracle/fields_theta.npz, oracle/q4_fields_theta.npz and, with
--crossmodel, oracle/fields_crossmodel.npz and
oracle/fields_crossmodel_reg.npz.
Writes figures/lever_arm.json.

Run:  python scripts/lever_arm.py --crossmodel [--fields F] [--arm MM]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "oracle"))

import figdata as FD
from axial_only import compression_resultant
from problem import DeepBeam
from recover_utils import (bracket_root, element_strains, state_arm,
                           out_path)

DELTA = 3.5
DELTAS_SENS = (1.0, 3.5, 7.0)
OFFSETS = np.arange(-40.0, 40.1, 5.0)
GRID = np.linspace(0.0, 0.70, 71)
N_REAL, NOISE = 50, 0.05
H_EPS = 1.0e-5


def parts(prob, st, area, theta):
    """Tie force T and compression C (kN), centroids y_C and y_T and arm
    z (mm) at the true theta.
    """
    cx, cy, ex, ey, gxy = st
    T, z, C = FD.band_couple(prob, cx, cy, ex, ey, gxy, area, theta)
    Cc, yC = compression_resultant(prob, cx, cy, ex, ey, gxy, area, theta)
    return {"T_kN": T, "C_kN": Cc, "yC_mm": yC, "yT_mm": yC - z, "z_mm": z}


def curves(prob, st, area, lam, arm, offsets=OFFSETS):
    """Recovered theta for each offset (mm) of y_C, with the trial T, z, the
    required moment and |dC/dtheta|. An offset adds T(theta) times the
    offset to every trial couple.
    """
    cx, cy, ex, ey, gxy = st
    M_req = lam * prob.P / 2.0 * (FD.X_CUT - arm) / 1e6
    T, z = [], []
    for q in GRID:
        t, zz, _ = FD.band_couple(prob, cx, cy, ex, ey, gxy, area, q)
        T.append(t); z.append(zz)
    T, z = np.array(T), np.array(z)
    out = []
    for off in offsets:
        out.append(bracket_root(T * (z + off) / 1e3 - M_req, GRID))
    slope = np.polyfit(GRID, T * z / 1e3, 1)[0]
    return np.array(out), T, z, M_req, abs(float(slope))


def jac_sd(prob, st, area, theta, sd_eps, which, functional="couple",
           z_fixed=None):
    """First-order standard deviation of the couple under independent strain
    noise sd_eps, by forward difference. `which`: 'full', 'band_all',
    'band_ex' (axial only) or 'compression'.
    """
    cx, cy, ex, ey, gxy = st
    sel = np.abs(cx - FD.X_CUT) < FD.BAND_W
    inb = cy < FD.BAND
    if which == "full":
        mask, comps = sel, (0, 1, 2)
    elif which == "band_all":
        mask, comps = sel & inb, (0, 1, 2)
    elif which == "band_ex":
        mask, comps = sel & inb, (0,)
    elif which == "compression":
        mask, comps = sel & ~inb, (0, 1, 2)
    else:
        raise KeyError(which)

    def f(arr):
        T, z, C = FD.band_couple(prob, cx, cy, arr[0], arr[1], arr[2], area,
                                 theta)
        return T * z_fixed / 1e3 if functional == "T_only" else C

    base = [ex, ey, gxy]
    c0 = f(base)
    d2 = 0.0
    for comp in comps:
        for idx in np.where(mask)[0]:
            arr = [a.copy() for a in base]
            arr[comp][idx] += H_EPS
            d2 += ((f(arr) - c0) / H_EPS) ** 2
    return sd_eps * float(np.sqrt(d2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields",
                    default=str(HERE.parent / "oracle" / "fields_theta.npz"))
    ap.add_argument("--arm", type=float, default=None)
    ap.add_argument("--crossmodel", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    d = np.load(a.fields)
    prob = DeepBeam()
    area = (prob.L / FD.NX) * (prob.H / FD.NY) / 2.0
    thetas = [float(t) for t in d["theta_true"]]
    deltas = [float(t) for t in d["deltas"]]
    strains, lams, arms = {}, {}, {}
    for th in thetas:
        for dl in deltas:
            k = f"{th:.2f}_{dl:.1f}"
            if f"u_{k}" not in d.files:
                continue
            strains[k] = element_strains(d["xy"], d[f"u_{k}"], FD.NX, FD.NY)
            lams[k] = float(np.ravel(d[f"lam_{k}"])[0])
            arms[k] = state_arm(d, k, a.arm)

    out = {"arm_mm": ("own reaction centroid" if a.arm is None else a.arm),
           "arm_by_state_mm": arms,
           "band_mm": FD.BAND, "cut_x_mm": FD.X_CUT,
           "strip_mm": 2.0 * FD.BAND_W, "theta_true": thetas,
           "deltas": deltas, "offsets_mm": OFFSETS.tolist()}

    print("1. the two centroids and the couple they make, at the true value")
    print(f"  {'state':>10}{'T (kN)':>10}{'C (kN)':>10}{'yT (mm)':>10}"
          f"{'yC (mm)':>10}{'z (mm)':>10}")
    yC_grid = {}
    for k in strains:
        th = float(k.split("_")[0])
        yC_grid[k] = parts(prob, strains[k], area, th)
        v = yC_grid[k]
        print(f"  {k:>10}{v['T_kN']:>10.1f}{v['C_kN']:>10.1f}"
              f"{v['yT_mm']:>10.1f}{v['yC_mm']:>10.1f}{v['z_mm']:>10.1f}")
    out["yC_grid"] = yC_grid
    yCs = np.array([v["yC_mm"] for v in yC_grid.values()])
    per_load = {f"{th:.2f}": max(yC_grid[f"{th:.2f}_{dl:.1f}"]["yC_mm"]
                                 for dl in deltas
                                 if f"{th:.2f}_{dl:.1f}" in yC_grid)
                - min(yC_grid[f"{th:.2f}_{dl:.1f}"]["yC_mm"] for dl in deltas
                      if f"{th:.2f}_{dl:.1f}" in yC_grid)
                for th in thetas}
    per_theta = {f"{dl:.1f}": max(yC_grid[f"{th:.2f}_{dl:.1f}"]["yC_mm"]
                                  for th in thetas
                                  if f"{th:.2f}_{dl:.1f}" in yC_grid)
                 - min(yC_grid[f"{th:.2f}_{dl:.1f}"]["yC_mm"] for th in thetas
                       if f"{th:.2f}_{dl:.1f}" in yC_grid)
                 for dl in deltas}
    out["yC_summary"] = {
        "min_mm": float(yCs.min()), "max_mm": float(yCs.max()),
        "mean_mm": float(yCs.mean()), "sd_mm": float(yCs.std()),
        "range_mm": float(yCs.max() - yCs.min()),
        "range_across_load_at_fixed_theta_mm": per_load,
        "range_across_theta_at_fixed_load_mm": per_theta,
        "max_range_across_load_mm": max(per_load.values()),
        "max_range_across_theta_mm": max(per_theta.values())}
    print(f"   y_C runs {yCs.min():.1f} to {yCs.max():.1f} mm over the grid, "
          f"sd {yCs.std():.1f} mm")

    print("\n2. sensitivity of the recovered value to the compression "
          "centroid, and to the reaction arm")
    print(f"  {'state':>10}{'theta_hat':>11}{'measured':>11}{'first order':>13}"
          f"{'arm':>9}{'|dC/dth|':>10}{'r2':>8}")
    sens, curve_out = {}, {}
    for th in thetas:
        for dl in DELTAS_SENS:
            k = f"{th:.2f}_{dl:.1f}"
            if k not in strains:
                continue
            rec, T, z, M_req, slope = curves(prob, strains[k], area, lams[k],
                                             arms[k])
            ok = np.isfinite(rec)
            if ok.sum() >= 3:
                p = np.polyfit(OFFSETS[ok], rec[ok], 1)
                resid = rec[ok] - np.polyval(p, OFFSETS[ok])
                sst = float(np.sum((rec[ok] - rec[ok].mean()) ** 2))
                r2 = 1.0 - float(np.sum(resid ** 2)) / sst if sst else None
                slope_pp = 100.0 * float(p[0])
            else:
                slope_pp, r2 = None, None
            i0 = int(np.argmin(np.abs(OFFSETS)))
            th_hat = rec[i0]
            T_hat = float(np.interp(th_hat, GRID, T)) if np.isfinite(th_hat) \
                else float("nan")
            first = 100.0 * (T_hat / 1e3) / slope
            R = lams[k] * prob.P / 2.0 / 1e3
            v = dict(yC_grid[k])
            v.update(lam=lams[k], arm_mm=arms[k],
                     theta_hat=None if not np.isfinite(th_hat)
                     else float(th_hat),
                     slope_kNm_per_unit_theta=slope,
                     slope_pp_per_mm=slope_pp,
                     first_order_pp_per_mm=first,
                     arm_pp_per_mm=100.0 * (R / 1e3) / slope,
                     r2=r2, n_admissible=int(ok.sum()))
            sens[k] = v
            curve_out[k] = [None if not np.isfinite(r) else float(r)
                            for r in rec]
            print(f"  {k:>10}{'   none' if not np.isfinite(th_hat) else f'{th_hat:>11.4f}'}"
                  f"{'      none' if slope_pp is None else f'{slope_pp:>11.4f}'}"
                  f"{first:>13.4f}{v['arm_pp_per_mm']:>9.4f}{slope:>10.2f}"
                  f"{0.0 if r2 is None else r2:>8.4f}")
    out["sensitivity"] = sens
    out["curves_theta_vs_offset"] = curve_out
    yc_pp = [v["slope_pp_per_mm"] for v in sens.values()
             if v["slope_pp_per_mm"] is not None]
    yc35 = [v["slope_pp_per_mm"] for k, v in sens.items()
            if k.endswith(f"_{DELTA:.1f}") and v["slope_pp_per_mm"] is not None]
    arm35 = [v["arm_pp_per_mm"] for k, v in sens.items()
             if k.endswith(f"_{DELTA:.1f}") and v["slope_pp_per_mm"] is not None]
    arm_all = [v["arm_pp_per_mm"] for v in sens.values()
               if v["slope_pp_per_mm"] is not None]
    out["summary_sensitivity"] = {
        "n_states": len(sens),
        "yC_pp_per_mm_min": min(yc_pp), "yC_pp_per_mm_max": max(yc_pp),
        "yC_pp_per_mm_mean": float(np.mean(yc_pp)),
        "yC_pp_per_mm_delta35_min": min(yc35),
        "yC_pp_per_mm_delta35_max": max(yc35),
        "yC_pp_per_mm_delta35_mean": float(np.mean(yc35)),
        "arm_pp_per_mm_min": min(arm_all), "arm_pp_per_mm_max": max(arm_all),
        "arm_pp_per_mm_delta35_mean": float(np.mean(arm35)),
        "ratio_yC_to_arm_delta35": float(np.mean(yc35) / np.mean(arm35))}
    print(f"   y_C costs {np.mean(yc35):.4f} pp/mm at {DELTA} mm against "
          f"{np.mean(arm35):.4f} for the reaction arm, a ratio of "
          f"{np.mean(yc35) / np.mean(arm35):.3f}")

    k_ref = f"0.20_{DELTA:.1f}"
    yc_trial = [compression_resultant(prob, *strains[k_ref], area, q)[1]
                for q in (0.0, 0.20, 0.40, 0.70)]
    out["yC_drift_with_trial_theta_mm"] = float(max(yc_trial) - min(yc_trial))
    print(f"   y_C moves {out['yC_drift_with_trial_theta_mm']:.2e} mm over "
          f"the trial grid, so displacing it is a pure arm perturbation")

    print(f"\n3. first-order propagation of {NOISE:.0%} strain noise at "
          f"delta = {DELTA} mm, against {N_REAL} realizations")
    print(f"  {'theta':>7}{'full':>9}{'band all':>10}{'band ex':>9}"
          f"{'compression':>13}{'T only':>9}{'share':>8}{'sampled':>9}"
          f"{'n':>4}")
    rng = np.random.default_rng(1)
    rows, paths = {}, {}
    for th in thetas:
        k = f"{th:.2f}_{DELTA:.1f}"
        if k not in strains:
            continue
        cx, cy, ex, ey, gxy = strains[k]
        sd_eps = NOISE * float(np.abs(ex[cy < FD.BAND]).mean())
        slope = sens[k]["slope_kNm_per_unit_theta"]
        z_nom = yC_grid[k]["z_mm"]
        sd = {w: 100.0 * jac_sd(prob, strains[k], area, th, sd_eps, w) / slope
              for w in ("full", "band_all", "band_ex", "compression")}
        sd["T_only"] = 100.0 * jac_sd(prob, strains[k], area, th, sd_eps,
                                      "full", functional="T_only",
                                      z_fixed=z_nom) / slope
        got = []
        for _ in range(N_REAL):
            pert = [v + rng.normal(0.0, sd_eps, v.shape)
                    for v in (ex, ey, gxy)]
            r = FD.recover_band(prob, cx, cy, *pert, area, lams[k],
                                arms[k])[0]
            if np.isfinite(r):
                got.append(r)
        samp = 100.0 * float(np.std(got)) if got else None
        share = (sd["compression"] / sd["full"]) ** 2
        rows[f"{th:.2f}"] = {
            "sd_full_pp": sd["full"],
            "sd_band_all_components_pp": sd["band_all"],
            "sd_band_ex_only_pp": sd["band_ex"],
            "sd_compression_side_pp": sd["compression"],
            "compression_variance_share": share,
            "sd_sampled_pp": samp, "n_admissible": len(got),
            "slope_kNm_per_unit_theta": slope}
        paths[f"{th:.2f}"] = {
            "full": sd["full"], "band_all": sd["band_all"],
            "band_ex": sd["band_ex"], "T_only": sd["T_only"],
            "ratio_full_over_T_only": sd["full"] / sd["T_only"]}
        print(f"  {th:>7.2f}{sd['full']:>9.3f}{sd['band_all']:>10.3f}"
              f"{sd['band_ex']:>9.3f}{sd['compression']:>13.3f}"
              f"{sd['T_only']:>9.3f}{share:>8.3f}"
              f"{-1.0 if samp is None else samp:>9.3f}{len(got):>4d}")
    keys = ("sd_full_pp", "sd_band_all_components_pp", "sd_band_ex_only_pp",
            "sd_compression_side_pp", "compression_variance_share",
            "sd_sampled_pp")
    out["noise_split"] = {
        "delta_mm": DELTA, "n_real": N_REAL, "noise": NOISE, "rows": rows,
        "summary": {kk: [min(r[kk] for r in rows.values() if r[kk] is not None),
                         max(r[kk] for r in rows.values() if r[kk] is not None)]
                    for kk in keys}}
    sh = out["noise_split"]["summary"]["compression_variance_share"]
    print(f"   {100*sh[0]:.0f} to {100*sh[1]:.0f} % of the propagated "
          f"variance enters through the compression side")

    kk = f"0.20_{DELTA:.1f}"
    y = {f"{dl:.1f}": yC_grid[f"0.20_{dl:.1f}"]["yC_mm"] for dl in deltas}
    l_ = {f"{dl:.1f}": lams[f"0.20_{dl:.1f}"] for dl in deltas}
    dy_limit = (y["3.5"] - y["2.0"]) / (l_["3.5"] - l_["2.0"])
    dy_rise = (y["2.0"] - y["1.0"]) / (l_["2.0"] - l_["1.0"])
    paths.update(dyC_dlam_near_limit_mm=dy_limit, dyC_dlam_rising_mm=dy_rise,
                 dyC_per_10pc_load_near_limit_mm=0.1 * lams[kk] * dy_limit,
                 dyC_per_10pc_load_rising_mm=0.1 * lams[kk] * dy_rise)
    out["propagation_paths"] = paths
    print(f"   a 10 % error in the load moves y_C by "
          f"{0.1 * lams[kk] * dy_rise:.1f} mm on the rising branch and "
          f"{0.1 * lams[kk] * dy_limit:.1f} mm at the limit point")

    print("\n4. re-identification with y_C taken from another model")
    base_rec = {f"{th:.2f}": (None if not np.isfinite(sens[f"{th:.2f}_{DELTA:.1f}"]["theta_hat"] or np.nan)
                              else sens[f"{th:.2f}_{DELTA:.1f}"]["theta_hat"])
                for th in thetas if f"{th:.2f}_{DELTA:.1f}" in sens}
    out["reference_recovery_delta3.5"] = base_rec

    def shift_for(dy_by_state, tag):
        res = {}
        for th in thetas:
            k = f"{th:.2f}_{DELTA:.1f}"
            if k not in strains or f"{th:.2f}" not in dy_by_state:
                continue
            off = dy_by_state[f"{th:.2f}"]
            rec, *_ = curves(prob, strains[k], area, lams[k], arms[k],
                             offsets=np.array([off]))
            b = base_rec.get(f"{th:.2f}")
            res[f"{th:.2f}"] = {
                "dyC_mm": off,
                "theta_rec": None if not np.isfinite(rec[0]) else float(rec[0]),
                "shift_pp": (None if (b is None or not np.isfinite(rec[0]))
                             else 100.0 * (float(rec[0]) - b))}
            print(f"   {tag:>12} theta {th:.2f}: dyC {off:+7.2f} mm -> "
                  f"shift {res[f'{th:.2f}']['shift_pp']}")
        return res

    asbuilt = {f"{th:.2f}": (yC_grid[f"0.00_{DELTA:.1f}"]["yC_mm"]
                             - yC_grid[f"{th:.2f}_{DELTA:.1f}"]["yC_mm"])
               for th in thetas if f"{th:.2f}_{DELTA:.1f}" in yC_grid}
    e2e = {"asbuilt": shift_for(asbuilt, "as built")}

    q4_yc = {}
    try:
        import q4_oracle as Q
        from arclength_oracle import Material
        import q4_recovery as Q4
        import os
        zq = np.load(os.environ.get(
            "P4_Q4_FIELDS",
            str(HERE.parent / "oracle" / "q4_fields_theta.npz")))
        meshq = Q.build_q4(Q4.L, Q4.H, Q4.NX, Q4.NY, Q4.A_NOM, 200.0,
                           Q4.P_REF)
        matq = Material(fc=30.0)
        from csfm_constitutive import membrane as membrane_t
        for th in thetas:
            kq = f"u_{th:.2f}_{DELTA:.1f}"
            if kq not in zq.files:
                continue
            u = zq[kq].ravel()
            cxq, cyq, epsq = [], [], []
            for q in meshq.quads:
                xe = meshq.xy[q]
                dofs = np.array([dd for n in q for dd in (2 * n, 2 * n + 1)])
                dNxy, _ = Q.shape_derivs(xe, 0.0, 0.0)
                epsq.append(Q.b_matrix(dNxy) @ u[dofs])
                cxq.append(xe[:, 0].mean()); cyq.append(xe[:, 1].mean())
            cxq, cyq = np.array(cxq), np.array(cyq)
            epsq = np.array(epsq)
            sel = (np.abs(cxq - Q4.X_CUT) < (Q4.L / Q4.NX)) & (cyq >= Q4.BAND)
            t = lambda v: torch.tensor(np.asarray(v, float)).unsqueeze(-1)
            st = membrane_t(t(epsq[sel, 0]), t(epsq[sel, 1]), t(epsq[sel, 2]),
                            t(np.where(cyq[sel] < Q4.BAND,
                                       Q4.RHO_NOM * (1.0 - th), Q4.RHO_MIN)),
                            t(np.full(int(sel.sum()), Q4.RHO_Y)), prob.mat,
                            soften=True)
            sxq = st["sigma_x"].squeeze().numpy()
            w = np.clip(-sxq, 0.0, None)
            q4_yc[f"{th:.2f}"] = float((w * cyq[sel]).sum()
                                       / max(w.sum(), 1e-9))
    except Exception as exc:
        print(f"   q4 element comparison unavailable: {exc}")
    dq4 = {k: q4_yc[k] - yC_grid[f"{k}_{DELTA:.1f}"]["yC_mm"] for k in q4_yc}
    if dq4:
        e2e["q4_element"] = shift_for(dq4, "q4 element")

    alt_yc = {}
    if a.crossmodel:
        from csfm_constitutive import membrane as membrane_t
        for tag, fn in (("alt_model", "fields_crossmodel.npz"),
                        ("alt_model_reg", "fields_crossmodel_reg.npz")):
            zc = np.load(HERE.parent / "oracle" / fn)
            yc = {}
            for th in thetas:
                key = f"40x20_{th:.2f}_{DELTA:.1f}"
                if f"u_{key}" not in zc.files:
                    continue
                if (f"conv_{key}" in zc.files
                        and not bool(np.ravel(zc[f"conv_{key}"])[0])):
                    print(f"   {tag} theta {th:.2f}: excluded, generator "
                          f"short of 4 N")
                    continue
                cxc, cyc, exc, eyc, gxc = element_strains(
                    zc["xy"], zc[f"u_{key}"], FD.NX, FD.NY)
                sel = (np.abs(cxc - FD.X_CUT) < FD.BAND_W) & (cyc >= FD.BAND)
                t = lambda v: torch.tensor(np.asarray(v, float)).unsqueeze(-1)
                st = membrane_t(t(exc[sel]), t(eyc[sel]), t(gxc[sel]),
                                t(np.full(int(sel.sum()), prob.rho_min)),
                                t(np.full(int(sel.sum()),
                                          prob.rho_min + prob.rho_stirrup)),
                                prob.mat, soften=True)
                sxc = st["sigma_x"].squeeze().numpy()
                w = np.clip(-sxc, 0.0, None)
                yc[f"{th:.2f}"] = float((w * cyc[sel]).sum()
                                        / max(w.sum(), 1e-9))
            alt_yc[tag] = yc
            d_alt = {k: v - yC_grid[f"{k}_{DELTA:.1f}"]["yC_mm"]
                     for k, v in yc.items()}
            e2e[tag] = shift_for(d_alt, tag)
            e2e[f"max_abs_shift_pp_{tag}"] = max(
                (abs(v["shift_pp"]) for v in e2e[tag].values()
                 if v["shift_pp"] is not None), default=None)

    cross = {"asbuilt_offset_mm": {k: -v for k, v in asbuilt.items()},
             "alt_model_yC_mm": alt_yc,
             "q4_yC_mm": q4_yc,
             "ref_yC_mm": {f"{th:.2f}": yC_grid[f"{th:.2f}_{DELTA:.1f}"]["yC_mm"]
                           for th in thetas
                           if f"{th:.2f}_{DELTA:.1f}" in yC_grid},
             "d_q4_mm": dq4}
    if not a.crossmodel:
        cross["fixed_crack_families"] = ("skipped: pass --crossmodel to "
                                         "include oracle/fields_crossmodel*")
    out["crossmodel"] = cross

    dy_dth = float(np.polyfit([th for th in thetas
                               if f"{th:.2f}" in asbuilt],
                              [-asbuilt[f"{th:.2f}"] for th in thetas
                               if f"{th:.2f}" in asbuilt], 1)[0])
    e2e.update(
        dyC_dtheta_mm_per_unit=dy_dth,
        dyC_dlam_mm_per_unit_lam=dy_limit,
        dyC_per_10pc_load_mm=0.1 * lams[kk] * dy_limit,
        baseline_measured=base_rec,
        max_abs_shift_pp_asbuilt=max(
            abs(v["shift_pp"]) for v in e2e["asbuilt"].values()
            if v["shift_pp"] is not None),
        max_abs_shift_pp_q4_element=(
            max(abs(v["shift_pp"]) for v in e2e["q4_element"].values()
                if v["shift_pp"] is not None) if "q4_element" in e2e
            else None))
    out["end_to_end"] = e2e

    s20 = sens[f"0.20_{DELTA:.1f}"]
    sens_pp = s20["slope_pp_per_mm"]
    scen = {
        "centroid_known_to_20_mm_same_tolerance_as_the_arm": {
            "yC_offset_mm": 20.0, "pp_by_product": 20.0 * sens_pp,
            "basis": "stated on the same footing as the reaction-arm line"},
        "model_run_as_built_theta_zero": {
            "yC_offset_mm": max(abs(v) for v in asbuilt.values()),
            "pp_by_product": max(abs(v) for v in asbuilt.values()) * sens_pp,
            "pp_end_to_end_max": e2e["max_abs_shift_pp_asbuilt"],
            "basis": "model never told the section loss it is being asked "
                     "to find"},
        "model_told_the_load_to_10_per_cent": {
            "yC_offset_mm": [abs(0.1 * lams[kk] * dy_rise),
                             abs(0.1 * lams[kk] * dy_limit)],
            "pp_by_product": [abs(0.1 * lams[kk] * dy_rise) * sens_pp,
                              abs(0.1 * lams[kk] * dy_limit) * sens_pp],
            "basis": "an additional path for the load error; ill conditioned "
                     "at the reference station because it sits at the limit "
                     "point"}}
    if e2e.get("max_abs_shift_pp_alt_model") is not None:
        off = max(abs(v) for tag in ("alt_model", "alt_model_reg")
                  if tag in alt_yc
                  for v in (np.array(list(alt_yc[tag].values()))
                            - np.array([yC_grid[f"{k}_{DELTA:.1f}"]["yC_mm"]
                                        for k in alt_yc[tag]])))
        scen["model_at_correct_state_alt_forward_model"] = {
            "yC_offset_mm": float(off),
            "pp_by_product": float(off) * sens_pp,
            "pp_end_to_end_max": max(
                e2e[k] for k in ("max_abs_shift_pp_alt_model",
                                 "max_abs_shift_pp_alt_model_reg")
                if e2e.get(k) is not None),
            "basis": "fixed smeared-crack Q4 model, both variants"}
    if dq4:
        scen["model_at_correct_state_element_change"] = {
            "yC_offset_mm": max(abs(v) for v in dq4.values()),
            "pp_by_product": max(abs(v) for v in dq4.values()) * sens_pp,
            "pp_end_to_end_max": e2e["max_abs_shift_pp_q4_element"],
            "basis": "same constitutive on Q4 elements"}
    out["contribution"] = {
        "note": "per cent of the section contributed by a model-supplied "
                "compression centroid, sensitivity times plausible offset, "
                "checked against the end-to-end re-identification",
        "sensitivity_at_theta020_delta35_pp_per_mm": sens_pp,
        "scenarios": scen,
        "comparison": {
            "reaction_arm_sensitivity_pp_per_mm":
                out["summary_sensitivity"]["arm_pp_per_mm_delta35_mean"],
            "reaction_arm_line_pp":
                20.0 * out["summary_sensitivity"]["arm_pp_per_mm_delta35_mean"],
            "ratio_of_sensitivities_yC_over_arm":
                out["summary_sensitivity"]["ratio_yC_to_arm_delta35"],
            "compression_centroid_pp_if_model_state_wrong":
                e2e["max_abs_shift_pp_asbuilt"],
            "compression_centroid_pp_element_change":
                e2e["max_abs_shift_pp_q4_element"]}}

    bs = out["noise_split"]["summary"]
    out["deployments"] = {
        "A_fully_measured_field": {
            "what_is_measured": "full in-plane strain tensor over the whole "
                                "cut depth",
            "random_first_order_pp": bs["sd_full_pp"],
            "random_strain_noise_5pc_pp": bs["sd_sampled_pp"],
            "systematic_lines_pp": {"compression_centroid_from_model": 0.0}},
        "B_axial_strain_plus_model_supplied_compression_side": {
            "what_is_measured": "eps_x along the tie band, plus the applied "
                                "load",
            "random_strain_noise_5pc_pp": bs["sd_band_ex_only_pp"],
            "systematic_lines_pp": {
                "compression_centroid_from_model":
                    out["end_to_end"]["max_abs_shift_pp_q4_element"],
                "compression_centroid_if_model_state_wrong":
                    e2e["max_abs_shift_pp_asbuilt"]},
            "invalid_term": "a random line taken from the full-field case: "
                            f"{100*sh[0]:.0f} to {100*sh[1]:.0f} per cent of "
                            "its variance enters through the compression "
                            "side, which the instrument never touches"}}
    out["caveats"] = [
        "The compression centroid is far more robust than the reaction arm: "
        f"it moves {max(abs(v) for v in dq4.values()):.0f} mm across a change "
        "of element against the 100 mm the reaction arm is wrong by if the "
        "plate center is assumed." if dq4 else
        "The element-change bound could not be computed.",
        f"delta = {DELTA} mm sits at the limit point of the reference "
        f"solver, so dyC/dlambda there is {dy_limit:.0f} mm per unit lambda "
        f"against {dy_rise:.0f} mm on the rising branch; the load-error path "
        "through y_C is quoted as a range for that reason.",
        "y_C is independent of the trial parameter to "
        f"{out['yC_drift_with_trial_theta_mm']:.1e} mm, so displacing it is a "
        "pure lever-arm perturbation and does not contaminate the tie term.",
        "The model-form bounds are self-referential to one degree or another: "
        "the forward models compared here are written in one repository on "
        "identical geometry with the same steel law."]

    dst = Path(a.out) if a.out else out_path(HERE.parent / "figures"
                                             / "lever_arm.json")
    dst.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
