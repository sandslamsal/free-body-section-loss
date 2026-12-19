"""Sectional idealization against the free-body form on the same band strain.

The sectional form solves T(theta) 0.85 d = R (x_c - 250), with d = H - band/2
and the reaction at the bearing plate center; the free-body form solves
T(theta) (y_C - y_T) = R (x_c - a) at the reaction centroid a. Band strain,
constitutive map, trial grid and root rule are shared.

Reads oracle/fields_theta.npz (or --fields).
Writes figures/sectional_baseline.json (or --out).

Run:  python scripts/sectional_baseline.py [--delta 3.5] [--arm mm]
          [--plate-center 250]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "oracle"))

import figdata as FD
from problem import DeepBeam
from recover_utils import (bracket_root, element_strains, state_arm,
                           out_path)

GRID = np.linspace(0.0, 0.70, 71)


def sectional_root(prob, cx, cy, ex, ey, gxy, area, lam, z_sect, plate):
    """Root of T(theta) z_sect = R (x_c - plate), the demand (kN m) and T on
    GRID (kN)."""
    M_req = lam * prob.P / 2.0 * (FD.X_CUT - plate) / 1e6
    T = np.array([FD.band_couple(prob, cx, cy, ex, ey, gxy, area, q)[0]
                  for q in GRID])
    f = T * z_sect / 1e3 - M_req
    return bracket_root(f, GRID), M_req, T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields",
                    default=str(HERE.parent / "oracle" / "fields_theta.npz"))
    ap.add_argument("--delta", default="3.5")
    ap.add_argument("--arm", type=float, default=None,
                    help="free-body arm in mm; default: the field's own "
                         "reaction centroid")
    ap.add_argument("--plate-center", type=float, default=250.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    d = np.load(a.fields)
    prob = DeepBeam()
    area = (prob.L / FD.NX) * (prob.H / FD.NY) / 2.0
    d_eff = prob.H - FD.BAND / 2.0
    z_sect = 0.85 * d_eff

    print("The sectional idealization against the free-body form")
    print("=" * 74)
    print(f"  effective depth d = H - band/2 = {d_eff:.1f} mm, "
          f"sectional arm 0.85 d = {z_sect:.2f} mm")
    print(f"  reaction at the plate center, {a.plate_center:.0f} mm; the "
          f"free-body arm is "
          + (f"{a.arm:.1f} mm" if a.arm is not None
             else "each field's own reaction centroid"))
    print(f"\n{'theta':>7}{'z field':>10}{'sectional':>11}{'err pp':>9}"
          f"{'free body':>11}{'err pp':>9}{'arm':>9}")
    rows = {}
    for th in [float(t) for t in d["theta_true"]]:
        k = f"u_{th:.2f}_{a.delta}"
        if k not in d.files:
            continue
        lam = float(np.ravel(d[f"lam_{th:.2f}_{a.delta}"])[0])
        arm = state_arm(d, f"{th:.2f}_{a.delta}", a.arm)
        cx, cy, ex, ey, gxy = element_strains(d["xy"], d[k], FD.NX, FD.NY)
        r_s, M_req_s, T = sectional_root(prob, cx, cy, ex, ey, gxy, area,
                                         lam, z_sect, a.plate_center)
        r_f = FD.recover_band(prob, cx, cy, ex, ey, gxy, area, lam, arm)[0]
        z_field = FD.band_couple(prob, cx, cy, ex, ey, gxy, area, th)[1]
        rows[f"{th:.2f}"] = {
            "theta_true": th, "lam": lam, "arm_mm": arm,
            "z_field_mm": float(z_field), "z_sectional_mm": z_sect,
            "M_req_sectional_kNm": float(M_req_s),
            "sectional": None if not np.isfinite(r_s) else float(r_s),
            "sectional_err_pp": None if not np.isfinite(r_s)
                                else 100.0 * (r_s - th),
            "free_body": None if not np.isfinite(r_f) else float(r_f),
            "free_body_err_pp": None if not np.isfinite(r_f)
                                else 100.0 * (r_f - th),
            "T_intact_kN": float(T[0]),
            "sectional_couple_intact_kNm": float(T[0] * z_sect / 1e3)}
        fmt = lambda v: "     none" if v is None else f"{v:>9.4f}"
        fe = lambda v: "     --" if v is None else f"{v:>+9.2f}"
        print(f"{th:>7.2f}{z_field:>10.1f}{fmt(rows[f'{th:.2f}']['sectional'])}"
              f"{fe(rows[f'{th:.2f}']['sectional_err_pp'])}"
              f"{fmt(rows[f'{th:.2f}']['free_body'])}"
              f"{fe(rows[f'{th:.2f}']['free_body_err_pp'])}{arm:>9.2f}")

    s_err = [abs(v["sectional_err_pp"]) for v in rows.values()
             if v["sectional_err_pp"] is not None]
    f_err = [abs(v["free_body_err_pp"]) for v in rows.values()
             if v["free_body_err_pp"] is not None]
    n_none = sum(v["sectional"] is None for v in rows.values())
    print(f"\n  sectional: mean |error| {np.mean(s_err):.1f} % of the section "
          f"over the {len(s_err)} states with a solution; {n_none} without")
    print(f"  free body: mean |error| {np.mean(f_err):.1f} %, "
          f"{min(f_err):.1f} to {max(f_err):.1f} over {len(f_err)} states")
    out = {"what": "the 0.85 d sectional idealization with the reaction at "
                   "the plate center, against the free-body form on the "
                   "same band strain",
           "fields": Path(a.fields).name, "delta_mm": float(a.delta),
           "d_eff_mm": d_eff, "z_sectional_mm": z_sect,
           "plate_center_mm": a.plate_center,
           "free_body_arm": "own reaction centroid" if a.arm is None
                            else a.arm,
           "states": rows,
           "sectional_mean_abs_err_pp": float(np.mean(s_err)) if s_err
                                        else None,
           "sectional_n_with_solution": len(s_err),
           "sectional_n_without_solution": n_none,
           "free_body_mean_abs_err_pp": float(np.mean(f_err)) if f_err
                                        else None,
           "free_body_abs_err_range_pp": [float(min(f_err)),
                                          float(max(f_err))] if f_err
                                         else None}
    dst = Path(a.out) if a.out else out_path(HERE.parent / "figures"
                                             / "sectional_baseline.json")
    dst.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
