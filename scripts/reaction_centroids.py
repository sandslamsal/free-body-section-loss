"""Reaction centroid of every stored field.

The centroid is the first moment of the assembled reaction
R = F_int(u, theta) - lambda F_ref over the fixed vertical dofs of the
support. The equilibrium residual of each field is recorded beside it, in N
and as a percentage of the applied load.

Reads oracle/fields_theta.npz, oracle/q4_fields_theta.npz,
oracle/field_60x30_020.npz, oracle/mesh_levels/field_*_020.npz,
oracle/field_asym.npz and oracle/field_asym_sound.npz.
Writes figures/reaction_centroids.json.

Run:  python scripts/reaction_centroids.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "oracle"))

from recover_utils import reaction_centroid, out_path

ORACLE = HERE.parent / "oracle"
OUT = out_path(HERE.parent / "figures" / "reaction_centroids.json")
P_REF = 800.0e3


def resid_of(d, key=None):
    k = "resid" if key is None else f"resid_{key}"
    if k not in d.files:
        return None
    return float(np.ravel(d[k])[0])


def cst_grid(path):
    d = np.load(path)
    rows = {}
    for th in d["theta_true"]:
        for dl in d["deltas"]:
            key = f"{float(th):.2f}_{float(dl):.1f}"
            if f"u_{key}" not in d.files:
                continue
            lam = float(np.ravel(d[f"lam_{key}"])[0])
            c = reaction_centroid(d["xy"], d[f"u_{key}"], float(th), lam)
            r = resid_of(d, key)
            rows[key] = {"centroid_mm": c, "lam": lam, "resid_N": r,
                         "resid_pct_of_applied_load":
                             None if r is None else 100.0 * r / (lam * P_REF)}
    return rows, (float(d["tol_N"]) if "tol_N" in d.files else None)


def single(path, theta, nx=None):
    d = np.load(path)
    lam = float(np.ravel(d["lam"])[0])
    c = reaction_centroid(d["xy"], d["u"], theta, lam)
    r = resid_of(d)
    return {"centroid_mm": c, "lam": lam, "resid_N": r,
            "resid_pct_of_applied_load":
                None if r is None else 100.0 * r / (lam * P_REF),
            "tol_N": float(d["tol_N"]) if "tol_N" in d.files else None}


def q4_grid(path):
    import q4_oracle as Q
    from arclength_oracle import Material
    from q4_recovery import L, H, NX, NY, A_NOM, reaction_centroid as q4_centroid
    d = np.load(path)
    mesh = Q.build_q4(L, H, NX, NY, A_NOM, 200.0, P_REF)
    mat = Material(fc=30.0)
    rows = {}
    for th in d["theta_true"]:
        for dl in d["deltas"]:
            key = f"{float(th):.2f}_{float(dl):.1f}"
            if f"u_{key}" not in d.files:
                continue
            lam = float(np.ravel(d[f"lam_{key}"])[0])
            c = q4_centroid(mesh, d[f"u_{key}"].ravel(), lam, mat, float(th))
            r = resid_of(d, key)
            rows[key] = {"centroid_mm": c, "lam": lam, "resid_N": r,
                         "resid_pct_of_applied_load":
                             None if r is None else 100.0 * r / (lam * P_REF)}
    return rows, (float(d["tol_N"]) if "tol_N" in d.files else None)


def asym(path):
    """Left and right reaction centroids (mm) and reactions (kN) of a two-zone
    field."""
    import two_parameter as TP
    d = np.load(path)
    th = tuple(float(v) for v in d["theta_true"])
    lam = float(np.ravel(d["lam"])[0])
    prob = TP.deepbeam_two(*th)
    mesh = TP.build_mesh(prob)
    left, right = TP.own_arms(d["u"], prob, mesh, lam, *th)
    r = resid_of(d)
    return {"theta_true": list(th), "lam": lam,
            "left_centroid_mm": left, "right_centroid_mm": right,
            "R_left_kN": float(np.ravel(d["R_left_kN"])[0]),
            "R_right_kN": float(np.ravel(d["R_right_kN"])[0]),
            "resid_N": r,
            "resid_pct_of_applied_load":
                None if r is None else 100.0 * r / (lam * P_REF),
            "tol_N": float(d["tol_N"]) if "tol_N" in d.files else None}


def main() -> None:
    out = {"what": "the reaction centroid every identification uses, one per "
                   "stored state, with the field's own equilibrium residual",
           "definition": "first moment over the fixed vertical dofs of the "
                         "support of R = F_int(u, theta) - lambda F_ref "
                         "(recover_utils.reaction_centroid)"}

    rows, tol = cst_grid(ORACLE / "fields_theta.npz")
    out["fields_theta"] = {"tol_N": tol, "states": rows}
    print("fields_theta.npz")
    for k, v in rows.items():
        print(f"  {k:>10}  {v['centroid_mm']:8.2f} mm   lam {v['lam']:.5f}"
              f"   resid {v['resid_N']:.2f} N "
              f"({v['resid_pct_of_applied_load']:.2e} % of the applied load)")

    q4, tol4 = q4_grid(ORACLE / "q4_fields_theta.npz")
    out["q4_fields_theta"] = {"tol_N": tol4, "states": q4}
    print("\nq4_fields_theta.npz")
    for k, v in q4.items():
        print(f"  {k:>10}  {v['centroid_mm']:8.2f} mm   lam {v['lam']:.5f}"
              f"   resid {v['resid_N']:.2f} N")

    print("\nrefinement")
    ref = {"field_60x30_020": single(ORACLE / "field_60x30_020.npz", 0.20)}
    for nx, ny in ((20, 10), (30, 15), (50, 25)):
        p = ORACLE / "mesh_levels" / f"field_{nx}x{ny}_020.npz"
        if p.exists():
            ref[f"field_{nx}x{ny}_020"] = single(p, 0.20)
    for k, v in ref.items():
        rp = v["resid_pct_of_applied_load"]
        print(f"  {k:>20}  {v['centroid_mm']:8.2f} mm   lam {v['lam']:.5f}"
              f"   resid " + ("--" if v["resid_N"] is None
                              else f"{v['resid_N']:.2f} N ({rp:.2e} %)"))
    out["refinement"] = ref

    print("\nasymmetric fields (both supports)")
    asy = {}
    for name in ("field_asym.npz", "field_asym_sound.npz"):
        p = ORACLE / name
        if p.exists():
            asy[name[:-4]] = asym(p)
            v = asy[name[:-4]]
            print(f"  {name:>22}  left {v['left_centroid_mm']:8.2f} mm, "
                  f"right {v['right_centroid_mm']:8.2f} mm   "
                  f"R = ({v['R_left_kN']:.1f}, {v['R_right_kN']:.1f}) kN   "
                  f"resid {v['resid_N']:.2f} N")
    out["asymmetric"] = asy

    pcts = [v["resid_pct_of_applied_load"] for v in rows.values()
            if v["resid_pct_of_applied_load"] is not None]
    out["residual_summary"] = {
        "fields_theta_pct_of_applied_load": [min(pcts), max(pcts)],
        "fields_theta_resid_N": [min(v["resid_N"] for v in rows.values()),
                                 max(v["resid_N"] for v in rows.values())]}
    print(f"\nfields_theta residuals: "
          f"{out['residual_summary']['fields_theta_resid_N'][0]:.2f} to "
          f"{out['residual_summary']['fields_theta_resid_N'][1]:.2f} N, "
          f"{min(pcts):.2e} to {max(pcts):.2e} % of the applied load")

    OUT.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
