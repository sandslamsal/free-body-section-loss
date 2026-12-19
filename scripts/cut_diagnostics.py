"""Sectional resultants on vertical cuts from element stresses.

At each cut station, integrates sigma_x and tau_xy over the depth and
compares the shear, axial force and moment with statics, together with the
tension and compression that cancel in the axial sum. Also compares the
assembled-force recovery with the constrained bearing dofs excluded and
included.

Reads oracle/fields_theta.npz.
Writes figures/cut_diagnostics.json.

Run:  python scripts/cut_diagnostics.py [--fields FILE] [--delta 3.5]
          [--arm MM] [--out FILE]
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

from arclength_oracle import build_mesh
from csfm_constitutive import membrane
from identify import rho_x_of_theta
from oracle_rho_sweep import deepbeam_rho, RHO_NOM
from problem import DeepBeam
from recover_nodal import internal_forces, THETA_MAX
from recover_utils import element_strains, state_arm, out_path

NX, NY = 40, 20
BAND = 150.0
STATIONS = tuple(float(x) for x in range(400, 901, 50))
CLEAR = (350.0, 900.0)
X_CUT = 700.0


def cut_stresses(prob, cx, cy, ex, ey, gxy, theta, x_cut, half):
    """sigma_x and tau_xy (MPa) of the elements in the column at x_cut, their
    y coordinates and their number."""
    sel = np.abs(cx - x_cut) < half
    X = torch.tensor(cx[sel]).unsqueeze(-1)
    Y = torch.tensor(cy[sel]).unsqueeze(-1)
    st = membrane(torch.tensor(ex[sel]).unsqueeze(-1),
                  torch.tensor(ey[sel]).unsqueeze(-1),
                  torch.tensor(gxy[sel]).unsqueeze(-1),
                  rho_x_of_theta(prob, X, Y, torch.tensor(float(theta))),
                  prob.rho_y(X, Y), prob.mat, soften=True)
    return (st["sigma_x"].squeeze().numpy(), st["tau_xy"].squeeze().numpy(),
            cy[sel], int(sel.sum()))


def station(prob, cx, cy, ex, ey, gxy, theta, lam, arm, x_cut):
    """Sectional resultants at one station, in kN and kN m."""
    half = prob.L / NX / 2.0 + 1e-6
    sx, txy, ys, n = cut_stresses(prob, cx, cy, ex, ey, gxy, theta, x_cut,
                                  half)
    dy = prob.H / NY
    n_col = max(1, int(round(n / NY)))
    dA = dy * prob.t / n_col
    N = float((sx * dA).sum()) / 1e3
    V = float((txy * dA).sum()) / 1e3
    M = float((sx * (ys - prob.H / 2.0) * dA).sum()) / 1e6
    tens = float((np.clip(sx, 0.0, None) * dA).sum()) / 1e3
    comp = float((np.clip(-sx, 0.0, None) * dA).sum()) / 1e3
    R = lam * prob.P / 2.0 / 1e3
    M_req = R * (x_cut - arm) / 1e3
    return {"x_mm": x_cut, "N_kN": N, "V_kN": V, "M_kNm": M,
            "tension_kN": tens, "compression_kN": comp,
            "R_kN": R, "M_req_kNm": M_req,
            "shear_err_pct": 100.0 * (abs(V) - R) / R,
            "moment_offset_kNm": abs(M) - M_req,
            "axial_over_tension_pct": 100.0 * N / max(tens, 1e-9)}


def bearing_cost(u, prob, mesh, lam, x_cut=X_CUT):
    """Recovered theta with the bearing's constrained dofs excluded and
    included in the band sum; None where there is no root."""
    def g(theta, keep_fixed):
        F = internal_forces(u, prob, mesh, theta) - lam * mesh.F_ref
        fixed = np.asarray(mesh.fixed, bool)
        tot = 0.0
        for n in range(mesh.n_node):
            if mesh.xy[n, 1] < BAND and mesh.xy[n, 0] < x_cut:
                if keep_fixed or not fixed[2 * n]:
                    tot += F[2 * n]
        return tot / 1e3

    out = {}
    for tag, keep in (("excluded", False), ("included", True)):
        g0, g7 = g(0.0, keep), g(THETA_MAX, keep)
        out[tag] = (None if g0 * g7 > 0
                    else -g0 / (g7 - g0) * THETA_MAX)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields",
                    default=str(HERE.parent / "oracle" / "fields_theta.npz"))
    ap.add_argument("--delta", default="3.5")
    ap.add_argument("--arm", type=float, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    d = np.load(a.fields)
    prob = DeepBeam()
    thetas = [float(t) for t in d["theta_true"]]

    print("Sectional resultants from element stresses, station by station")
    print("=" * 78)
    rows, bear = {}, {}
    for th in thetas:
        k = f"u_{th:.2f}_{a.delta}"
        if k not in d.files:
            continue
        lam = float(np.ravel(d[f"lam_{th:.2f}_{a.delta}"])[0])
        arm = state_arm(d, f"{th:.2f}_{a.delta}", a.arm)
        cx, cy, ex, ey, gxy = element_strains(d["xy"], d[k], NX, NY)
        st = [station(prob, cx, cy, ex, ey, gxy, th, lam, arm, x)
              for x in STATIONS]
        rows[f"{th:.2f}"] = {"arm_mm": arm, "lam": lam, "stations": st}
        print(f"\n  theta = {th:.2f}, arm {arm:.2f} mm, R = {st[0]['R_kN']:.1f} kN")
        print(f"  {'x (mm)':>8}{'N (kN)':>10}{'V (kN)':>10}{'shear err':>11}"
              f"{'M (kN m)':>11}{'M_req':>10}{'offset':>10}"
              f"{'tension':>10}{'compression':>13}")
        for s in st:
            print(f"  {s['x_mm']:>8.0f}{s['N_kN']:>10.1f}{s['V_kN']:>10.1f}"
                  f"{s['shear_err_pct']:>10.1f} %{s['M_kNm']:>11.1f}"
                  f"{s['M_req_kNm']:>10.1f}{s['moment_offset_kNm']:>10.1f}"
                  f"{s['tension_kN']:>10.1f}{s['compression_kN']:>13.1f}")

        prob_s = deepbeam_rho(RHO_NOM * (1.0 - th))
        mesh = build_mesh(prob_s)
        b = bearing_cost(d[k].ravel(), prob_s, mesh, lam)
        bear[f"{th:.2f}"] = b
        if b["excluded"] is not None and b["included"] is not None:
            print(f"    assembled form: theta_hat {b['excluded']:.4f} with "
                  f"the bearing dofs excluded, {b['included']:.4f} with them "
                  f"included ({100 * (b['included'] - b['excluded']):+.1f} "
                  f"points of section)")

    print("\n" + "=" * 78)
    print(f"the cut at x = {X_CUT:.0f} mm, every stored state")
    print(f"  {'theta':>7}{'delta':>7}{'N (kN)':>10}{'V (kN)':>10}"
          f"{'shear err':>11}{'M offset':>11}{'tension':>10}"
          f"{'compression':>13}")
    strip = {}
    for th in thetas:
        for dl in [float(x) for x in d["deltas"]]:
            k = f"u_{th:.2f}_{dl:.1f}"
            if k not in d.files:
                continue
            lam = float(np.ravel(d[f"lam_{th:.2f}_{dl:.1f}"])[0])
            arm = state_arm(d, f"{th:.2f}_{dl:.1f}", a.arm)
            cx, cy, ex, ey, gxy = element_strains(d["xy"], d[k], NX, NY)
            v = station(prob, cx, cy, ex, ey, gxy, th, lam, arm, X_CUT)
            v["arm_mm"] = arm
            strip[f"{th:.2f}_{dl:.1f}"] = v
            print(f"  {th:>7.2f}{dl:>7.1f}{v['N_kN']:>10.1f}{v['V_kN']:>10.1f}"
                  f"{v['shear_err_pct']:>10.1f} %{v['moment_offset_kNm']:>11.1f}"
                  f"{v['tension_kN']:>10.1f}{v['compression_kN']:>13.1f}")

    allst = [s for r in rows.values() for s in r["stations"]
             if CLEAR[0] < s["x_mm"] < CLEAR[1]]
    shear = [abs(s["shear_err_pct"]) for s in allst]
    axial = [abs(s["N_kN"]) for s in allst]
    offs = [s["moment_offset_kNm"] for s in allst]
    tens = [s["tension_kN"] for s in allst]
    shift = [100.0 * (b["included"] - b["excluded"]) for b in bear.values()
             if b["excluded"] is not None and b["included"] is not None]
    print("\n" + "=" * 78)
    print(f"  shear recovered to within {max(shear):.1f} % "
          f"(range {min(shear):.1f} to {max(shear):.1f})")
    print(f"  axial resultant, which must vanish: {min(axial):.0f} to "
          f"{max(axial):.0f} kN")
    print(f"  moment offset: {np.mean(offs):.0f} kN m on average, "
          f"{min(offs):.0f} to {max(offs):.0f} across stations and states")
    print(f"  the axial sum cancels {min(tens):.0f} to {max(tens):.0f} kN of "
          f"tension against as much compression")
    if shift:
        print(f"  including the bearing dofs shifts the recovered value by "
              f"{min(shift):+.1f} to {max(shift):+.1f} points of section")

    sN = [abs(v["N_kN"]) for v in strip.values()]
    sT = [v["tension_kN"] for v in strip.values()]
    sS = [abs(v["shear_err_pct"]) for v in strip.values()]
    sM = [v["moment_offset_kNm"] for v in strip.values()]
    print(f"\n  at x = {X_CUT:.0f} mm over all stored states: axial "
          f"{min(sN):.0f} to {max(sN):.0f} kN, tension {min(sT):.0f} to "
          f"{max(sT):.0f} kN, shear within {max(sS):.1f} %, moment offset "
          f"{min(sM):.0f} to {max(sM):.0f} kN m")

    out = {"what": "sectional resultants from element stresses on a cut, and "
                   "what the bearing's constrained dofs would do to the "
                   "assembled form",
           "fields": Path(a.fields).name, "delta_mm": float(a.delta),
           "arm": "own reaction centroid" if a.arm is None else a.arm,
           "stations_mm": list(STATIONS),
           "states": rows, "bearing_dofs": bear,
           "cut_station_every_state": strip,
           "cut_station_summary": {
               "axial_kN_range": [min(sN), max(sN)],
               "tension_kN_range": [min(sT), max(sT)],
               "shear_err_pct_max": max(sS),
               "moment_offset_kNm_range": [min(sM), max(sM)]},
           "summary": {
               "shear_err_pct_range": [min(shear), max(shear)],
               "axial_kN_range": [min(axial), max(axial)],
               "moment_offset_kNm_range": [min(offs), max(offs)],
               "moment_offset_kNm_mean": float(np.mean(offs)),
               "tension_kN_range": [min(tens), max(tens)],
               "bearing_shift_pp_range": ([min(shift), max(shift)]
                                          if shift else None)}}
    dst = Path(a.out) if a.out else out_path(HERE.parent / "figures"
                                             / "cut_diagnostics.json")
    dst.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
