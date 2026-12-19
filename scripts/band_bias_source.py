"""Source of the bias in the band-strain form.

At each stored state, compares the exact cut integral of sigma_x (y - y_T) with
the moment statics requires and with the band couple T z, and computes the
tension carried above the band. The identification is then solved again with
the tension taken from every tensile fiber on the cut.

Reads oracle/fields_theta.npz.
Writes figures/band_bias_source.json.

Run:  python scripts/band_bias_source.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "oracle"))

import figdata as FD
from problem import DeepBeam
from recover_utils import element_strains, state_arm, bracket_root

OUT = HERE.parent / "figures" / "band_bias_source.json"
STATES = ("0.00", "0.10", "0.20", "0.30", "0.40")
DEFL = "3.5"


def parts(prob, d, xy, area, key, theta):
    """Band and web tension (kN), centroids y_T, y_C (mm), band couple T z
    and exact cut moment (kN m) at one trial theta."""
    u = d[f"u_{key}"]
    cx, cy, ex, ey, gxy = element_strains(xy, u, FD.NX, FD.NY)
    sx, ys, dA = FD.cut_quantities(prob, cx, cy, ex, ey, gxy, area, theta)
    inb = ys < FD.BAND
    T_band = float((sx[inb] * dA).sum()) / 1e3
    T_web = float((np.clip(sx[~inb], 0.0, None) * dA).sum()) / 1e3
    wT = np.clip(sx[inb], 0.0, None)
    yT = float((wT * ys[inb]).sum() / max(wT.sum(), 1e-9))
    wC = np.clip(-sx[~inb], 0.0, None)
    yC = float((wC * ys[~inb]).sum() / max(wC.sum(), 1e-9))
    exact = float((sx * dA * (ys - yT)).sum()) / 1e6
    return dict(T_band=T_band, T_web=T_web, yT=yT, yC=yC,
                Tz=T_band * (yC - yT) / 1e3, exact=abs(exact))


def couple_all_tension(prob, d, xy, area, key, theta):
    """Couple T (y_C - y_T) in kN m, with T from every tensile fiber on the
    cut."""
    u = d[f"u_{key}"]
    cx, cy, ex, ey, gxy = element_strains(xy, u, FD.NX, FD.NY)
    sx, ys, dA = FD.cut_quantities(prob, cx, cy, ex, ey, gxy, area, theta)
    wT = np.clip(sx, 0.0, None)
    T = float((wT * dA).sum()) / 1e3
    yT = float((wT * ys).sum() / max(wT.sum(), 1e-9))
    wC = np.clip(-sx, 0.0, None)
    yC = float((wC * ys).sum() / max(wC.sum(), 1e-9))
    return T * (yC - yT) / 1e3


def main() -> None:
    prob = DeepBeam()
    d = np.load(FD.FIELDS)
    xy = d["xy"]
    area = float((prob.L / FD.NX) * (prob.H / FD.NY) / 2.0)
    grid = np.linspace(0.0, 0.70, 141)
    rows = []
    for th in STATES:
        key = f"{th}_{DEFL}"
        lam = float(np.asarray(d[f"lam_{key}"]).ravel()[0])
        arm = state_arm(d, key)
        M_req = lam * prob.P / 2.0 * (FD.X_CUT - arm) / 1e6
        p = parts(prob, d, xy, area, key, float(th))
        f_band = np.array([FD.band_couple(
            prob, *element_strains(xy, d[f"u_{key}"], FD.NX, FD.NY),
            area, g)[2] - M_req for g in grid])
        f_all = np.array([couple_all_tension(prob, d, xy, area, key, g) - M_req
                          for g in grid])
        r_band = bracket_root(f_band, grid)
        r_all = bracket_root(f_all, grid)
        rows.append(dict(
            theta=float(th), lam=lam, arm_mm=arm, M_req_kNm=M_req,
            exact_kNm=p["exact"], Tz_kNm=p["Tz"],
            exact_over_Mreq=p["exact"] / M_req,
            shortfall_kNm=p["exact"] - p["Tz"],
            T_band_kN=p["T_band"], T_web_kN=p["T_web"],
            rec_band=None if r_band != r_band else r_band,
            rec_all_tension=None if r_all != r_all else r_all,
            err_band_pp=None if r_band != r_band else 100 * (r_band - float(th)),
            err_all_pp=None if r_all != r_all else 100 * (r_all - float(th))))
        print(f"  theta {th}: exact/M_req {p['exact']/M_req:.3f}, "
              f"T_web {p['T_web']:.1f} kN, band err "
              f"{'none' if r_band != r_band else f'{100*(r_band-float(th)):+.1f}'} pp, "
              f"all-tension err "
              f"{'none' if r_all != r_all else f'{100*(r_all-float(th)):+.1f}'} pp")
    det = [r for r in rows if r["theta"] > 0]
    out = dict(
        what="source of the band-strain bias: statics, the form of the "
             "measured quantity, or the tension the band cannot see",
        exact_over_Mreq_range=[min(r["exact_over_Mreq"] for r in rows),
                               max(r["exact_over_Mreq"] for r in rows)],
        T_web_kN_range=[min(r["T_web_kN"] for r in rows),
                        max(r["T_web_kN"] for r in rows)],
        shortfall_kNm_range=[min(r["shortfall_kNm"] for r in rows),
                             max(r["shortfall_kNm"] for r in rows)],
        err_band_pp_range=[min(r["err_band_pp"] for r in det),
                           max(r["err_band_pp"] for r in det)],
        err_all_pp_range=[min(r["err_all_pp"] for r in det),
                          max(r["err_all_pp"] for r in det)],
        rows=rows)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"  wrote {OUT}")


if __name__ == "__main__":
    main()
