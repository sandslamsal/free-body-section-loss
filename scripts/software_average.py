"""Software average of point readings compared with a physical gauge.

On the synthesized bonded-fiber strain profile of scripts/sawtooth.py,
compares the reading of a gauge of length ell with the mean of point
readings at a given pitch over the same window, worst over 24 crack phases,
and repeats the comparison on the smooth band-strain profile along the span.

Reads oracle/fields_theta.npz.
Writes figures/software_average.json.

Run:  python scripts/software_average.py [--ell 260] [--theta 0.40]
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

import sawtooth as SW
import tcm
from problem import DeepBeam
from recover_utils import element_strains, fields_path, out_path

PITCHES = (1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0)
N_PHASE = 24
N_QUAD = 20001


def readings(sig_sr, phi, mat, f_ct, s_r, phase, x0, ell, pitch, n_quad):
    """Gauge average and pitch average of the bar strain at station x0.

    Also returns the number of point readings.
    """
    xq = x0 + (np.arange(n_quad) + 0.5) / n_quad * ell - 0.5 * ell
    n = max(1, int(round(ell / pitch)))
    xs = x0 + (np.arange(n) + 0.5) * pitch - 0.5 * n * pitch
    out = []
    for x in (xq, xs):
        u = (x - phase) / s_r
        xi = np.abs(u - np.round(u)) * s_r
        e = SW.bar_strain(SW.sig_profile(sig_sr, xi, phi, mat, f_ct), mat)
        out.append(float(np.mean(e)))
    return out[0], out[1], n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields",
                    default=str(fields_path(HERE.parent / "oracle"
                                            / "fields_theta.npz")))
    ap.add_argument("--theta", type=float, default=0.40)
    ap.add_argument("--delta", default="3.5")
    ap.add_argument("--ell", type=float, default=260.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    d = np.load(a.fields)
    prob = DeepBeam()
    mat = prob.mat
    f_ct = tcm.f_ctm(mat.fc)
    s_r, phi = SW.spacing(a.theta, prob, f_ct)
    cx, cy, ex, _, _ = element_strains(
        d["xy"], d[f"u_{a.theta:.2f}_{a.delta}"], SW.FD.NX, SW.FD.NY)
    inc = (np.abs(cx - SW.FD.X_CUT) < SW.FD.BAND_W) & (cy < SW.FD.BAND)
    eps_m = float(np.clip(ex[inc], 0.0, None).mean())
    sig_sr = float(tcm.stress_at_crack(np.array([eps_m]), s_r, phi, mat,
                                       f_ct)[0])

    print("A software average over point readings against a physical gauge")
    print("=" * 74)
    print(f"  state theta = {a.theta:.2f}, delta = {a.delta} mm: crack "
          f"spacing {s_r:.1f} mm, bar {phi:.2f} mm, mean band strain "
          f"{eps_m:.3e}, stress at the crack {sig_sr:.1f} MPa")
    print(f"  gauge length {a.ell:.0f} mm, {N_PHASE} crack phases\n")
    print(f"  {'pitch (mm)':>11}{'readings':>10}{'worst error':>14}"
          f"{'mean error':>13}")
    rows = {}
    phases = np.linspace(0.0, s_r, N_PHASE, endpoint=False)
    for pitch in PITCHES:
        errs = []
        for ph in phases:
            phys, soft, n = readings(sig_sr, phi, mat, f_ct, s_r, float(ph),
                                     SW.FD.X_CUT, a.ell, pitch, N_QUAD)
            errs.append(100.0 * abs(soft - phys) / phys)
        rows[f"{pitch:.0f}"] = {"pitch_mm": pitch, "n_readings": n,
                                "worst_err_pct": float(max(errs)),
                                "mean_err_pct": float(np.mean(errs))}
        print(f"  {pitch:>11.0f}{n:>10d}{max(errs):>13.3f} %"
              f"{np.mean(errs):>12.3f} %")

    rows_s = {}
    xs_prof = np.unique(np.round(cx[cy < SW.FD.BAND], 6))
    prof = np.array([ex[cy < SW.FD.BAND][
        np.isclose(cx[cy < SW.FD.BAND], x)].mean() for x in xs_prof])

    def smooth(x):
        return np.interp(x, xs_prof, prof)

    print(f"\n  the same on the smooth band-strain profile, station by "
          f"station along the shear span")
    print(f"  {'pitch (mm)':>11}{'readings':>10}{'worst error':>14}"
          f"{'mean error':>13}")
    stations = np.arange(400.0, 900.1, 10.0)
    for pitch in PITCHES:
        n = max(1, int(round(a.ell / pitch)))
        errs = []
        for x0 in stations:
            xq = x0 + (np.arange(N_QUAD) + 0.5) / N_QUAD * a.ell - 0.5 * a.ell
            xsm = x0 + (np.arange(n) + 0.5) * pitch - 0.5 * n * pitch
            phys = float(smooth(xq).mean())
            errs.append(100.0 * abs(float(smooth(xsm).mean()) - phys) / phys)
        rows_s[f"{pitch:.0f}"] = {"pitch_mm": pitch, "n_readings": n,
                                  "worst_err_pct": float(max(errs)),
                                  "mean_err_pct": float(np.mean(errs))}
        print(f"  {pitch:>11.0f}{n:>10d}{max(errs):>13.3f} %"
              f"{np.mean(errs):>12.3f} %")

    print("\n  a uniform average is linear, so the only error is the "
          "quadrature of the pitch:\n  it falls with the pitch and vanishes "
          "when the pitch divides the gauge into\n  a whole number of "
          "periods of the profile")
    out = {"what": "a software average over point readings against a "
                   "physical gauge of the same length, on the synthesized "
                   "bonded-fibre profile",
           "fields": Path(a.fields).name, "theta": a.theta,
           "delta_mm": float(a.delta), "ell_mm": a.ell,
           "s_rm_mm": s_r, "phi_mm": phi, "eps_mean": eps_m,
           "sig_sr_MPa": sig_sr, "n_phase": N_PHASE, "n_quad": N_QUAD,
           "rows": rows, "rows_smooth_profile": rows_s,
           "stations_mm": [float(stations[0]), float(stations[-1])]}
    dst = Path(a.out) if a.out else out_path(HERE.parent / "figures"
                                             / "software_average.json")
    dst.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
