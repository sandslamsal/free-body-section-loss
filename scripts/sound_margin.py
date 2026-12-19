"""Linearized section loss without the clip at zero, on the sound tie.

Computes theta_tilde = [C(0) - M_req] / |dC/dtheta| on the sound field
under the three noise models of scripts/detection_three_models.py, for
inconsistent readings (reaction at the plate center, reaction centroid off
by 20 mm, load off by 10 %) and on the noiseless deteriorated states.

Reads oracle/fields_theta.npz.
Writes figures/sound_margin.json.

Run:  python scripts/sound_margin.py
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
from detection_three_models import DELTA, ELL, MODELS, N_REAL, NOISE, perturb
from problem import DeepBeam
from recover_utils import element_strains, state_arm, fields_path, out_path

FIELDS = fields_path(HERE.parent / "oracle" / "fields_theta.npz")
OUT = out_path(HERE.parent / "figures" / "sound_margin.json")
PLATE_CENTER_MM = 250.0


def theta_tilde(prob, cx, cy, ex, ey, gxy, area, lam, arm):
    """Linearized solution without the clip at zero, and the clipped root
    (None if no root)."""
    root, grid, f, _ = FD.recover_band(prob, cx, cy, ex, ey, gxy, area, lam, arm)
    slope = np.polyfit(grid, f, 1)[0]
    return float(f[0] / -slope), (float(root) if np.isfinite(root) else None)


def main() -> None:
    d = np.load(FIELDS)
    prob = DeepBeam()
    area = (prob.L / FD.NX) * (prob.H / FD.NY) / 2.0
    thetas = [float(t) for t in d["theta_true"]]
    out = {"what": "linearized solution theta_tilde = [C(0) - M_req]/|dC/dtheta| "
                   "on the sound field: its scatter under noise, and its value "
                   "for readings that are inconsistent rather than sound",
           "delta_mm": DELTA, "noise": NOISE, "n_real": N_REAL, "ell_mm": ELL}

    k = f"u_0.00_{DELTA}"
    lam = float(d[f"lam_0.00_{DELTA}"][0])
    arm0 = state_arm(d, f"0.00_{DELTA}")
    cx, cy, ex, ey, gxy = element_strains(d["xy"], d[k], FD.NX, FD.NY)
    sd = NOISE * float(np.abs(ex[cy < FD.BAND]).mean())

    tt0, root0 = theta_tilde(prob, cx, cy, ex, ey, gxy, area, lam, arm0)
    out["sound_noiseless"] = {"theta_tilde": tt0, "root": root0, "arm_mm": arm0}

    rng = np.random.default_rng(2)
    scatter = {}
    for model in MODELS:
        vals = []
        for _ in range(N_REAL):
            tt, _ = theta_tilde(prob, cx, cy,
                                *perturb(model, rng, cx, cy, ex, ey, gxy, sd),
                                area, lam, arm0)
            vals.append(tt)
        v = np.array(vals)
        scatter[model] = {"mean": float(v.mean()), "sd": float(v.std()),
                          "p05": float(np.quantile(v, 0.05)),
                          "p95": float(np.quantile(v, 0.95)),
                          "min": float(v.min()), "max": float(v.max()),
                          "share_below_zero": float((v < 0).mean())}
        print(f"{model:>13}: theta_tilde on the sound tie {100*v.mean():+.1f} "
              f"+- {100*v.std():.1f} %  (5th {100*np.quantile(v,0.05):+.1f}, "
              f"95th {100*np.quantile(v,0.95):+.1f}); below zero in "
              f"{100*(v<0).mean():.0f} % of draws")
    out["sound_scatter"] = scatter

    cases = {"arm at plate center": dict(arm=PLATE_CENTER_MM, lam=lam),
             "arm 20 mm short": dict(arm=arm0 - 20.0, lam=lam),
             "arm 20 mm long": dict(arm=arm0 + 20.0, lam=lam),
             "load +10 %": dict(arm=arm0, lam=1.10 * lam),
             "load -10 %": dict(arm=arm0, lam=0.90 * lam)}
    incons = {}
    for name, c in cases.items():
        tt, root = theta_tilde(prob, cx, cy, ex, ey, gxy, area, c["lam"], c["arm"])
        incons[name] = {"theta_tilde": tt, "root": root, **c}
        print(f"{name:>20}: theta_tilde {100*tt:+.1f} %  root {root}")
    out["inconsistent_readings"] = incons

    det = {}
    for th in thetas:
        if th == 0.0:
            continue
        kk = f"u_{th:.2f}_{DELTA}"
        lamd = float(d[f"lam_{th:.2f}_{DELTA}"][0])
        armd = state_arm(d, f"{th:.2f}_{DELTA}")
        cxd, cyd, exd, eyd, gd = element_strains(d["xy"], d[kk], FD.NX, FD.NY)
        tt, root = theta_tilde(prob, cxd, cyd, exd, eyd, gd, area, lamd, armd)
        det[f"{th:.2f}"] = {"theta_tilde": tt, "root": root}
        print(f"  imposed {th:.2f}: theta_tilde {tt:+.3f}, root {root}")
    out["deteriorated_noiseless"] = det

    out["rule"] = {m: {"lower_limit_pct": 100.0 * scatter[m]["p05"]} for m in MODELS}
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
