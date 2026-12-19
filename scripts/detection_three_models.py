"""Probability of detection under three strain error models.

Draws 200 noisy copies of each stored field at 3.5 mm under independent
noise, a 260 mm gauge-length average and an isotropic exponential
covariance, on one random stream. The threshold is the 95th percentile of
the recovered value over all sound-tie draws, a draw with no root counted
as zero; the share of draws with a root is also recorded.

Reads oracle/fields_theta.npz and figures/sound_margin.json (written by
scripts/sound_margin.py).
Writes figures/pod.json.

Run:  python scripts/detection_three_models.py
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
from gauge_length_noise import gauge_average, gauge_noise
from noise_study import correlated
from problem import DeepBeam
from recover_utils import (element_strains, state_arm, fields_path,
                           out_path)

FIELDS = fields_path(HERE.parent / "oracle" / "fields_theta.npz")
OUT = out_path(HERE.parent / "figures" / "pod.json")
SOUND = out_path(HERE.parent / "figures" / "sound_margin.json")

DELTA, N_REAL, NOISE, PFA = "3.5", 200, 0.05, 0.05
ELL = 260.0
MODELS = ("independent", "gauge length", "isotropic")


def perturb(model, rng, cx, cy, ex, ey, gxy, sd):
    """One draw of the measured strains (ex, ey, gxy) under the named error
    model; sd is the noise standard deviation."""
    if model == "gauge length":
        base = [gauge_average(cx, cy, ex, ELL), ey, gxy]
        return [b + gauge_noise(rng, cx, cy, sd, ELL) for b in base]
    if model == "isotropic":
        return [a + correlated(rng, cx, cy, sd) for a in (ex, ey, gxy)]
    return [a + rng.normal(0.0, sd, a.shape) for a in (ex, ey, gxy)]


def main() -> None:
    d = np.load(FIELDS)
    prob = DeepBeam()
    area = (prob.L / FD.NX) * (prob.H / FD.NY) / 2.0
    thetas = [float(t) for t in d["theta_true"]]
    rng = np.random.default_rng(2)
    band = json.loads(SOUND.read_text())["sound_scatter"]
    out = {}

    print("Detection under three error models, one stream, one convention")
    print("=" * 68)
    for model in MODELS:
        k = f"u_0.00_{DELTA}"
        lam = float(d[f"lam_0.00_{DELTA}"][0])
        arm0 = state_arm(d, f"0.00_{DELTA}")
        cx, cy, ex, ey, gxy = element_strains(d["xy"], d[k], FD.NX, FD.NY)
        sd = NOISE * float(np.abs(ex[cy < FD.BAND]).mean())

        sound, n_sound_root = [], 0
        for _ in range(N_REAL):
            r = FD.recover_band(prob, cx, cy,
                                *perturb(model, rng, cx, cy, ex, ey, gxy, sd),
                                area, lam, arm0)[0]
            n_sound_root += bool(np.isfinite(r))
            sound.append(r if np.isfinite(r) else 0.0)
        sound = np.array(sound)
        thr = float(np.quantile(sound, 1.0 - PFA))
        rooted = n_sound_root / N_REAL

        pods = {}
        rooted_by_state = {"0.00": rooted}
        lo, hi = band[model]["p05"], band[model]["p95"]
        no_root = {}
        for th in thetas:
            if th == 0.0:
                continue
            kk = f"u_{th:.2f}_{DELTA}"
            lamd = float(d[f"lam_{th:.2f}_{DELTA}"][0])
            armd = state_arm(d, f"{th:.2f}_{DELTA}")
            cxd, cyd, exd, eyd, gd = element_strains(d["xy"], d[kk],
                                                     FD.NX, FD.NY)
            hits = 0
            n_root = 0
            unclipped = []
            for _ in range(N_REAL):
                r, grid, f, _ = FD.recover_band(prob, cxd, cyd,
                                                *perturb(model, rng, cxd, cyd,
                                                         exd, eyd, gd, sd),
                                                area, lamd, armd)
                n_root += bool(np.isfinite(r))
                hits += bool(np.isfinite(r) and r > thr)
                if not np.isfinite(r):
                    unclipped.append(float(f[0] / -np.polyfit(grid, f, 1)[0]))
            pods[f"{th:.2f}"] = hits / N_REAL
            rooted_by_state[f"{th:.2f}"] = n_root / N_REAL
            u = np.array(unclipped)
            no_root[f"{th:.2f}"] = {"n": int(u.size),
                                    "above_sound_band": int((u > hi).sum()),
                                    "inside_sound_band": int(((u >= lo) & (u <= hi)).sum()),
                                    "below_sound_band": int((u < lo).sum())}

        out[model] = {"threshold": thr, "pod": pods,
                      "rooted": rooted_by_state,
                      "no_root": no_root,
                      "sound_mean": float(sound.mean()),
                      "sound_sd": float(sound.std()),
                      "sound_rooted": rooted,
                      "sound": [float(v) for v in sound]}
        print(f"  {model:>13}: threshold {100*thr:5.1f} pp   "
              + "  ".join(f"P({k})={v:.2f}" for k, v in pods.items()))

    a = out["independent"]["pod"]["0.10"]
    g = out["gauge length"]["pod"]["0.10"]
    i = out["isotropic"]["pod"]["0.10"]
    print(f"\n  at ten per cent loss the representative case is {g:.2f}, "
          f"between {i:.2f} and {a:.2f}")
    out["_meta"] = {
        "convention": "95th percentile of the recovered value over all "
                      "sound-tie draws, a draw admitting no root counted as "
                      "zero; not the root-conditional mean of the noise table",
        "n_real": N_REAL, "pfa": PFA, "noise": NOISE, "ell_mm": ELL,
        "arm_mm": {f"{t:.2f}": state_arm(d, f"{t:.2f}_{DELTA}")
                   for t in thetas},
        "arm_rule": "each recovery at the reaction centroid of its own field",
        "standing": {"independent": "lower bound, no instrument delivers it",
                     "gauge length": "representative for a bonded fiber",
                     "isotropic": "upper bound, correlates across the depth"}}
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
