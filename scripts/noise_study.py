"""Section loss recovered under three measurement-noise models.

Fifty realizations per state at 5 % noise, scaled by the mean band strain:
independent Gaussian, exponential covariance with a 150 mm correlation length,
and independent with 15 % of the gauges removed. figdata.py caches the same
realizations.

Reads oracle/fields_theta.npz.

Run:  python scripts/noise_study.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "oracle"))

import figdata as FD
from problem import DeepBeam
from recover_utils import element_strains, state_arm, fields_path

FIELDS = fields_path(HERE.parent / "oracle" / "fields_theta.npz")
DELTA, N_REAL, CORR_LEN = "3.5", 50, 150.0
MODELS = ("independent", "correlated", "dropout")


def correlated(rng, cx, cy, sd):
    """One draw of an exponential-covariance field on 400 sampled elements,
    mapped to every element by nearest neighbor."""
    n = cx.size
    idx = rng.choice(n, size=min(n, 400), replace=False)
    d2 = ((cx[idx, None] - cx[None, idx]) ** 2
          + (cy[idx, None] - cy[None, idx]) ** 2)
    K = np.exp(-np.sqrt(d2) / CORR_LEN) + 1e-8 * np.eye(idx.size)
    L = np.linalg.cholesky(K)
    z = L @ rng.standard_normal(idx.size)
    from scipy.spatial import cKDTree
    _, nn = cKDTree(np.c_[cx[idx], cy[idx]]).query(np.c_[cx, cy])
    return sd * z[nn]


def run_models(d=None):
    """Recovered theta, shape (model, state, realization), NaN where no
    root. One generator seeded once, so figdata.py gets the same draws."""
    if d is None:
        d = np.load(FIELDS)
    prob = DeepBeam()
    area = (prob.L / FD.NX) * (prob.H / FD.NY) / 2.0
    thetas = [float(t) for t in d["theta_true"]]
    rng = np.random.default_rng(0)
    rec = np.full((len(MODELS), len(thetas), N_REAL), np.nan)
    for mi, model in enumerate(MODELS):
        for ti, th in enumerate(thetas):
            k = f"u_{th:.2f}_{DELTA}"
            if k not in d.files:
                continue
            lam = float(d[f"lam_{th:.2f}_{DELTA}"][0])
            arm = state_arm(d, f"{th:.2f}_{DELTA}")
            cx, cy, ex, ey, gxy = element_strains(d["xy"], d[k], FD.NX, FD.NY)
            scale = float(np.abs(ex[cy < FD.BAND]).mean())
            for j in range(N_REAL):
                sd = 0.05 * scale
                if model == "correlated":
                    pert = [a + correlated(rng, cx, cy, sd)
                            for a in (ex, ey, gxy)]
                else:
                    pert = [a + rng.normal(0.0, sd, a.shape)
                            for a in (ex, ey, gxy)]
                keep = np.ones(cx.size, bool)
                if model == "dropout":
                    keep[rng.choice(cx.size, int(0.15 * cx.size),
                                    replace=False)] = False
                rec[mi, ti, j] = FD.recover_band(
                    prob, cx[keep], cy[keep], pert[0][keep], pert[1][keep],
                    pert[2][keep], area, lam, arm)[0]
    return np.array(thetas), rec


def main() -> None:
    d = np.load(FIELDS)
    print(f"{N_REAL} realizations, 5 % noise, correlation length "
          f"{CORR_LEN:.0f} mm, 15 % dropout\n")
    thetas, rec = run_models(d)
    print(f"{'model':>13}" + "".join(f"{f'th={t:.2f}':>14}" for t in thetas))
    for mi, model in enumerate(MODELS):
        cells = []
        for ti, th in enumerate(thetas):
            if f"u_{th:.2f}_{DELTA}" not in d.files:
                cells.append("--"); continue
            got = rec[mi, ti][np.isfinite(rec[mi, ti])]
            if got.size:
                cells.append(f"{got.mean():.3f}+-{got.std():.3f}")
            else:
                cells.append("none")
        print(f"{model:>13}" + "".join(f"{c:>14}" for c in cells), flush=True)
    print("\nfigdata.py caches "
          "the same realizations for the recovery figure.")


if __name__ == "__main__":
    main()
