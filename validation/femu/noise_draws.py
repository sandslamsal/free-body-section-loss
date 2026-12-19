"""Noisy strain readings of the noise study, stored for every load station.

Replays the seeded generator of scripts/noise_study.py (default_rng(0), loop
order model, imposed state, realization; three perturbations ex, ey, gxy and
one dropout mask per realization), so the 3.5 mm draws equal those of the noise
study; the 1.0, 2.0, 5.0 and 7.0 mm stations are seeded the same way. An
existing file is kept when the regenerated draws are identical.

Reads oracle/fields_theta.npz (400N: oracle/fields_theta_400N.npz).
Writes validation/femu/noise4N_draws.npz and noise4N_draws_<station>.npz, or
noise_draws*.npz for 400N (not shipped; about a minute).

Run:  python validation/femu/noise_draws.py [4N|400N]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P4 = HERE.parent.parent
sys.path.insert(0, str(P4 / "scripts"))
sys.path.insert(0, str(P4 / "oracle"))
sys.path.insert(0, str(HERE))

import figdata as FD
import noise_study as NS
from recover_utils import element_strains

import dataset as DS

SET = DS.from_argv()
FIELDS = DS.oracle("fields_theta.npz", SET)
STATIONS = ["1.0", "2.0", "3.5", "5.0", "7.0"]


def path_for(delta, ds=None):
    return DS.draws(delta, SET if ds is None else ds)


OUT = path_for("3.5")


def draws(d=None, delta="3.5"):
    if d is None:
        d = np.load(FIELDS)
    thetas = [float(t) for t in d["theta_true"]]
    rng = np.random.default_rng(0)
    for mi, model in enumerate(NS.MODELS):
        for ti, th in enumerate(thetas):
            k = f"u_{th:.2f}_{delta}"
            if k not in d.files:
                continue
            lam = float(d[f"lam_{th:.2f}_{delta}"][0])
            cx, cy, ex, ey, gxy = element_strains(d["xy"], d[k], FD.NX, FD.NY)
            scale = float(np.abs(ex[cy < FD.BAND]).mean())
            for j in range(NS.N_REAL):
                sd = 0.05 * scale
                if model == "correlated":
                    pert = [a + NS.correlated(rng, cx, cy, sd)
                            for a in (ex, ey, gxy)]
                else:
                    pert = [a + rng.normal(0.0, sd, a.shape)
                            for a in (ex, ey, gxy)]
                keep = np.ones(cx.size, bool)
                if model == "dropout":
                    keep[rng.choice(cx.size, int(0.15 * cx.size),
                                    replace=False)] = False
                yield mi, ti, j, th, lam, pert, keep


def generate(d, delta):
    """Arrays eps (model, state, realization, 3, element),
    keep (model, state, realization, element) and lam (state).
    """
    nt = len(d["theta_true"])
    eps = np.zeros((len(NS.MODELS), nt, NS.N_REAL, 3, 1600))
    keep = np.ones((len(NS.MODELS), nt, NS.N_REAL, 1600), bool)
    lam = np.zeros(nt)
    for mi, ti, j, th, lm, pert, kp in draws(d, delta):
        eps[mi, ti, j] = np.array(pert)
        keep[mi, ti, j] = kp
        lam[ti] = lm
    return eps, keep, lam


def main():
    d = np.load(FIELDS)
    for delta in STATIONS:
        eps, keep, lam = generate(d, delta)
        f = path_for(delta)
        if f.exists():
            z = np.load(f)
            same = np.array_equal(z["eps"], eps) and \
                np.array_equal(z["keep"], keep)
            print(f"{f.name}: exists, regenerated draws identical: {same}")
            if same:
                continue
        np.savez_compressed(f, eps=eps, keep=keep, lam=lam,
                            theta=np.array(d["theta_true"], float),
                            models=np.array(NS.MODELS), delta=float(delta))
        print(f"-> {f.name}: {eps.shape}")


if __name__ == "__main__":
    main()
