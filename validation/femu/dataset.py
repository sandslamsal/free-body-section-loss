"""Paths of the stored fields and noise draws of the 400 N and 4 N data sets.

The 400N set is the fields as first generated (Newton residual up to 400 N),
oracle/<name>_400N.npz, with validation/femu/noise_draws*.npz; the 4N set is
the same states re-converged to 4 N, oracle/<name>.npz, with
noise4N_draws*.npz. Grids 'loose' and 'tight' use the 400N set, all others the
4N set.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P4 = HERE.parent.parent


def for_grid(tol):
    return "400N" if tol in ("loose", "tight") else "4N"


def oracle(name, ds):
    p = P4 / "oracle" / name
    return p if ds == "4N" else p.with_name(p.stem + "_400N.npz")


def draws(delta, ds):
    base = "noise_draws" if ds == "400N" else "noise4N_draws"
    return HERE / (f"{base}.npz" if delta == "3.5" else f"{base}_{delta}.npz")


def from_argv(default="4N"):
    for a in sys.argv[1:]:
        if a in ("400N", "4N"):
            return a
    return default
