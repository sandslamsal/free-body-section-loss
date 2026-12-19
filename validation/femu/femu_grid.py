"""Forward load paths of the reference solver on a grid of trial section loss.

For each trial theta the displacement-controlled path is traced to 7 mm in
0.125 mm steps and every converged state is stored, one file per theta, so an
interrupted run resumes. Grid 'loose' uses the generating Newton tolerance
5e-4 P_ref (400 N) on theta from -0.70 to 0.70; 'tight' uses 5e-6 P_ref (4 N)
on -0.30 to 0.50 at 0.01.

Writes validation/femu/grid/<loose|tight>/theta_<value>.npz (not shipped;
several hours on 10 worker processes).

Run:  python validation/femu/femu_grid.py <loose|tight> [theta_lo theta_hi]
"""
from __future__ import annotations

import sys
import time
from multiprocessing import Pool

import numpy as np

import femu_forward as FF

DELTA_MAX = 7.0
THETA_GRID = np.unique(np.r_[np.round(np.arange(-0.70, -0.10, 0.02), 3),
                             np.round(np.arange(-0.10, 0.70 + 1e-9, 0.005), 3)])
TIGHT_GRID = np.round(np.arange(-0.30, 0.50 + 1e-9, 0.01), 3)
TOLS = {"loose": FF.GEN_TOL_REL, "tight": 5e-6}
WORKERS = 10


def fname(tol, th):
    return FF.HERE / "grid" / tol / f"theta_{th:+.3f}.npz"


def job(args):
    tol, th = args
    f = fname(tol, th)
    if f.exists():
        return th, None
    t = time.time()
    p = FF.trace(float(th), DELTA_MAX, tol_rel=TOLS[tol])
    dt = time.time() - t
    np.savez_compressed(
        f, theta=th, delta=np.array([q["delta"] for q in p]),
        lam=np.array([q["lam"] for q in p]),
        resid=np.array([q["resid"] for q in p]),
        conv=np.array([q["converged"] for q in p]),
        iters=np.array([q["iters"] for q in p]),
        u=np.array([q["u"] for q in p]), wall_s=dt)
    return th, dt


def main():
    tol = sys.argv[1]
    thetas = THETA_GRID if tol == "loose" else TIGHT_GRID
    if len(sys.argv) > 2:
        lo, hi = float(sys.argv[2]), float(sys.argv[3])
        thetas = thetas[(thetas >= lo - 1e-9) & (thetas <= hi + 1e-9)]
    (FF.HERE / "grid" / tol).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    done = 0
    with Pool(WORKERS) as pool:
        for th, dt in pool.imap_unordered(job, [(tol, t) for t in thetas]):
            done += 1
            if dt is not None:
                print(f"  {tol} theta {th:+.3f}: {dt:.0f} s   "
                      f"[{done}/{len(thetas)}, {(time.time() - t0) / 60:.1f} min]",
                      flush=True)
    print(f"{tol}: {len(thetas)} paths, wall {(time.time() - t0) / 60:.1f} min "
          f"on {WORKERS} workers")


if __name__ == "__main__":
    main()
