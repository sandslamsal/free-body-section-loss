"""Model-updating forward paths re-converged to a 4 N residual.

Every state of every loose-tolerance path (191 trial values, 56 stations to
7 mm) is re-converged at its own prescribed deflection from its stored
displacement with reconv_core.newton_generic; paths are not re-traced.

Reads validation/femu/grid/loose/theta_*.npz.
Writes validation/femu/grid/r4N/theta_*.npz.

Run:  python validation/femu/phaseB_grid.py [n_workers]
"""
from __future__ import annotations

import sys
import time
from multiprocessing import Pool

import numpy as np

import reconv_core as RC
from femu_grid import THETA_GRID, fname
from oracle_rho_sweep import deepbeam_rho, RHO_NOM

TOL = 4.0
WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 8


def job(th):
    f = fname("r4N", th)
    if f.exists():
        return th, None, None
    z = np.load(fname("loose", th))
    mesh, kern, fixed, patch = RC.cst(deepbeam_rho(RHO_NOM * (1.0 - th)))
    t = time.time()
    U, L, R, C, I = [], [], [], [], []
    for k, dl in enumerate(z["delta"]):
        u, lam, rn, cv, nit = RC.newton_generic(kern.internal, kern.tangent,
                                                fixed, patch, z["u"][k],
                                                float(dl), TOL)
        U.append(u); L.append(lam); R.append(rn); C.append(cv); I.append(nit)
    dt = time.time() - t
    np.savez_compressed(f, theta=th, delta=z["delta"], lam=np.array(L),
                        resid=np.array(R), conv=np.array(C),
                        iters=np.array(I), u=np.array(U), wall_s=dt,
                        lam_loose=z["lam"], resid_loose=z["resid"])
    return th, dt, int((~np.array(C)).sum())


def main():
    (RC.HERE / "grid" / "r4N").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n = 0
    with Pool(WORKERS) as pool:
        for th, dt, nbad in pool.imap_unordered(job, list(THETA_GRID)):
            n += 1
            if dt is not None:
                print(f"  theta {th:+.3f}: {dt:5.0f} s, {nbad} of 56 states "
                      f"short of 4 N   [{n}/{len(THETA_GRID)}, "
                      f"{(time.time() - t0) / 60:.1f} min]", flush=True)
    print(f"r4N: {len(THETA_GRID)} paths, wall {(time.time() - t0) / 60:.1f} "
          f"min on {WORKERS} workers")


if __name__ == "__main__":
    main()
