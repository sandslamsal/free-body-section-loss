"""Corbel service state re-solved with a tighter Newton tolerance.

Re-solves the service deflection of one deterioration level with the relative
Newton tolerance at 5e-6 instead of 5e-4, all else as in the generator.

Reads validation/corbel/stored/corbel_level_<i>.npz.
Writes validation/corbel/fields/tight_level_<i>.npz.

Run:  python validation/corbel/tight_service.py <level 0-3>
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "solver"))
from arclength_oracle import build_mesh
from arclength_oracle_crisfield import newton_displacement_control
from corbel_newton import corbel_rho, LEVELS, RHO_NOM

TOL = 5e-6


def main() -> None:
    idx = int(sys.argv[1])
    loss = LEVELS[idx]
    d_s = float(np.load(HERE / "stored" / f"corbel_level_{idx}.npz")["delta"][0])
    prob = corbel_rho(RHO_NOM * (1.0 - loss))
    mesh = build_mesh(prob)
    t0 = time.time()
    pts = newton_displacement_control(prob, mesh, delta_max=d_s, n_steps=4,
                                      newton_tol_rel=TOL, newton_max_iter=200,
                                      verbose=False)
    p = pts[-1]
    np.savez_compressed(HERE / "fields" / f"tight_level_{idx}.npz",
                        u=np.asarray(p.u).reshape(-1, 2), lam=np.array([p.lam]),
                        delta=np.array([p.delta]), resid=np.array([p.resid]),
                        converged=np.array([p.converged]), tol_rel=np.array([TOL]),
                        seconds=np.array([time.time() - t0]))
    print(f"level {idx}: delta {p.delta:.5f}, lam {p.lam:.5f}, resid "
          f"{p.resid:.3f} N, converged {p.converged}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
