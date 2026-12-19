"""Reference strain fields at known section loss theta on quadrilaterals.

Solves the deep beam on a 40x20 mesh of four-node elements with four
integration points, under displacement control, for theta = 0 to 0.40 and
delta = 2.0, 3.5 and 5.0 mm. The stored file was afterwards re-converged to
a 4 N residual by validation/femu/phaseA_csfm.py, which keeps the output of
this script as oracle/q4_fields_theta_400N.npz.

Writes oracle/q4_fields_theta.npz (displacement, load factor and residual
per theta and delta, with xy and quads).

Run:  python oracle/generate_q4_fields.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import q4_oracle as q
from arclength_oracle import Material

RHO_NOM = 0.012
THETA = [0.0, 0.10, 0.20, 0.30, 0.40]
DELTAS = [2.0, 3.5, 5.0]
NX, NY = 40, 20


def main() -> None:
    mat = Material(fc=30.0)
    mesh = q.build_q4(2000.0, 1000.0, NX, NY, 250.0, 200.0, 800e3)
    out = {"xy": mesh.xy, "quads": mesh.quads,
           "theta_true": np.array(THETA), "deltas": np.array(DELTAS),
           "rho_nom": np.array([RHO_NOM])}
    t0 = time.time()
    for th in THETA:
        for dt in DELTAS:
            u, hist = q.solve_dc(mesh, RHO_NOM * (1.0 - th), mat, 300.0,
                                 800e3, dt, n_steps=max(8, int(dt * 4)),
                                 verbose=False)
            key = f"{th:.2f}_{dt:.1f}"
            out[f"u_{key}"] = u
            out[f"lam_{key}"] = np.array([hist[-1][1]])
            out[f"resid_{key}"] = np.array([hist[-1][2]])
            print(f"  theta={th:.2f}  delta={dt:.1f}  lam={hist[-1][1]:.4f}"
                  f"  resid={hist[-1][2]:.2e}  "
                  f"[{(time.time()-t0)/60:.0f} min]", flush=True)
    np.savez(HERE / "q4_fields_theta.npz", **out)
    print(f"\n-> q4_fields_theta.npz  ({len(THETA)*len(DELTAS)} fields, "
          f"{(time.time()-t0)/60:.0f} min)")


if __name__ == "__main__":
    main()
