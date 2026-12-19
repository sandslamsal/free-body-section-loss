"""Reference strain fields at known section loss theta, across load level.

Solves the deep beam with the consistent-tangent Newton scheme under
displacement control for theta = 0 to 0.40 and load-patch deflections
delta = 1.0 to 7.0 mm. The stored file was afterwards re-converged to a 4 N
residual by validation/femu/phaseA_csfm.py, which keeps the output of this
script as oracle/fields_theta_400N.npz.

Writes oracle/fields_theta.npz, keyed by theta and delta.

Run:  python oracle/generate_fields.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arclength_oracle import build_mesh
from arclength_oracle_crisfield import newton_displacement_control
from oracle_rho_sweep import deepbeam_rho, RHO_NOM

THETA_TRUE = [0.0, 0.10, 0.20, 0.30, 0.40]
DELTAS = [1.0, 2.0, 3.5, 5.0, 7.0]
N_STEPS_PER_MM = 8


def main() -> None:
    here = Path(__file__).resolve().parent
    out, meta = {}, []
    for th in THETA_TRUE:
        prob = deepbeam_rho(RHO_NOM * (1.0 - th))
        mesh = build_mesh(prob)
        for dt in DELTAS:
            n = max(6, int(dt * N_STEPS_PER_MM))
            hist = newton_displacement_control(prob, mesh, delta_max=dt,
                                               n_steps=n, verbose=False)
            last = hist[-1]
            key = f"{th:.2f}_{dt:.1f}"
            out[f"u_{key}"] = np.asarray(last.u).reshape(-1, 2)
            out[f"lam_{key}"] = np.array([last.lam])
            out[f"delta_{key}"] = np.array([last.delta])
            out[f"resid_{key}"] = np.array([last.resid])
            meta.append((th, dt, last.lam))
            print(f"  theta={th:.2f}  delta={last.delta:5.2f} mm  "
                  f"lam={last.lam:.3f}  resid={last.resid:.2e}  "
                  f"conv={last.converged}", flush=True)
    out["xy"] = mesh.xy
    out["theta_true"] = np.array(THETA_TRUE)
    out["deltas"] = np.array(DELTAS)
    out["rho_nom"] = np.array([RHO_NOM])
    np.savez(here / "fields_theta.npz", **out)
    print(f"\n-> fields_theta.npz  ({len(meta)} fields)")


if __name__ == "__main__":
    main()
