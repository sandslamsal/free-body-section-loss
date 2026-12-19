"""Reaction centroid under a compression-only support.

Re-solves the states theta = 0, 0.20 and 0.40 at 3.5 mm with an active set
on the support: nodes with a tensile reaction are released and the solve is
repeated until the set stops changing. Compares the centroid with that of
the bilateral fields.

Reads oracle/fields_theta.npz.

Run:  python scripts/unilateral.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "oracle"))

from arclength_oracle import build_mesh
from oracle_rho_sweep import deepbeam_rho, RHO_NOM
from recover_utils import state_arm, fields_path
import fast_solve as FS

DELTA = 3.5


def support_nodes(mesh):
    return [n for n in range(mesh.n_node)
            if mesh.fixed[2 * n + 1] and mesh.xy[n, 0] < 600.0]


def centroid(xs, rs):
    return float((xs * rs).sum() / rs.sum())


def main() -> None:
    d = np.load(fields_path(HERE.parent / "oracle" / "fields_theta.npz"))
    for th in (0.0, 0.20, 0.40):
        prob = deepbeam_rho(RHO_NOM * (1.0 - th))
        mesh = build_mesh(prob)
        released: set[int] = set()
        for sweep in range(6):
            m = build_mesh(prob)
            for n in released:
                m.fixed[2 * n + 1] = False
            u, lam_s, resid, cv = FS.solve_dc(prob, m, DELTA,
                                              max(6, int(DELTA * 8)),
                                              fixed=m.fixed)
            assert cv, (th, sweep, resid)
            from recover_nodal import internal_forces
            R = internal_forces(u, prob, m, th) - lam_s * m.F_ref
            act = [n for n in support_nodes(mesh) if n not in released]
            xs = np.array([m.xy[n, 0] for n in act])
            rs = np.array([R[2 * n + 1] / 1e3 for n in act])
            tensile = [n for n, r in zip(act, rs) if r < -1.0]
            if not tensile:
                break
            released |= set(tensile)
        keep = np.array([m.xy[n, 0] for n in act])
        vals = np.array([R[2 * n + 1] / 1e3 for n in act])
        print(f"theta = {th:.2f}, {sweep + 1} active-set sweeps, "
              f"{len(released)} node(s) released")
        for x, r in zip(keep, vals):
            print(f"    x = {x:5.0f} mm   {r:+8.1f} kN")
        bil = state_arm(d, f"{th:.2f}_{DELTA:.1f}")
        print(f"    total {vals.sum():.1f} kN, centroid "
              f"{centroid(keep, vals):.1f} mm   "
              f"(bilateral gives {bil:.1f} mm at theta = {th:.2f}; "
              f"residual {resid:.2f} N, lambda {lam_s:.4f})\n", flush=True)


if __name__ == "__main__":
    main()
