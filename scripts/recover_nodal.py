"""Identification of section loss from assembled internal forces.

Solves g(theta) = 0, where g is the x component of
F_int(u, theta) - lambda F_ref summed over the tie-band nodes left of the
cut. g is affine in theta, so the root follows from g(0) and g(0.70).
Prints the recovered value and the error for every stored state.

Reads oracle/fields_theta.npz.

Run:  python scripts/recover_nodal.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "oracle"))
from arclength_oracle import build_mesh, membrane
from oracle_rho_sweep import deepbeam_rho, RHO_NOM

THETA_MAX = 0.70


def internal_forces(u: np.ndarray, prob, mesh, theta: float) -> np.ndarray:
    """Assembled internal force vector in N, with the tie-band reinforcement
    ratio set to RHO_NOM (1 - theta)."""
    F = np.zeros(mesh.ndof)
    t = prob.thickness
    band, rho_min = 150.0, 0.0010
    for e, (nodes, rx, ry) in enumerate(mesh.tris):
        B = mesh.B[e]
        dofs = np.array([2 * nodes[0], 2 * nodes[0] + 1,
                         2 * nodes[1], 2 * nodes[1] + 1,
                         2 * nodes[2], 2 * nodes[2] + 1])
        eps = B @ u[dofs]
        yc = mesh.xy[list(nodes), 1].mean()
        rx_t = RHO_NOM * (1.0 - theta) if yc < band else rho_min
        sig, _, _ = membrane(eps[0], eps[1], eps[2], rx_t, ry, prob.mat)
        F[dofs] += (B.T @ np.asarray(sig).ravel()) * mesh.area[e] * t
    return F


def band_imbalance(u, prob, mesh, theta, lam, x_cut=700.0) -> float:
    """x component of F_int - lambda F_ref summed over the free tie-band nodes
    left of x_cut, in kN; zero at the theta that generated u."""
    F_int = internal_forces(u, prob, mesh, theta)
    F_ext = lam * mesh.F_ref
    R = F_int - F_ext
    fixed = np.asarray(mesh.fixed, dtype=bool)
    nodes = [n for n in range(mesh.n_node)
             if mesh.xy[n, 1] < 150.0 and mesh.xy[n, 0] < x_cut
             and not fixed[2 * n]]
    return float(sum(R[2 * n] for n in nodes)) / 1e3


def main() -> None:
    d = np.load(HERE.parent / "oracle" / "fields_theta.npz")
    print("Recovery against assembled internal forces\n")
    print(f"{'delta':>6}{'theta true':>11}{'g(0)':>10}{'g(0.7)':>10}"
          f"{'theta rec':>11}{'error':>9}")
    errs = {}
    for dt in d["deltas"]:
        e_list = []
        for th in d["theta_true"]:
            key = f"{th:.2f}_{dt:.1f}"
            if f"u_{key}" not in d:
                continue
            u = d[f"u_{key}"].ravel()
            lam = float(d[f"lam_{key}"][0])
            prob = deepbeam_rho(RHO_NOM * (1.0 - float(th)))
            mesh = build_mesh(prob)
            g0 = band_imbalance(u, prob, mesh, 0.0, lam)
            g7 = band_imbalance(u, prob, mesh, THETA_MAX, lam)
            if g0 * g7 > 0:
                print(f"{dt:>6.1f}{th:>11.2f}{g0:>10.2f}{g7:>10.2f}"
                      f"{'none':>11}{'--':>9}")
                continue
            th_rec = -g0 / (g7 - g0) * THETA_MAX
            e = th_rec - float(th)
            e_list.append(abs(e))
            print(f"{dt:>6.1f}{th:>11.2f}{g0:>10.2f}{g7:>10.2f}"
                  f"{th_rec:>11.3f}{e:>+9.3f}")
        errs[float(dt)] = e_list
    print(f"\n{'delta (mm)':>12}{'recovered':>11}{'mean |err| (pp)':>18}")
    for dt, e in errs.items():
        m = f"{np.mean(e)*100:.2f}" if e else "--"
        print(f"{dt:>12.1f}{len(e):>11d}{m:>18}")


if __name__ == "__main__":
    main()
