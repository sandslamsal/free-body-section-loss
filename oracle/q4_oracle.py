"""Displacement-controlled CSFM reference solver on four-node quadrilaterals.

Same deep-beam problem, materials and membrane law as arclength_oracle.py,
on Q4 elements with 2x2 Gauss integration.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arclength_oracle import membrane

GP = 1.0 / np.sqrt(3.0)
GAUSS = [(-GP, -GP), (GP, -GP), (GP, GP), (-GP, GP)]


@dataclass
class Q4Mesh:
    nx: int
    ny: int
    xy: np.ndarray
    quads: np.ndarray
    ndof: int
    fixed: np.ndarray
    F_ref: np.ndarray
    load_nodes: list


def build_q4(L, H, nx, ny, a, bearing, P_ref):
    nnx, nny = nx + 1, ny + 1
    xs = np.linspace(0, L, nnx)
    ys = np.linspace(0, H, nny)
    xy = np.array([[x, y] for y in ys for x in xs])
    nid = lambda i, j: j * nnx + i
    quads = np.array([[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
                      for j in range(ny) for i in range(nx)])
    ndof = 2 * len(xy)
    fixed = np.zeros(ndof, bool)
    half = bearing / 2.0
    for n in range(len(xy)):
        x, y = xy[n]
        if y < 1e-9 and abs(x - a) <= half + 1e-9:
            fixed[2 * n] = fixed[2 * n + 1] = True
        if y < 1e-9 and abs(x - (L - a)) <= half + 1e-9:
            fixed[2 * n + 1] = True
    load_nodes = [n for n in range(len(xy))
                  if abs(xy[n, 1] - H) < 1e-9
                  and abs(xy[n, 0] - L / 2) <= half + 1e-9]
    F_ref = np.zeros(ndof)
    for n in load_nodes:
        F_ref[2 * n + 1] -= P_ref / len(load_nodes)
    return Q4Mesh(nx, ny, xy, quads, ndof, fixed, F_ref, load_nodes)


def shape_derivs(xe, xi, eta):
    """dN/dx, dN/dy (2x4) and the Jacobian determinant at one Gauss point."""
    dN = 0.25 * np.array([[-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)],
                          [-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]])
    J = dN @ xe
    detJ = np.linalg.det(J)
    return np.linalg.solve(J, dN), detJ


def b_matrix(dNxy):
    B = np.zeros((3, 8))
    B[0, 0::2] = dNxy[0]
    B[1, 1::2] = dNxy[1]
    B[2, 0::2] = dNxy[1]
    B[2, 1::2] = dNxy[0]
    return B


def element_state(u_e, xe, rho_x, rho_y, mat, t):
    """Internal force (8,) and tangent (8, 8) of one Q4 element."""
    fe = np.zeros(8)
    ke = np.zeros((8, 8))
    for xi, eta in GAUSS:
        dNxy, detJ = shape_derivs(xe, xi, eta)
        B = b_matrix(dNxy)
        eps = B @ u_e
        sig, D, _ = membrane(eps[0], eps[1], eps[2], rho_x, rho_y, mat)
        w = detJ * t
        fe += B.T @ np.asarray(sig).ravel() * w
        ke += B.T @ np.asarray(D) @ B * w
    return fe, ke


def assemble(u, mesh, prob_rho, mat, t, band=150.0, rho_min=0.0010,
             rho_y=0.0025):
    """Global internal force and tangent; tie ratio prob_rho below y = band,
    rho_min above."""
    F = np.zeros(mesh.ndof)
    K = np.zeros((mesh.ndof, mesh.ndof))
    for q in mesh.quads:
        xe = mesh.xy[q]
        dofs = np.array([2 * q[0], 2 * q[0] + 1, 2 * q[1], 2 * q[1] + 1,
                         2 * q[2], 2 * q[2] + 1, 2 * q[3], 2 * q[3] + 1])
        yc = xe[:, 1].mean()
        rx = prob_rho if yc < band else rho_min
        fe, ke = element_state(u[dofs], xe, rx, rho_y, mat, t)
        F[dofs] += fe
        K[np.ix_(dofs, dofs)] += ke
    return F, K


def solve_dc(mesh, rho_tie, mat, t, P_ref, delta, n_steps=20,
             tol=1e-3, max_it=60, verbose=False):
    """Damped Newton under displacement control to patch deflection delta.

    Returns u and a list of (delta, load factor, residual) per step."""
    u = np.zeros(mesh.ndof)
    pres = np.array([2 * n + 1 for n in mesh.load_nodes])
    free = ~mesh.fixed.copy()
    free[pres] = False
    hist = []
    for k in range(1, n_steps + 1):
        d = -delta * k / n_steps
        u[pres] = d
        mu = 1e-4
        for it in range(max_it):
            F, K = assemble(u, mesh, rho_tie, mat, t)
            r = -F[free]
            nr = np.linalg.norm(r)
            if nr < tol * max(1.0, P_ref * 1e-3):
                break
            Kff = K[np.ix_(free, free)]
            Kff = Kff + mu * np.diag(np.diag(Kff) + 1e-9)
            try:
                du = np.linalg.solve(Kff, r)
            except np.linalg.LinAlgError:
                mu *= 10
                continue
            u_try = u.copy()
            u_try[free] += du
            F2, _ = assemble(u_try, mesh, rho_tie, mat, t)
            if np.linalg.norm(F2[free]) < nr:
                u = u_try
                mu = max(mu * 0.5, 1e-8)
            else:
                mu *= 4
        lam = -F[pres].sum() / P_ref
        hist.append((float(-d), float(lam), float(nr)))
        if verbose:
            print(f"  step {k:2d}  delta={-d:6.2f}  lam={lam:.4f}  "
                  f"resid={nr:.2e}", flush=True)
    return u, hist
