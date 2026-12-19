"""Re-convergence of stored equilibrium states to a tighter Newton tolerance.

A state is re-solved at its own prescribed load-patch deflection from its
stored displacement by damped Newton with a central-difference tangent, on
the triangle kernels of fast_kernels.py or the quadrilateral kernels below.
The membrane map has no history, so a state depends on (theta, delta) alone.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

HERE = Path(__file__).resolve().parent
P4 = HERE.parent.parent
sys.path.insert(0, str(P4 / "oracle"))
sys.path.insert(0, str(P4 / "scripts"))
sys.path.insert(0, str(HERE))

from fast_kernels import Kernels

P_REF = 800.0e3


def newton_generic(f_int, k_tan, fixed, patch_y, u0, delta, tol_N,
                   max_iter=3000, lm_tries=25, mu0=1e-3):
    """Damped Newton at a fixed load-patch deflection delta (mm).

    Returns (u, lam, resid_N, converged, iters).
    """
    prescribed = fixed.copy()
    prescribed[patch_y] = True
    free = ~prescribed
    u = np.array(u0, float).ravel().copy()
    u[fixed] = 0.0
    u[patch_y] = -float(delta)
    mu = mu0
    F = f_int(u)
    rn = float(np.linalg.norm(F[free]))
    nit = 0
    converged = rn < tol_N
    while not converged and nit < max_iter:
        nit += 1
        K_T, F = k_tan(u)
        Kff = K_T[free][:, free]
        dscale = float(np.abs(Kff.diagonal()).mean()) or 1.0
        accepted = False
        for _ in range(lm_tries):
            A = Kff + diags(mu * dscale * np.ones(Kff.shape[0]))
            du = spsolve(A.tocsc(), -F[free])
            u_try = u.copy()
            u_try[free] = u[free] + du
            F_try = f_int(u_try)
            rn_try = float(np.linalg.norm(F_try[free]))
            if np.isfinite(rn_try) and rn_try < rn:
                accepted = True
                mu = max(mu * 0.5, 1e-8)
                break
            mu *= 3.0
        if not accepted:
            break
        u, F, rn = u_try, F_try, rn_try
        converged = rn < tol_N
    F = f_int(u)
    lam = -float(F[patch_y].sum()) / P_REF
    return u, lam, float(np.linalg.norm(F[free])), converged, nit


def cst(prob):
    from arclength_oracle import build_mesh
    mesh = build_mesh(prob)
    kern = Kernels(prob, mesh)
    patch_y = np.array([2 * n + 1 for n in mesh.load_dofs])
    return mesh, kern, np.asarray(mesh.fixed, bool), patch_y


class Q4Kernels:
    """Vectorized oracle/q4_oracle.py equations: Q4 elements, 2 by 2 Gauss.

    rho_x is rho_tie for element centroids below `band` and rho_min above.
    """

    def __init__(self, mesh, rho_tie, mat, t=300.0, band=150.0,
                 rho_min=0.0010, rho_y=0.0025):
        import q4_oracle as Q

        class _P:
            pass
        p = _P()
        p.mat, p.thickness = mat, t

        class _M:
            tris, B, area, ndof = [], [], [], mesh.ndof
        self.base = Kernels(p, _M())
        self.mesh = mesh
        ne = mesh.quads.shape[0]
        self.dofs = np.empty((ne, 8), dtype=np.int64)
        self.dofs[:, 0::2] = 2 * mesh.quads
        self.dofs[:, 1::2] = 2 * mesh.quads + 1
        B = np.empty((4, ne, 3, 8))
        W = np.empty((4, ne))
        for k, (xi, eta) in enumerate(Q.GAUSS):
            for e in range(ne):
                dNxy, detJ = Q.shape_derivs(mesh.xy[mesh.quads[e]], xi, eta)
                B[k, e] = Q.b_matrix(dNxy)
                W[k, e] = detJ * t
        self.B, self.W = B, W
        yc = mesh.xy[mesh.quads][:, :, 1].mean(axis=1)
        self.rx = np.where(yc < band, rho_tie, rho_min)
        self.ry = np.full(ne, rho_y)
        self.ndof = mesh.ndof
        self._ri = np.repeat(self.dofs, 8, axis=1).ravel()
        self._ci = np.tile(self.dofs, (1, 8)).ravel()

    def _sig(self, eps):
        return self.base.sigma(eps[:, 0], eps[:, 1], eps[:, 2],
                               self.rx, self.ry)

    def internal(self, u):
        U = u[self.dofs]
        F = np.zeros(self.ndof)
        for k in range(4):
            eps = np.einsum("eij,ej->ei", self.B[k], U)
            fe = np.einsum("eji,ej->ei", self.B[k], self._sig(eps)) \
                * self.W[k][:, None]
            F += np.bincount(self.dofs.ravel(), weights=fe.ravel(),
                             minlength=self.ndof)
        return F

    def tangent(self, u, h=1e-7):
        U = u[self.dofs]
        Ke = np.zeros((self.dofs.shape[0], 8, 8))
        F = np.zeros(self.ndof)
        for k in range(4):
            eps = np.einsum("eij,ej->ei", self.B[k], U)
            sig = self._sig(eps)
            D = np.empty((eps.shape[0], 3, 3))
            for j in range(3):
                ep = eps.copy(); ep[:, j] += h
                em = eps.copy(); em[:, j] -= h
                D[:, :, j] = (self._sig(ep) - self._sig(em)) / (2 * h)
            Ke += np.einsum("eki,ekl,elj->eij", self.B[k], D, self.B[k]) \
                * self.W[k][:, None, None]
            fe = np.einsum("eji,ej->ei", self.B[k], sig) * self.W[k][:, None]
            F += np.bincount(self.dofs.ravel(), weights=fe.ravel(),
                             minlength=self.ndof)
        K = coo_matrix((Ke.ravel(), (self._ri, self._ci)),
                       shape=(self.ndof, self.ndof)).tocsr()
        return K, F


def q4(rho_tie):
    import q4_oracle as Q
    from arclength_oracle import Material
    mesh = Q.build_q4(2000.0, 1000.0, 40, 20, 250.0, 200.0, 800e3)
    kern = Q4Kernels(mesh, rho_tie, Material(fc=30.0))
    patch_y = np.array([2 * n + 1 for n in mesh.load_nodes])
    return mesh, kern, np.asarray(mesh.fixed, bool), patch_y


def strip_change(xy, u_old, u_new, nx=40, ny=20):
    """Largest and rms strain change over the strip |x - 700| < 50 mm.

    In per cent of the mean |ex| in the strip's tie band (y < 150 mm) of the
    old field; returns (max, rms, scale).
    """
    from recover_utils import element_strains
    cx, cy, *e0 = element_strains(xy, np.asarray(u_old).reshape(-1, 2), nx, ny)
    _, _, *e1 = element_strains(xy, np.asarray(u_new).reshape(-1, 2), nx, ny)
    dxc = 2000.0 / nx
    strip = np.abs(cx - 700.0) < max(50.0, dxc / 2.0 + 1e-9)
    band = strip & (cy < 150.0)
    scale = float(np.abs(e0[0][band]).mean())
    d = np.concatenate([(e1[i] - e0[i])[strip] for i in range(3)])
    return (100.0 * float(np.abs(d).max()) / scale,
            100.0 * float(np.sqrt(np.mean(d * d))) / scale, scale)
