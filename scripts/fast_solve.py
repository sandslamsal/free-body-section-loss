"""Vectorized reference solver with re-convergence to a 4 N residual.

Rotating-crack membrane map and constant-strain triangles of the reference
solver, solved by damped Newton under load-patch deflection control; the
final state is re-converged to TOL_N = 4 N.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

P_REF = 800.0e3
TOL_N = 4.0


class Kernels:
    """Element arrays, stress, internal force and tangent of one mesh."""

    def __init__(self, prob, mesh):
        self.prob, self.mesh = prob, mesh
        mat = prob.mat
        self.eta_fc = mat.eta * mat.fc
        self.eps_c2 = mat.eps_c2
        self.Es, self.fy, self.ft = mat.Es, mat.fy, mat.ft
        self.eps_y = mat.eps_y
        self.esh = (mat.ft - mat.fy) / (mat.eps_u - mat.eps_y)
        n = len(mesh.tris)
        self.dofs = np.empty((n, 6), dtype=np.int64)
        self.rx = np.empty(n)
        self.ry = np.empty(n)
        for e, (nodes, rx, ry) in enumerate(mesh.tris):
            self.dofs[e] = [2 * nodes[0], 2 * nodes[0] + 1,
                            2 * nodes[1], 2 * nodes[1] + 1,
                            2 * nodes[2], 2 * nodes[2] + 1]
            self.rx[e], self.ry[e] = rx, ry
        self.B = np.array(mesh.B)
        self.vol = np.array(mesh.area) * prob.thickness
        self.ndof = mesh.ndof
        self._ri = np.repeat(self.dofs, 6, axis=1).ravel()
        self._ci = np.tile(self.dofs, (1, 6)).ravel()

    def _comp(self, e, fce):
        e = np.maximum(0.0, e)
        return np.where(e >= self.eps_c2, fce,
                        fce * (1.0 - (1.0 - e / self.eps_c2) ** 2))

    def _steel(self, eps):
        s = np.abs(eps)
        mag = np.where(s <= self.eps_y, self.Es * s,
                       np.minimum(self.ft,
                                  self.fy + self.esh * (s - self.eps_y)))
        return np.sign(eps) * mag

    def sigma(self, ex, ey, gxy, rx=None, ry=None):
        rx = self.rx if rx is None else rx
        ry = self.ry if ry is None else ry
        eav = 0.5 * (ex + ey)
        rad = np.hypot(0.5 * (ex - ey), 0.5 * gxy)
        e1, e2 = eav + rad, eav - rad
        th = 0.5 * np.arctan2(gxy, ex - ey)
        c, s = np.cos(th), np.sin(th)
        both = (e1 < 0.0) & (e2 < 0.0)
        one = (~both) & (e2 < 0.0)
        e1p = np.maximum(0.0, e1)
        kc2 = np.where(e1p <= 0.0, 1.0,
                       np.minimum(1.0, 1.0 / (0.8 + 140.0 * e1p)))
        sc1 = np.where(both, -self._comp(-e1, self.eta_fc), 0.0)
        sc2 = np.where(both, -self._comp(-e2, self.eta_fc),
                       np.where(one, -self._comp(-e2, self.eta_fc * kc2),
                                0.0))
        c2, s2, cs = c * c, s * s, c * s
        sx = c2 * sc1 + s2 * sc2 + rx * self._steel(ex)
        sy = s2 * sc1 + c2 * sc2 + ry * self._steel(ey)
        txy = cs * sc1 - cs * sc2
        return np.stack([sx, sy, txy], axis=1)

    def strains(self, u):
        return np.einsum("eij,ej->ei", self.B, u[self.dofs])

    def internal(self, u):
        eps = self.strains(u)
        sig = self.sigma(eps[:, 0], eps[:, 1], eps[:, 2])
        fe = np.einsum("eji,ej->ei", self.B, sig) * self.vol[:, None]
        return np.bincount(self.dofs.ravel(), weights=fe.ravel(),
                           minlength=self.ndof)

    def tangent(self, u, h=1e-7):
        eps = self.strains(u)
        sig = self.sigma(eps[:, 0], eps[:, 1], eps[:, 2])
        D = np.empty((eps.shape[0], 3, 3))
        for j in range(3):
            ep = eps.copy(); ep[:, j] += h
            em = eps.copy(); em[:, j] -= h
            D[:, :, j] = (self.sigma(ep[:, 0], ep[:, 1], ep[:, 2])
                          - self.sigma(em[:, 0], em[:, 1], em[:, 2])) / (2 * h)
        Ke = np.einsum("eki,ekl,elj->eij", self.B, D, self.B) \
            * self.vol[:, None, None]
        K = coo_matrix((Ke.ravel(), (self._ri, self._ci)),
                       shape=(self.ndof, self.ndof)).tocsr()
        fe = np.einsum("eji,ej->ei", self.B, sig) * self.vol[:, None]
        F = np.bincount(self.dofs.ravel(), weights=fe.ravel(),
                        minlength=self.ndof)
        return K, F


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


def _patch(mesh):
    return np.array([2 * n + 1 for n in mesh.load_dofs])


def reconverge(prob, mesh, u, delta, fixed=None, tol_N=TOL_N,
               max_iter=3000):
    """Re-converge one state to tol_N at its own deflection.

    Returns (u, lam, resid_N, converged).
    """
    kern = Kernels(prob, mesh)
    fx = np.asarray(mesh.fixed if fixed is None else fixed, bool)
    u2, lam, rn, cv, _ = newton_generic(kern.internal, kern.tangent, fx,
                                        _patch(mesh), np.asarray(u, float),
                                        delta, tol_N, max_iter=max_iter)
    return u2, lam, rn, cv


def solve_dc(prob, mesh, delta_max, n_steps, fixed=None, tol_N=TOL_N):
    """Deflection ramp at 400 N per-step tolerance, then the end to tol_N.

    `fixed` overrides the support mask. Returns (u, lam, resid_N, converged).
    """
    kern = Kernels(prob, mesh)
    fx = np.asarray(mesh.fixed if fixed is None else fixed, bool)
    patch = _patch(mesh)
    u = np.zeros(mesh.ndof)
    step_tol = 5e-4 * P_REF
    for delta in np.linspace(0.0, delta_max, n_steps + 1)[1:]:
        u, lam, rn, cv, _ = newton_generic(kern.internal, kern.tangent, fx,
                                           patch, u, delta, step_tol,
                                           max_iter=120)
    u, lam, rn, cv, _ = newton_generic(kern.internal, kern.tangent, fx,
                                       patch, u, delta_max, tol_N)
    return u, lam, rn, cv
