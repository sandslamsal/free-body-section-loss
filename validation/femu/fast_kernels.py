"""Vectorized element kernels for the triangle membrane model.

Evaluates the stress map, the internal force and the finite-difference
tangent (h = 1e-7) of oracle/arclength_oracle_crisfield.py over all
elements at once.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix


class Kernels:
    """Stress, internal force and tangent over all elements of one mesh."""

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
        """Stresses (sigma_x, sigma_y, tau_xy), shape (n_elements, 3)."""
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
        """Element strains (ex, ey, gxy), shape (n_elements, 3)."""
        return np.einsum("eij,ej->ei", self.B, u[self.dofs])

    def internal(self, u):
        eps = self.strains(u)
        sig = self.sigma(eps[:, 0], eps[:, 1], eps[:, 2])
        fe = np.einsum("eji,ej->ei", self.B, sig) * self.vol[:, None]
        return np.bincount(self.dofs.ravel(), weights=fe.ravel(),
                           minlength=self.ndof)

    def tangent(self, u, h=1e-7):
        """Global tangent K_T (CSR) by central differences of step h, and the
        internal force F_int."""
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
