"""Finite element model updating (FEMU) misfit and minimizer over stored paths.

The model strain at trial theta is taken at the measured load factor, at
the measured deflection, or anywhere on the path with the load fitted, and
the misfit is the unweighted sum of squared strain differences over the
measurement vector. The minimizer is the best grid value, refined by the
vertex of the parabola through it and its two feasible neighbors.
"""
from __future__ import annotations

import numpy as np

import femu_forward as FF
from measure import VARIANTS

NE = 1600
BAD_RESID = 5 * FF.GEN_TOL_REL * FF.P_REF


class Paths:
    """Forward paths of one grid: load factor (T, S) and element strain
    (T, S, 3, NE), component-major."""

    def __init__(self, tol="loose", thetas=None, bad_resid=None,
                 drop="cut"):
        """drop='cut' ends a path at its first state with residual above
        bad_resid (N); drop='skip' drops each such state and bridges the
        gap."""
        from femu_grid import fname
        if thetas is None:
            thetas = sorted(float(f.stem.split("_")[1]) for f in
                            (FF.HERE / "grid" / tol).glob("theta_*.npz"))
        bad_resid = BAD_RESID if bad_resid is None else bad_resid
        _, _, kern = FF.make(0.0)
        self.theta, self.delta, self.lam, self.eps = [], None, [], []
        self.resid, self.wall = [], []
        for th in thetas:
            f = fname(tol, th)
            if not f.exists():
                continue
            z = np.load(f)
            u = z["u"]
            e = np.einsum("eij,sej->sie", kern.B, u[:, kern.dofs])
            lam = z["lam"].astype(float).copy()
            bad = np.where(z["resid"] > bad_resid)[0]
            if bad.size and drop == "cut":
                lam[bad[0]:] = np.nan
                e[bad[0]:] = np.nan
            elif bad.size:
                lam[bad] = np.nan
                e[bad] = np.nan
            self.theta.append(float(th))
            self.lam.append(lam)
            self.eps.append(e)
            self.resid.append(z["resid"])
            self.wall.append(float(z["wall_s"]))
            self.delta = z["delta"]
        self.theta = np.array(self.theta)
        self.lam = np.array(self.lam)
        self.eps = np.array(self.eps)
        self.tol = tol

    def at_load(self, lam_t):
        """Every crossing of load factor lam_t on every path, as Candidates:
        strain (N, 3, NE), trial index, deflection and first-crossing flag."""
        T, S = self.lam.shape
        z3 = np.zeros((1, 3, NE))
        d = np.r_[0.0, self.delta]
        E_, idx, dl, first = [], [], [], []
        for i in range(T):
            ok = np.r_[True, np.isfinite(self.lam[i])]
            vi = np.where(ok)[0]
            lam = np.r_[0.0, self.lam[i]][vi]
            dd = d[vi]
            E = np.concatenate([z3, self.eps[i]], axis=0)
            a, b = lam[:-1] - lam_t, lam[1:] - lam_t
            ks = np.where((a * b < 0.0) | (b == 0.0))[0] + 1
            for n, k in enumerate(ks):
                den = lam[k] - lam[k - 1]
                w = 1.0 if den == 0.0 else (lam_t - lam[k - 1]) / den
                E_.append((1.0 - w) * E[vi[k - 1]] + w * E[vi[k]])
                idx.append(i)
                dl.append((1 - w) * dd[k - 1] + w * dd[k])
                first.append(n == 0)
        return Candidates(np.array(E_), np.array(idx, int), np.array(dl),
                          np.array(first, bool), T)

    def at_deflection(self, delta_t):
        k = int(np.searchsorted(self.delta, delta_t))
        if abs(self.delta[k] - delta_t) < 1e-9:
            return self.eps[:, k].copy()
        w = (delta_t - self.delta[k - 1]) / (self.delta[k] - self.delta[k - 1])
        return (1 - w) * self.eps[:, k - 1] + w * self.eps[:, k]

    def free_misfit(self, m_full, sel):
        """Per trial theta, the smallest misfit on sel over the path (piecewise
        linear in deflection) and the load factor where it occurs."""
        T, S = self.lam.shape
        J = np.full(T, np.inf)
        lam_at = np.full(T, np.nan)
        m = m_full[sel]
        for i in range(T):
            vi = np.where(np.r_[True, np.isfinite(self.lam[i])])[0]
            E = np.concatenate([np.zeros((1, 3, NE)), self.eps[i]],
                               axis=0)[vi]
            lam = np.r_[0.0, self.lam[i]][vi]
            A = E[:-1][:, sel]
            B = E[1:][:, sel]
            D = B - A
            num = ((m - A) * D).sum(1)
            den = (D * D).sum(1)
            w = np.clip(np.where(den > 0, num / np.where(den > 0, den, 1), 0),
                        0.0, 1.0)
            r = m - A - w[:, None] * D
            j = (r * r).sum(1)
            j = np.where(np.isfinite(j), j, np.inf)
            k = int(j.argmin())
            J[i] = j[k]
            lam_at[i] = (1 - w[k]) * lam[k] + w[k] * lam[k + 1]
        return J, lam_at


def paths_for(tol):
    """Forward paths of one grid: 'loose' and 'tight' (400 N) cut at the first
    state above 2000 N; the 4 N grids drop each state above 40 N."""
    if tol in ("loose", "tight"):
        return Paths(tol)
    return Paths(tol, bad_resid=40.0, drop="skip")


class Candidates:
    """Model states at one load factor, possibly several per trial value."""

    def __init__(self, E, idx, delta, first, T):
        self.E, self.idx, self.delta, self.first, self.T = \
            E, idx, delta, first, T

    def misfit(self, m_full, sel, first_only=False):
        """Per trial value, the smallest misfit over its crossings (inf if
        none) and the deflection of the crossing that attains it."""
        J = np.full(self.T, np.inf)
        dl = np.full(self.T, np.nan)
        if not len(self.idx):
            return J, dl
        r = self.E[:, sel] - m_full[sel][None, :]
        j = (r * r).sum(1)
        if first_only:
            j = np.where(self.first, j, np.inf)
        np.minimum.at(J, self.idx, j)
        hit = np.isfinite(j) & (j == J[self.idx])
        dl[self.idx[hit]] = self.delta[hit]
        return J, dl

    def first_state(self):
        """(T, 3, NE) pre-peak state per trial value, NaN if infeasible."""
        P = np.full((self.T, 3, NE), np.nan)
        k = np.where(self.first)[0]
        P[self.idx[k]] = self.E[k]
        return P


def sel_mask(masks, variant, keep=None):
    """Boolean selector over the (3, NE) strain array."""
    pts, comps = VARIANTS[variant]
    m = masks[pts] if keep is None else (masks[pts] & keep)
    s = np.zeros((3, NE), bool)
    for c in comps:
        s[c] = m
    return s


def misfit(P, m_full, sel):
    """Sum of squares over sel, per trial value; inf where infeasible."""
    r = P[:, sel] - m_full[sel][None, :]
    J = (r * r).sum(1)
    J[~np.isfinite(J)] = np.inf
    return J


def argmin_refined(theta, J, lo=-np.inf, hi=np.inf):
    """Grid minimizer within [lo, hi], refined by a parabola through the
    minimum and its two neighbors when both are feasible and in range."""
    ok = np.isfinite(J) & (theta >= lo - 1e-12) & (theta <= hi + 1e-12)
    if not ok.any():
        return np.nan
    Jm = np.where(ok, J, np.inf)
    i = int(Jm.argmin())
    if 0 < i < theta.size - 1 and ok[i - 1] and ok[i + 1]:
        x0, x1, x2 = theta[i - 1], theta[i], theta[i + 1]
        j0, j1, j2 = Jm[i - 1], Jm[i], Jm[i + 1]
        num = (x1 - x0) ** 2 * (j1 - j2) - (x1 - x2) ** 2 * (j1 - j0)
        den = (x1 - x0) * (j1 - j2) - (x1 - x2) * (j1 - j0)
        if den != 0.0 and (j0 - j1) * (x2 - x1) + (j2 - j1) * (x1 - x0) > 0:
            v = x1 - 0.5 * num / den
            return float(np.clip(v, x0, x2))
    return float(theta[i])
