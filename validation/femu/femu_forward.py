"""FEMU forward model: the reference solver driven to a target load factor.

Damped Newton solves under displacement control at any trial section loss,
paths at 8 steps per mm, and secant refinement of the deflection at which
the load factor equals a target.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P4 = HERE.parent.parent
sys.path.insert(0, str(P4 / "oracle"))
sys.path.insert(0, str(P4 / "scripts"))

from arclength_oracle import build_mesh
from arclength_oracle_crisfield import (assemble_tangent,
                                        assemble_internal)
from oracle_rho_sweep import deepbeam_rho, RHO_NOM

sys.path.insert(0, str(HERE))
from fast_kernels import Kernels

P_REF = 800.0e3
GEN_TOL_REL = 5e-4


_CACHE = {}


def make(theta):
    """Problem, mesh and vectorized kernels at trial loss theta (cached)."""
    key = round(float(theta), 12)
    if key not in _CACHE:
        prob = deepbeam_rho(RHO_NOM * (1.0 - theta))
        mesh = build_mesh(prob)
        _CACHE[key] = (prob, mesh, Kernels(prob, mesh))
        if len(_CACHE) > 8:
            _CACHE.pop(next(iter(_CACHE)))
    return _CACHE[key]


def _dofs(mesh):
    patch_y = [2 * n + 1 for n in mesh.load_dofs]
    prescribed = mesh.fixed.copy()
    for d in patch_y:
        prescribed[d] = True
    return patch_y, prescribed, ~prescribed


def load_factor(u, theta):
    prob, mesh, kern = make(theta)
    patch_y, _, _ = _dofs(mesh)
    return -float(np.sum(kern.internal(u)[patch_y])) / P_REF


def solve_at(theta, u0, delta, tol_rel=GEN_TOL_REL,
             newton_max_iter=120, lm_tries=25, oracle_loops=False):
    """Damped Newton solve at patch deflection delta, warm-started from u0.

    Returns (u, load factor, residual norm in N, converged, iterations)."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    prob, mesh, kern = make(theta)
    if oracle_loops:
        f_int = lambda v: assemble_internal(v, prob, mesh)
        k_tan = lambda v: assemble_tangent(v, prob, mesh)
    else:
        f_int, k_tan = kern.internal, kern.tangent
    patch_y, prescribed, free = _dofs(mesh)
    tol = tol_rel * P_REF
    u = np.array(u0, float).copy()
    u[mesh.fixed] = 0.0
    for d in patch_y:
        u[d] = -float(delta)
    mu = 1e-3
    rn = float(np.linalg.norm(f_int(u)[free]))
    converged, nit = False, 0
    for it in range(newton_max_iter):
        nit = it + 1
        if rn < tol:
            converged = True
            break
        K_T, F_int = k_tan(u)
        rn = float(np.linalg.norm(F_int[free]))
        if rn < tol:
            converged = True
            break
        Kff = K_T[free][:, free]
        dscale = float(np.abs(Kff.diagonal()).mean()) or 1.0
        accepted = False
        for _ in range(lm_tries):
            A = Kff + diags(mu * dscale * np.ones(Kff.shape[0]))
            du = spsolve(A, -F_int[free])
            u_try = u.copy()
            u_try[free] = u[free] + du
            rn_try = float(np.linalg.norm(f_int(u_try)[free]))
            if np.isfinite(rn_try) and rn_try < rn:
                accepted = True
                mu = max(mu * 0.5, 1e-8)
                break
            mu *= 3.0
        if not accepted:
            break
        u = u_try
        rn = rn_try
    lam = -float(np.sum(f_int(u)[patch_y])) / P_REF
    return u, lam, rn, converged, nit


def trace(theta, delta_max, steps_per_mm=8, tol_rel=GEN_TOL_REL):
    """Displacement-controlled path from zero to delta_max, as state dicts."""
    prob, mesh, _ = make(theta)
    n = int(round(delta_max * steps_per_mm))
    u = np.zeros(mesh.ndof)
    path = []
    for delta in np.linspace(0.0, delta_max, n + 1)[1:]:
        u, lam, rn, conv, nit = solve_at(theta, u, delta, tol_rel)
        path.append(dict(delta=float(delta), lam=lam, resid=rn,
                         converged=conv, iters=nit, u=u.copy()))
    return path


def crossings(path, lam_t):
    """Indices k with lam_t between path[k-1] and path[k]; k = 0 pairs with the
    unloaded origin."""
    lam = np.r_[0.0, [p["lam"] for p in path]]
    out = []
    for k in range(1, lam.size):
        a, b = lam[k - 1] - lam_t, lam[k] - lam_t
        if a == 0.0 or a * b < 0.0 or b == 0.0:
            out.append(k - 1)
    return out


def refine_crossing(theta, path, k, lam_t, tol_rel, max_it=12,
                    lam_tol=2e-6):
    """State dict at the deflection where the load factor equals lam_t, between
    path states k-1 and k, by Illinois regula falsi; None if not bracketed."""
    prob, mesh, _ = make(theta)
    if k == 0:
        d0, l0, u0 = 0.0, 0.0, np.zeros(mesh.ndof)
    else:
        d0, l0, u0 = path[k - 1]["delta"], path[k - 1]["lam"], path[k - 1]["u"]
    d1, l1, u1 = path[k]["delta"], path[k]["lam"], path[k]["u"]
    if tol_rel < GEN_TOL_REL:
        if k > 0:
            u0, l0, *_ = solve_at(theta, u0, d0, tol_rel)
        u1, l1, *_ = solve_at(theta, u1, d1, tol_rel)
    fa, fb = l0 - lam_t, l1 - lam_t
    if fa * fb > 0.0:
        return None
    a, b, ua, ub = d0, d1, u0, u1
    best = None
    n_solves = 0
    for _ in range(max_it):
        d = b - fb * (b - a) / (fb - fa) if fb != fa else 0.5 * (a + b)
        w = ua if abs(d - a) < abs(d - b) else ub
        u, lam, rn, conv, nit = solve_at(theta, w, d, tol_rel)
        n_solves += 1
        f = lam - lam_t
        best = dict(delta=float(d), lam=lam, resid=rn, converged=conv,
                    iters=nit, u=u.copy(), n_solves=n_solves)
        if abs(f) < lam_tol:
            break
        if f * fb < 0.0:
            a, fa, ua = b, fb, ub
        else:
            fa *= 0.5
        b, fb, ub = d, f, u
    return best


if __name__ == "__main__":
    t0 = time.time()
    p = trace(0.2, 0.5)
    print(f"{len(p)} steps in {time.time() - t0:.1f} s; lam {p[-1]['lam']:.4f}")
