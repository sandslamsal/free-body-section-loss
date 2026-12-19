"""Model, constitutive maps and free-body forms for the corbel identification.

Units mm and N unless a name says kN, y up; the clamped face is x = 0 and the
pad spans x = 400 to 500 mm on the top edge. The free body is the part right
of the cut x = x_c, loaded by the pad resultant V (downward) at x_V, so the
couple of sigma_x on the cut equals V (x_V - x_c).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P4 = HERE.parent.parent
sys.path.insert(0, str(HERE / "solver"))
sys.path.insert(1, str(P4 / "scripts"))

from arclength_oracle import build_mesh, membrane as membrane_gen
from corbel_newton import corbel_rho, LEVELS, RHO_NOM, TIE_BAND
from recover_utils import bracket_root

RHO_MIN = 0.0010
THETA_MAX = 0.70
GRID = np.linspace(0.0, THETA_MAX, 71)
WIDE = np.linspace(-0.70, 0.70, 141)
FINE = np.linspace(0.0, 0.70, 281)
X_CUT = 200.0
STRIP_W = 50.0
PAD_CENTER = 450.0


def problem(loss: float):
    return corbel_rho(RHO_NOM * (1.0 - loss))


class Model:
    """Mesh, element geometry and the element strains of one field."""

    def __init__(self, loss: float):
        self.loss = float(loss)
        self.prob = problem(loss)
        self.mesh = build_mesh(self.prob)
        m = self.mesh
        self.t = self.prob.thickness
        self.mat = self.prob.mat
        self.nodes = np.array([n for n, _, _ in m.tris])
        self.rx_imp = np.array([rx for _, rx, _ in m.tris])
        self.ry = np.array([ry for _, _, ry in m.tris])
        self.B = np.array(m.B)
        self.A = np.array(m.area)
        xy = m.xy
        self.cx = xy[self.nodes, 0].mean(axis=1)
        self.cy = xy[self.nodes, 1].mean(axis=1)
        self.band = self.rx_imp > RHO_MIN + 1e-12
        self.dofs = np.stack([2 * self.nodes[:, 0], 2 * self.nodes[:, 0] + 1,
                              2 * self.nodes[:, 1], 2 * self.nodes[:, 1] + 1,
                              2 * self.nodes[:, 2], 2 * self.nodes[:, 2] + 1],
                             axis=1)
        self.patch_nodes = np.array(m.load_dofs)
        self.patch_y = 2 * self.patch_nodes + 1
        self.fixed = np.asarray(m.fixed, bool)
        pres = self.fixed.copy()
        pres[self.patch_y] = True
        self.free = ~pres

    def strains(self, u):
        """Constant strain of every element, [ex, ey, gxy] (ne, 3)."""
        u = np.asarray(u, float).ravel()
        return np.einsum("eij,ej->ei", self.B, u[self.dofs])

    def rho_x(self, theta: float):
        """Horizontal ratio per element; band ratio scaled by (1 - theta)."""
        return np.where(self.band, RHO_NOM * (1.0 - theta), RHO_MIN)


def _comp_mag(e, fce, eps_c2):
    e = np.maximum(0.0, e)
    return np.where(e >= eps_c2, fce, fce * (1.0 - (1.0 - e / eps_c2) ** 2))


def _steel(eps, mat):
    s = np.abs(eps)
    ey = mat.eps_y
    esh = (mat.ft - mat.fy) / (mat.eps_u - ey)
    mag = np.where(s <= ey, mat.Es * s,
                   np.minimum(mat.ft, mat.fy + esh * (s - ey)))
    return np.sign(eps) * mag


def sigma_gen(eps, rho_x, rho_y, mat):
    """Stress branch of solver/arclength_oracle.membrane, vectorized.

    eps is (ne, 3) [ex, ey, gxy]; returns (ne, 3) [sx, sy, txy] in MPa.
    """
    ex, ey, gxy = eps[:, 0], eps[:, 1], eps[:, 2]
    eav = 0.5 * (ex + ey)
    rad = np.hypot(0.5 * (ex - ey), 0.5 * gxy)
    e1, e2 = eav + rad, eav - rad
    th = 0.5 * np.arctan2(gxy, ex - ey)
    c, s = np.cos(th), np.sin(th)
    eta_fc = mat.eta * mat.fc
    biax = (e1 < 0.0) & (e2 < 0.0)
    crk = (~biax) & (e2 < 0.0)
    kc2 = np.where(e1 > 0.0, np.minimum(1.0, 1.0 / (0.8 + 140.0 * np.maximum(e1, 0.0))), 1.0)
    sc1 = np.where(biax, -_comp_mag(-e1, eta_fc, mat.eps_c2), 0.0)
    sc2 = np.where(biax, -_comp_mag(-e2, eta_fc, mat.eps_c2),
                   np.where(crk, -_comp_mag(-e2, eta_fc * kc2, mat.eps_c2), 0.0))
    c2, s2, cs = c * c, s * s, c * s
    sx = c2 * sc1 + s2 * sc2 + rho_x * _steel(ex, mat)
    sy = s2 * sc1 + c2 * sc2 + rho_y * _steel(ey, mat)
    txy = cs * sc1 - cs * sc2
    return np.stack([sx, sy, txy], axis=1)


def sigma_gen_scalar(eps, rho_x, rho_y, mat):
    """The same stress from the scalar solver routine, element by element."""
    return np.array([membrane_gen(e[0], e[1], e[2], rx, ry, mat)[0]
                     for e, rx, ry in zip(eps, rho_x, rho_y)])


def sigma_p4(eps, rho_x, rho_y, mat_np):
    """Stress (ne, 3) from scripts/csfm_constitutive.membrane (torch)."""
    import torch
    from csfm_constitutive import CsfmMaterial, membrane as membrane_p4
    mat = CsfmMaterial(fc=mat_np.fc, lam=mat_np.lam, fy=mat_np.fy,
                       ft=mat_np.ft, Es=mat_np.Es, eps_u=mat_np.eps_u)
    T = lambda a: torch.tensor(np.asarray(a, float)).unsqueeze(-1)
    st = membrane_p4(T(eps[:, 0]), T(eps[:, 1]), T(eps[:, 2]),
                     T(rho_x), T(rho_y), mat, soften=True)
    return np.stack([st["sigma_x"].squeeze(-1).numpy(),
                     st["sigma_y"].squeeze(-1).numpy(),
                     st["tau_xy"].squeeze(-1).numpy()], axis=1)


MAPS = {"generator": sigma_gen, "p4": sigma_p4}


def internal_forces(md: Model, eps, theta, mapname="generator"):
    """Assembled internal force vector at a trial section loss."""
    sig = MAPS[mapname](eps, md.rho_x(theta), md.ry, md.mat)
    fe = np.einsum("eji,ej->ei", md.B, sig) * (md.A * md.t)[:, None]
    F = np.zeros(2 * md.mesh.n_node)
    np.add.at(F, md.dofs.ravel(), fe.ravel())
    return F


def patch_loads(md: Model, u):
    """Pad node x positions (mm) and nodal pad loads (N, positive downward)."""
    F = internal_forces(md, md.strains(u), md.loss)
    V_n = -F[md.patch_y]
    x_n = md.mesh.xy[md.patch_nodes, 0]
    return x_n, V_n


def strip_sel(md: Model, x_c=X_CUT, w=STRIP_W):
    return np.abs(md.cx - x_c) < w


def band_couple(md: Model, eps, theta, x_c=X_CUT, w=STRIP_W,
                mapname="generator"):
    """Band tie force T (kN), centroids y_T, y_C (mm) and couple (kN m).

    The couple is T (y_T - y_C) at the cut x_c, with the tie on top.
    """
    sel = strip_sel(md, x_c, w)
    e = eps[sel]
    sig = MAPS[mapname](e, md.rho_x(theta)[sel], md.ry[sel], md.mat)
    sx, ys = sig[:, 0], md.cy[sel]
    dA = md.A[sel] / (2.0 * w) * md.t
    inb = md.band[sel]
    T = float((sx[inb] * dA[inb]).sum())
    wT = np.clip(sx[inb], 0.0, None)
    yT = float((wT * ys[inb]).sum() / max(wT.sum(), 1e-12))
    wC = np.clip(-sx[~inb], 0.0, None)
    yC = float((wC * ys[~inb]).sum() / max(wC.sum(), 1e-12))
    return T / 1e3, yT, yC, T * (yT - yC) / 1e6


def fullcut(md: Model, eps, theta, x_c=X_CUT, w=STRIP_W, mapname="generator",
            pivot="comp"):
    """Moment of sigma_x over the whole strip about the compression centroid.

    Returns (M kN m, N kN, V_cut kN, y_C mm).
    """
    sel = strip_sel(md, x_c, w)
    sig = MAPS[mapname](eps[sel], md.rho_x(theta)[sel], md.ry[sel], md.mat)
    sx, txy, ys = sig[:, 0], sig[:, 2], md.cy[sel]
    dA = md.A[sel] / (2.0 * w) * md.t
    wC = np.clip(-sx, 0.0, None)
    yC = float((wC * ys).sum() / max(wC.sum(), 1e-12))
    y0 = yC if pivot == "comp" else float(pivot)
    M = float((sx * (ys - y0) * dA).sum()) / 1e6
    N = float((sx * dA).sum()) / 1e3
    Vc = float((txy * dA).sum()) / 1e3
    return M, N, Vc, yC


def nodal_band_force(md: Model, eps, theta, lam, x_c=X_CUT,
                     mapname="generator"):
    """Nodal x-residual over the band nodes right of the cut, in kN.

    Free DOFs only; no load enters.
    """
    F = internal_forces(md, eps, theta, mapname) - lam * md.mesh.F_ref
    xy = md.mesh.xy
    n = np.where((xy[:, 1] > md.prob.H - TIE_BAND) & (xy[:, 0] > x_c + 1e-6))[0]
    n = n[~md.fixed[2 * n]]
    return float(F[2 * n].sum()) / 1e3


def nodal_couple(md: Model, eps, theta, x_c=X_CUT, mapname="generator"):
    """Minus the moment (kN m) of the retained part's internal forces.

    Taken about (x_c, y_C); statics requires it to equal V (x_V - x_c).
    """
    F = internal_forces(md, eps, theta, mapname)
    xy = md.mesh.xy
    R = np.where(xy[:, 0] > x_c + 1e-6)[0]
    col = (md.cx > x_c) & (md.cx < x_c + md.prob.L / md.prob.nx)
    sig = MAPS[mapname](eps[col], md.rho_x(theta)[col], md.ry[col], md.mat)
    wC = np.clip(-sig[:, 0], 0.0, None)
    y0 = float((wC * md.cy[col]).sum() / max(wC.sum(), 1e-12))
    M_int = float(((xy[R, 0] - x_c) * F[2 * R + 1]
                   - (xy[R, 1] - y0) * F[2 * R]).sum())
    return -M_int / 1e6


def nodal_moment(md: Model, eps, theta, V, x_V, x_c=X_CUT,
                 mapname="generator"):
    """Moment of the retained part's internal forces plus V (x_V - x_c).

    Taken about (x_c, y_C), in kN m, zero at equilibrium; y_C is the
    compression centroid of the element column the cut crosses.
    """
    F = internal_forces(md, eps, theta, mapname)
    xy = md.mesh.xy
    R = np.where(xy[:, 0] > x_c + 1e-6)[0]
    col = (md.cx > x_c) & (md.cx < x_c + md.prob.L / md.prob.nx)
    sig = MAPS[mapname](eps[col], md.rho_x(theta)[col], md.ry[col], md.mat)
    wC = np.clip(-sig[:, 0], 0.0, None)
    y0 = float((wC * md.cy[col]).sum() / max(wC.sum(), 1e-12))
    M_int = float(((xy[R, 0] - x_c) * F[2 * R + 1]
                   - (xy[R, 1] - y0) * F[2 * R]).sum())
    return (M_int + V * (x_V - x_c)) / 1e6


def root(fvals, grid):
    return bracket_root(np.asarray(fvals, float), np.asarray(grid, float))


def secant_departure(T, g):
    """Maximum deviation of T from its secant, relative to the range of T."""
    sec = T[0] + (T[-1] - T[0]) * (g - g[0]) / (g[-1] - g[0])
    rng = abs(T.max() - T.min())
    return float(np.abs(T - sec).max() / max(rng, 1e-30))
