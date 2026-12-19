"""Fixed smeared-crack model of the deep beam, for cross-model fields.

Smeared fixed-crack concrete on four-node quadrilaterals (2 by 2 Gauss),
differing from the identifying model in form: the crack normal freezes at
first cracking, concrete carries tension with exponential softening,
compression follows a Hognestad parabola with a crack-band regularized
descent and Vecchio and Collins (1993) Model B softening, and cracks keep a
reduced shear modulus. Material constants and the steel law are those of the
reference solver; the tangent is formed by finite differences. As a script
it runs a patch test, one load-deflection curve and a section check.

Run:  python oracle/fixed_crack_oracle.py
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

FC = 30.0
EC = 4700.0 * FC ** 0.5
EPS_C0 = 0.0020
FY, FTS, ES, EPS_US = 500.0, 550.0, 200_000.0, 0.05

FCT = 0.33 * FC ** 0.5
GF = 0.13
GC = 250.0 * GF
RESID_C = 0.20
NU = 0.2
G0 = EC / (2.0 * (1.0 + NU))
EPS_BETA = 4.0e-4
BETA_MIN = 0.01
EPS_CR = FCT / EC
EPS_RAMP = 5.0 * EPS_CR
BETA_C_MIN = 0.15

_TINY = 1e-12


def steel_stress(eps: np.ndarray) -> np.ndarray:
    """Bilinear bare-bar steel stress (MPa), the reference solver law."""
    s = np.abs(eps)
    ey = FY / ES
    esh = (FTS - FY) / (EPS_US - ey)
    harden = np.minimum(FY + esh * (s - ey), FTS)
    return np.sign(eps) * np.where(s <= ey, ES * s, harden)


def comp_hognestad(e_mag: np.ndarray, fcp: np.ndarray,
                   gc_h: float) -> np.ndarray:
    """Compressive stress magnitude (MPa) at strain magnitude e_mag.

    Hognestad parabola to fcp at EPS_C0, then a linear descent over
    de = 2 Gc / (h fcp (1 - RESID_C)) to RESID_C fcp; gc_h is Gc / h.
    """
    e = np.maximum(e_mag, 0.0)
    r = e / EPS_C0
    asc = fcp * (2.0 * r - r * r)
    de = 2.0 * gc_h / (np.maximum(fcp, _TINY) * (1.0 - RESID_C))
    desc = fcp * (1.0 - (1.0 - RESID_C) * (e - EPS_C0) / de)
    return np.where(e <= EPS_C0, asc, np.maximum(desc, RESID_C * fcp))


def beta_vc93b(e_ten: np.ndarray, e_comp: np.ndarray) -> np.ndarray:
    """Compression softening factor, Vecchio and Collins (1993) Model B.

    beta = 1 / (1 + 0.35 (-eps_1/eps_2 - 0.28)^0.8), floored at BETA_C_MIN
    and ramped in between tensile strains EPS_CR and EPS_RAMP.
    """
    ratio = np.maximum(e_ten, 0.0) / np.maximum(-e_comp, _TINY)
    kc = 0.35 * np.maximum(ratio - 0.28, 0.0) ** 0.8
    beta = np.maximum(1.0 / (1.0 + kc), BETA_C_MIN)
    ramp = np.clip((e_ten - EPS_CR) / (EPS_RAMP - EPS_CR), 0.0, 1.0)
    return 1.0 + (beta - 1.0) * ramp


def tension_soft(e: np.ndarray, eps_soft: float) -> np.ndarray:
    """Concrete tensile stress (MPa).

    Linear to f_ct at EPS_CR, then f_ct exp(-(e - EPS_CR) / eps_soft) with
    eps_soft = G_f / (h f_ct).
    """
    return np.where(e <= EPS_CR, EC * e,
                    FCT * np.exp(-np.maximum(e - EPS_CR, 0.0) / eps_soft))


def uniaxial(e: np.ndarray, e_lat: np.ndarray, eps_soft: float,
             gc_h: float) -> np.ndarray:
    """Concrete stress along one crack-frame axis; e < 0 is compression."""
    fcp = FC * beta_vc93b(e_lat, e)
    return np.where(e < 0.0, -comp_hognestad(-e, fcp, gc_h),
                    tension_soft(e, eps_soft))


def crack_frame(ex, ey, gxy, cracked, th_cr):
    """Evaluation angle (rad) and cracked flag at each point.

    Cracked points keep th_cr; others use the current principal direction and
    are flagged cracked when e1 >= EPS_CR.
    """
    eav = 0.5 * (ex + ey)
    rad = np.hypot(0.5 * (ex - ey), 0.5 * gxy)
    e1 = eav + rad
    th_p = 0.5 * np.arctan2(gxy, ex - ey)
    th = np.where(cracked, th_cr, th_p)
    return th, (cracked | (e1 >= EPS_CR))


def concrete_stress(ex, ey, gxy, th, is_cracked, eps_soft, gc_h):
    """Concrete sx, sy, txy (MPa) from strains resolved on axes at angle th."""
    c, s = np.cos(th), np.sin(th)
    c2, s2, cs = c * c, s * s, c * s
    e_n = ex * c2 + ey * s2 + gxy * cs
    e_t = ex * s2 + ey * c2 - gxy * cs
    g_nt = 2.0 * (ey - ex) * cs + gxy * (c2 - s2)

    s_n = uniaxial(e_n, e_t, eps_soft, gc_h)
    s_t = uniaxial(e_t, e_n, eps_soft, gc_h)
    beta = np.maximum(BETA_MIN,
                      1.0 / (1.0 + np.maximum(e_n, 0.0) / EPS_BETA))
    t_nt = np.where(is_cracked, beta * G0 * g_nt, 0.0)

    sx = s_n * c2 + s_t * s2 - 2.0 * t_nt * cs
    sy = s_n * s2 + s_t * c2 + 2.0 * t_nt * cs
    txy = (s_n - s_t) * cs + t_nt * (c2 - s2)
    return sx, sy, txy


def total_stress(eps, th, is_cracked, rho_x, rho_y, eps_soft, gc_h):
    """Concrete plus smeared reinforcement, (n, 3) array [sx, sy, txy]."""
    ex, ey, gxy = eps[:, 0], eps[:, 1], eps[:, 2]
    sx, sy, txy = concrete_stress(ex, ey, gxy, th, is_cracked, eps_soft, gc_h)
    return np.stack([sx + rho_x * steel_stress(ex),
                     sy + rho_y * steel_stress(ey), txy], axis=1)


GP = 1.0 / np.sqrt(3.0)
GAUSS = [(-GP, -GP), (GP, -GP), (GP, GP), (-GP, GP)]


@dataclass
class Q4Grid:
    nx: int
    ny: int
    dx: float
    dy: float
    xy: np.ndarray
    dofs: np.ndarray
    Be: np.ndarray
    wgt: float
    rho_x: np.ndarray
    rho_y: np.ndarray
    fixed: np.ndarray
    load_nodes: np.ndarray
    supp_left: np.ndarray
    supp_right: np.ndarray
    ndof: int
    h_band: float


def _b_matrices(dx: float, dy: float) -> tuple[np.ndarray, float]:
    xe = np.array([[0.0, 0.0], [dx, 0.0], [dx, dy], [0.0, dy]])
    out = []
    detJ = None
    for xi, eta in GAUSS:
        dN = 0.25 * np.array([[-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)],
                              [-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]])
        J = dN @ xe
        detJ = float(np.linalg.det(J))
        dNxy = np.linalg.solve(J, dN)
        B = np.zeros((3, 8))
        B[0, 0::2] = dNxy[0]
        B[1, 1::2] = dNxy[1]
        B[2, 0::2] = dNxy[1]
        B[2, 1::2] = dNxy[0]
        out.append(B)
    return np.array(out), detJ


def build_grid(rho_tie: float, L=2000.0, H=1000.0, nx=80, ny=40,
               a=250.0, bearing=200.0, band=150.0,
               rho_min=0.0010, rho_stirrup=0.0015) -> Q4Grid:
    """Uniform Q4 grid with the reference geometry and reinforcement."""
    dx, dy = L / nx, H / ny
    nnx = nx + 1
    xs = np.linspace(0.0, L, nnx)
    ys = np.linspace(0.0, H, ny + 1)
    xy = np.array([[x, y] for y in ys for x in xs])
    nid = lambda i, j: j * nnx + i

    quads, rx, ry = [], [], []
    for j in range(ny):
        for i in range(nx):
            quads.append([nid(i, j), nid(i + 1, j),
                          nid(i + 1, j + 1), nid(i, j + 1)])
            yc = (j + 0.5) * dy
            rx.append(rho_tie if yc < band else rho_min)
            ry.append(rho_min + rho_stirrup)
    quads = np.array(quads)
    dofs = np.empty((len(quads), 8), dtype=int)
    dofs[:, 0::2] = 2 * quads
    dofs[:, 1::2] = 2 * quads + 1

    Be, detJ = _b_matrices(dx, dy)
    half = bearing / 2.0
    ndof = 2 * len(xy)
    fixed = np.zeros(ndof, bool)
    left, right = [], []
    for n in range(len(xy)):
        x, y = xy[n]
        if y < 1e-9 and abs(x - a) <= half + 1e-9:
            fixed[2 * n] = fixed[2 * n + 1] = True
            left.append(n)
        if y < 1e-9 and abs(x - (L - a)) <= half + 1e-9:
            fixed[2 * n + 1] = True
            right.append(n)
    load = np.array([n for n in range(len(xy))
                     if abs(xy[n, 1] - H) < 1e-9
                     and abs(xy[n, 0] - L / 2.0) <= half + 1e-9])
    return Q4Grid(nx=nx, ny=ny, dx=dx, dy=dy, xy=xy, dofs=dofs, Be=Be,
                  wgt=detJ, rho_x=np.array(rx), rho_y=np.array(ry),
                  fixed=fixed, load_nodes=load,
                  supp_left=np.array(left), supp_right=np.array(right),
                  ndof=ndof, h_band=float(np.sqrt(dx * dy)))


def _response(eps, cracked, th_cr, rho_x, rho_y, eps_soft, gc_h):
    """Stress (n, 3), crack angle and cracked flag at strain eps.

    The crack frame comes from the committed crack state.
    """
    th, is_cr = crack_frame(eps[:, 0], eps[:, 1], eps[:, 2], cracked, th_cr)
    return (total_stress(eps, th, is_cr, rho_x, rho_y, eps_soft, gc_h),
            th, is_cr)


def assemble(u, g: Q4Grid, state, thickness=300.0, tangent=True, fd=1e-8):
    """Internal force and, if tangent, a finite-difference tangent stiffness.

    Perturbed strains re-resolve the frame of uncracked points. Returns
    (F, K, (cracked, theta)); the caller commits the crack state.
    """
    ne = g.dofs.shape[0]
    U = u[g.dofs]
    w = g.wgt * thickness
    F = np.zeros(g.ndof)
    K_vals = np.zeros((ne, 8, 8)) if tangent else None
    new_cr = np.zeros((ne, 4), bool)
    new_th = np.zeros((ne, 4))
    eps_soft = GF / (g.h_band * FCT)
    gc_h = GC / g.h_band

    for k in range(4):
        B = g.Be[k]
        eps = U @ B.T
        ck, tk = state["cracked"][:, k], state["theta"][:, k]
        sig, th, is_cr = _response(eps, ck, tk, g.rho_x, g.rho_y,
                                   eps_soft, gc_h)
        new_cr[:, k], new_th[:, k] = is_cr, th
        F += np.bincount(g.dofs.ravel(),
                         weights=(np.einsum('ki,ek->ei', B, sig) * w).ravel(),
                         minlength=g.ndof)
        if tangent:
            D = np.empty((ne, 3, 3))
            for j in range(3):
                e2 = eps.copy()
                e2[:, j] += fd
                s2, _, _ = _response(e2, ck, tk, g.rho_x, g.rho_y,
                                     eps_soft, gc_h)
                D[:, :, j] = (s2 - sig) / fd
            K_vals += np.einsum('ki,ekl,lj->eij', B, D, B) * w

    if not tangent:
        return F, None, (new_cr, new_th)
    rows = np.repeat(g.dofs[:, :, None], 8, axis=2).ravel()
    cols = np.repeat(g.dofs[:, None, :], 8, axis=1).ravel()
    K = coo_matrix((K_vals.ravel(), (rows, cols)),
                   shape=(g.ndof, g.ndof)).tocsr()
    return F, K, (new_cr, new_th)


STEP = 0.00625


def schedule(delta: float, step: float = STEP) -> np.ndarray:
    """Uniform deflection stations (mm) up to delta.

    The response is path dependent; at STEP = 0.00625 mm the load factor agrees
    with half and quarter steps to 1 per cent.
    """
    return np.arange(step, delta + 1e-9, step)


def solve(rho_tie: float, delta: float, nx=80, ny=40,
          thickness=300.0, P_ref=800.0e3, tol_rel=5e-4, max_it=60,
          lm_tries=20, verbose=False, steps=None):
    """Damped Newton trace under load-patch deflection control to delta (mm).

    Returns (u, grid, crack state, history); history rows are (delta, lam,
    residual in N, iterations, converged, cracked fraction).
    """
    g = build_grid(rho_tie, nx=nx, ny=ny)
    patch = 2 * g.load_nodes + 1
    prescribed = g.fixed.copy()
    prescribed[patch] = True
    free = ~prescribed
    tol = tol_rel * P_ref

    u = np.zeros(g.ndof)
    state = {"cracked": np.zeros((g.dofs.shape[0], 4), bool),
             "theta": np.zeros((g.dofs.shape[0], 4))}
    hist = []
    stations = schedule(delta) if steps is None else np.asarray(steps)
    n_steps = len(stations)
    for k, d in enumerate(stations):
        u[g.fixed] = 0.0
        u[patch] = -float(d)
        mu = 1e-3
        F, K, st = assemble(u, g, state, thickness)
        rn = float(np.linalg.norm(F[free]))
        converged = rn < tol
        nit = 0
        while not converged and nit < max_it:
            nit += 1
            Kff = K[free][:, free]
            scale = float(np.abs(Kff.diagonal()).mean()) or 1.0
            ok = False
            for _ in range(lm_tries):
                A = Kff + diags(mu * scale * np.ones(Kff.shape[0]))
                du = spsolve(A.tocsc(), -F[free])
                ut = u.copy()
                ut[free] += du
                F2, _, _ = assemble(ut, g, state, thickness, tangent=False)
                r2 = float(np.linalg.norm(F2[free]))
                if np.isfinite(r2) and r2 < rn:
                    ok = True
                    mu = max(mu * 0.5, 1e-9)
                    break
                mu *= 3.0
            if not ok:
                break
            u = ut
            F, K, st = assemble(u, g, state, thickness)
            rn = float(np.linalg.norm(F[free]))
            converged = rn < tol
        state["cracked"], state["theta"] = st
        lam = -float(F[patch].sum()) / P_ref
        hist.append((float(d), lam, rn, nit, converged,
                     float(state["cracked"].mean())))
        if verbose:
            print(f"  step {k + 1:>2}/{n_steps}  delta={d:5.3f}  "
                  f"lam={lam:+.4f}  it={nit:>2}  r={rn:.2e}  "
                  f"cracked={state['cracked'].mean():.2%}"
                  f"{'' if converged else '  [no conv]'}", flush=True)
    return u, g, state, hist


def patch_test(nx=6, ny=4) -> float:
    """Largest interior nodal residual (N) under a uniform strain field."""
    g = build_grid(0.012, nx=nx, ny=ny)
    a, b, c = 3.0e-4, -1.0e-4, 2.0e-4
    x, y = g.xy[:, 0], g.xy[:, 1]
    u = np.empty(g.ndof)
    u[0::2] = a * x + 0.5 * c * y
    u[1::2] = b * y + 0.5 * c * x
    state = {"cracked": np.zeros((g.dofs.shape[0], 4), bool),
             "theta": np.zeros((g.dofs.shape[0], 4))}
    F, _, _ = assemble(u, g, state, tangent=False)
    interior = np.ones(g.ndof, bool)
    edge = ((x < 1e-9) | (x > g.xy[:, 0].max() - 1e-9)
            | (y < 1e-9) | (y > g.xy[:, 1].max() - 1e-9))
    interior[2 * np.where(edge)[0]] = False
    interior[2 * np.where(edge)[0] + 1] = False
    return float(np.abs(F[interior]).max())


def gauss_state(u, g: Q4Grid, state, thickness=300.0):
    """Gauss-point x, y, sx, sy, txy of a converged field.

    Also returns the Gauss weight times thickness.
    """
    U = u[g.dofs]
    eps_soft = GF / (g.h_band * FCT)
    gc_h = GC / g.h_band
    xs, ys, sx, sy, txy = [], [], [], [], []
    ge = g.xy[g.dofs[:, 0::2] // 2]
    for k, (xi, eta) in enumerate(GAUSS):
        N = 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta),
                             (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
        xs.append(ge[:, :, 0] @ N)
        ys.append(ge[:, :, 1] @ N)
        eps = U @ g.Be[k].T
        sig, _, _ = _response(eps, state["cracked"][:, k],
                              state["theta"][:, k], g.rho_x, g.rho_y,
                              eps_soft, gc_h)
        sx.append(sig[:, 0])
        sy.append(sig[:, 1])
        txy.append(sig[:, 2])
    w = g.wgt * thickness
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(sx),
            np.concatenate(sy), np.concatenate(txy), w)


def section_check(u, g: Q4Grid, state, x_cut=700.0, H=1000.0,
                  thickness=300.0) -> dict:
    """Stress resultants at the vertical cut x_cut compared with statics.

    The moment arm is taken from the computed left-reaction centroid. Values in
    kN and kNm.
    """
    xg, yg, sx, sy, txy, w = gauss_state(u, g, state, thickness)
    sel = np.abs(xg - x_cut) < g.dx / 2.0
    dA = w / g.dx
    n_cut = float((sx[sel] * dA).sum())
    v_cut = float((txy[sel] * dA).sum())
    m_cut = -float((sx[sel] * (yg[sel] - H / 2.0) * dA).sum())

    F, _, _ = assemble(u, g, state, thickness, tangent=False)
    ry = F[2 * g.supp_left + 1]
    reaction = float(ry.sum())
    x_r = float((g.xy[g.supp_left, 0] * ry).sum() / ry.sum())
    r_all = float(F[2 * np.concatenate([g.supp_left, g.supp_right]) + 1].sum())
    applied = -float(F[2 * g.load_nodes + 1].sum())
    return {"N_cut_kN": n_cut / 1e3, "V_cut_kN": v_cut / 1e3,
            "M_cut_kNm": m_cut / 1e6, "R_kN": reaction / 1e3,
            "x_reaction_mm": x_r,
            "M_statics_kNm": reaction * (x_cut - x_r) / 1e6,
            "V_statics_kN": -reaction / 1e3,
            "R_total_kN": r_all / 1e3, "P_applied_kN": applied / 1e3,
            "global_closure": r_all / applied}


def main() -> None:
    g0 = build_grid(0.012)
    print(f"crack band h = {g0.h_band:.1f} mm, f_ct = {FCT:.3f} MPa, "
          f"eps_soft = {GF / (g0.h_band * FCT):.2e}, Gc = {GC:.1f} N/mm, "
          f"compressive descent span at fcp = fc: "
          f"{2.0 * GC / g0.h_band / (FC * (1.0 - RESID_C)):.2e}")
    print(f"patch test, max interior residual = {patch_test():.3e} N")
    u, g, st, hist = solve(0.012, 3.5, verbose=True)
    d, lam, rn, nit, cv, fr = hist[-1]
    print(f"\nfinal: delta={d:.2f} mm  lam={lam:.4f}  resid={rn:.2e} N  "
          f"({rn / (lam * 800.0e3):.2%} of the applied load)  "
          f"cracked={fr:.1%}  converged={cv}")
    ck = section_check(u, g, st)
    print("\nsection check at x = 700 mm, from this model's own stresses")
    for k, v in ck.items():
        print(f"  {k:>16} {v:10.2f}")
    print(f"  moment closure {100 * ck['M_cut_kNm'] / ck['M_statics_kNm']:.1f}"
          f" %   shear closure "
          f"{100 * ck['V_cut_kN'] / ck['V_statics_kN']:.1f} %")


if __name__ == "__main__":
    main()
