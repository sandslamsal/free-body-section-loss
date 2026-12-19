"""Two-parameter recovery: section loss of the two halves of the tie.

theta1 scales the tie band for x < 1000 mm and theta2 for x >= 1000 mm;
the band couple on each cut, x = 700 and 1300 mm, is set against the moment
of the nearer support reaction, with each reaction and its centroid computed
from the solved field. Checks the machinery on the uniform theta = 0.20
field first, then reports the sensitivity matrix, the Newton and grid
recoveries and the one-cut null direction.

Reads oracle/fields_theta.npz, oracle/field_asym.npz, figures/figdata.npz.
Writes figures/two_parameter.json, and oracle/field_asym.npz if absent (a
few minutes; the stored file was re-converged to a 4 N residual by
validation/femu/phaseA_csfm.py).

Run:  python scripts/two_parameter.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "oracle"))

from arclength_oracle import (Material, Problem, build_mesh,
                              membrane as membrane_np)
from arclength_oracle_crisfield import newton_displacement_control
from csfm_constitutive import membrane
from oracle_rho_sweep import RHO_NOM
from problem import DeepBeam
from recover_utils import element_strains, bracket_root, support_centroids, fields_path, out_path

FIELDS = fields_path(HERE.parent / "oracle" / "fields_theta.npz")
ASYM = HERE.parent / "oracle" / "field_asym.npz"
OUT = out_path(HERE.parent / "figures" / "two_parameter.json")

NX, NY = 40, 20
BAND = 150.0
BAND_W = 50.0
X_SPLIT = 1000.0
CUTS = (700.0, 1300.0)
THETA_TRUE = (0.30, 0.10)
DELTA = 3.5
N_STEPS = 28
H_FD = 0.02
THETA_MAX = 0.70


def rho_x_two(prob: DeepBeam, x, y, th1: float, th2: float):
    """Smeared rho_x with the band scaled by (1 - theta1) for x < X_SPLIT and
    by (1 - theta2) otherwise."""
    in_band = (y < prob.band).to(x.dtype)
    left = (x < X_SPLIT).to(x.dtype)
    theta = th1 * left + th2 * (1.0 - left)
    rho_tie = prob.rho_tie * (1.0 - theta)
    return prob.rho_min + (rho_tie - prob.rho_min) * in_band


def deepbeam_two(th1: float, th2: float, P_ref: float = 800.0e3) -> Problem:
    """Solver problem with the tie band split at x = 1000 mm: theta1 on the
    left, theta2 on the right."""
    L, H, t = 2000.0, 1000.0, 300.0
    a, bearing = 250.0, 200.0
    rho_stirrup, rho_min = 0.0015, 0.0010

    def rho_x(x: float, y: float) -> float:
        if y >= BAND:
            return rho_min
        return RHO_NOM * (1.0 - (th1 if x < X_SPLIT else th2))

    def rho_y(x: float, y: float) -> float:
        return rho_min + rho_stirrup

    return Problem(L=L, H=H, thickness=t, nx=NX, ny=NY,
                   rho_x=rho_x, rho_y=rho_y,
                   x_load=L / 2.0, bearing=bearing, P_ref=P_ref,
                   supports=((a, True, True), (L - a, False, True)),
                   mat=Material(fc=30.0))


def internal_forces_two(u: np.ndarray, prob: Problem, mesh,
                        th1: float, th2: float) -> np.ndarray:
    """Assembled internal force vector (N) at a trial (theta1, theta2)."""
    F = np.zeros(mesh.ndof)
    t = prob.thickness
    rho_min = 0.0010
    for e, (nodes, rx, ry) in enumerate(mesh.tris):
        B = mesh.B[e]
        dofs = np.array([2 * nodes[0], 2 * nodes[0] + 1,
                         2 * nodes[1], 2 * nodes[1] + 1,
                         2 * nodes[2], 2 * nodes[2] + 1])
        eps = B @ u[dofs]
        xc = mesh.xy[list(nodes), 0].mean()
        yc = mesh.xy[list(nodes), 1].mean()
        if yc < BAND:
            rx_t = RHO_NOM * (1.0 - (th1 if xc < X_SPLIT else th2))
        else:
            rx_t = rho_min
        sig, _, _ = membrane_np(eps[0], eps[1], eps[2], rx_t, ry, prob.mat)
        F[dofs] += (B.T @ np.asarray(sig).ravel()) * mesh.area[e] * t
    return F


def own_arms(u: np.ndarray, prob: Problem, mesh, lam: float,
             th1: float, th2: float) -> tuple[float, float]:
    """Reaction centroid x (mm) of each support from the field's own
    reactions; P4_ARM, if set, overrides it with (a, L - a)."""
    import os
    if os.environ.get("P4_ARM"):
        a = float(os.environ["P4_ARM"])
        return a, prob.L - a
    Rv = internal_forces_two(u.ravel(), prob, mesh, th1, th2) \
        - lam * mesh.F_ref
    c = support_centroids(Rv, mesh)
    return c["left"][0], c["right"][0]


def support_reactions(u: np.ndarray, prob: Problem, mesh, lam: float,
                      th1: float, th2: float) -> tuple[float, float]:
    """Vertical reactions (left, right) in kN: F_int - lambda * F_ref summed
    over the fixed vertical dofs of each support (mesh.fixed is a boolean
    mask over dofs)."""
    Rv = internal_forces_two(u, prob, mesh, th1, th2) - lam * mesh.F_ref
    fixed = np.asarray(mesh.fixed, dtype=bool)
    r_left = r_right = 0.0
    for n in range(mesh.n_node):
        if not fixed[2 * n + 1]:
            continue
        if mesh.xy[n, 0] < 600.0:
            r_left += Rv[2 * n + 1]
        elif mesh.xy[n, 0] > 1400.0:
            r_right += Rv[2 * n + 1]
    return r_left / 1e3, r_right / 1e3


def band_couple_two(prob: DeepBeam, cx, cy, ex, ey, gxy, area,
                    x_cut: float, th1: float, th2: float):
    """Tie resultant T (kN), lever arm z (mm) and couple (kN m) at a cut."""
    sel = np.abs(cx - x_cut) < BAND_W
    X = torch.tensor(cx[sel]).unsqueeze(-1)
    Y = torch.tensor(cy[sel]).unsqueeze(-1)
    st = membrane(torch.tensor(ex[sel]).unsqueeze(-1),
                  torch.tensor(ey[sel]).unsqueeze(-1),
                  torch.tensor(gxy[sel]).unsqueeze(-1),
                  rho_x_two(prob, X, Y, th1, th2),
                  prob.rho_y(X, Y), prob.mat, soften=True)
    sx = st["sigma_x"].squeeze().numpy()
    ys = cy[sel]
    dA = area / (2.0 * BAND_W) * prob.t
    inb = ys < BAND
    T = float((sx[inb] * dA).sum()) / 1e3
    wT = np.clip(sx[inb], 0.0, None)
    yT = float((wT * ys[inb]).sum() / max(wT.sum(), 1e-9))
    wC = np.clip(-sx[~inb], 0.0, None)
    yC = float((wC * ys[~inb]).sum() / max(wC.sum(), 1e-9))
    z = yC - yT
    return T, z, T * z / 1e3


def moment_demands(R_left_kN: float, R_right_kN: float,
                   arms: tuple[float, float]) -> np.ndarray:
    """Moment each cut must transmit (kN m, both positive):
    R_left (x_cut1 - a_left) and R_right (a_right - x_cut2)."""
    return np.array([R_left_kN * (CUTS[0] - arms[0]) / 1e3,
                     R_right_kN * (arms[1] - CUTS[1]) / 1e3])


class CoupleSystem:
    """Band couples C(theta1, theta2) (kN m) on a fixed measured field, and
    their Jacobian."""

    def __init__(self, prob: DeepBeam, xy: np.ndarray, u: np.ndarray):
        self.prob = prob
        self.cx, self.cy, self.ex, self.ey, self.gxy = \
            element_strains(xy, u, NX, NY)
        self.area = (prob.L / NX) * (prob.H / NY) / 2.0

    def couples(self, th: np.ndarray) -> np.ndarray:
        return np.array([band_couple_two(self.prob, self.cx, self.cy,
                                         self.ex, self.ey, self.gxy,
                                         self.area, c, th[0], th[1])[2]
                         for c in CUTS])

    def jacobian(self, th: np.ndarray, h: float = H_FD) -> np.ndarray:
        J = np.zeros((2, 2))
        for j in range(2):
            tp, tm = th.copy(), th.copy()
            tp[j] += h
            tm[j] -= h
            J[:, j] = (self.couples(tp) - self.couples(tm)) / (2.0 * h)
        return J

    def recover_grid(self, M_req: np.ndarray) -> np.ndarray:
        """Per-cut sign-change roots on a theta grid with theta1 = theta2, NaN
        where none."""
        grid = np.linspace(0.0, THETA_MAX, 71)
        roots = np.full(2, np.nan)
        for i in range(2):
            f = []
            for g in grid:
                th = np.array([g, g])
                f.append(band_couple_two(self.prob, self.cx, self.cy,
                                         self.ex, self.ey, self.gxy,
                                         self.area, CUTS[i], th[0], th[1])[2]
                         - M_req[i])
            f = np.array(f)
            s = np.where(np.sign(f[:-1]) != np.sign(f[1:]))[0]
            if len(s):
                roots[i] = bracket_root(f, grid)
        return roots

    def recover_newton(self, M_req: np.ndarray,
                       th0=(0.20, 0.20), tol: float = 1e-8,
                       max_iter: int = 60) -> tuple[np.ndarray, float]:
        th = np.array(th0, dtype=float)
        for _ in range(max_iter):
            r = self.couples(th) - M_req
            if np.max(np.abs(r)) < tol:
                break
            J = self.jacobian(th)
            th = np.clip(th - np.linalg.solve(J, r), 0.0, THETA_MAX)
        return th, float(np.max(np.abs(self.couples(th) - M_req)))


def solve_asymmetric() -> None:
    """Solves the asymmetric field and writes it with its reactions to
    oracle/field_asym.npz."""
    th1, th2 = THETA_TRUE
    prob = deepbeam_two(th1, th2)
    mesh = build_mesh(prob)
    print(f"solving asymmetric field theta=({th1:.2f}, {th2:.2f}), "
          f"delta={DELTA} mm, {N_STEPS} steps ...", flush=True)
    t0 = time.time()
    hist = newton_displacement_control(prob, mesh, delta_max=DELTA,
                                       n_steps=N_STEPS, verbose=True)
    last = hist[-1]
    if not last.converged:
        raise RuntimeError(
            f"asymmetric solve did not converge: resid={last.resid:.2e} "
            f"at delta={last.delta:.2f} mm; not saving the field")
    r_l, r_r = support_reactions(np.asarray(last.u), prob, mesh,
                                 last.lam, th1, th2)
    np.savez(ASYM,
             u=np.asarray(last.u).reshape(-1, 2),
             lam=np.array([last.lam]),
             delta=np.array([last.delta]),
             resid=np.array([last.resid]),
             theta_true=np.array(THETA_TRUE),
             R_left_kN=np.array([r_l]),
             R_right_kN=np.array([r_r]),
             xy=mesh.xy)
    print(f"  lam={last.lam:.4f}  resid={last.resid:.2e}  "
          f"R=({r_l:.1f}, {r_r:.1f}) kN  [{time.time() - t0:.0f} s]",
          flush=True)


def verify_uniform() -> dict:
    """Two-cut recovery on the uniform theta = 0.20 field; both cuts must
    match the one-parameter result in figures/figdata.npz within 0.02."""
    d = np.load(FIELDS)
    prob = DeepBeam()
    u = d["u_0.20_3.5"]
    lam = float(d["lam_0.20_3.5"][0])
    p2 = deepbeam_two(0.20, 0.20)
    mesh = build_mesh(p2)
    r_l, r_r = support_reactions(u.ravel(), p2, mesh, lam, 0.20, 0.20)
    arms = own_arms(u, p2, mesh, lam, 0.20, 0.20)
    sys_ = CoupleSystem(prob, d["xy"], u)
    M_req = moment_demands(r_l, r_r, arms)
    rec = sys_.recover_grid(M_req)
    half = lam * prob.P / 2.0 / 1e3
    want = float(np.load(out_path(HERE.parent / "figures"
                                  / "figdata.npz"))["rec"][2, 0, 0])
    print("\n== verification on the uniform theta = 0.20 field ==")
    print(f"  lam = {lam:.4f}   R_left = {r_l:.1f} kN   R_right = {r_r:.1f} kN"
          f"   (lam P/2 = {half:.1f} kN)")
    print(f"  arms = ({arms[0]:.2f}, {arms[1]:.2f}) mm, from this field's "
          f"own reactions")
    print(f"  M_req = ({M_req[0]:.2f}, {M_req[1]:.2f}) kN m")
    print(f"  recovered theta = ({rec[0]:.3f}, {rec[1]:.3f})   "
          f"against figdata {want:.4f} at both cuts")
    if not (np.all(np.isfinite(rec)) and np.all(np.abs(rec - want) < 0.02)):
        raise RuntimeError(
            f"machinery check failed: recovered {rec} against the known "
            f"one-parameter result {want:.4f}; fix before generating")
    return {"lam": lam, "R_left_kN": r_l, "R_right_kN": r_r,
            "R_halfP_kN": half, "arms_mm": list(arms),
            "one_parameter_figdata": want,
            "M_req_kNm": M_req.tolist(), "recovered": rec.tolist()}


def main() -> None:
    check = verify_uniform()

    if not ASYM.exists():
        solve_asymmetric()
    d = np.load(ASYM)
    th_true = np.array(THETA_TRUE)
    prob = DeepBeam()
    u = d["u"]
    lam = float(d["lam"][0])
    r_l, r_r = float(d["R_left_kN"][0]), float(d["R_right_kN"][0])
    print("\n== asymmetric field theta = (0.30, 0.10), delta = 3.5 mm ==")
    print(f"  lam = {lam:.4f}   resid = {float(d['resid'][0]):.2e}")
    print(f"  R_left = {r_l:.1f} kN   R_right = {r_r:.1f} kN   "
          f"sum = {r_l + r_r:.1f} kN   lam P = {lam * prob.P / 1e3:.1f} kN")

    sys_ = CoupleSystem(prob, d["xy"], u)
    p2 = deepbeam_two(*THETA_TRUE)
    mesh2 = build_mesh(p2)
    arms = own_arms(u, p2, mesh2, lam, *THETA_TRUE)
    print(f"  arms = ({arms[0]:.2f}, {arms[1]:.2f}) mm, from this field's "
          f"own reactions")

    J = sys_.jacobian(th_true)
    Jn = J / np.linalg.norm(J, axis=1, keepdims=True)
    cond = float(np.linalg.cond(Jn))
    off = np.array([abs(J[0, 1]) / abs(J[0, 0]),
                    abs(J[1, 0]) / abs(J[1, 1])])
    print("\n== sensitivity J_ij = dC_i / dtheta_j (kN m per unit theta) ==")
    print(f"  J = [[{J[0, 0]:+9.3f}, {J[0, 1]:+9.3f}],")
    print(f"       [{J[1, 0]:+9.3f}, {J[1, 1]:+9.3f}]]")
    print(f"  row-normalized condition number = {cond:.4f}")
    print(f"  off-diagonal ratios |J12|/|J11| = {off[0]:.2e},  "
          f"|J21|/|J22| = {off[1]:.2e}")
    print(f"  measured dC1/dtheta2 = {J[0, 1]:+.3e} kN m  "
          f"(cut-1 band elements all at x < 1000, so ~0 was expected)")

    M_req = moment_demands(r_l, r_r, arms)
    th_hat, res = sys_.recover_newton(M_req)
    th_grid = sys_.recover_grid(M_req)
    err_pp = (th_hat - th_true) * 100.0
    print("\n== two-cut recovery ==")
    print(f"  M_req = ({M_req[0]:.2f}, {M_req[1]:.2f}) kN m")
    print(f"  {'':>10}{'true':>8}{'newton':>9}{'grid':>8}{'err (pp)':>10}")
    for i in (0, 1):
        print(f"  theta_{i + 1:<4}{th_true[i]:>8.3f}{th_hat[i]:>9.3f}"
              f"{th_grid[i]:>8.3f}{err_pp[i]:>+10.1f}")
    print(f"  newton residual = {res:.2e} kN m")

    J1 = J[0:1, :]
    _, _, Vt = np.linalg.svd(J1)
    null = Vt[-1]
    if null[1] < 0:
        null = -null
    print("\n== one-cut case (cut 1 only) ==")
    print(f"  sensitivity row [dC1/dtheta1, dC1/dtheta2] = "
          f"[{J1[0, 0]:+.3f}, {J1[0, 1]:+.3f}] kN m")
    print(f"  null direction = ({null[0]:+.4f}, {null[1]:+.4f}): "
          f"theta2 is invisible, because every band element entering the "
          f"cut-1 couple lies at x < 1000, outside theta2's support.")

    sigma_C = 0.025 * abs(J[0, 0])
    cov = sigma_C ** 2 * np.linalg.inv(J.T @ J)
    corr = float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]))
    sig_th = np.sqrt(np.diag(cov))
    print("\n== posterior, couple noise sigma_C = 0.025 |J11| per cut ==")
    print(f"  sigma_C = {sigma_C:.3f} kN m")
    print(f"  sigma_theta = ({sig_th[0]:.4f}, {sig_th[1]:.4f})")
    print(f"  correlation(theta1_hat, theta2_hat) = {corr:+.4f}")

    d0 = np.load(FIELDS)
    u10 = d0["u_0.10_3.5"]
    lam10 = float(d0["lam_0.10_3.5"][0])
    p10 = deepbeam_two(0.10, 0.10)
    mesh10 = build_mesh(p10)
    rl10, rr10 = support_reactions(u10.ravel(), p10, mesh10, lam10, 0.10, 0.10)
    arms10 = own_arms(u10, p10, mesh10, lam10, 0.10, 0.10)
    sys10 = CoupleSystem(prob, d0["xy"], u10)
    dem10 = moment_demands(rl10, rr10, arms10)
    rec10 = sys10.recover_grid(dem10)
    short_asym = M_req - sys_.couples(th_true)
    short10 = dem10 - sys10.couples(np.array([0.10, 0.10]))
    from csfm_constitutive import steel_stress
    sel = (np.abs(sys_.cx - CUTS[1]) < BAND_W) & (sys_.cy < BAND)
    sig_s = steel_stress(torch.tensor(sys_.ex[sel]), prob.mat).numpy()
    sel10 = (np.abs(sys10.cx - CUTS[1]) < BAND_W) & (sys10.cy < BAND)
    sig10 = steel_stress(torch.tensor(sys10.ex[sel10]), prob.mat).numpy()
    print("\n== the right cut on its own convention ==")
    print(f"  uniform theta = 0.10 field: arms ({arms10[0]:.2f}, "
          f"{arms10[1]:.2f}) mm, R = ({rl10:.1f}, {rr10:.1f}) kN")
    print(f"  one-parameter recovery at cut 2 = {rec10[1]:.4f} "
          f"({100*(rec10[1]-0.10):+.2f} pp), at cut 1 = {rec10[0]:.4f} "
          f"({100*(rec10[0]-0.10):+.2f} pp)")
    print(f"  band-couple shortfall at the imposed parameters: asymmetric "
          f"right cut {short_asym[1]:.2f} kN m, uniform 0.10 right cut "
          f"{short10[1]:.2f} kN m")
    print(f"  band steel at the right cut, asymmetric field: mean "
          f"{sig_s.mean()/prob.mat.fy:.2f} f_y, max "
          f"{sig_s.max()/prob.mat.fy:.2f} f_y; uniform 0.10 field: mean "
          f"{sig10.mean()/prob.mat.fy:.2f} f_y, max "
          f"{sig10.max()/prob.mat.fy:.2f} f_y")
    own_convention = {
        "uniform_theta_0.10": {
            "arms_mm": list(arms10), "R_kN": [rl10, rr10],
            "M_req_kNm": dem10.tolist(), "recovered": rec10.tolist(),
            "bias_pp": [100.0 * (rec10[0] - 0.10),
                        100.0 * (rec10[1] - 0.10)],
            "couple_shortfall_kNm": short10.tolist(),
            "band_steel_over_fy_cut2": {"mean": float(sig10.mean()
                                                      / prob.mat.fy),
                                        "max": float(sig10.max()
                                                     / prob.mat.fy)}},
        "asymmetric": {
            "couple_shortfall_kNm": short_asym.tolist(),
            "band_steel_over_fy_cut2": {"mean": float(sig_s.mean()
                                                      / prob.mat.fy),
                                        "max": float(sig_s.max()
                                                     / prob.mat.fy)}}}

    out = {
        "uniform_check": check,
        "right_cut_own_convention": own_convention,
        "theta_true": th_true.tolist(),
        "delta_mm": DELTA,
        "lam": lam,
        "R_left_kN": r_l, "R_right_kN": r_r,
        "arms_mm": list(arms),
        "arm_rule": "each cut at the contact centroid of its own support "
                    "reaction on this field",
        "M_req_kNm": M_req.tolist(),
        "J_kNm": J.tolist(),
        "condition_number_rownorm": cond,
        "offdiag_ratios": off.tolist(),
        "theta_hat_newton": th_hat.tolist(),
        "theta_hat_grid": th_grid.tolist(),
        "error_pp": err_pp.tolist(),
        "one_cut_null_direction": null.tolist(),
        "sigma_C_kNm": sigma_C,
        "sigma_theta": sig_th.tolist(),
        "correlation": corr,
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
