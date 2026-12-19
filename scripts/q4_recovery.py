"""Band-strain identification on the quadrilateral reference fields.

Solves the band-strain identification on fields generated with four-node
quadrilaterals at 2 by 2 Gauss points, each state at its own reaction centroid,
and compares with the triangle fields at a common arm of 370 mm. Also recovers
theta from the assembled nodal forces.

Reads oracle/q4_fields_theta.npz, oracle/fields_theta.npz.

Run:  python scripts/q4_recovery.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from recover_utils import bracket_root

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "oracle"))

import q4_oracle as Q
from arclength_oracle import Material, membrane

from recover_utils import state_arm, fields_path

FIELDS = HERE.parent / "oracle" / "q4_fields_theta.npz"
CST = fields_path(HERE.parent / "oracle" / "fields_theta.npz")
COMMON_ARM = 370.0

L, H, T_THK = 2000.0, 1000.0, 300.0
NX, NY = 40, 20
BAND, RHO_NOM, RHO_MIN, RHO_Y = 150.0, 0.012, 0.0010, 0.0025
X_CUT, P_REF, A_NOM = 700.0, 800.0e3, 250.0


def cell_state(mesh, u, theta, mat):
    """Element-center coordinates (mm) and sigma_x (MPa) of every
    quadrilateral."""
    cx, cy, sx = [], [], []
    for q in mesh.quads:
        xe = mesh.xy[q]
        dofs = np.array([d for n in q for d in (2 * n, 2 * n + 1)])
        dNxy, _ = Q.shape_derivs(xe, 0.0, 0.0)
        eps = Q.b_matrix(dNxy) @ u[dofs]
        yc = xe[:, 1].mean()
        rx = RHO_NOM * (1.0 - theta) if yc < BAND else RHO_MIN
        sig, _, _ = membrane(eps[0], eps[1], eps[2], rx, RHO_Y, mat)
        cx.append(xe[:, 0].mean()); cy.append(yc)
        sx.append(float(np.asarray(sig).ravel()[0]))
    return np.array(cx), np.array(cy), np.array(sx)


def reaction_centroid(mesh, u, lam, mat, theta):
    """x (mm) of the left bearing reaction, from the assembled nodal forces."""
    F, _ = Q.assemble(u, mesh, RHO_NOM * (1.0 - theta), mat, T_THK)
    R = F - lam * mesh.F_ref
    fx = np.asarray(mesh.fixed, bool)
    xs, rs = [], []
    for n in range(mesh.xy.shape[0]):
        if fx[2 * n + 1] and mesh.xy[n, 0] < 600.0:
            xs.append(mesh.xy[n, 0]); rs.append(R[2 * n + 1])
    xs, rs = np.array(xs), np.array(rs)
    return float((xs * rs).sum() / rs.sum())


def strip_state(mesh, u, x_cut=X_CUT):
    """Element centers and strains [eps_x, eps_y, gamma_xy] in the cut
    strip, independent of theta."""
    cx, cy, eps = [], [], []
    for q in mesh.quads:
        xe = mesh.xy[q]
        xc = float(xe[:, 0].mean())
        if abs(xc - x_cut) >= (L / NX):
            continue
        dofs = np.array([d for n in q for d in (2 * n, 2 * n + 1)])
        dNxy, _ = Q.shape_derivs(xe, 0.0, 0.0)
        eps.append(Q.b_matrix(dNxy) @ u[dofs])
        cx.append(xc); cy.append(float(xe[:, 1].mean()))
    return np.array(cx), np.array(cy), np.array(eps)


def couple_from(st, theta, mat):
    """Tie resultant (kN), arm (mm) and couple (kN m) on the cut, from a
    strip_state result."""
    cx, cy, eps = st
    sx = []
    for e, yc in zip(eps, cy):
        rx = RHO_NOM * (1.0 - theta) if yc < BAND else RHO_MIN
        sig, _, _ = membrane(e[0], e[1], e[2], rx, RHO_Y, mat)
        sx.append(float(np.asarray(sig).ravel()[0]))
    s, y = np.array(sx), cy
    dA = (H / NY) * T_THK / 2.0
    inb = y < BAND
    Tf = float((s[inb] * dA).sum())
    wT = np.clip(s[inb], 0.0, None)
    wC = np.clip(-s[~inb], 0.0, None)
    yT = float((wT * y[inb]).sum() / max(wT.sum(), 1e-9))
    yC = float((wC * y[~inb]).sum() / max(wC.sum(), 1e-9))
    return Tf / 1e3, (yC - yT), Tf * (yC - yT) / 1e6


def couple(mesh, u, theta, mat):
    """Tie resultant (kN), arm (mm) and couple (kN m) on the cut."""
    cx, cy, sx = cell_state(mesh, u, theta, mat)
    sel = np.abs(cx - X_CUT) < (L / NX)
    s, y = sx[sel], cy[sel]
    dA = (H / NY) * T_THK / 2.0
    inb = y < BAND
    Tf = float((s[inb] * dA).sum())
    wT = np.clip(s[inb], 0.0, None)
    wC = np.clip(-s[~inb], 0.0, None)
    yT = float((wT * y[inb]).sum() / max(wT.sum(), 1e-9))
    yC = float((wC * y[~inb]).sum() / max(wC.sum(), 1e-9))
    return Tf / 1e3, (yC - yT), Tf * (yC - yT) / 1e6


def main() -> None:
    d = np.load(FIELDS)
    mat = Material(fc=30.0)
    mesh = Q.build_q4(L, H, NX, NY, A_NOM, 200.0, P_REF)
    thetas = [float(t) for t in d["theta_true"]]
    deltas = [float(t) for t in d["deltas"]]
    grid = np.linspace(0.0, 0.70, 71)

    print("Band-strain recovery on quadrilateral fields\n")
    print(f"{'theta':>7}{'delta':>7}{'a (mm)':>9}{'T (kN)':>9}{'z (mm)':>9}"
          f"{'couple':>9}{'needed':>9}{'gap %':>8}{'rec':>8}{'err pp':>8}")
    rows = {}
    for th in thetas:
        for dl in deltas:
            k = f"u_{th:.2f}_{dl:.1f}"
            if k not in d.files:
                continue
            u = d[k].ravel()
            lam = float(np.atleast_1d(d[f"lam_{th:.2f}_{dl:.1f}"])[0])
            a = reaction_centroid(mesh, u, lam, mat, th)
            M_req = lam * P_REF / 2.0 * (X_CUT - a) / 1e6
            st = strip_state(mesh, u)
            Tf, z, C = couple_from(st, th, mat)
            f = np.array([couple_from(st, g, mat)[2] - M_req for g in grid])
            rec = bracket_root(f, grid)
            gap = 100.0 * (C - M_req) / M_req
            rows[(th, dl)] = rec
            print(f"{th:>7.2f}{dl:>7.1f}{a:>9.1f}{Tf:>9.1f}{z:>9.1f}"
                  f"{C:>9.1f}{M_req:>9.1f}{gap:>8.1f}"
                  f"{('none' if np.isnan(rec) else f'{rec:.3f}'):>8}"
                  f"{('--' if np.isnan(rec) else f'{100*(rec-th):+.1f}'):>8}")

    ok = [(k, v) for k, v in rows.items() if np.isfinite(v) and k[0] > 0]
    if ok:
        bias = np.array([abs(v - k[0]) * 100 for k, v in ok])
        print(f"\nquadrilateral: mean |bias| {bias.mean():.1f} pp, "
              f"range {bias.min():.1f} to {bias.max():.1f} pp over "
              f"{len(ok)} states  (each state at its own reaction centroid)")
    common_arm(mesh, mat, d, thetas, deltas, grid)


def common_arm(mesh, mat, d, thetas, deltas, grid):
    """Quadrilateral and triangle recoveries at COMMON_ARM and at each
    field's own centroid; returns the absolute errors (pp)."""
    import figdata as FD
    from problem import DeepBeam
    from recover_utils import element_strains

    prob = DeepBeam()
    c = np.load(CST)
    area = (prob.L / FD.NX) * (prob.H / FD.NY) / 2.0
    rows = {"quadrilateral": {"common": [], "own": []},
            "triangulation": {"common": [], "own": []}}
    print(f"\nthe two discretizations at a common arm of {COMMON_ARM:.0f} mm, "
          f"and each at its own centroid\n")
    print(f"{'theta':>7}{'delta':>7}{'q4 common':>11}{'q4 own':>9}"
          f"{'cst common':>12}{'cst own':>9}")
    for th in thetas:
        if th == 0.0:
            continue
        for dl in deltas:
            kq = f"u_{th:.2f}_{dl:.1f}"
            kc = f"u_{th:.2f}_{dl:.1f}"
            if kq not in d.files or kc not in c.files:
                continue
            u = d[kq].ravel()
            lam = float(np.atleast_1d(d[f"lam_{th:.2f}_{dl:.1f}"])[0])
            a_q4 = reaction_centroid(mesh, u, lam, mat, th)
            st = strip_state(mesh, u)
            C_of = np.array([couple_from(st, g, mat)[2] for g in grid])
            vals = {}
            for tag, a in (("common", COMMON_ARM), ("own", a_q4)):
                M_req = lam * P_REF / 2.0 * (X_CUT - a) / 1e6
                f = C_of - M_req
                vals[tag] = bracket_root(f, grid)
                if np.isfinite(vals[tag]):
                    rows["quadrilateral"][tag].append(abs(vals[tag] - th) * 100)
            lam_c = float(np.atleast_1d(c[f"lam_{th:.2f}_{dl:.1f}"])[0])
            cx, cy, ex, ey, gxy = element_strains(c["xy"], c[kc], FD.NX, FD.NY)
            cvals = {}
            for tag, a in (("common", COMMON_ARM),
                           ("own", state_arm(c, f"{th:.2f}_{dl:.1f}"))):
                cvals[tag] = FD.recover_band(prob, cx, cy, ex, ey, gxy, area,
                                             lam_c, a)[0]
                if np.isfinite(cvals[tag]):
                    rows["triangulation"][tag].append(abs(cvals[tag] - th) * 100)
            print(f"{th:>7.2f}{dl:>7.1f}{vals['common']:>11.3f}"
                  f"{vals['own']:>9.3f}{cvals['common']:>12.3f}"
                  f"{cvals['own']:>9.3f}")
    for name, r in rows.items():
        for tag, v in r.items():
            if v:
                print(f"  {name:>14} at the {tag:>6} arm: mean |bias| "
                      f"{np.mean(v):.1f} pp over {len(v)} states "
                      f"(range {min(v):.1f} to {max(v):.1f})")
    return rows


def band_imbalance(mesh, u, theta, lam, mat, x_cut=X_CUT):
    """Sum of the x nodal residuals over the free band nodes left of the
    cut, in kN."""
    F, _ = Q.assemble(u, mesh, RHO_NOM * (1.0 - theta), mat, T_THK)
    R = F - lam * mesh.F_ref
    fx = np.asarray(mesh.fixed, bool)
    tot = 0.0
    for n in range(mesh.xy.shape[0]):
        if (mesh.xy[n, 1] < BAND and mesh.xy[n, 0] < x_cut
                and not fx[2 * n]):
            tot += R[2 * n]
    return tot / 1e3


def exact_instance_a() -> None:
    """Recover theta from the assembled nodal forces, quadrilateral fields."""
    d = np.load(FIELDS)
    mat = Material(fc=30.0)
    mesh = Q.build_q4(L, H, NX, NY, A_NOM, 200.0, P_REF)
    grid = np.linspace(0.0, 0.70, 71)
    print("\n\nExact form (assembled nodal forces) on quadrilateral fields\n")
    print(f"{'theta':>7}{'delta':>7}{'recovered':>11}{'error pp':>10}")
    errs = []
    for th in [float(t) for t in d["theta_true"]]:
        for dl in [float(t) for t in d["deltas"]]:
            k = f"u_{th:.2f}_{dl:.1f}"
            if k not in d.files:
                continue
            u = d[k].ravel()
            lam = float(np.atleast_1d(d[f"lam_{th:.2f}_{dl:.1f}"])[0])
            f = np.array([band_imbalance(mesh, u, g, lam, mat) for g in grid])
            s = np.where(np.sign(f[:-1]) != np.sign(f[1:]))[0]
            if not len(s):
                print(f"{th:>7.2f}{dl:>7.1f}{'none':>11}{'--':>10}")
                continue
            r = bracket_root(f, grid)
            if not np.isfinite(r):
                continue
            errs.append(abs(r - th) * 100)
            print(f"{th:>7.2f}{dl:>7.1f}{r:>11.4f}{100*(r-th):>+10.3f}")
    if errs:
        print(f"\nmean |error| {np.mean(errs):.3f} pp over {len(errs)} states")


if __name__ == "__main__":
    main()
    exact_instance_a()
