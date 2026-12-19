"""Quantities plotted by the figures, computed from the reference fields.

Reads oracle/fields_theta.npz.
Writes figures/figdata.npz.

Run:  python scripts/figdata.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "oracle"))

from arclength_oracle import build_mesh
from csfm_constitutive import membrane
from identify import rho_x_of_theta
from oracle_rho_sweep import deepbeam_rho, RHO_NOM
from problem import DeepBeam
from recover_nodal import internal_forces
from recover_utils import (element_strains, bracket_root, state_arm,
                           fields_path, out_path)

FIELDS = fields_path(HERE.parent / "oracle" / "fields_theta.npz")
OUT = out_path(HERE.parent / "figures" / "figdata.npz")

NX, NY = 40, 20
BAND = 150.0
X_CUT = 700.0
BAND_W = 50.0
REF = ("0.00", "3.5")


def cell_fields(prob, xy, u, theta):
    """Cell-centered stress and strain, each an (NY, NX) array.

    Each cell value is the mean of its two constant-strain triangles.
    """
    cx, cy, ex, ey, gxy = element_strains(xy, u, NX, NY)
    X = torch.tensor(cx).unsqueeze(-1)
    Y = torch.tensor(cy).unsqueeze(-1)
    st = membrane(torch.tensor(ex).unsqueeze(-1), torch.tensor(ey).unsqueeze(-1),
                  torch.tensor(gxy).unsqueeze(-1),
                  rho_x_of_theta(prob, X, Y, torch.tensor(float(theta))),
                  prob.rho_y(X, Y), prob.mat, soften=True)
    out = {}
    for k, v in (("sx", st["sigma_x"]), ("sy", st["sigma_y"]),
                 ("txy", st["tau_xy"])):
        out[k] = v.squeeze().numpy()
    out.update(cx=cx, cy=cy, ex=ex, ey=ey, gxy=gxy)
    for k in list(out):
        a = out[k]
        out[k] = 0.5 * (a[0::2] + a[1::2])
    n = out["cx"].size
    assert n == NX * NY, n
    for k in list(out):
        out[k] = out[k].reshape(NY, NX)
    return out


def principal(sx, sy, txy):
    """Principal stresses s1, s3 and the direction (rad) of s3."""
    m = 0.5 * (sx + sy)
    r = np.sqrt((0.5 * (sx - sy)) ** 2 + txy ** 2)
    s1, s3 = m + r, m - r
    ang = 0.5 * np.arctan2(2.0 * txy, sx - sy)
    return s1, s3, ang + np.pi / 2.0


def tie_profile(prob, f):
    """Cell-column x (mm) and band tension T (kN) along the span."""
    dy = prob.H / NY
    band_rows = f["cy"][:, 0] < BAND
    t = prob.t
    T = (f["sx"][band_rows, :] * dy * t).sum(axis=0) / 1e3
    x = f["cx"][0, :]
    return x, T


def internal_moment_profile(prob, f, y0):
    """Moment of sigma_x about y0, station by station, in kN m."""
    dy = prob.H / NY
    return (f["sx"] * (f["cy"] - y0) * dy * prob.t).sum(axis=0) / 1e6


def cut_quantities(prob, cx, cy, ex, ey, gxy, area, theta):
    """sigma_x, y and area weight dA of the cells in the cut strip.

    The strip is |x - X_CUT| < BAND_W.
    """
    sel = np.abs(cx - X_CUT) < BAND_W
    X = torch.tensor(cx[sel]).unsqueeze(-1)
    Y = torch.tensor(cy[sel]).unsqueeze(-1)
    st = membrane(torch.tensor(ex[sel]).unsqueeze(-1),
                  torch.tensor(ey[sel]).unsqueeze(-1),
                  torch.tensor(gxy[sel]).unsqueeze(-1),
                  rho_x_of_theta(prob, X, Y, torch.tensor(float(theta))),
                  prob.rho_y(X, Y), prob.mat, soften=True)
    sx = st["sigma_x"].squeeze().numpy()
    ys = cy[sel]
    dA = area / (2.0 * BAND_W) * prob.t
    return sx, ys, dA


def band_couple(prob, cx, cy, ex, ey, gxy, area, theta):
    """Tie force T (kN), lever arm z (mm) and couple T z (kN m) at the cut.

    z runs between the tension centroid in the band and the compression
    centroid above it.
    """
    sx, ys, dA = cut_quantities(prob, cx, cy, ex, ey, gxy, area, theta)
    inb = ys < BAND
    T = float((sx[inb] * dA).sum()) / 1e3
    wT = np.clip(sx[inb], 0.0, None)
    yT = float((wT * ys[inb]).sum() / max(wT.sum(), 1e-9))
    wC = np.clip(-sx[~inb], 0.0, None)
    yC = float((wC * ys[~inb]).sum() / max(wC.sum(), 1e-9))
    z = yC - yT
    return T, z, T * z / 1e3


def recover_band(prob, cx, cy, ex, ey, gxy, area, lam, a_arm,
                 grid=None):
    """Root theta of the band couple against R (X_CUT - a_arm).

    Returns (root, grid, f, M_req).
    """
    if grid is None:
        grid = np.linspace(0.0, 0.70, 71)
    R = lam * prob.P / 2.0
    M_req = R * (X_CUT - a_arm) / 1e6
    f = np.array([band_couple(prob, cx, cy, ex, ey, gxy, area, g)[2] - M_req
                  for g in grid])
    root = bracket_root(f, grid)
    return root, grid, f, M_req


def main() -> None:
    d = np.load(FIELDS)
    prob = DeepBeam()
    xy = d["xy"]
    area = (prob.L / NX) * (prob.H / NY) / 2.0
    thetas = [float(t) for t in d["theta_true"]]
    deltas = [float(t) for t in d["deltas"]]
    out = {}

    print("field at the reference state ...", flush=True)
    th_r, dl_r = REF
    u_r = d[f"u_{th_r}_{dl_r}"]
    f_r = cell_fields(prob, xy, u_r, float(th_r))
    s1, s3, ang = principal(f_r["sx"], f_r["sy"], f_r["txy"])
    out.update(cx=f_r["cx"], cy=f_r["cy"], sx=f_r["sx"], sy=f_r["sy"],
               txy=f_r["txy"], ex=f_r["ex"], s1=s1, s3=s3, ang=ang,
               lam_ref=float(d[f"lam_{th_r}_{dl_r}"][0]))

    x, T = tie_profile(prob, f_r)
    R = out["lam_ref"] * prob.P / 2.0
    arm_ref = state_arm(d, f"{th_r}_{dl_r}")
    out["arm_ref"] = arm_ref
    M_app = R * np.clip(x - arm_ref, 0.0, None) / 1e6
    z_implied = np.where(np.abs(T) > 1.0, M_app * 1e3 / np.maximum(T, 1e-9),
                         np.nan)
    yT, yC = [], []
    for c in range(NX):
        col_s, col_y = f_r["sx"][:, c], f_r["cy"][:, c]
        wT = np.clip(col_s * (col_y < BAND), 0.0, None)
        wC = np.clip(-col_s * (col_y >= BAND), 0.0, None)
        yT.append((wT * col_y).sum() / max(wT.sum(), 1e-9))
        yC.append((wC * col_y).sum() / max(wC.sum(), 1e-9))
    yT, yC = np.array(yT), np.array(yC)
    out.update(prof_x=x, prof_T=T, prof_Mapp=M_app, prof_z=z_implied,
               prof_yT=yT, prof_yC=yC, prof_zfield=yC - yT)

    eps_band = []
    for th in (0.0, 0.20, 0.40):
        k = f"u_{th:.2f}_{dl_r}"
        if k not in d:
            eps_band.append(np.full_like(x, np.nan)); continue
        fx = cell_fields(prob, xy, d[k], th)
        rows = fx["cy"][:, 0] < BAND
        eps_band.append(fx["ex"][rows, :].mean(axis=0))
    out["eps_band"] = np.array(eps_band)

    print("observables ...", flush=True)
    dxc, dyc = prob.L / NX, prob.H / NY

    def pointwise(u, theta, rows=None):
        """Squared equilibrium residual of the cell stress field."""
        f = cell_fields(prob, xy, u, theta)
        r1 = (np.gradient(f["sx"], dxc, axis=1)
              + np.gradient(f["txy"], dyc, axis=0))
        r2 = (np.gradient(f["txy"], dxc, axis=1)
              + np.gradient(f["sy"], dyc, axis=0))
        sq = r1 ** 2 + r2 ** 2
        return sq if rows is None else sq[:rows, 1:-1].mean()

    trial = np.linspace(0.0, 0.70, 29)
    pw, tie, argmin = [], [], []
    for th in thetas:
        k = f"u_{th:.2f}_{dl_r}"
        if k not in d:
            pw.append(np.full(trial.size, np.nan))
            tie.append(np.full(trial.size, np.nan))
            argmin.append(np.nan)
            continue
        uu = d[k]
        v = np.array([pointwise(uu, g)[1:-1, 1:-1].mean() for g in trial])
        pw.append(v)
        argmin.append(float(trial[v.argmin()]))
        cx_, cy_, ex_, ey_, gxy_ = element_strains(xy, uu, NX, NY)
        tie.append(np.array([band_couple(prob, cx_, cy_, ex_, ey_, gxy_,
                                         area, g)[0] for g in trial]))
        print(f"  true {th:.2f}: pointwise minimized at {argmin[-1]:.3f}",
              flush=True)
    out.update(obs_trial=trial, obs_pw=np.array(pw), obs_tie=np.array(tie),
               obs_argmin=np.array(argmin), obs_theta=np.array(thetas))

    print("sensitivity map ...", flush=True)
    u_o = d[f"u_0.20_{dl_r}"]
    h = 0.05
    smap = (np.sqrt(pointwise(u_o, 0.20 + h)) - np.sqrt(pointwise(u_o, 0.20 - h))) / (2 * h)
    out["sens_map"] = np.abs(smap)

    print("dilution ...", flush=True)
    betas, sens = [], []
    for rows in range(3, NY + 1):
        v = np.array([pointwise(u_o, g, rows=rows) for g in trial])
        betas.append(3.0 / rows)
        sens.append(float((v.max() - v.min()) / v.mean()))
    out.update(dil_beta=np.array(betas), dil_sens=np.array(sens))

    print("signal fraction ...", flush=True)
    eps = np.logspace(-4.3, -1.6, 60)
    e_t = torch.tensor(eps).unsqueeze(-1)
    z_t = torch.zeros_like(e_t)
    y_b = torch.full_like(e_t, 50.0)
    rho_b = rho_x_of_theta(prob, z_t, y_b, torch.tensor(0.0))
    st = membrane(e_t, z_t, z_t, rho_b, prob.rho_y(z_t, y_b), prob.mat,
                  soften=True)
    sx_tot = st["sigma_x"].squeeze().numpy()
    st0 = membrane(e_t, z_t, z_t, torch.zeros_like(rho_b),
                   prob.rho_y(z_t, y_b), prob.mat, soften=True)
    sx_conc = st0["sigma_x"].squeeze().numpy()
    share = np.clip((sx_tot - sx_conc) / np.where(np.abs(sx_tot) > 1e-9,
                                                  sx_tot, np.nan), 0.0, 1.0)
    eps_reached = float(np.abs(f_r["ex"][f_r["cy"] < BAND]).max())
    out.update(sf_eps=eps, sf_share=share, sf_reached=eps_reached,
               sf_yield=prob.mat.fy / prob.mat.Es)
    print(f"  band reaches {eps_reached:.2e}; yield at "
          f"{prob.mat.fy/prob.mat.Es:.2e}", flush=True)

    print("reactions ...", flush=True)
    xs_ref, rs_ref, cents = None, None, []
    for th in thetas:
        row = []
        for dl in deltas:
            k = f"u_{th:.2f}_{dl:.1f}"
            if k not in d:
                row.append(np.nan); continue
            pr = deepbeam_rho(RHO_NOM * (1 - th)); mh = build_mesh(pr)
            uu = d[k].ravel(); lm = float(d[f"lam_{th:.2f}_{dl:.1f}"][0])
            Rv = internal_forces(uu, pr, mh, th) - lm * mh.F_ref
            fx = np.asarray(mh.fixed, bool)
            xs, rs = [], []
            for n in range(mh.n_node):
                if fx[2 * n + 1] and mh.xy[n, 0] < 600:
                    xs.append(mh.xy[n, 0]); rs.append(Rv[2 * n + 1] / 1e3)
            xs, rs = np.array(xs), np.array(rs)
            row.append(float((xs * rs).sum() / rs.sum()))
            if th == 0.20 and abs(dl - 3.5) < 1e-9:
                xs_ref, rs_ref = xs, rs
        cents.append(row)
    out.update(react_x=xs_ref, react_r=rs_ref,
               cent=np.array(cents), cent_theta=np.array(thetas),
               cent_delta=np.array(deltas))

    print("moment profile ...", flush=True)
    y0 = prob.H / 2.0
    M_int = internal_moment_profile(prob, f_r, y0)
    xs_m = f_r["cx"][0, :]
    out.update(mom_x=xs_m, mom_int=M_int,
               mom_a250=R * np.clip(xs_m - 250.0, 0, None) / 1e6,
               mom_a370=R * np.clip(xs_m - 370.0, 0, None) / 1e6,
               mom_acent=R * np.clip(xs_m - arm_ref, 0, None) / 1e6)

    print("arm sweep ...", flush=True)
    arms = np.linspace(240.0, 440.0, 21)
    arm_rec = np.full((len(thetas), arms.size), np.nan)
    for i, th in enumerate(thetas):
        k = f"u_{th:.2f}_{dl_r}"
        if k not in d:
            continue
        lm = float(d[f"lam_{th:.2f}_{dl_r}"][0])
        cx, cy, ex, ey, gxy = element_strains(xy, d[k], NX, NY)
        for j, a in enumerate(arms):
            arm_rec[i, j] = recover_band(prob, cx, cy, ex, ey, gxy, area,
                                         lm, float(a))[0]
    out.update(arm_a=arms, arm_rec=arm_rec)
    H_ARM = 5.0
    arm_own = np.full(len(thetas), np.nan)
    arm_sens = np.full(len(thetas), np.nan)
    for i, th in enumerate(thetas):
        k = f"u_{th:.2f}_{dl_r}"
        if k not in d:
            continue
        lm = float(d[f"lam_{th:.2f}_{dl_r}"][0])
        a0 = state_arm(d, f"{th:.2f}_{dl_r}")
        cx, cy, ex, ey, gxy = element_strains(xy, d[k], NX, NY)
        rp = recover_band(prob, cx, cy, ex, ey, gxy, area, lm, a0 + H_ARM)[0]
        rm = recover_band(prob, cx, cy, ex, ey, gxy, area, lm, a0 - H_ARM)[0]
        arm_own[i] = a0
        arm_sens[i] = (rp - rm) / (2.0 * H_ARM)
    out.update(arm_own=arm_own, arm_sens=arm_sens)

    print("recovery ...", flush=True)
    rng = np.random.default_rng(0)
    noises = [0.0, 0.02, 0.05]
    rec = np.full((len(thetas), len(noises), 5), np.nan)
    fcurves = []
    for i, th in enumerate(thetas):
        k = f"u_{th:.2f}_{dl_r}"
        if k not in d:
            fcurves.append(np.full(71, np.nan)); continue
        lm = float(d[f"lam_{th:.2f}_{dl_r}"][0])
        cx, cy, ex, ey, gxy = element_strains(xy, d[k], NX, NY)
        scale = np.abs(ex[cy < BAND]).mean()
        a_i = state_arm(d, f"{th:.2f}_{dl_r}")
        r0_, g_, f_, _ = recover_band(prob, cx, cy, ex, ey, gxy, area,
                                      lm, a_i)
        fcurves.append(f_)
        for j, nz in enumerate(noises):
            for r in range(5 if nz > 0 else 1):
                if nz == 0.0:
                    rec[i, j, :] = r0_
                    break
                e2 = [a + rng.normal(0.0, nz * scale, a.shape)
                      for a in (ex, ey, gxy)]
                rec[i, j, r] = recover_band(prob, cx, cy, *e2, area,
                                            lm, a_i)[0]
        print(f"  theta {th:.2f}: no noise {r0_:.3f}, "
              f"2 % {np.nanmean(rec[i,1]):.3f}, 5 % {np.nanmean(rec[i,2]):.3f}",
              flush=True)
    out.update(rec_theta=np.array(thetas), rec_noise=np.array(noises),
               rec=rec, rec_grid=np.linspace(0.0, 0.70, 71),
               rec_f=np.array(fcurves))

    print("noise models ...", flush=True)
    import noise_study
    nm_theta, nm_rec = noise_study.run_models(d)
    out.update(nm_theta=nm_theta, nm_rec=nm_rec,
               nm_models=np.array(noise_study.MODELS))
    for mi, mdl in enumerate(noise_study.MODELS):
        cells = "  ".join(
            f"{np.nanmean(nm_rec[mi, ti]):.3f}+-{np.nanstd(nm_rec[mi, ti]):.3f}"
            for ti in range(nm_theta.size))
        print(f"  {mdl:>11}: {cells}", flush=True)

    print("load levels ...", flush=True)
    rec_dl = np.full((len(thetas), len(deltas)), np.nan)
    arm_dl = np.full((len(thetas), len(deltas)), np.nan)
    for i, th in enumerate(thetas):
        for j, dl in enumerate(deltas):
            k = f"u_{th:.2f}_{dl:.1f}"
            if k not in d:
                continue
            lm = float(d[f"lam_{th:.2f}_{dl:.1f}"][0])
            cx, cy, ex, ey, gxy = element_strains(xy, d[k], NX, NY)
            arm_dl[i, j] = state_arm(d, f"{th:.2f}_{dl:.1f}")
            rec_dl[i, j] = recover_band(prob, cx, cy, ex, ey, gxy, area,
                                        lm, arm_dl[i, j])[0]
    out["rec_dl"] = rec_dl
    out["arm_dl"] = arm_dl

    np.savez_compressed(OUT, **out)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
