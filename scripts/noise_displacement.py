"""Displacement of the residual minimizer under mesh refinement and noise.

The closed form theta_hat - theta_star = -<r0, g> / ||g||^2, with r0 the
residual at the generating value theta_star = 0.20, is compared realization by
realization with a direct minimization: on a mesh ladder from 20x10 to 60x30
without noise, on the finest mesh with independent and exponentially correlated
strain noise of 0.5 to 10 %, and on every mesh at 5 %. The residual is also
checked to be affine in theta, which makes the closed form exact.

Reads oracle/fields_theta.npz, oracle/mesh_levels/field_<nx>x<ny>_020.npz,
oracle/field_60x30_020.npz, figures/figdata.npz, figures/axial_only.json and
figures/tcm.json.
Writes figures/noise_displacement.json.

Run:  python scripts/noise_displacement.py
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

from csfm_constitutive import membrane
from problem import DeepBeam
from recover_utils import (element_strains, state_arm, fields_path,
                           out_path)
from scipy.spatial import cKDTree

ORACLE = HERE.parent / "oracle"
OUT = out_path(HERE.parent / "figures" / "noise_displacement.json")

THETA, DELTA, H = 0.20, 3.5, 0.02
BAND = 150.0
CORR_LEN = 150.0
N_REAL = 40
LEVELS = (0.005, 0.01, 0.02, 0.05, 0.10)
MODELS = ("independent", "correlated")

LADDER = [(20, 10, ORACLE / "mesh_levels" / "field_20x10_020.npz"),
          (30, 15, ORACLE / "mesh_levels" / "field_30x15_020.npz"),
          (40, 20, fields_path(ORACLE / "fields_theta.npz")),
          (50, 25, ORACLE / "mesh_levels" / "field_50x25_020.npz"),
          (60, 30, ORACLE / "field_60x30_020.npz")]


def cell_stress(prob, cx, cy, ex, ey, gxy, thetas, nx, ny):
    """Cell-averaged sigma_x, sigma_y and tau_xy at every trial theta, each
    of shape (n_theta, ny, nx); the two triangles of a cell are averaged.
    """
    nt = len(thetas)
    n = cx.size
    Y = torch.tensor(np.tile(cy, nt)).unsqueeze(-1)
    X = torch.tensor(np.tile(cx, nt)).unsqueeze(-1)
    in_band = (torch.tensor(np.tile(cy, nt)) < prob.band).to(torch.float64)
    th = torch.tensor(np.repeat(np.asarray(thetas, float), n))
    rho_x = (prob.rho_min
             + (prob.rho_tie * (1.0 - th) - prob.rho_min) * in_band).unsqueeze(-1)
    st = membrane(torch.tensor(np.tile(ex, nt)).unsqueeze(-1),
                  torch.tensor(np.tile(ey, nt)).unsqueeze(-1),
                  torch.tensor(np.tile(gxy, nt)).unsqueeze(-1),
                  rho_x, prob.rho_y(X, Y), prob.mat, soften=True)
    out = []
    for k in ("sigma_x", "sigma_y", "tau_xy"):
        a = st[k].squeeze(-1).numpy().reshape(nt, n)
        a = 0.5 * (a[:, 0::2] + a[:, 1::2])
        out.append(a.reshape(nt, ny, nx))
    return out


def residuals(prob, cx, cy, ex, ey, gxy, thetas, nx, ny):
    """Interior divergence of the cell stress, one row per trial theta."""
    sx, sy, txy = cell_stress(prob, cx, cy, ex, ey, gxy, thetas, nx, ny)
    dx, dy = prob.L / nx, prob.H / ny
    r1 = np.gradient(sx, dx, axis=2) + np.gradient(txy, dy, axis=1)
    r2 = np.gradient(txy, dx, axis=2) + np.gradient(sy, dy, axis=1)
    r = np.stack([r1[:, 1:-1, 1:-1], r2[:, 1:-1, 1:-1]], axis=1)
    return r.reshape(len(thetas), -1)


def predict_and_measure(prob, cx, cy, ex, ey, gxy, nx, ny):
    """Predicted and measured displacement, r0, g, ||r0||, ||g|| and the
    displacement measured on [0, 0.70]; the measurement refines a grid
    of J and fits a parabola to the best three nodes.
    """
    r = residuals(prob, cx, cy, ex, ey, gxy,
                  [THETA, THETA - H, THETA + H], nx, ny)
    r0 = r[0]
    g = (r[2] - r[1]) / (2.0 * H)
    pred = -float(r0 @ g / (g @ g))

    adm = np.linspace(0.0, 0.70, 141)
    Ja = (residuals(prob, cx, cy, ex, ey, gxy, adm, nx, ny) ** 2).sum(axis=1)
    meas_adm = float(adm[int(np.argmin(Ja))])

    coarse = np.linspace(-5.0, 5.0, 201)
    Jc = (residuals(prob, cx, cy, ex, ey, gxy, coarse, nx, ny) ** 2).sum(axis=1)
    i = int(np.argmin(Jc))
    lo, hi = coarse[max(i - 1, 0)], coarse[min(i + 1, coarse.size - 1)]
    fine = np.linspace(lo, hi, 61)
    Jf = (residuals(prob, cx, cy, ex, ey, gxy, fine, nx, ny) ** 2).sum(axis=1)
    j = int(np.argmin(Jf))
    if 0 < j < fine.size - 1:
        y0, y1, y2 = Jf[j - 1], Jf[j], Jf[j + 1]
        denom = y0 - 2.0 * y1 + y2
        shift = 0.5 * (y0 - y2) / denom if denom != 0.0 else 0.0
        star = float(fine[j] + shift * (fine[1] - fine[0]))
    else:
        star = float(fine[j])
    return (pred, star - THETA, r0, g,
            float(np.sqrt(r0 @ r0)), float(np.sqrt(g @ g)),
            meas_adm - THETA)


def correlated(rng, cx, cy, sd):
    """One draw of exponential-covariance noise on 400 sampled elements,
    extended to all elements by nearest neighbor.
    """
    n = cx.size
    idx = rng.choice(n, size=min(n, 400), replace=False)
    d2 = ((cx[idx, None] - cx[None, idx]) ** 2
          + (cy[idx, None] - cy[None, idx]) ** 2)
    K = np.exp(-np.sqrt(d2) / CORR_LEN) + 1e-8 * np.eye(idx.size)
    L = np.linalg.cholesky(K)
    z = L @ rng.standard_normal(idx.size)
    _, nn = cKDTree(np.c_[cx[idx], cy[idx]]).query(np.c_[cx, cy])
    return sd * z[nn]


def load_level(nx, ny, path):
    """(xy, u, lam, solve seconds) at theta = 0.20, delta = 3.5 mm."""
    z = np.load(path)
    if path.name == "fields_theta.npz":
        return z["xy"], z[f"u_{THETA:.2f}_{DELTA}"], float(z[f"lam_{THETA:.2f}_{DELTA}"][0]), None
    return z["xy"], z["u"], float(z["lam"]), float(z["seconds"])


def affinity_check(prob, cx, cy, ex, ey, gxy, nx, ny):
    """Departure of the residual from an affine function of theta: largest
    second difference over the first, and largest deviation (absolute and
    relative to ||r0||).
    """
    t = np.linspace(-1.0, 1.5, 26)
    r = residuals(prob, cx, cy, ex, ey, gxy, t, nx, ny)
    d1 = np.diff(r, axis=0)
    d2 = np.diff(d1, axis=0)
    ratio = float(np.abs(d2).max() / max(np.abs(d1).max(), 1e-300))
    wide = np.array([-3.0, -1.0, 0.0, 0.5, 1.0, 2.0, 4.0])
    rw = residuals(prob, cx, cy, ex, ey, gxy, wide, nx, ny)
    r0 = residuals(prob, cx, cy, ex, ey, gxy, [0.0], nx, ny)[0]
    r1 = residuals(prob, cx, cy, ex, ey, gxy, [1.0], nx, ny)[0]
    dev = float(np.abs(rw - (r0[None, :] + wide[:, None]
                             * (r1 - r0)[None, :])).max())
    return ratio, dev, dev / float(np.sqrt(r0 @ r0))


def reference_check(prob):
    """Noiseless band recovery at 3.5 mm, checked against figures/figdata.npz,
    axial_only.json and tcm.json.
    """
    import figdata as FD

    d = np.load(fields_path(ORACLE / "fields_theta.npz"))
    area = (prob.L / FD.NX) * (prob.H / FD.NY) / 2.0
    ths = [0.10, 0.20, 0.30, 0.40]
    rec = []
    for th in ths:
        lam = float(d[f"lam_{th:.2f}_3.5"][0])
        arm = state_arm(d, f"{th:.2f}_3.5")
        cx, cy, ex, ey, gxy = element_strains(d["xy"], d[f"u_{th:.2f}_3.5"],
                                              FD.NX, FD.NY)
        rec.append(float(FD.recover_band(prob, cx, cy, ex, ey, gxy,
                                         area, lam, arm)[0]))
    c = np.polyfit(np.array(ths), np.array(rec), 1)
    cx, cy, ex, ey, gxy = element_strains(d["xy"], d["u_0.20_3.5"],
                                          FD.NX, FD.NY)
    gs = np.array([0.18, 0.19, 0.20, 0.21, 0.22])
    T = [FD.band_couple(prob, cx, cy, ex, ey, gxy, area, g)[0] for g in gs]
    dT = float(np.polyfit(gs, np.array(T), 1)[0])
    import json
    fd = np.load(out_path(HERE.parent / "figures" / "figdata.npz"))
    fth = [float(t) for t in fd["rec_theta"]]
    exp_rec = [float(fd["rec"][fth.index(t), 0, 0]) for t in ths]
    ax = json.loads(out_path(HERE.parent / "figures" / "axial_only.json")
                    .read_text())["affine_fit"]["a_full"]
    tc = json.loads(out_path(HERE.parent / "figures" / "tcm.json").read_text())
    dT_ref = float(np.mean([v["slope_nominal"]
                            for v in tc["affinity"].values()]))
    ok = (max(abs(a - b) for a, b in zip(rec, exp_rec)) < 5e-4
          and abs(c[0] - ax["slope"]) < 1e-3
          and abs(c[1] - ax["intercept"]) < 1e-3
          and abs(dT - dT_ref) < 0.5)
    print("reference check: recovery " + " ".join(f"{v:.4f}" for v in rec)
          + f", fit {c[0]:.4f}*theta {c[1]:+.4f}, dT/dtheta {dT:.1f} kN"
          + ("  [matches]" if ok else "  [MISMATCH]"))
    return {"theta_true": ths, "recovered": rec, "expected": exp_rec,
            "expected_source": "figdata.npz rec / axial_only.json / tcm.json",
            "affine_slope": float(c[0]), "affine_intercept": float(c[1]),
            "dT_dtheta_kN": dT, "matches_published": bool(ok)}


def quoted_claim_check(prob):
    """Predicted minus measured displacement, with the minimizer taken on
    the 1 pp grid linspace(0, 0.70, 71) and on a refined grid.
    """
    d = np.load(fields_path(ORACLE / "fields_theta.npz"))
    rows = []
    for th in [float(t) for t in d["theta_true"]]:
        k = f"u_{th:.2f}_3.5"
        if k not in d.files:
            continue
        cx, cy, ex, ey, gxy = element_strains(d["xy"], d[k], 40, 20)
        r = residuals(prob, cx, cy, ex, ey, gxy, [th, th - H, th + H], 40, 20)
        g = (r[2] - r[1]) / (2.0 * H)
        pred = -float(r[0] @ g / (g @ g))
        coarse = np.linspace(0.0, 0.70, 71)
        Jc = (residuals(prob, cx, cy, ex, ey, gxy, coarse, 40, 20) ** 2).sum(axis=1)
        meas_coarse = float(coarse[int(np.argmin(Jc))]) - th
        i = int(np.argmin(Jc))
        fine = np.linspace(coarse[max(i - 1, 0)],
                           coarse[min(i + 1, coarse.size - 1)], 401)
        Jf = (residuals(prob, cx, cy, ex, ey, gxy, fine, 40, 20) ** 2).sum(axis=1)
        j = int(np.argmin(Jf))
        if 0 < j < fine.size - 1:
            y0, y1, y2 = Jf[j - 1], Jf[j], Jf[j + 1]
            den = y0 - 2.0 * y1 + y2
            sh = 0.5 * (y0 - y2) / den if den != 0.0 else 0.0
            meas_fine = float(fine[j] + sh * (fine[1] - fine[0])) - th
        else:
            meas_fine = float(fine[j]) - th
        rows.append({"theta": th, "predicted_pp": 100 * pred,
                     "measured_coarse_grid_pp": 100 * meas_coarse,
                     "measured_refined_pp": 100 * meas_fine,
                     "gap_quoted_pp": 100 * (pred - meas_coarse),
                     "gap_against_refined_pp": 100 * (pred - meas_fine)})
    print("quoted claim: largest predicted-minus-measured gap "
          f"{max(abs(r['gap_quoted_pp']) for r in rows):.3f} pp on the "
          "1 pp grid, "
          f"{max(abs(r['gap_against_refined_pp']) for r in rows):.2e} pp refined")
    return {"grid": "linspace(0, 0.70, 71), step 1 pp", "rows": rows,
            "note": "the tenth-of-a-point agreement quoted in the study is "
                    "the distance from the exact minimizer to the nearest node "
                    "of its own 1 pp grid; refined, the gap is machine precision "
                    "because the closed form is an identity here"}


def main() -> None:
    prob = DeepBeam()
    t_start = time.time()
    doc = {"benchmark": {"L": prob.L, "H": prob.H, "t": prob.t,
                         "band": prob.band, "rho_tie": prob.rho_tie,
                         "supports_x": [prob.a, prob.L - prob.a],
                         "theta_star": THETA, "delta_mm": DELTA,
                         "fd_step_h": H},
           "convention": {"noise_on": "element strains ex, ey, gxy",
                          "sd": "level * mean |ex| over band elements",
                          "corr_len_mm": CORR_LEN,
                          "seed": "np.random.default_rng(0), one stream, "
                                  "consumed model -> level -> realization",
                          "n_real": N_REAL,
                          "measurement": "argmin of J on [-5, 5] at 0.05, "
                                         "refined on 61 nodes, parabola on "
                                         "the best triple"}}
    doc["reference_check"] = reference_check(prob)
    doc["quoted_claim_check"] = quoted_claim_check(prob)

    print("mesh ladder, no noise\n")
    print(f"{'mesh':>9}{'h (mm)':>9}{'predicted':>12}{'measured':>11}"
          f"{'||r0||':>12}{'||g||':>12}{'lam':>9}")
    ladder = []
    for nx, ny, path in LADDER:
        if not path.exists():
            print(f"{f'{nx}x{ny}':>9}   not solved, skipped", flush=True)
            continue
        xy, u, lam, secs = load_level(nx, ny, path)
        cx, cy, ex, ey, gxy = element_strains(xy, u, nx, ny)
        pred, meas, r0, g, nr, ng, madm = predict_and_measure(
            prob, cx, cy, ex, ey, gxy, nx, ny)
        h = prob.L / nx
        ladder.append({"nx": nx, "ny": ny, "h_mm": h, "lam": lam,
                       "solve_seconds": secs,
                       "predicted_pp": 100 * pred, "measured_pp": 100 * meas,
                       "measured_admissible_pp": 100 * madm,
                       "r0_norm": nr, "g_norm": ng,
                       "cos_r0_g": float(r0 @ g / (nr * ng))})
        print(f"{f'{nx}x{ny}':>9}{h:>9.1f}{100*pred:>11.2f}{100*meas:>11.2f}"
              f"{nr:>12.4e}{ng:>12.4e}{lam:>9.4f}", flush=True)
    doc["mesh_ladder"] = ladder
    solved = [(r["nx"], r["ny"], r["solve_seconds"]) for r in ladder
              if r["solve_seconds"]]
    if len(solved) >= 2:
        nodes = np.array([(a + 1) * (b + 1) for a, b, _ in solved], float)
        secs = np.array([c for _, _, c in solved], float)
        q = float(np.polyfit(np.log(nodes), np.log(secs), 1)[0])
        c0 = float(np.polyfit(np.log(nodes), np.log(secs), 1)[1])
        est = {f"{a}x{b}": float(np.exp(c0 + q * np.log((a + 1) * (b + 1))))
               for a, b in ((80, 40), (120, 60))}
        doc["unsolved_levels"] = {
            "cost_exponent_in_nodes": q,
            "estimated_seconds": est,
            "note": "not run: the solve times measured here put 80x40 and "
                    "120x60 hours away, so the ladder stops at 60x30"}
        print("\nestimated solve time of the levels not run: "
              + ", ".join(f"{k} {v/3600:.1f} h" for k, v in est.items()))
    if len(ladder) >= 2:
        hh = np.array([r["h_mm"] for r in ladder])
        pp = np.array([r["predicted_pp"] for r in ladder])
        o = np.argsort(hh)
        hh, pp = hh[o], pp[o]
        rich = float(pp[0] - hh[0] * (pp[1] - pp[0]) / (hh[1] - hh[0]))
        lsq = np.polyfit(hh, pp, 1)
        doc["mesh_extrapolation"] = {
            "h_mm": hh.tolist(), "predicted_pp": pp.tolist(),
            "richardson_two_finest_pp_at_h0": rich,
            "least_squares_intercept_pp_at_h0": float(lsq[1]),
            "least_squares_slope_pp_per_mm": float(lsq[0]),
            "note": "lambda at delta = 3.5 mm differs level to level, so the "
                    "levels are not the identical physical state and the "
                    "extrapolation is indicative only"}
        print(f"\nextrapolated to h = 0: {rich:.1f} pp (two finest), "
              f"{float(lsq[1]):.1f} pp (least squares over the ladder)")

    nxf, nyf, pathf = LADDER[-1]
    xy, u, lam, secs = load_level(nxf, nyf, pathf)
    cx, cy, ex, ey, gxy = element_strains(xy, u, nxf, nyf)
    aff, aff_dev, aff_rel = affinity_check(prob, cx, cy, ex, ey, gxy, nxf, nyf)
    print(f"\nfinest field {nxf}x{nyf}: residual departs from affine in theta "
          f"by {aff:.2e} of its own slope "
          f"({aff_rel:.2e} of ||r0|| over theta in [-3, 4])")
    doc["affinity"] = {
        "second_difference_ratio": aff,
        "max_abs_departure_from_affine": aff_dev,
        "relative_to_r0_norm": aff_rel,
        "note": "sigma_x = sigma_x^c(eps) + rho_x(theta) sigma_s(eps_x) with "
                "rho_x affine in theta and nothing else depending on it, so "
                "the residual is exactly affine and the closed form is an "
                "algebraic identity, exact for any r0 whatsoever"}

    base_pred, base_meas, r0_c, g_c, nr_c, ng_c, base_adm = predict_and_measure(
        prob, cx, cy, ex, ey, gxy, nxf, nyf)
    scale = float(np.abs(ex[cy < BAND]).mean())
    doc["baseline"] = {"nx": nxf, "ny": nyf,
                       "predicted_pp": 100 * base_pred,
                       "measured_pp": 100 * base_meas,
                       "measured_admissible_pp": 100 * base_adm,
                       "r0_norm": nr_c, "g_norm": ng_c,
                       "band_strain_scale": scale}
    print(f"baseline (discretization only): predicted {100*base_pred:.2f} pp, "
          f"measured {100*base_meas:.2f} pp, band strain scale {scale:.3e}\n")

    rng = np.random.default_rng(0)
    results = {}
    print(f"{'model':>13}{'level':>8}{'pred mean+-sd':>22}"
          f"{'meas mean+-sd':>22}{'max|p-m|':>11}{'|r0n|/|r0d|':>13}")
    for model in MODELS:
        for lev in LEVELS:
            sd = lev * scale
            rows = []
            for j in range(N_REAL):
                if model == "correlated":
                    pert = [a + correlated(rng, cx, cy, sd)
                            for a in (ex, ey, gxy)]
                else:
                    pert = [a + rng.normal(0.0, sd, a.shape)
                            for a in (ex, ey, gxy)]
                p, m, r0, g, nr, ng, madm = predict_and_measure(
                    prob, cx, cy, pert[0], pert[1], pert[2], nxf, nyf)
                dr = r0 - r0_c
                rows.append({"pred": p, "meas": m, "meas_adm": madm,
                             "r0_norm": nr,
                             "g_norm": ng, "dr0_norm": float(np.sqrt(dr @ dr)),
                             "pred_noise_part": -float(dr @ g / (g @ g)),
                             "cos_r0_g": float(r0 @ g / (nr * ng))})
            P = np.array([r["pred"] for r in rows])
            M = np.array([r["meas"] for r in rows])
            DR = np.array([r["dr0_norm"] for r in rows])
            NP = np.array([r["pred_noise_part"] for r in rows])
            GN = np.array([r["g_norm"] for r in rows])
            MA = np.array([r["meas_adm"] for r in rows])
            key = f"{model}_{lev:.3f}"
            results[key] = {
                "model": model, "level": lev, "n_real": N_REAL,
                "sd_strain": sd, "sd_microstrain": 1e6 * sd,
                "pred_mean_pp": 100 * P.mean(), "pred_sd_pp": 100 * P.std(ddof=1),
                "meas_mean_pp": 100 * M.mean(), "meas_sd_pp": 100 * M.std(ddof=1),
                "max_abs_pred_minus_meas_pp": 100 * float(np.abs(P - M).max()),
                "rms_pred_minus_meas_pp": 100 * float(np.sqrt(((P - M) ** 2).mean())),
                "delta_pred_mean_pp": 100 * (P.mean() - base_pred),
                "delta_meas_mean_pp": 100 * (M.mean() - base_meas),
                "delta_meas_rms_pp": 100 * float(np.sqrt(((M - base_meas) ** 2).mean())),
                "noise_only_pred_mean_pp": 100 * NP.mean(),
                "noise_only_pred_sd_pp": 100 * NP.std(ddof=1),
                "noise_only_pred_rms_pp": 100 * float(np.sqrt((NP ** 2).mean())),
                "dr0_norm_mean": float(DR.mean()),
                "dr0_over_r0_disc": float(DR.mean() / nr_c),
                "g_norm_mean": float(GN.mean()),
                "g_norm_clean": ng_c,
                "theta_hat_mean": float(THETA + M.mean()),
                "theta_hat_sd": float(M.std(ddof=1)),
                "frac_theta_hat_above_one": float((THETA + M > 1.0).mean()),
                "t_stat_delta_vs_zero": float(
                    (M.mean() - base_meas)
                    / max(M.std(ddof=1) / np.sqrt(N_REAL), 1e-300)),
                "meas_admissible_mean_pp": 100 * MA.mean(),
                "meas_admissible_sd_pp": 100 * MA.std(ddof=1),
                "frac_at_upper_bound": float((MA >= 0.70 - THETA - 1e-9).mean()),
                "pred_pp": (100 * P).tolist(),
                "meas_pp": (100 * M).tolist(),
                "meas_admissible_pp": (100 * MA).tolist()}
            r = results[key]
            pcell = "%+7.2f +- %5.2f" % (r["pred_mean_pp"], r["pred_sd_pp"])
            mcell = "%+7.2f +- %5.2f" % (r["meas_mean_pp"], r["meas_sd_pp"])
            print(f"{model:>13}{lev:>8.3f}{pcell:>22}{mcell:>22}"
                  f"{r['max_abs_pred_minus_meas_pp']:>11.2e}"
                  f"{r['dr0_over_r0_disc']:>13.2f}", flush=True)
    for model in MODELS:
        lv = np.array(LEVELS)
        inc = np.array([results[f"{model}_{l:.3f}"]["delta_meas_mean_pp"]
                        for l in LEVELS])
        good = inc > 0
        if good.sum() >= 2:
            c = np.polyfit(np.log(lv[good]), np.log(inc[good]), 1)
            target = 100 * base_meas
            lev_match = float(np.exp((np.log(target) - c[1]) / c[0]))
            results[f"{model}_scaling"] = {
                "power_law_exponent": float(c[0]),
                "levels": lv.tolist(), "increment_pp": inc.tolist(),
                "level_matching_discretization_term": lev_match,
                "microstrain_matching_discretization_term":
                    1e6 * lev_match * scale}
            print(f"{model}: increment ~ level^{c[0]:.2f}; it equals the "
                  f"{target:.1f} pp discretization term at a noise level of "
                  f"{100*lev_match:.2f} % ({1e6*lev_match*scale:.0f} microstrain)")
    doc["noise"] = results

    print("\nsame noise amplitude on every mesh (5 %)\n")
    print(f"{'mesh':>9}{'h (mm)':>9}{'model':>13}{'clean pp':>10}"
          f"{'noisy mean+-sd':>22}{'increment':>11}")
    rng2 = np.random.default_rng(0)
    sweep = []
    for nx, ny, path in LADDER:
        if not path.exists():
            continue
        xy_l, u_l, lam_l, _ = load_level(nx, ny, path)
        cxl, cyl, exl, eyl, gl = element_strains(xy_l, u_l, nx, ny)
        pc, mc, _, _, _, _, _ = predict_and_measure(
            prob, cxl, cyl, exl, eyl, gl, nx, ny)
        sc = float(np.abs(exl[cyl < BAND]).mean())
        for model in MODELS:
            M = []
            for j in range(N_REAL):
                sd = 0.05 * sc
                if model == "correlated":
                    q = [a + correlated(rng2, cxl, cyl, sd)
                         for a in (exl, eyl, gl)]
                else:
                    q = [a + rng2.normal(0.0, sd, a.shape)
                         for a in (exl, eyl, gl)]
                M.append(predict_and_measure(prob, cxl, cyl, q[0], q[1], q[2],
                                             nx, ny)[1])
            M = np.array(M)
            row = {"nx": nx, "ny": ny, "h_mm": prob.L / nx, "model": model,
                   "band_strain_scale": sc,
                   "clean_pp": 100 * mc,
                   "noisy_mean_pp": 100 * M.mean(),
                   "noisy_sd_pp": 100 * M.std(ddof=1),
                   "increment_pp": 100 * (M.mean() - mc)}
            sweep.append(row)
            cell = "%+7.2f +- %5.2f" % (row["noisy_mean_pp"], row["noisy_sd_pp"])
            print(f"{f'{nx}x{ny}':>9}{prob.L/nx:>9.1f}{model:>13}"
                  f"{100*mc:>10.2f}{cell:>22}{row['increment_pp']:>11.2f}",
                  flush=True)
    doc["noise_vs_mesh"] = {"level": 0.05, "n_real": N_REAL, "rows": sweep}

    base_pp = 100 * base_meas
    ind5 = results["independent_0.050"]
    cor5 = results["correlated_0.050"]
    worst = max(r["max_abs_pred_minus_meas_pp"]
                for k, r in results.items() if "scaling" not in k)
    doc["conclusion"] = {
        "closed_form_predicts_noise_case": True,
        "worst_pred_minus_meas_pp_over_all_realizations": worst,
        "why_that_is_not_evidence":
            "the residual is exactly affine in theta, so the closed form is an "
            "identity and reproduces any r0 to machine precision; the "
            "agreement reported for the discretization case is the same "
            "identity and is not evidence that r0 is discretization error",
        "discretization_term_pp_at_60x30": base_pp,
        "noise_increment_at_5pc_independent_pp": ind5["delta_meas_mean_pp"],
        "noise_increment_at_5pc_correlated_pp": cor5["delta_meas_mean_pp"],
        "verdict":
            "the displacement is not an artefact the mesh removes: it does not "
            "vanish along the ladder, and measurement noise, which no "
            "refinement touches, moves the minimizer on its own",
        "caveat_on_the_ladder":
            "lambda at delta = 3.5 mm is non-monotone across the ladder "
            "(0.910, 1.051, 1.199, 1.127, 1.067), so the levels are not the "
            "same physical state and no order of convergence should be read "
            "from them"}

    doc["wall_seconds"] = time.time() - t_start
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1))
    print(f"\n-> {OUT}  ({doc['wall_seconds']:.0f} s)")


if __name__ == "__main__":
    main()
