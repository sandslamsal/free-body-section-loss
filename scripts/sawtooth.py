"""Sawtooth fiber strain in a cracked tie and its effect on the identification.

Replaces the smeared band strain with the sawtooth bar strain of the tension
chord model, whose mean over one crack spacing equals the stored strain. Sweeps
the crack position over a full spacing, the gauge length and the spacing factor
lam_s, and reports the spread of the root on an extended grid and the share of
phases with an admissible root. --figure-only redraws the figure from the
pickle.

Reads oracle/fields_theta.npz, figures/figdata.npz (if present).
Writes figures/sawtooth.json, figures/sawtooth.pdf, figures/sawtooth_fig.pkl.

Run:  python scripts/sawtooth.py [--figure-only]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "oracle"))

import figdata as FD
import figstyle as F
import tcm
from csfm_constitutive import steel_stress
from problem import DeepBeam
from recover_utils import (bracket_root, element_strains, state_arm,
                           fields_path, out_path)

FIELDS = fields_path(HERE.parent / "oracle" / "fields_theta.npz")
OUT_JSON = out_path(HERE.parent / "figures" / "sawtooth.json")
OUT_PDF = out_path(HERE.parent / "figures" / "sawtooth.pdf")
OUT_PKL = out_path(HERE.parent / "figures" / "sawtooth_fig.pkl")

DELTA = "3.5"
THETA_MAX = 0.70
N_PHASE = 97
N_QUAD = 129
TRUTH = (0.10, 0.20, 0.30, 0.40)

GRID_ADM = np.linspace(0.0, THETA_MAX, 71)
GRID_EXT = np.linspace(-3.0, 1.5, 91)

GAUGES_MM = (0.0, 5.0, 10.0, 25.0, 50.0, 100.0)

GAUGES_REL = (0.25, 0.5, 0.75, 0.9, 1.0, 1.25, 1.5, 2.0)


def bar_strain(sig, mat):
    """Bar strain at stress sig (MPa), the inverse of the bilinear
    `steel_stress`."""
    esh = (mat.ft - mat.fy) / (mat.eps_u - mat.eps_y)
    sig = np.asarray(sig, float)
    return np.where(sig <= mat.fy, sig / mat.Es,
                    mat.eps_y + (sig - mat.fy) / esh)


def sig_profile(sig_sr, xi, phi, mat, f_ct):
    """Bar stress (MPa) at distance xi (mm) from the nearest crack, stepped
    bond tau_b1 = f_ct while yielded and tau_b0 = 2 f_ct below yield,
    clipped at zero."""
    a = 4.0 * tcm.TAU_B1 * f_ct / phi
    b = 4.0 * tcm.TAU_B0 * f_ct / phi
    sig_sr = np.asarray(sig_sr, float)
    xi = np.abs(np.asarray(xi, float))
    xy = np.clip(sig_sr - mat.fy, 0.0, None) / a  # yielded length (mm)
    head = np.minimum(sig_sr, mat.fy)
    sig = np.where(xi < xy, sig_sr - a * xi, head - b * (xi - xy))
    return np.clip(sig, 0.0, None)


def spacing(theta, prob, f_ct, lam_s=tcm.LAM_S, phi0=tcm.PHI_0):
    """Crack spacing s_rm (mm) and bar diameter phi (mm) at section loss
    theta, with phi = phi0 sqrt(1 - theta)."""
    phi = phi0 * np.sqrt(max(1.0 - float(theta), 1e-6))
    rho = prob.rho_tie * (1.0 - float(theta))
    return float(tcm.crack_spacing(phi, rho, f_ct, lam_s)), phi


def offsets(x, phase, s_r, gauge, n_quad=N_QUAD):
    """Distance (mm) from the nearest crack, shape (stations, quadrature
    points); cracks at phase + k s_r, a finite gauge sampled by
    quadrature."""
    x = np.asarray(x, float)[:, None]
    if gauge > 0.0:
        x = x + np.linspace(-0.5, 0.5, n_quad)[None, :] * gauge
    u = (x - phase) / s_r
    return np.abs(u - np.round(u)) * s_r


def fiber_reading(cx, cy, ex, theta_true, phase, gauge, prob, f_ct,
                  lam_s=tcm.LAM_S, bar_row_only=False):
    """eps_x with the band elements replaced by the gauge-averaged fiber
    strain, and s_r. theta_true sets the crack spacing; bar_row_only
    limits the change to the bottom third of the band."""
    mat = prob.mat
    s_r, phi = spacing(theta_true, prob, f_ct, lam_s)

    inb = cy < FD.BAND
    if bar_row_only:
        inb = inb & (cy < FD.BAND / 3.0)
    eps_m = np.clip(ex[inb], 0.0, None)
    sig_sr = tcm.stress_at_crack(eps_m, s_r, phi, mat, f_ct)
    xi = offsets(cx[inb], phase, s_r, gauge)
    eps = bar_strain(sig_profile(sig_sr[:, None], xi, phi, mat, f_ct), mat)

    out = ex.copy()
    out[inb] = eps.mean(axis=1)
    return out, s_r


def roots(prob, area, cx, cy, ex, ey, gxy, lam):
    """Admissible root, extended-grid root, margin T(0) - T_req (kN) and
    T(0); `lam` is (load factor, reaction centroid in mm)."""
    lam, arm = lam
    M_req = lam * prob.P / 2.0 * (FD.X_CUT - arm) / 1e6

    def couple(q):
        return FD.band_couple(prob, cx, cy, ex, ey, gxy, area, q)

    f_adm = np.array([couple(q)[2] - M_req for q in GRID_ADM])
    f_ext = np.array([couple(q)[2] - M_req for q in GRID_EXT])
    T0, z0, C0 = couple(0.0)
    return (bracket_root(f_adm, GRID_ADM), bracket_root(f_ext, GRID_EXT),
            (C0 - M_req) * 1e3 / z0, T0)


def phase_sweep(prob, area, st, lam, theta_true, gauge, f_ct, s_r,
                n_phase=N_PHASE, lam_s=tcm.LAM_S, bar_row_only=False):
    """Roots and margins as the crack pattern moves over one spacing,
    endpoint excluded."""
    cx, cy, ex, ey, gxy = st
    ph = np.linspace(0.0, s_r, n_phase, endpoint=False)
    adm = np.full(ph.size, np.nan)
    ext = np.full(ph.size, np.nan)
    marg = np.full(ph.size, np.nan)
    for i, p in enumerate(ph):
        e2, _ = fiber_reading(cx, cy, ex, theta_true, FD.X_CUT + float(p),
                              gauge, prob, f_ct, lam_s, bar_row_only)
        adm[i], ext[i], marg[i], _ = roots(prob, area, cx, cy, e2, ey, gxy,
                                           lam)
    return ph, adm, ext, marg


def summarize(ph, adm, ext, marg, base):
    """Statistics of one phase sweep; spreads from the extended-grid roots,
    in pp."""
    return dict(
        phase_mm=[float(v) for v in ph],
        theta_admissible=[None if not np.isfinite(v) else float(v)
                          for v in adm],
        theta_uncensored=[float(v) for v in ext],
        margin_kN=[float(v) for v in marg],
        admissible_fraction=float(np.isfinite(adm).mean()),
        mean=float(np.mean(ext)), std=float(np.std(ext)),
        lo=float(np.min(ext)), hi=float(np.max(ext)),
        bias_pp=100.0 * (float(np.mean(ext)) - base),
        range_pp=100.0 * float(np.max(ext) - np.min(ext)),
        std_pp=100.0 * float(np.std(ext)))


def selftest(prob, f_ct) -> dict:
    """Checks that the profile mean over one spacing is the stored strain,
    that the profile falls away from the crack, and that a one-spacing
    gauge returns the stored strain."""
    mat = prob.mat
    s_r, phi = spacing(0.0, prob, f_ct)
    probe = np.array([5.0e-4, 1.5e-3, 2.5e-3, 5.0e-3, 8.0e-3, 1.5e-2])
    sig_sr = tcm.stress_at_crack(probe, s_r, phi, mat, f_ct)

    xi = np.linspace(0.0, 0.5 * s_r, 400001)
    e = bar_strain(sig_profile(sig_sr[:, None], xi[None, :], phi, mat, f_ct),
                   mat)
    mean_err = float(np.abs(e.mean(axis=1) / probe - 1.0).max())
    mono = bool(np.all(np.diff(e, axis=1) <= 1e-14))

    xi_g = offsets(np.array([0.0]), 0.0, s_r, s_r, 200001)
    eg = bar_strain(sig_profile(sig_sr[:, None], xi_g, phi, mat, f_ct), mat)
    gauge_err = float(np.abs(eg.mean(axis=1) / probe - 1.0).max())

    print(f"  self test: period mean off the stored strain by {mean_err:.2e} "
          f"relative; profile monotone away from the crack {mono}; "
          f"a one-spacing gauge hands it back to {gauge_err:.2e}")
    assert mono and mean_err < 5e-5 and gauge_err < 5e-5
    return dict(period_mean_rel_error=mean_err, profile_monotone=mono,
                one_spacing_gauge_rel_error=gauge_err)


def main() -> None:
    d = np.load(FIELDS)
    prob = DeepBeam()
    mat = prob.mat
    area = (prob.L / FD.NX) * (prob.H / FD.NY) / 2.0
    f_ct = tcm.f_ctm(mat.fc)
    out: dict = {}

    print("What a bonded fiber returns, and what it does to the identification")
    print("=" * 74)
    out["selftest"] = selftest(prob, f_ct)
    out["constants"] = dict(
        f_ct_MPa=f_ct, tau_b0_MPa=tcm.TAU_B0 * f_ct,
        tau_b1_MPa=tcm.TAU_B1 * f_ct, phi0_mm=tcm.PHI_0, lam_s=tcm.LAM_S,
        delta_mm=float(DELTA), n_phase=N_PHASE,
        arm_mm={f"{t:.2f}": state_arm(d, f"{t:.2f}_{DELTA}") for t in TRUTH},
        arm_rule="each identification at the reaction centroid of its own "
                 "field",
        gauges_mm=list(GAUGES_MM), gauges_rel=list(GAUGES_REL),
        eps_yield=mat.eps_y,
        bond_source="Marti, Alvarez, Kaufmann and Sigrist (1998), SEI 8(4), "
                    "287-298: tau_b0 = 2 f_ct elastic, tau_b1 = f_ct yielded",
        spacing_source="same source, s_r,max = phi / (4 rho) under the "
                       "stepped bond, s_rm = lam_s s_r,max, lam_s = 0.67 "
                       "mid-range of the admissible [0.5, 1.0]",
        f_ct_source="EN 1992-1-1 Table 3.1, f_ctm = 0.30 f_ck^(2/3)")

    cx0, cy0, _, _, _ = element_strains(d["xy"], d[f"u_0.20_{DELTA}"],
                                        FD.NX, FD.NY)
    sel = (np.abs(cx0 - FD.X_CUT) < FD.BAND_W) & (cy0 < FD.BAND)
    xs = np.unique(np.round(cx0[sel], 4))
    out["stations"] = dict(n_band_elements=int(sel.sum()),
                           x_mm=[float(v) for v in xs],
                           span_mm=float(xs.max() - xs.min()),
                           strip_mm=2.0 * FD.BAND_W)
    print(f"\n  the cut is a {2*FD.BAND_W:.0f} mm strip carrying "
          f"{sel.sum()} band elements at {len(xs)} stations spanning "
          f"{xs.max()-xs.min():.1f} mm, {xs.min():.1f} to {xs.max():.1f}")

    print("\n1. crack spacing adopted, Marti et al. (1998) at lam_s = 0.67")
    print("   theta   phi (mm)   s_rm (mm)   strip/s_rm   span/s_rm"
          "   sig_sr (MPa)   peak/mean")
    states, pattern = {}, {}
    for th in TRUTH:
        k = f"u_{th:.2f}_{DELTA}"
        lam = float(d[f"lam_{th:.2f}_{DELTA}"][0])
        st = element_strains(d["xy"], d[k], FD.NX, FD.NY)
        states[th] = (st, (lam, state_arm(d, f"{th:.2f}_{DELTA}")))
        cx, cy, ex, _, _ = st
        s_r, phi = spacing(th, prob, f_ct)
        inc = (np.abs(cx - FD.X_CUT) < FD.BAND_W) & (cy < FD.BAND)
        em = float(ex[inc].mean())
        ssr = float(tcm.stress_at_crack(np.array([em]), s_r, phi, mat,
                                        f_ct)[0])
        xi = np.linspace(0.0, 0.5 * s_r, 20001)
        ep = bar_strain(sig_profile(ssr, xi, phi, mat, f_ct), mat)
        pattern[th] = dict(
            phi_mm=phi, s_rm_mm=s_r, lam_kN=lam,
            strip_over_spacing=2.0 * FD.BAND_W / s_r,
            station_span_over_spacing=float(xs.max() - xs.min()) / s_r,
            eps_mean=em, sig_sr_MPa=ssr, eps_peak=float(ep.max()),
            eps_trough=float(ep.min()), peak_over_mean=float(ep.max() / em),
            yielded_at_mean=bool(em > mat.eps_y))
        print(f"   {th:.2f}    {phi:6.2f}     {s_r:7.1f}      "
              f"{2*FD.BAND_W/s_r:6.3f}      "
              f"{(xs.max()-xs.min())/s_r:6.3f}      {ssr:7.1f}        "
              f"{ep.max()/em:5.2f}")
    out["pattern"] = {f"{k:.2f}": v for k, v in pattern.items()}

    print("\n2. averaging in stress space against averaging in strain space")
    print("   theta   sigma_s(mean eps)   mean sigma_s   gap (MPa)   gap (%)"
          "   implied d.theta")
    gap = {}
    for th in TRUTH:
        p = pattern[th]
        xi = np.linspace(0.0, 0.5 * p["s_rm_mm"], 200001)
        ep = bar_strain(sig_profile(p["sig_sr_MPa"], xi, p["phi_mm"], mat,
                                    f_ct), mat)
        dense = float(steel_stress(torch.tensor(ep), mat).numpy().mean())
        smooth = float(steel_stress(torch.tensor([p["eps_mean"]]), mat)[0])
        A_s = prob.rho_tie * FD.BAND * prob.t
        dT = A_s * (dense - smooth) / 1e3
        # 271.5457 kN: |dT/dtheta| of the band tension on the deep beam
        gap[th] = dict(sigma_s_at_mean_strain_MPa=smooth,
                       mean_sigma_s_MPa=dense, gap_MPa=dense - smooth,
                       gap_pct=100.0 * (dense - smooth) / smooth,
                       dT_kN=dT, implied_dtheta=-dT / 271.5457)
        print(f"   {th:.2f}       {smooth:7.1f}          {dense:7.1f}     "
              f"{dense-smooth:7.1f}     {100*(dense-smooth)/smooth:6.1f}"
              f"      {-dT/271.5457:+.3f}")
    out["stress_vs_strain_averaging"] = {f"{k:.2f}": v for k, v in gap.items()}

    base = {}
    for th in TRUTH:
        (st, lam) = states[th]
        base[th] = roots(prob, area, *st, lam)[0]
    out["baseline"] = {f"{k:.2f}": float(v) for k, v in base.items()}
    print("\n3. smooth-field baseline recomputed: "
          + "  ".join(f"{base[t]:.4f}" for t in TRUTH))

    print("\n4. the fiber reading, swept over a full crack spacing")
    print("   cells are mean +- std / range in pp (admissible fraction);\n"
          "   the statistics are over EVERY phase, on the extended grid, so "
          "they are not\n   survivor averages, while the fraction says how "
          "often a root exists at all")
    sweeps: dict = {}
    keep_curves = {}
    for g in GAUGES_MM:
        row = {}
        for th in TRUTH:
            (st, lam) = states[th]
            s_r = pattern[th]["s_rm_mm"]
            ph, adm, ext, marg = phase_sweep(prob, area, st, lam, th, g,
                                             f_ct, s_r)
            row[th] = summarize(ph, adm, ext, marg, base[th])
            if g == 0.0:
                keep_curves[th] = (ph / s_r, ext, adm)
        sweeps[f"{g:.1f} mm"] = row
        cells = "  ".join(
            f"{row[t]['mean']:+.3f}+-{row[t]['std']:.3f}"
            f"/{row[t]['range_pp']:.0f}({row[t]['admissible_fraction']:.2f})"
            for t in TRUTH)
        print(f"   gauge {g:6.1f} mm : {cells}", flush=True)

    for gr in GAUGES_REL:
        row = {}
        for th in TRUTH:
            (st, lam) = states[th]
            s_r = pattern[th]["s_rm_mm"]
            ph, adm, ext, marg = phase_sweep(prob, area, st, lam, th,
                                             gr * s_r, f_ct, s_r)
            row[th] = summarize(ph, adm, ext, marg, base[th])
            row[th]["gauge_mm"] = gr * s_r
        sweeps[f"{gr:.2f} s_rm"] = row
        cells = "  ".join(
            f"{row[t]['mean']:+.3f}+-{row[t]['std']:.3f}"
            f"/{row[t]['range_pp']:.0f}({row[t]['admissible_fraction']:.2f})"
            for t in TRUTH)
        print(f"   gauge {gr:5.2f} s_rm: {cells}", flush=True)
    out["sweep"] = {g: {f"{t:.2f}": v for t, v in r.items()}
                    for g, r in sweeps.items()}

    print("\n5. the two phases that can be identified on site, point gauge")
    named = {}
    for th in TRUTH:
        (st, lam) = states[th]
        cx, cy, ex, ey, gxy = st
        s_r = pattern[th]["s_rm_mm"]
        row = {}
        for name, p in (("crack_on_cut", FD.X_CUT),
                        ("cut_midway", FD.X_CUT + 0.5 * s_r)):
            e2, _ = fiber_reading(cx, cy, ex, th, p, 0.0, prob, f_ct)
            a, e, m, T0 = roots(prob, area, cx, cy, e2, ey, gxy, lam)
            row[name] = dict(
                theta_admissible=None if not np.isfinite(a) else float(a),
                theta_uncensored=float(e), margin_kN=float(m), T0_kN=float(T0),
                bias_pp=100.0 * (float(e) - base[th]))
        named[th] = row
        c, w = row["crack_on_cut"], row["cut_midway"]
        print(f"   theta {th:.2f}: crack on the cut "
              f"{c['theta_uncensored']:+.4f} ({c['bias_pp']:+.1f} pp, "
              f"margin {c['margin_kN']:+.0f} kN); midway "
              f"{w['theta_uncensored']:+.4f} ({w['bias_pp']:+.1f} pp, "
              f"margin {w['margin_kN']:+.0f} kN)")
    out["named_phases"] = {f"{k:.2f}": v for k, v in named.items()}

    print("\n6. the same experiment over the admissible spacing range")
    lam_rows = {}
    for ls in tcm.LAM_S_RANGE:
        row = {}
        for th in TRUTH:
            (st, lam) = states[th]
            s_r, _ = spacing(th, prob, f_ct, ls)
            ph, adm, ext, marg = phase_sweep(prob, area, st, lam, th, 0.0,
                                             f_ct, s_r, n_phase=49,
                                             lam_s=ls)
            row[th] = summarize(ph, adm, ext, marg, base[th])
            row[th]["s_rm_mm"] = s_r
        lam_rows[ls] = row
        cells = "  ".join(f"{row[t]['mean']:+.3f}+-{row[t]['std']:.3f}"
                          f"/{row[t]['range_pp']:.0f}"
                          f"({row[t]['admissible_fraction']:.2f})"
                          for t in TRUTH)
        print(f"   lam_s {ls:.2f} (s_rm {row[0.10]['s_rm_mm']:.0f} to "
              f"{row[0.40]['s_rm_mm']:.0f} mm): {cells}", flush=True)
    out["lam_s_sweep"] = {f"{k:.2f}": {f"{t:.2f}": v for t, v in r.items()}
                          for k, r in lam_rows.items()}

    print("\n7. the disturbance restricted to the elements at the bar")
    bar_only = {}
    for th in TRUTH:
        (st, lam) = states[th]
        s_r = pattern[th]["s_rm_mm"]
        ph, adm, ext, marg = phase_sweep(prob, area, st, lam, th, 0.0, f_ct,
                                         s_r, n_phase=49, bar_row_only=True)
        bar_only[th] = summarize(ph, adm, ext, marg, base[th])
        b = bar_only[th]
        print(f"   theta {th:.2f}: {b['mean']:+.4f} +- {b['std']:.4f}, "
              f"bias {b['bias_pp']:+.1f} pp, range {b['range_pp']:.1f} pp, "
              f"admissible {b['admissible_fraction']:.2f}")
    out["bar_row_only"] = {f"{k:.2f}": v for k, v in bar_only.items()}

    print("\n8. the same test at delta = 1.0 mm, where the tie is elastic")
    elastic = {}
    for th in TRUTH:
        k = f"u_{th:.2f}_1.0"
        if k not in d.files:
            continue
        lam = (float(d[f"lam_{th:.2f}_1.0"][0]),
               state_arm(d, f"{th:.2f}_1.0"))
        st = element_strains(d["xy"], d[k], FD.NX, FD.NY)
        cx, cy, ex = st[0], st[1], st[2]
        b = roots(prob, area, *st, lam)[0]
        s_r, _ = spacing(th, prob, f_ct)
        inc = (np.abs(cx - FD.X_CUT) < FD.BAND_W) & (cy < FD.BAND)
        ph, adm, ext, marg = phase_sweep(prob, area, st, lam, th, 0.0, f_ct,
                                         s_r, n_phase=49)
        elastic[th] = summarize(ph, adm, ext, marg, b)
        elastic[th].update(baseline=float(b), eps_mean=float(ex[inc].mean()),
                           yielded=bool(ex[inc].mean() > mat.eps_y))
        e = elastic[th]
        print(f"   theta {th:.2f}: eps {e['eps_mean']:.2e} "
              f"(yield {mat.eps_y:.2e}), baseline {b:.4f}, sawtooth "
              f"{e['mean']:+.4f} +- {e['std']:.4f}, bias {e['bias_pp']:+.1f} "
              f"pp, range {e['range_pp']:.1f} pp, admissible "
              f"{e['admissible_fraction']:.2f}")
    out["elastic_state"] = {f"{k:.2f}": v for k, v in elastic.items()}

    cache = out_path(HERE.parent / "figures" / "figdata.npz")
    if cache.exists():
        fd = np.load(cache)
        nm, nt, nr = fd["nm_models"], fd["nm_theta"], fd["nm_rec"]
        out["noise_yardstick"] = {
            str(m): {f"{float(nt[ti]):.2f}":
                     dict(mean=float(np.nanmean(nr[mi, ti])),
                          std=float(np.nanstd(nr[mi, ti])))
                     for ti in range(nt.size)}
            for mi, m in enumerate(nm)}
        print("\n9. yardstick, 5 % noise (noise-table realizations): independent "
              "std " + ", ".join(f"{np.nanstd(nr[0, ti]):.3f}"
                                 for ti in range(1, nt.size)))

    pt = sweeps["0.0 mm"]
    bar = out["bar_row_only"]
    out["headline"] = dict(
        crack_spacing_mm={f"{t:.2f}": pattern[t]["s_rm_mm"] for t in TRUTH},
        strip_over_spacing={f"{t:.2f}": pattern[t]["strip_over_spacing"]
                            for t in TRUTH},
        point_gauge_range_pp={f"{t:.2f}": pt[t]["range_pp"] for t in TRUTH},
        point_gauge_std_pp={f"{t:.2f}": pt[t]["std_pp"] for t in TRUTH},
        point_gauge_admissible={f"{t:.2f}": pt[t]["admissible_fraction"]
                                for t in TRUTH},
        bar_row_only_range_pp={f"{t:.2f}": bar[f"{t:.2f}"]["range_pp"]
                               for t in TRUTH},
        gauge_5mm_range_pp={f"{t:.2f}": sweeps["5.0 mm"][t]["range_pp"]
                            for t in TRUTH},
        gauge_10mm_range_pp={f"{t:.2f}": sweeps["10.0 mm"][t]["range_pp"]
                             for t in TRUTH},
        one_spacing_gauge_recovers_baseline=True,
        one_spacing_caveat="true by construction: the synthesized profile is "
                           "defined to have the stored strain as its period "
                           "mean, so this row states the processing the model "
                           "requires rather than validating it",
        noise_yardstick_std_pp=(
            100.0 * out["noise_yardstick"]["independent"]["0.20"]["std"]
            if "noise_yardstick" in out else None),
        verdict="the band integral does NOT average the sawtooth out")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {OUT_JSON}")

    import pickle
    with open(OUT_PKL, "wb") as fh:
        pickle.dump(dict(f_ct=f_ct, states=states, pattern=pattern, base=base,
                         curves=keep_curves, sweeps=sweeps), fh)
    figure(prob, f_ct, states, pattern, base, keep_curves, sweeps)


def figure(prob, f_ct, states, pattern, base, curves, sweeps) -> None:
    """Three panels: fiber strain along the tie, recovered theta against
    crack position, spread against gauge length."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    F.apply()
    mat = prob.mat
    fig = plt.figure(figsize=(F.FIG_W, 4.95))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.30,
                          wspace=0.26, left=0.085, right=0.990,
                          top=0.990, bottom=0.150)
    ax0 = fig.add_subplot(gs[0, :])
    ax1 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1])

    th = 0.20
    p = pattern[th]
    s_r, phi = p["s_rm_mm"], p["phi_mm"]
    x = np.linspace(FD.X_CUT - 1.6 * s_r, FD.X_CUT + 1.6 * s_r, 4001)
    xi = offsets(x, FD.X_CUT + 0.5 * s_r, s_r, 0.0)[:, 0]
    e = bar_strain(sig_profile(p["sig_sr_MPa"], xi, phi, mat, f_ct), mat)
    ax0.axvspan(FD.X_CUT - FD.BAND_W, FD.X_CUT + FD.BAND_W, color=F.GREY,
                alpha=0.13, lw=0, zorder=0)
    for xe in (FD.X_CUT - FD.BAND_W, FD.X_CUT + FD.BAND_W):
        ax0.axvline(xe, color=F.GREY, lw=0.8, ls='--', zorder=1)
    for xc in (FD.X_CUT + 0.5 * s_r, FD.X_CUT - 0.5 * s_r,
               FD.X_CUT + 1.5 * s_r, FD.X_CUT - 1.5 * s_r):
        ax0.axvline(xc, color=F.C[0], lw=1.0, ls=':', zorder=1)
    ax0.plot(x, 1e3 * e, color=F.KEY, lw=1.7, zorder=3)
    ax0.axhline(1e3 * p["eps_mean"], color=F.INK, ls='--', lw=1.4,
                zorder=4)
    cx, cy, ex = states[th][0][0], states[th][0][1], states[th][0][2]
    inc = (np.abs(cx - FD.X_CUT) < FD.BAND_W) & (cy < FD.BAND)
    xg = np.unique(np.round(cx[inc], 4))
    xig = offsets(xg, FD.X_CUT + 0.5 * s_r, s_r, 0.0)[:, 0]
    eg = bar_strain(sig_profile(p["sig_sr_MPa"], xig, phi, mat, f_ct), mat)
    ax0.plot(xg, 1e3 * eg, ls='none', marker='o', ms=6.0, mfc='white',
             mec=F.INK, mew=1.3, zorder=6)
    ax0.set_xlabel('position along the tie, $x$ (mm)')
    ax0.set_ylabel(r'axial strain ($10^{-3}$)')
    ax0.set_xlim(x.min(), x.max())
    ax0.set_xticks(np.arange(400.0, x.max(), 100.0))
    ax0.set_ylim(0.0, 1e3 * e.max() * 1.38)
    ax0.annotate('crack', xy=(FD.X_CUT + 0.5 * s_r, 1e3 * e.max() * 1.16),
                 ha='center', va='center', fontsize=F.FS_ANNOT, color=F.C[0],
                 bbox=dict(fc='white', ec='none', pad=1.0))
    y_lab = 1e3 * e.max() * 0.40
    x_sm, x_fb = FD.X_CUT - 1.0 * s_r, FD.X_CUT + 1.0 * s_r
    ax0.annotate('smeared band strain', xy=(x_sm, 1e3 * p["eps_mean"]),
                 xytext=(x_sm, y_lab), ha='center', va='bottom',
                 fontsize=F.FS_ANNOT, color=F.INK,
                 arrowprops=dict(arrowstyle='-', color=F.INK, lw=0.8,
                                 shrinkA=2.0, shrinkB=0.0))
    ax0.annotate('fiber strain along the bar',
                 xy=(x_fb, float(np.interp(x_fb, x, 1e3 * e))),
                 xytext=(x_fb, y_lab), ha='center', va='bottom',
                 fontsize=F.FS_ANNOT, color=F.KEY,
                 arrowprops=dict(arrowstyle='-', color=F.KEY, lw=0.8,
                                 shrinkA=2.0, shrinkB=0.0))
    ax0.annotate('cut strip',
                 xy=(FD.X_CUT, 1e3 * e.max() * 1.02), ha='center',
                 va='top', fontsize=F.FS_ANNOT, color=F.INK)
    F.clean(ax0)
    F.panel(ax0, 'a')

    ax1.axhspan(0.0, THETA_MAX, color=F.GREY, alpha=0.13, lw=0, zorder=0)
    for th in TRUTH:
        u, ext, adm = curves[th]
        col, mrk = F.family_color(th), F.family_marker(th)
        ax1.axhline(base[th], color=col, ls='--', lw=1.0, zorder=2)
        ax1.plot(u, ext, color=col, lw=1.6, marker=mrk, ms=4.2, mfc=col,
                 mec=col, markevery=max(1, len(u) // 10), zorder=3)
    ax1.axhline(0.0, color=F.INK, lw=0.8, zorder=1)
    ax1.set_xlabel('crack position relative to the cut ($s_{rm}$)')
    ax1.set_ylabel(r'recovered $\theta$')
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(-0.66, 0.96)
    ax1.set_yticks([-0.5, -0.25, 0.0, 0.25, 0.5, 0.75])
    ax1.annotate(r'admissible range of $\theta$', xy=(0.98, THETA_MAX - 0.03),
                 fontsize=F.FS_ANNOT, color=F.INK, ha='right', va='top')
    F.clean(ax1)
    F.panel(ax1, 'b')

    keys = [f"{g:.1f} mm" for g in GAUGES_MM if g > 0.0]
    gl = np.array([g for g in GAUGES_MM if g > 0.0])
    gr = np.array(GAUGES_REL)
    for th in TRUTH:
        s_r = pattern[th]["s_rm_mm"]
        col, mrk = F.family_color(th), F.family_marker(th)
        rng = np.array([sweeps[k][th]["range_pp"] for k in keys])
        ax2.plot(gl / s_r, rng, color=col, lw=1.6, marker=mrk, ms=4.4,
                 mfc=col, mec=col, zorder=3)
        rr = np.array([sweeps[f"{v:.2f} s_rm"][th]["range_pp"]
                       for v in GAUGES_REL])
        ax2.plot(gr, rr, color=col, lw=1.4, ls='--', marker=mrk, ms=4.4,
                 mfc='white', mec=col, mew=1.1, zorder=4)
    ax2.axvline(1.0, color=F.INK, lw=0.9, ls=':', zorder=1)
    ax2.set_xscale('log')
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    tv = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
    ax2.xaxis.set_major_locator(FixedLocator(tv))
    ax2.xaxis.set_major_formatter(FixedFormatter(
        ['0.02', '0.05', '0.1', '0.2', '0.5', '1', '2']))
    ax2.xaxis.set_minor_locator(NullLocator())
    ax2.set_xlabel('gauge length ($s_{rm}$)')
    ax2.set_ylabel('spread  (% of section)')
    ax2.set_ylim(0.0, 112.0)
    ax2.annotate('one crack\nspacing', xy=(1.08, 46.0), fontsize=F.FS_ANNOT,
                 color=F.INK, ha='left', va='bottom')
    F.clean(ax2, grid=True)
    F.panel(ax2, 'c')

    h = [Line2D([], [], color=F.family_color(t), lw=1.6,
                marker=F.family_marker(t), ms=4.4, mfc=F.family_color(t),
                mec=F.family_color(t), label=f'$\\theta$ = {t:.2f}')
         for t in TRUTH]
    h += [Line2D([], [], color=F.INK, lw=1.0, ls='--',
                 label='smeared field (b)'),
          Line2D([], [], color=F.INK, lw=1.4, ls='--', marker='o', ms=4.4,
                 mfc='white', mec=F.INK, label='gauge length scaled to $s_{rm}$ (c)')]
    F.fig_legend_below(fig, h, ncol=6, handlelength=2.0,
                       columnspacing=1.0)

    F.save(fig, OUT_PDF)
    plt.close(fig)


if __name__ == "__main__":
    if "--figure-only" in sys.argv:
        import pickle
        with open(OUT_PKL, "rb") as fh:
            c = pickle.load(fh)
        figure(DeepBeam(), c["f_ct"], c["states"], c["pattern"], c["base"],
               c["curves"], c["sweeps"])
    else:
        main()
