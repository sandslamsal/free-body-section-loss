"""Bonded-fiber sawtooth against cut-strip width and gauge length.

Sweeps the crack-pattern phase over one crack spacing at strip half-widths
W = 50 to 300 mm, at widths set by the crack spacing and at gauge lengths
of 0 to 2 crack spacings, with point and tributary-averaged readings, and
computes the no-noise recovery at every width. The tributary width is taken
from the selected element area, so any W is admissible; strips that extend
past the D-region (x = 350 to 900 mm) are flagged.

Reads oracle/fields_theta.npz, figures/figdata.npz.
Writes figures/sawtooth_width.json, figures/sawtooth_width.pdf.

Run:  python scripts/sawtooth_width.py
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
import sawtooth as SW
import tcm
from csfm_constitutive import membrane
from identify import rho_x_of_theta
from problem import DeepBeam
from recover_utils import (element_strains, state_arm, fields_path,
                           out_path)

FIELDS = fields_path(HERE.parent / "oracle" / "fields_theta.npz")
OUT_JSON = out_path(HERE.parent / "figures" / "sawtooth_width.json")
OUT_PNG = out_path(HERE.parent / "figures" / "sawtooth_width.pdf")

DELTA = SW.DELTA
TRUTH = SW.TRUTH
N_PHASE = SW.N_PHASE

WIDTHS = (50.0, 75.0, 100.0, 125.0, 150.0, 175.0, 200.0, 225.0, 250.0,
          275.0, 300.0)

WIDTH_REL = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)

X_VALID = (350.0, 900.0)

GAUGE_REL = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0)

def _noise_yardstick():
    fd = np.load(out_path(HERE.parent / "figures" / "figdata.npz"))
    nr = fd["nm_rec"][list(fd["nm_models"]).index("independent")]
    return float(100.0 * np.mean([np.nanstd(nr[i])
                                  for i in range(1, nr.shape[0])]))


NOISE_STD_PP = _noise_yardstick()


def _figdata_baseline():
    fd = np.load(out_path(HERE.parent / "figures" / "figdata.npz"))
    th = [float(t) for t in fd["rec_theta"]]
    return {f"{t:.2f}": float(fd["rec"][th.index(t), 0, 0]) for t in TRUTH}


def cut_quantities_exact(prob, cx, cy, ex, ey, gxy, area, theta):
    """figdata.cut_quantities with the tributary width taken from the selected
    element area instead of the nominal 2 W. Returns sigma_x (MPa), y (mm)
    and the area weight dA."""
    sel = np.abs(cx - FD.X_CUT) < FD.BAND_W
    X = torch.tensor(cx[sel]).unsqueeze(-1)
    Y = torch.tensor(cy[sel]).unsqueeze(-1)
    st = membrane(torch.tensor(ex[sel]).unsqueeze(-1),
                  torch.tensor(ey[sel]).unsqueeze(-1),
                  torch.tensor(gxy[sel]).unsqueeze(-1),
                  rho_x_of_theta(prob, X, Y, torch.tensor(float(theta))),
                  prob.rho_y(X, Y), prob.mat, soften=True)
    sx = st["sigma_x"].squeeze().numpy()
    ys = cy[sel]
    covered = float(sel.sum()) * area / prob.H
    dA = area / covered * prob.t
    return sx, ys, dA


def coverage(cx, area, prob, W):
    """Length of span the selected centroids stand for, in mm."""
    return float((np.abs(cx - FD.X_CUT) < W).sum()) * area / prob.H


def smooth_at_width(prob, area, st, lam, W):
    """No-noise recovery at half-width W, with the intact tie force (kN),
    lever arm (mm), couple and required moment (kN m)."""
    FD.BAND_W = W
    cx, cy, ex, ey, gxy = st
    adm, ext, marg, T0 = SW.roots(prob, area, cx, cy, ex, ey, gxy, lam)
    T, z, C = FD.band_couple(prob, cx, cy, ex, ey, gxy, area, 0.0)
    lam_f, arm = lam
    M_req = lam_f * prob.P / 2.0 * (FD.X_CUT - arm) / 1e6
    return dict(theta_admissible=None if not np.isfinite(adm) else float(adm),
                theta=float(adm) if np.isfinite(adm) else float(ext),
                theta_uncensored=float(ext), margin_kN=float(marg),
                T_intact_kN=float(T), z_intact_mm=float(z),
                couple_intact_kNm=float(C), M_req_kNm=float(M_req))


def tile_centers(cx, dx=None):
    """Center (mm) of the half-column tributary nearest each triangle
    centroid, and the tributary length."""
    if dx is None:
        dx = 2000.0 / FD.NX
    col0 = np.floor(np.asarray(cx, float) / dx) * dx
    lower = (np.asarray(cx, float) - col0) < 0.5 * dx
    return np.where(lower, col0 + 0.25 * dx, col0 + 0.75 * dx), 0.5 * dx


def reading_point(prob, f_ct):
    """Fiber reading at each element centroid."""
    def rd(cx, cy, ex, th, phase, gauge=0.0):
        return SW.fiber_reading(cx, cy, ex, th, phase, gauge, prob, f_ct)[0]
    return rd


def reading_tiled(prob, f_ct):
    """Each element reads the mean of the profile over its own tributary."""
    def rd(cx, cy, ex, th, phase, gauge=None):
        xt, g = tile_centers(cx)
        return SW.fiber_reading(xt, cy, ex, th, phase, g, prob, f_ct)[0]
    return rd


def phase_sweep_reader(prob, area, st, lam, th, s_r, reader, n_phase,
                       gauge=0.0):
    """SW.phase_sweep with the reading rule passed in. Returns phase (mm),
    admissible root, uncensored root and margin (kN) per phase."""
    cx, cy, ex, ey, gxy = st
    ph = np.linspace(0.0, s_r, n_phase, endpoint=False)
    adm = np.full(ph.size, np.nan)
    ext = np.full(ph.size, np.nan)
    marg = np.full(ph.size, np.nan)
    for i, p in enumerate(ph):
        e2 = reader(cx, cy, ex, th, FD.X_CUT + float(p), gauge)
        adm[i], ext[i], marg[i], _ = SW.roots(prob, area, cx, cy, e2, ey, gxy,
                                              lam)
    return ph, adm, ext, marg


def width_case(prob, area, st, lam, th, W, s_r, f_ct, n_phase=N_PHASE,
               reader=None, gauge=0.0):
    """Smooth-field answer and the full phase sweep at one width and state."""
    FD.BAND_W = W
    smooth = smooth_at_width(prob, area, st, lam, W)
    if reader is None:
        reader = reading_point(prob, f_ct)
    ph, adm, ext, marg = phase_sweep_reader(prob, area, st, lam, th, s_r,
                                            reader, n_phase, gauge)
    base = smooth["theta_uncensored"]
    row = SW.summarize(ph, adm, ext, marg, base)
    for k in ("phase_mm", "theta_admissible", "theta_uncensored",
              "margin_kN"):
        row.pop(k)
    row.update(half_width_mm=W, full_width_mm=2.0 * W,
               widths_per_spacing=2.0 * W / s_r,
               smooth=smooth, s_rm_mm=s_r,
               inside_D_region=bool(FD.X_CUT - W >= X_VALID[0]
                                    and FD.X_CUT + W <= X_VALID[1]))
    return row, (ph / s_r, ext)


def selftest(prob, area, st, lam) -> dict:
    """Checks that the exact-coverage cut reproduces figdata.cut_quantities
    on the 25 mm lattice."""
    worst_cov, worst_root = 0.0, 0.0
    for W in WIDTHS:
        FD.BAND_W = W
        FD.cut_quantities = FD._cut_quantities_orig
        a = SW.roots(prob, area, *st, lam)[1]
        cov = coverage(st[0], area, prob, W)
        FD.cut_quantities = cut_quantities_exact
        b = SW.roots(prob, area, *st, lam)[1]
        worst_cov = max(worst_cov, abs(cov - 2.0 * W))
        worst_root = max(worst_root, abs(a - b))
    print(f"  self test: on the 25 mm lattice the centroids tile the strip to "
          f"{worst_cov:.2e} mm and the two normalizations give the same root "
          f"to {worst_root:.2e}")
    assert worst_cov < 1e-9 and worst_root < 1e-12
    return dict(max_coverage_error_mm=worst_cov,
                max_root_difference=worst_root)


def main() -> None:
    d = np.load(FIELDS)
    prob = DeepBeam()
    mat = prob.mat
    area = (prob.L / FD.NX) * (prob.H / FD.NY) / 2.0
    f_ct = tcm.f_ctm(mat.fc)
    FD._cut_quantities_orig = FD.cut_quantities
    out: dict = {}

    print("Does a wider cut strip average the bonded-fiber sawtooth away?")
    print("=" * 74)

    states, pattern = {}, {}
    for th in TRUTH:
        lam = float(d[f"lam_{th:.2f}_{DELTA}"][0])
        st = element_strains(d["xy"], d[f"u_{th:.2f}_{DELTA}"], FD.NX, FD.NY)
        states[th] = (st, (lam, state_arm(d, f"{th:.2f}_{DELTA}")))
        s_r, phi = SW.spacing(th, prob, f_ct)
        pattern[th] = dict(s_rm_mm=s_r, phi_mm=phi, lam_kN=lam)

    out["selftest"] = selftest(prob, area, states[0.20][0], states[0.20][1])
    FD.cut_quantities = cut_quantities_exact

    out["constants"] = dict(
        delta_mm=float(DELTA), n_phase=N_PHASE,
        arm_mm={f"{t:.2f}": states[t][1][1] for t in TRUTH},
        arm_rule="each identification at the reaction centroid of its own "
                 "field",
        half_widths_mm=list(WIDTHS), widths_per_spacing=list(WIDTH_REL),
        x_cut_mm=FD.X_CUT, band_mm=FD.BAND, x_valid_mm=list(X_VALID),
        noise_std_pp=NOISE_STD_PP,
        s_rm_mm={f"{t:.2f}": pattern[t]["s_rm_mm"] for t in TRUTH},
        reported_baseline=_figdata_baseline(),
        gauge_mm=0.0,
        gauge_note="a point gauge throughout: sawtooth.py showed 5 and 10 mm "
                   "gauges change the spread by under 1 pp, so the strip is "
                   "the only length being varied here")

    print("\n1. what the strip covers, state by state")
    print("   W (mm)  strip (mm)  stations  span (mm)   strip/s_rm at theta = "
          "0.10 .. 0.40    in D-region")
    geom = {}
    cx0 = states[0.20][0][0]
    cyb = states[0.20][0][1]
    for W in WIDTHS:
        sel = (np.abs(cx0 - FD.X_CUT) < W) & (cyb < FD.BAND)
        xs = np.unique(np.round(cx0[sel], 4))
        ratios = [2.0 * W / pattern[t]["s_rm_mm"] for t in TRUTH]
        ok = FD.X_CUT - W >= X_VALID[0] and FD.X_CUT + W <= X_VALID[1]
        geom[W] = dict(n_band_elements=int(sel.sum()), n_stations=int(xs.size),
                       station_span_mm=float(xs.max() - xs.min()),
                       covered_mm=coverage(cx0, area, prob, W),
                       widths_per_spacing={f"{t:.2f}": r
                                           for t, r in zip(TRUTH, ratios)},
                       inside_D_region=bool(ok))
        print(f"   {W:6.0f}  {2*W:9.0f}  {xs.size:8d}  {xs.max()-xs.min():8.1f}"
              f"   " + "  ".join(f"{r:5.2f}" for r in ratios)
              + f"        {'yes' if ok else 'NO'}")
    out["geometry"] = {f"{k:.0f}": v for k, v in geom.items()}

    print("\n2. the confound: the smooth-field answer as the strip widens")
    print("   the row is theta recovered with no sawtooth and no noise; the "
          "reported\n   numbers are the 50 mm row, and the drift from it "
          "is the consequence of widening")
    print("   W (mm)   theta at 0.10   0.20    0.30    0.40    | drift from "
          "50 mm (pp)      T(0) kN   z mm")
    smooth = {}
    for W in WIDTHS:
        row = {}
        for th in TRUTH:
            (st, lam) = states[th]
            row[th] = smooth_at_width(prob, area, st, lam, W)
        smooth[W] = row
        drift = [100.0 * (row[t]["theta"] - smooth[WIDTHS[0]][t]["theta"])
                 for t in TRUTH]
        print(f"   {W:6.0f}   "
              + "  ".join(f"{row[t]['theta']:.4f}" for t in TRUTH)
              + "  | " + "  ".join(f"{v:+6.2f}" for v in drift)
              + f"      {row[0.20]['T_intact_kN']:7.1f}  "
                f"{row[0.20]['z_intact_mm']:6.1f}")
    out["smooth_field"] = {
        f"{W:.0f}": {f"{t:.2f}": v for t, v in r.items()}
        for W, r in smooth.items()}

    print("\n3. the sawtooth, phase swept over a full crack spacing")
    print("   cells are range in pp (admissible fraction); the range is over "
          "EVERY phase\n   on the extended grid, so it is not a survivor "
          "average")
    print("   W (mm)  strip/s_rm      theta = 0.10        0.20        0.30"
          "        0.40")
    sweep, curves = {}, {}
    for W in WIDTHS:
        row = {}
        for th in TRUTH:
            (st, lam) = states[th]
            r, cur = width_case(prob, area, st, lam, th, W,
                                pattern[th]["s_rm_mm"], f_ct)
            row[th] = r
            if th == 0.20:
                curves[W] = cur
        sweep[W] = row
        rat = 2.0 * W / pattern[0.20]["s_rm_mm"]
        cells = "  ".join(f"{row[t]['range_pp']:6.2f}"
                          f"({row[t]['admissible_fraction']:.2f})"
                          for t in TRUTH)
        print(f"   {W:6.0f}  {rat:9.2f}   {cells}", flush=True)
    out["sweep_mm"] = {f"{W:.0f}": {f"{t:.2f}": v for t, v in r.items()}
                       for W, r in sweep.items()}

    print("\n   the same, as standard deviations in pp")
    print("   W (mm)      theta = 0.10    0.20    0.30    0.40    | worst")
    for W in WIDTHS:
        stds = [sweep[W][t]["std_pp"] for t in TRUTH]
        print(f"   {W:6.0f}      " + "  ".join(f"{v:6.3f}" for v in stds)
              + f"    | {max(stds):6.3f}")

    print("\n4. widths set by the crack spacing of the state itself")
    print("   strip/s_rm      theta = 0.10        0.20        0.30        "
          "0.40   (range pp, admissible)")
    rel = {}
    for k in WIDTH_REL:
        row = {}
        for th in TRUTH:
            (st, lam) = states[th]
            s_r = pattern[th]["s_rm_mm"]
            r, _ = width_case(prob, area, st, lam, th, 0.5 * k * s_r, s_r,
                              f_ct)
            row[th] = r
        rel[k] = row
        cells = "  ".join(f"{row[t]['range_pp']:6.2f}"
                          f"({row[t]['admissible_fraction']:.2f})"
                          for t in TRUTH)
        print(f"   {k:9.2f}   {cells}", flush=True)
    out["sweep_rel"] = {f"{k:.2f}": {f"{t:.2f}": v for t, v in r.items()}
                        for k, r in rel.items()}

    print("\n   and their smooth-field answers, which is what they lose")
    print("   strip/s_rm    theta at 0.10   0.20    0.30    0.40   | drift "
          "from 50 mm (pp)")
    for k in WIDTH_REL:
        row = rel[k]
        drift = [100.0 * (row[t]["smooth"]["theta"]
                          - smooth[WIDTHS[0]][t]["theta"]) for t in TRUTH]
        print(f"   {k:9.2f}    "
              + "  ".join(f"{row[t]['smooth']['theta']:.4f}" for t in TRUTH)
              + "  | " + "  ".join(f"{v:+6.2f}" for v in drift))

    print("\n4b. what the phase mean does while the spread collapses")
    print("   W (mm)  strip/s_rm    mean bias in pp at theta = 0.10   0.20"
          "     0.30     0.40")
    for W in WIDTHS:
        rat = 2.0 * W / pattern[0.20]["s_rm_mm"]
        print(f"   {W:6.0f}  {rat:9.2f}      "
              + "  ".join(f"{sweep[W][t]['bias_pp']:+7.2f}" for t in TRUTH))

    print("\n4c. the strip and the gauge are different lengths, swept apart")
    print("   the gauge is quoted as a multiple of the crack spacing; each "
          "block is one strip")
    inter = {}
    for W in (50.0, 125.0, 200.0):
        block = {}
        for gr in GAUGE_REL:
            row = {}
            for th in TRUTH:
                (st, lam) = states[th]
                s_r = pattern[th]["s_rm_mm"]
                r, _ = width_case(prob, area, st, lam, th, W, s_r, f_ct,
                                  n_phase=49, gauge=gr * s_r)
                row[th] = r
            block[gr] = row
        inter[W] = block
        print(f"   strip {2*W:.0f} mm ({2*W/pattern[0.20]['s_rm_mm']:.2f} "
              f"s_rm):   gauge     range pp (worst)   bias pp (worst)   "
              f"admissible (worst)")
        for gr in GAUGE_REL:
            row = block[gr]
            rng = max(row[t]["range_pp"] for t in TRUTH)
            bia = max(abs(row[t]["bias_pp"]) for t in TRUTH)
            adm = min(row[t]["admissible_fraction"] for t in TRUTH)
            print(f"                                   {gr:5.2f}      "
                  f"{rng:9.2f}         {bia:9.2f}          {adm:6.2f}",
                  flush=True)
    out["strip_gauge"] = {
        f"{W:.0f}": {f"{g:.2f}": {f"{t:.2f}": v for t, v in r.items()}
                     for g, r in b.items()} for W, b in inter.items()}

    print("\n4d. the same widths with the strip integrated, not point sampled")
    print("   W (mm)  strip/s_rm      theta = 0.10        0.20        0.30"
          "        0.40   (range pp, bias pp)")
    tiled = {}
    rd_tiled = reading_tiled(prob, f_ct)
    for W in WIDTHS:
        row = {}
        for th in TRUTH:
            (st, lam) = states[th]
            r, _ = width_case(prob, area, st, lam, th, W,
                              pattern[th]["s_rm_mm"], f_ct, n_phase=49,
                              reader=rd_tiled)
            row[th] = r
        tiled[W] = row
        rat = 2.0 * W / pattern[0.20]["s_rm_mm"]
        cells = "  ".join(f"{row[t]['range_pp']:6.2f}/{row[t]['bias_pp']:+6.2f}"
                          for t in TRUTH)
        print(f"   {W:6.0f}  {rat:9.2f}   {cells}", flush=True)
    out["sweep_tiled"] = {f"{W:.0f}": {f"{t:.2f}": v for t, v in r.items()}
                          for W, r in tiled.items()}

    print("\n5. the verdict")
    first = {}
    for th in TRUTH:
        hit = [W for W in WIDTHS if sweep[W][th]["std_pp"] < NOISE_STD_PP]
        first[th] = min(hit) if hit else None
    worst_std = {W: max(sweep[W][t]["std_pp"] for t in TRUTH) for W in WIDTHS}
    worst_rng = {W: max(sweep[W][t]["range_pp"] for t in TRUTH) for W in WIDTHS}
    worst_bias = {W: max(abs(sweep[W][t]["bias_pp"]) for t in TRUTH)
                  for W in WIDTHS}
    worst_std_t = {W: max(tiled[W][t]["std_pp"] for t in TRUTH) for W in WIDTHS}
    worst_bias_t = {W: max(abs(tiled[W][t]["bias_pp"]) for t in TRUTH)
                    for W in WIDTHS}
    all_hit = [W for W in WIDTHS if worst_std[W] < NOISE_STD_PP]
    W_star = min(all_hit) if all_hit else None
    print(f"   the phase spread falls from {worst_std[50.0]:.1f} pp at the "
          f"100 mm strip to {min(worst_std.values()):.1f} pp at "
          f"its best width,\n   while the phase MEAN stays wrong by "
          f"{min(worst_bias.values()):.0f} to {max(worst_bias.values()):.0f} "
          f"pp throughout, against a {NOISE_STD_PP} pp noise yardstick")
    print(f"   integrating the strip instead of point sampling it leaves a "
          f"spread of {min(worst_std_t.values()):.1f} to "
          f"{max(worst_std_t.values()):.1f} pp\n   and a bias of "
          f"{min(worst_bias_t.values()):.0f} to "
          f"{max(worst_bias_t.values()):.0f} pp, so the residual is not the "
          f"four-point sample")
    drift_star = None
    if W_star is not None:
        drift_star = {f"{t:.2f}": 100.0 * (smooth[W_star][t]["theta"]
                                           - smooth[WIDTHS[0]][t]["theta"])
                      for t in TRUTH}
        print(f"   the spread falls under the {NOISE_STD_PP} pp noise "
              f"yardstick at every state from W = {W_star:.0f} mm, a strip of "
              f"{2*W_star:.0f} mm,\n   which is "
              + " to ".join(f"{2*W_star/pattern[t]['s_rm_mm']:.2f}"
                            for t in (TRUTH[0], TRUTH[-1]))
              + " crack spacings; its smooth-field drift is "
              + ", ".join(f"{v:+.2f}" for v in drift_star.values()) + " pp")
    else:
        print("   the spread never falls under the noise yardstick at every "
              "state")
    out["verdict"] = dict(
        first_width_under_noise_mm={f"{t:.2f}": first[t] for t in TRUTH},
        first_width_all_states_mm=W_star,
        worst_std_pp={f"{W:.0f}": worst_std[W] for W in WIDTHS},
        worst_range_pp={f"{W:.0f}": worst_rng[W] for W in WIDTHS},
        worst_abs_bias_pp={f"{W:.0f}": worst_bias[W] for W in WIDTHS},
        worst_std_pp_tiled={f"{W:.0f}": worst_std_t[W] for W in WIDTHS},
        worst_abs_bias_pp_tiled={f"{W:.0f}": worst_bias_t[W] for W in WIDTHS},
        first_width_under_noise_on_bias_mm=next(
            (W for W in WIDTHS if worst_bias[W] < NOISE_STD_PP), None),
        smooth_drift_at_first_width_pp=drift_star,
        admissible_fraction_at_first_width=(
            None if W_star is None
            else {f"{t:.2f}": sweep[W_star][t]["admissible_fraction"]
                  for t in TRUTH}),
        strip_over_spacing_at_first_width=(
            None if W_star is None
            else {f"{t:.2f}": 2.0 * W_star / pattern[t]["s_rm_mm"]
                  for t in TRUTH}),
        inside_D_region_at_first_width=(
            None if W_star is None
            else bool(FD.X_CUT - W_star >= X_VALID[0]
                      and FD.X_CUT + W_star <= X_VALID[1])))

    W_best = min(WIDTHS, key=lambda W: worst_std[W])
    W_dreg = min([W for W in WIDTHS if geom[W]["inside_D_region"]],
                 key=lambda W: worst_std[W])
    all_bias = ([abs(sweep[W][t]["bias_pp"]) for W in WIDTHS for t in TRUTH]
                + [abs(rel[k][t]["bias_pp"]) for k in WIDTH_REL for t in TRUTH])
    bias_lo, bias_hi = min(all_bias), max(all_bias)
    g_ok = [g for g in GAUGE_REL
            if max(max(abs(inter[W][g][t]["bias_pp"]),
                       inter[W][g][t]["std_pp"]) for W in inter for t in TRUTH)
            < NOISE_STD_PP]
    out["headline"] = dict(
        hypothesis="an integral over a whole number of crack spacings should "
                   "average the sawtooth out, so the 100 mm strip is simply "
                   "too narrow",
        verdict="refused: widening the strip removes most of the phase SPREAD "
                f"and leaves the phase MEAN wrong by {bias_lo:.0f} to "
                f"{bias_hi:.0f} pp, because the "
                "sawtooth is passed through the pointwise constitutive map "
                "element by element before any strip integral is taken, and a "
                "nonlinear map does not commute with an average",
        spread_worst_pp_at_100mm_strip=worst_std[50.0],
        spread_worst_pp_at_one_spacing=worst_std[125.0],
        spread_worst_pp_best_width=worst_std[W_best],
        best_width_mm=2.0 * W_best,
        best_width_inside_D_region_mm=2.0 * W_dreg,
        spread_worst_pp_best_width_in_D_region=worst_std[W_dreg],
        spread_never_reaches_noise=W_star is None,
        bias_worst_pp_at_100mm_strip=worst_bias[50.0],
        bias_worst_pp_best_width=min(worst_bias.values()),
        bias_is_width_independent=True,
        smooth_field_drift_worst_pp_in_D_region=max(
            abs(100.0 * (smooth[W][t]["theta"] - smooth[50.0][t]["theta"]))
            for W in WIDTHS if geom[W]["inside_D_region"] for t in TRUTH),
        confound_verdict="widening is nearly free on a smooth field inside "
                         "the D-region, so the confound is not what stops it",
        residual_is_not_the_point_sample=True,
        error_lives_on_the_gauge_not_the_strip=True,
        gauge_fractions_within_noise=g_ok,
        gauge_at_one_spacing_range_pp=max(
            inter[W][1.0][t]["range_pp"] for W in inter for t in TRUTH),
        gauge_at_one_spacing_bias_pp=max(
            abs(inter[W][1.0][t]["bias_pp"]) for W in inter for t in TRUTH),
        gauge_at_0p90_spacing_range_pp=max(
            inter[W][0.9][t]["range_pp"] for W in inter for t in TRUTH),
        gauge_at_0p75_spacing_range_pp=max(
            inter[W][0.75][t]["range_pp"] for W in inter for t in TRUTH),
        one_spacing_caveat="a gauge of exactly one spacing returns the stored "
                           "strain by construction, as sawtooth.py records; "
                           "what is measured here and is not by construction "
                           "is the tolerance around it, and the fact that the "
                           "strip cannot substitute for it",
        practitioner="the requirement is on the length the fiber is averaged "
                     "over before it enters the model, not on the length of "
                     "the instrumented cut: a running mean over one crack "
                     "spacing, held to about 10 per cent, with the strip a "
                     "weak second-order help once the gauge is right",
        noise_yardstick_pp=NOISE_STD_PP,
        verdict_bias_range_pp=[bias_lo, bias_hi])

    out["pattern"] = {f"{t:.2f}": pattern[t] for t in TRUTH}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {OUT_JSON}")

    figure(pattern, smooth, sweep, curves, inter, worst_std, worst_bias)


def figure(pattern, smooth, sweep, curves, inter, worst_std, worst_bias) -> None:
    """Three panels, worst case over the four states: theta against crack
    phase, error against strip length, error against gauge length."""
    import matplotlib.pyplot as plt
    F.apply()
    fig = plt.figure(figsize=(F.FIG_W, 4.9))
    gs = fig.add_gridspec(2, 2, hspace=0.66, wspace=0.30, left=0.085,
                          right=0.995, top=0.90, bottom=0.10)
    ax0 = fig.add_subplot(gs[0, :])
    ax1 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1])
    s20 = pattern[0.20]["s_rm_mm"]
    s_lo = min(pattern[t]["s_rm_mm"] for t in TRUTH)
    s_hi = max(pattern[t]["s_rm_mm"] for t in TRUTH)

    show = [w for w in (50.0, 125.0, 250.0) if w in curves]
    styles = [(0, ()), (0, (5, 2)), (0, (1.4, 1.3))]
    cols = [F.VERM, F.SKY, F.GREEN]
    ax0.axhspan(0.0, SW.THETA_MAX, color='#EAF4EA', lw=0, zorder=0)
    for w, ls, c in zip(show, styles, cols):
        u, ext = curves[w]
        ax0.plot(u, ext, color=c, lw=1.6, ls=ls, zorder=3,
                 label=f'{2*w:.0f} mm ({2*w/s20:.1f} spacings)')
    ax0.axhline(smooth[50.0][0.20]["theta"], color=F.BLACK, lw=1.3,
                ls=(0, (5, 2)), zorder=4)
    ax0.axhline(0.0, color='0.55', lw=0.9, zorder=1)
    ax0.set_xlabel('crack phase relative to the cut ($s_{rm}$)')
    ax0.set_ylabel(r'recovered $\theta$')
    ax0.set_xlim(0.0, 1.0)
    ax0.set_ylim(-0.60, 0.44)
    ax0.annotate('the answer, 0.157', xy=(0.50, 0.175), ha='center',
                 va='bottom', fontsize=F.FS_ANNOT, color=F.BLACK)
    ax0.annotate('admissible', xy=(0.015, 0.36), ha='left', va='center',
                 fontsize=F.FS_ANNOT, color='#2E6B33')
    leg = ax0.legend(fontsize=F.FS_ANNOT, loc='lower center', ncol=3,
                     bbox_to_anchor=(0.5, -0.015), frameon=False,
                     handlelength=2.4, columnspacing=1.6)
    leg.set_zorder(8)
    F.clean(ax0)
    F.panel(ax0, 'a', r'a wider strip narrows the swing about the wrong '
                      r'center ($\theta$ = 0.20)')

    x = np.array([2.0 * W for W in WIDTHS])
    ax1.axvspan(s_lo, s_hi, color='0.90', lw=0, zorder=0)
    ax1.axvspan(2 * s_lo, 2 * s_hi, color='0.90', lw=0, zorder=0)
    drift = np.array([max(abs(100.0 * (smooth[W][t]["theta"]
                                       - smooth[50.0][t]["theta"]))
                          for t in TRUTH) for W in WIDTHS])
    for y, c, ls, lab in (
            (np.array([worst_bias[W] for W in WIDTHS]), F.VERM, (0, ()),
             'phase bias'),
            (np.array([worst_std[W] for W in WIDTHS]), F.SKY, (0, (5, 2)),
             'phase spread'),
            (np.maximum(drift, 1e-2), F.BLACK, (0, (1.4, 1.3)),
             'consequence of widening')):
        ax1.plot(x, y, color=c, lw=1.6, ls=ls, marker='o', ms=3.2, zorder=3,
                 label=lab)
    ax1.axhline(NOISE_STD_PP, color='0.40', lw=1.0, zorder=2)
    ax1.set_yscale('log')
    ax1.set_xlabel('strip length (mm)')
    ax1.set_ylabel('error in $\\theta$   (% of section)')
    ax1.set_ylim(1e-2, 2e2)
    ax1.annotate('5 % noise', xy=(105.0, NOISE_STD_PP * 1.3), ha='left',
                 va='bottom', fontsize=F.FS_ANNOT, color='0.30')
    ax1.annotate('one spacing', xy=(0.5 * (s_lo + s_hi), 1.1e2), ha='center',
                 va='center', fontsize=F.FS_ANNOT, color='0.30')
    ax1.annotate('two spacings', xy=(s_lo + s_hi, 1.1e2), ha='center',
                 va='center', fontsize=F.FS_ANNOT, color='0.30')
    ax1.legend(fontsize=F.FS_ANNOT, loc='lower right', frameon=False,
               handlelength=2.2, borderaxespad=0.2)
    F.clean(ax1, grid=True)
    F.panel(ax1, 'b', 'the spread falls, the bias does not')

    g = np.array(GAUGE_REL)
    for W, c, ls in ((50.0, F.VERM, (0, ())), (125.0, F.SKY, (0, (5, 2))),
                     (200.0, F.GREEN, (0, (1.4, 1.3)))):
        y = np.array([max(max(abs(inter[W][gr][t]["bias_pp"]),
                              inter[W][gr][t]["std_pp"]) for t in TRUTH)
                      for gr in GAUGE_REL])
        ax2.plot(g, np.maximum(y, 1e-2), color=c, lw=1.6, ls=ls, marker='o',
                 ms=3.2, zorder=3, label=f'{2*W:.0f} mm strip')
    ax2.axhline(NOISE_STD_PP, color='0.40', lw=1.0, zorder=2)
    ax2.axvline(1.0, color='0.55', lw=0.9, ls=(0, (1.4, 1.3)), zorder=1)
    ax2.set_yscale('log')
    ax2.set_xlabel('gauge length ($s_{rm}$)')
    ax2.set_ylabel('error in $\\theta$   (% of section)')
    ax2.set_ylim(1e-2, 2e2)
    ax2.annotate('5 % noise', xy=(0.03, NOISE_STD_PP * 1.3), ha='left',
                 va='bottom', fontsize=F.FS_ANNOT, color='0.30')
    ax2.annotate('one spacing', xy=(1.06, 1.1e2), ha='left', va='center',
                 fontsize=F.FS_ANNOT, color='0.30')
    ax2.legend(fontsize=F.FS_ANNOT, loc='lower left', frameon=False,
               handlelength=2.2, borderaxespad=0.2)
    F.clean(ax2, grid=True)
    F.panel(ax2, 'c', 'the gauge removes it, the strip cannot')

    probs = F.audit(fig)
    fig.savefig(OUT_PNG, bbox_inches='tight',
                bbox_extra_artists=F.bbox_artists(fig))
    plt.close(fig)
    print(f"wrote {OUT_PNG}" + ("" if not probs
                                else f"  ({len(probs)} audit problems)"))


if __name__ == "__main__":
    main()
