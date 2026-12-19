"""Corbel tie section loss identified in four forms on every field.

Forms on the bracket part x > x_c: CF-N, the x nodal forces on the band nodes
right of the cut (no load needed); CF-M, the couple of the nodal forces; FC,
the first moment of sigma_x over the full strip depth; BC, the band couple T z.
The moment forms are solved against V (x_V - x_c), and BC is repeated with the
map of scripts/csfm_constitutive.py. Fields: stored and converged service
states, converged steps at 1, 2 and 5 mm, and the service state at a tight
tolerance and with a compression-only pad.

Reads validation/corbel/stored/corbel_level_<i>.npz,
validation/corbel/fields/{fields,tight,unilateral}_level_<i>.npz.
Writes validation/corbel/identify.log, validation/corbel/identify.json.

Run:  python validation/corbel/identify_corbel.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import corbel_common as C

LOAD_DELTAS = [1.0, 2.0, 5.0]
XV_SWEEP = np.arange(350.0, 500.0 + 1e-9, 5.0)
STATIONS = np.round(np.arange(3, 22) * (500.0 / 30.0), 6)  # 50 to 350 mm
STRIPS = [500.0 / 30.0, 2 * 500.0 / 30.0, 50.0, 5 * 500.0 / 30.0]
N_REAL, NOISE = 50, 0.05


class Tee:
    def __init__(self, path):
        self.f = open(path, "w")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


def fmt(v, p=4):
    return "  none" if v is None or not np.isfinite(v) else f"{v:+.{p}f}"


def clean(o):
    """NaN and numpy scalars to plain JSON values."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def err_pp(v, th):
    return None if v is None or not np.isfinite(v) else (v - th) * 100.0


def load_cases():
    cases = []
    for i, loss in enumerate(C.LEVELS):
        z = np.load(HERE / "stored" / f"corbel_level_{i}.npz")
        cases.append({"src": "stored", "level": i, "loss": loss,
                      "u": z["u"], "lam": float(z["lam_service"][0]),
                      "delta": float(z["delta"][0]), "solver_resid": None})
    for i, loss in enumerate(C.LEVELS):
        f = np.load(HERE / "fields" / f"fields_level_{i}.npz")
        cases.append({"src": "converged", "level": i, "loss": loss,
                      "u": f["svc_u"], "lam": float(f["svc_lam"][0]),
                      "delta": float(f["svc_delta"][0]),
                      "solver_resid": float(f["svc_resid"][0]),
                      "converged": bool(f["svc_converged"][0])})
    for D in LOAD_DELTAS:
        for i, loss in enumerate(C.LEVELS):
            f = np.load(HERE / "fields" / f"fields_level_{i}.npz")
            k = int(np.argmin(np.abs(f["delta"] - D)))
            cases.append({"src": f"delta {D:.1f}", "level": i, "loss": loss,
                          "u": f["u"][k], "lam": float(f["lam"][k]),
                          "delta": float(f["delta"][k]),
                          "solver_resid": float(f["resid"][k]),
                          "converged": bool(f["converged"][k])})
    for i, loss in enumerate(C.LEVELS):
        tp = HERE / "fields" / f"tight_level_{i}.npz"
        if not tp.exists():
            continue
        g = np.load(tp)
        cases.append({"src": "tight tol", "level": i, "loss": loss,
                      "u": g["u"], "lam": float(g["lam"][0]),
                      "delta": float(g["delta"][0]),
                      "solver_resid": float(g["resid"][0]),
                      "converged": bool(g["converged"][0])})
    for i, loss in enumerate(C.LEVELS):
        up = HERE / "fields" / f"unilateral_level_{i}.npz"
        if not up.exists():
            continue
        g = np.load(up)
        cases.append({"src": "unilateral", "level": i, "loss": loss,
                      "u": g["u"], "lam": float(g["lam"][0]),
                      "delta": float(g["delta"][0]),
                      "solver_resid": float(g["resid"][0]),
                      "converged": bool(g["converged"][0])})
    return cases


def observables(md, eps, grid, x_c=C.X_CUT, w=C.STRIP_W, forms=None):
    """Every observable on a trial grid. Moment forms in kN m, CF-N in kN."""
    forms = forms or ("bc", "fc", "cfm", "cfn", "bc_p4")
    o = {}
    if "bc" in forms:
        r = np.array([C.band_couple(md, eps, g, x_c, w) for g in grid])
        o["bc"], o["T"], o["yT"], o["yC"] = r[:, 3], r[:, 0], r[:, 1], r[:, 2]
    if "bc_p4" in forms:
        r = np.array([C.band_couple(md, eps, g, x_c, w, mapname="p4")
                      for g in grid])
        o["bc_p4"], o["T_p4"] = r[:, 3], r[:, 0]
    if "fc" in forms:
        o["fc"] = np.array([C.fullcut(md, eps, g, x_c, w)[0] for g in grid])
    if "cfm" in forms:
        o["cfm"] = np.array([C.nodal_couple(md, eps, g, x_c) for g in grid])
    if "cfn" in forms:
        o["cfn"] = None  # needs lam; filled by the caller
    return o


def solve_moment(obs, grid, V, x_V, x_c=C.X_CUT):
    """Root of obs(theta) = V (x_V - x_c), and the demand (kN m)."""
    M_req = V * (x_V - x_c) / 1e6
    return C.root(obs - M_req, grid), M_req


def status(obs_grid, M_req):
    """Whether a root exists on [0, THETA_MAX], or on which side it is
    censored."""
    o0, o7 = obs_grid[0], obs_grid[-1]
    if (o0 - M_req) * (o7 - M_req) <= 0:
        return "root"
    return "censored at 0 (demand above intact couple)" if M_req > max(o0, o7) \
        else "censored above 0.70"


def main() -> None:
    t0 = time.time()
    log = Tee(HERE / "identify.log")
    cases = load_cases()
    res = {"settings": {"x_cut_mm": C.X_CUT, "strip_halfwidth_mm": C.STRIP_W,
                        "pad_centre_mm": C.PAD_CENTER, "theta_max": C.THETA_MAX,
                        "grid": [0.0, 0.70, 71], "wide": [-0.70, 0.70, 141],
                        "fine": [0.0, 0.70, 281]},
           "cases": []}
    gi = np.searchsorted(C.WIDE, 0.0)  # index of theta = 0 in WIDE
    assert abs(C.WIDE[gi]) < 1e-12

    log(f"cut x_c = {C.X_CUT:.0f} mm, strip +-{C.STRIP_W:.0f} mm, retained part "
        f"x > x_c; roots on the widened grid [-0.70, 0.70] (signed), existence "
        f"judged on [0, 0.70]; errors in % of the intact tie section\n")
    hdr = (f"{'field':>11}{'theta':>6}{'lam':>8}{'V kN':>7}{'x_V':>7}"
           f"{'resid %V':>9}{'CF-N':>9}{'CF-M':>9}{'FC':>9}{'BC':>9}"
           f"{'BC-P4':>9}{' | at pad center 450:':>22}{'CF-M':>8}{'FC':>8}"
           f"{'BC':>8}")
    log(hdr)
    for cs in cases:
        md = C.Model(cs["loss"])
        eps = md.strains(cs["u"])
        V = cs["lam"] * md.prob.P_ref
        x_n, V_n = C.patch_loads(md, cs["u"])
        x_V = float((x_n * V_n).sum() / V_n.sum())
        F = C.internal_forces(md, eps, cs["loss"])
        rn = float(np.linalg.norm(F[md.free]))
        th = cs["loss"]

        o = observables(md, eps, C.WIDE)
        g = np.array([C.nodal_band_force(md, eps, t, cs["lam"]) for t in C.WIDE])
        o["cfn"] = g
        rec = {k: v for k, v in cs.items() if k != "u"}
        rec.update(V_kN=V / 1e3, x_V_mm=x_V, resid_norm_N=rn,
                   resid_rel_V=rn / V, uplift_kN=float(V_n[V_n < 0].sum() / 1e3),
                   pad_V_kN=(V_n / 1e3).tolist())
        rec["cfn"] = C.root(g, C.WIDE)
        rec["cfn_status"] = "root" if g[gi] * g[-1] <= 0 else "no root in [0,0.70]"
        for form in ("cfm", "fc", "bc", "bc_p4"):
            r, M_req = solve_moment(o[form], C.WIDE, V, x_V)
            rp, M_rp = solve_moment(o[form], C.WIDE, V, C.PAD_CENTER)
            rec[form] = r
            rec[form + "_pad"] = rp
            rec[form + "_status"] = status(o[form][gi:], M_req)
            rec[form + "_pad_status"] = status(o[form][gi:], M_rp)
            rec[form + "_headroom"] = float(o[form][gi] / M_req)
            rec[form + "_M_req_kNm"] = M_req
        rec["T0_kN"] = float(o["T"][gi]); rec["yT0"] = float(o["yT"][gi])
        rec["yC0"] = float(o["yC"][gi])
        rec["z0_mm"] = float(o["yT"][gi] - o["yC"][gi])

        fine = observables(md, eps, C.FINE, forms=("bc", "fc", "cfm"))
        gF = np.array([C.nodal_band_force(md, eps, t, cs["lam"]) for t in C.FINE])
        TF = fine["T"]
        dT = np.gradient(TF, C.FINE)
        rec["affinity"] = {
            "T_secant_departure": C.secant_departure(TF, C.FINE),
            "dT_dtheta_kN": float((TF[-1] - TF[0]) / (C.FINE[-1] - C.FINE[0])),
            "dT_dtheta_spread_rel": float((dT.max() - dT.min()) / abs(dT.mean())),
            "bc_secant_departure": C.secant_departure(fine["bc"], C.FINE),
            "fc_secant_departure": C.secant_departure(fine["fc"], C.FINE),
            "cfm_secant_departure": C.secant_departure(fine["cfm"], C.FINE),
            "cfn_secant_departure": C.secant_departure(gF, C.FINE),
            "dbc_dtheta_kNm": float((fine["bc"][-1] - fine["bc"][0]) / 0.70),
            "dfc_dtheta_kNm": float((fine["fc"][-1] - fine["fc"][0]) / 0.70),
            "dcfm_dtheta_kNm": float((fine["cfm"][-1] - fine["cfm"][0]) / 0.70),
            "dcfn_dtheta_kN": float((gF[-1] - gF[0]) / 0.70)}
        sel = C.strip_sel(md) & md.band
        sig_i = C.sigma_gen(eps[sel], md.rho_x(th)[sel], md.ry[sel], md.mat)
        sig_0 = C.sigma_gen(eps[sel], np.zeros(sel.sum()), md.ry[sel], md.mat)
        rec["affinity"]["steel_share_of_T"] = float(
            1.0 - sig_0[:, 0].sum() / sig_i[:, 0].sum())

        sw = {}
        for form in ("cfm", "fc", "bc"):
            vals = np.array([solve_moment(o[form], C.WIDE, V, xv)[0]
                             for xv in XV_SWEEP])
            ok = np.isfinite(vals)
            slope = float(np.polyfit(XV_SWEEP[ok], vals[ok], 1)[0]) if ok.sum() > 2 else None
            d_obs = rec["affinity"][f"d{form}_dtheta_kNm"]
            sw[form] = {"theta": vals.tolist(), "slope_per_mm": slope,
                        "analytic_per_mm": float((V / 1e6) / d_obs)}
        rec["xv_sweep"] = sw

        Hs = 0.2 * V
        yP = md.prob.H
        f_bc = o["bc"] - (V * (x_V - C.X_CUT) + Hs * (yP - o["yC"])) / 1e6
        r_bcH = C.root(f_bc, C.WIDE)
        r_cfnH = C.root(g - Hs / 1e3, C.WIDE)
        rec["H_sens"] = {
            "H_kN": Hs / 1e3,
            "bc_shift": r_bcH - rec["bc"], "cfn_shift": r_cfnH - rec["cfn"],
            "bc_per_kN": (r_bcH - rec["bc"]) / (Hs / 1e3),
            "cfn_per_kN": (r_cfnH - rec["cfn"]) / (Hs / 1e3)}
        res["cases"].append(rec)

        e = lambda k: err_pp(rec[k], th)
        log(f"{cs['src']:>11}{th:>6.2f}{cs['lam']:>8.4f}{V / 1e3:>7.2f}{x_V:>7.1f}"
            f"{rn / V * 100:>9.3f}"
            + "".join(f"{fmt(e(k), 2):>9}" for k in ("cfn", "cfm", "fc", "bc", "bc_p4"))
            + f"{'':>22}"
            + "".join(f"{fmt(e(k + '_pad'), 1):>8}" for k in ("cfm", "fc", "bc")))

    log("\nentries above are recovered minus imposed, in % of the section "
        "(signed root on [-0.70, 0.70]); 'none' = no root even there")

    log("\nrecovered theta (BC, band strain, x_V as the model applies it) and "
        "existence on [0, 0.70]")
    log(f"{'field':>11}{'theta':>6}{'BC rec':>9}{'status':>44}{'couple(0)/M_req':>17}"
        f"{'T(0) kN':>9}{'y_T':>7}{'y_C':>7}{'z mm':>7}")
    for r in res["cases"]:
        log(f"{r['src']:>11}{r['loss']:>6.2f}{fmt(r['bc'], 4):>9}"
            f"{r['bc_status']:>44}{r['bc_headroom']:>17.4f}{r['T0_kN']:>9.2f}"
            f"{r['yT0']:>7.1f}{r['yC0']:>7.1f}{r['z0_mm']:>7.1f}")
    log("\nat the pad center (450 mm):")
    for r in res["cases"]:
        log(f"{r['src']:>11}{r['loss']:>6.2f}  BC {fmt(r['bc_pad'], 4)} "
            f"[{r['bc_pad_status']}]  FC {fmt(r['fc_pad'], 4)} "
            f"[{r['fc_pad_status']}]  CF-M {fmt(r['cfm_pad'], 4)} "
            f"[{r['cfm_pad_status']}]")

    log("\nBC recovered against imposed, least squares over the four states:")
    res["bc_fit"] = {}
    for src in dict.fromkeys(r["src"] for r in res["cases"]):
        rows = [r for r in res["cases"] if r["src"] == src]
        th = np.array([r["loss"] for r in rows])
        for key in ("bc", "fc", "bc_p4"):
            rv = np.array([r[key] for r in rows], float)
            ok = np.isfinite(rv)
            if ok.sum() >= 2:
                s_, i_ = np.polyfit(th[ok], rv[ok], 1)
                res["bc_fit"][f"{src}/{key}"] = {"slope": float(s_), "intercept": float(i_)}
                errs = (rv[ok] - th[ok]) * 100
                log(f"  {src:>11} {key:>6}: theta_hat = {s_:.3f} theta {i_:+.4f};"
                    f" errors {', '.join(f'{v:+.2f}' for v in errs)} %")

    log("\naffinity on [0, 0.70] (281 points): secant departure = max |f - secant| "
        "/ range f")
    log(f"{'field':>11}{'theta':>6}{'dT/dth kN':>11}{'dT spread':>11}{'T dep':>10}"
        f"{'BC dep':>10}{'FC dep':>10}{'CF-M dep':>10}{'CF-N dep':>10}"
        f"{'dCFN kN':>9}{'steel %T':>9}")
    for r in res["cases"]:
        a = r["affinity"]
        log(f"{r['src']:>11}{r['loss']:>6.2f}{a['dT_dtheta_kN']:>11.3f}"
            f"{a['dT_dtheta_spread_rel']:>11.2e}{a['T_secant_departure']:>10.1e}"
            f"{a['bc_secant_departure']:>10.1e}{a['fc_secant_departure']:>10.1e}"
            f"{a['cfm_secant_departure']:>10.1e}{a['cfn_secant_departure']:>10.1e}"
            f"{a['dcfn_dtheta_kN']:>9.2f}{a['steel_share_of_T'] * 100:>9.1f}")

    log("\nd T / d theta across the deterioration states, per field family "
        "(the deep beam's is -271.5 kN at every state, to 0.01 %)")
    res["dT_across_states"] = {}
    for src in dict.fromkeys(r["src"] for r in res["cases"]):
        v = np.array([r["affinity"]["dT_dtheta_kN"] for r in res["cases"]
                      if r["src"] == src])
        spread = float((v.max() - v.min()) / abs(v.mean()))
        res["dT_across_states"][src] = {"values_kN": v.tolist(),
                                        "spread_rel": spread}
        log(f"  {src:>11}: " + ", ".join(f"{a:.1f}" for a in v)
            + f" kN; spread (max - min)/|mean| = {spread * 100:.1f} %")

    log("\nsensitivity to the assumed load position, d theta_hat / d x_V in % of "
        "the section per mm (fit over x_V = 350..500 mm; analytic V / (d couple/d theta))")
    log(f"{'field':>11}{'theta':>6}{'x_V':>7}{'CF-M':>8}{'FC':>8}{'BC':>8}"
        f"{'BC anal.':>10}{'BC err at 450':>15}")
    for r in res["cases"]:
        s = r["xv_sweep"]
        log(f"{r['src']:>11}{r['loss']:>6.2f}{r['x_V_mm']:>7.1f}"
            + "".join(f"{(s[k]['slope_per_mm'] or np.nan) * 100:>8.3f}"
                      for k in ("cfm", "fc", "bc"))
            + f"{s['bc']['analytic_per_mm'] * 100:>10.3f}"
            + f"{fmt(err_pp(r['bc_pad'], r['loss']), 1):>15}")

    log("\nan unmodeled horizontal bearing force (the model has none): shift of "
        "the recovered value if H = 0.2 V is assumed, % of the section")
    log(f"{'field':>11}{'theta':>6}{'H kN':>7}{'BC shift':>10}{'BC %/kN':>9}"
        f"{'CF-N shift':>12}{'CF-N %/kN':>11}")
    for r in res["cases"]:
        h = r["H_sens"]
        log(f"{r['src']:>11}{r['loss']:>6.2f}{h['H_kN']:>7.2f}"
            f"{h['bc_shift'] * 100:>10.2f}{h['bc_per_kN'] * 100:>9.3f}"
            f"{h['cfn_shift'] * 100:>12.2f}{h['cfn_per_kN'] * 100:>11.3f}")

    log("\nsensitivity to the cut station (x_V as applied, strip +-50 mm): "
        "recovered minus imposed, % of section")
    res["stations"] = {}
    for src in ("converged", "delta 1.0"):
        rows = [c for c in cases if c["src"] == src]
        log(f"  {src}:")
        log(f"  {'x_c':>6}  per state theta = "
            + ", ".join(f"{c['loss']:.2f}" for c in rows)
            + ": CF-N/CF-M/FC/BC")
        tab = []
        for x_c in STATIONS:
            w = min(C.STRIP_W, x_c, 400.0 - x_c)
            line = f"  {x_c:>6.1f}"
            row = {"x_c": float(x_c), "w": float(w), "states": []}
            for c in rows:
                md = C.Model(c["loss"])
                eps = md.strains(c["u"])
                V = c["lam"] * md.prob.P_ref
                x_n, V_n = C.patch_loads(md, c["u"])
                x_V = float((x_n * V_n).sum() / V_n.sum())
                o = observables(md, eps, C.WIDE, x_c=x_c, w=w,
                                forms=("bc", "fc", "cfm"))
                g = np.array([C.nodal_band_force(md, eps, t, c["lam"], x_c=x_c)
                              for t in C.WIDE])
                vals = [C.root(g, C.WIDE)] + [
                    solve_moment(o[k], C.WIDE, V, x_V, x_c)[0]
                    for k in ("cfm", "fc", "bc")]
                row["states"].append({"loss": c["loss"], "cfn": vals[0],
                                      "cfm": vals[1], "fc": vals[2],
                                      "bc": vals[3]})
                line += "  " + "/".join(fmt(err_pp(v, c["loss"]), 1).strip()
                                         for v in vals)
            log(line + (f"   (strip +-{w:.1f})" if w < C.STRIP_W else ""))
            tab.append(row)
        res["stations"][src] = tab

    log("\nsensitivity to the strip half-width at x_c = 200 (x_V as applied): "
        "FC / BC error, % of section")
    res["strips"] = {}
    for src in ("converged", "delta 1.0"):
        rows = [c for c in cases if c["src"] == src]
        for w in STRIPS:
            line = f"  {src:>10} w {w:5.1f}:"
            out = []
            for c in rows:
                md = C.Model(c["loss"])
                eps = md.strains(c["u"])
                V = c["lam"] * md.prob.P_ref
                x_n, V_n = C.patch_loads(md, c["u"])
                x_V = float((x_n * V_n).sum() / V_n.sum())
                o = observables(md, eps, C.WIDE, w=w, forms=("bc", "fc"))
                v = [solve_moment(o[k], C.WIDE, V, x_V)[0] for k in ("fc", "bc")]
                out.append({"loss": c["loss"], "fc": v[0], "bc": v[1]})
                line += (f"  {fmt(err_pp(v[0], c['loss']), 2)}/"
                         f"{fmt(err_pp(v[1], c['loss']), 2).strip()}")
            log(line)
            res["strips"][f"{src}/w={w:.2f}"] = out

    log(f"\nindependent Gaussian noise, {NOISE * 100:.0f} % of the mean band "
        f"|eps_x|, {N_REAL} realizations, seed 0, converged service fields, "
        f"grid [0, 0.70] as noise_study.py (x_V as applied)")
    rng = np.random.default_rng(0)
    res["noise"] = []
    for c in [c for c in cases if c["src"] == "converged"]:
        md = C.Model(c["loss"])
        eps = md.strains(c["u"])
        V = c["lam"] * md.prob.P_ref
        x_n, V_n = C.patch_loads(md, c["u"])
        x_V = float((x_n * V_n).sum() / V_n.sum())
        sd = NOISE * float(np.abs(eps[md.band, 0]).mean())
        rec_bc, rec_fc, rec_cfn = [], [], []
        for _ in range(N_REAL):
            pe = eps + rng.normal(0.0, sd, eps.shape)
            o = observables(md, pe, C.GRID, forms=("bc", "fc"))
            rec_bc.append(solve_moment(o["bc"], C.GRID, V, x_V)[0])
            rec_fc.append(solve_moment(o["fc"], C.GRID, V, x_V)[0])
            gn = np.array([C.nodal_band_force(md, pe, t, c["lam"])
                           for t in C.WIDE])
            rec_cfn.append(C.root(gn, C.WIDE))
        rb, rf = np.array(rec_bc), np.array(rec_fc)
        rn_ = np.array(rec_cfn)
        n_in = int(((rn_ >= 0) & (rn_ <= C.THETA_MAX)).sum())
        log(f"  theta {c['loss']:.2f}: CF-N from the noisy strains "
            f"{np.nanmean(rn_):+.3f} +- {np.nanstd(rn_):.3f} (signed, "
            f"{int(np.isfinite(rn_).sum())}/{N_REAL} finite, {n_in} in [0, 0.70])")
        nb, nf = int(np.isfinite(rb).sum()), int(np.isfinite(rf).sum())
        base = [r for r in res["cases"] if r["src"] == "converged"
                and r["level"] == c["level"]][0]
        disp = float(np.nanmean(np.abs(rb - base["bc"]))) if nb else None
        log(f"  theta {c['loss']:.2f}: BC {np.nanmean(rb) if nb else np.nan:.3f} "
            f"+- {np.nanstd(rb) if nb else np.nan:.3f} ({nb}/{N_REAL}), noise-free "
            f"{fmt(base['bc'], 3)}, mean |displacement| "
            f"{(disp or np.nan) * 100:.2f} %;  FC "
            f"{np.nanmean(rf) if nf else np.nan:.3f} +- "
            f"{np.nanstd(rf) if nf else np.nan:.3f} ({nf}/{N_REAL})")
        res["noise"].append({"loss": c["loss"], "sd_strain": sd,
                             "bc": rb.tolist(), "fc": rf.tolist(),
                             "cfn_signed": rn_.tolist(),
                             "bc_noise_free": base["bc"],
                             "bc_mean_abs_disp": disp})

    log("\nSUMMARY: recovered minus imposed, % of the section, x_V as applied "
        "(deteriorated states theta > 0; the intact state listed separately)")
    res["summary"] = {}
    for src in dict.fromkeys(r["src"] for r in res["cases"]):
        rows = [r for r in res["cases"] if r["src"] == src]
        line = f"  {src:>11}:"
        for k in ("cfn", "cfm", "fc", "bc", "bc_p4", "bc_pad"):
            e = [err_pp(r[k], r["loss"]) for r in rows if r["loss"] > 0]
            e0 = [err_pp(r[k], r["loss"]) for r in rows if r["loss"] == 0][0]
            e = [v for v in e if v is not None]
            if not e:
                continue
            res["summary"][f"{src}/{k}"] = {"det_min": min(e), "det_max": max(e),
                                           "det_mean_abs": float(np.mean(np.abs(e))),
                                           "intact": e0}
            line += (f"  {k} [{min(e):+.2f}, {max(e):+.2f}] (intact "
                     f"{fmt(e0, 2).strip()})")
        log(line)

    res["seconds"] = time.time() - t0
    (HERE / "identify.json").write_text(json.dumps(clean(res), indent=1))
    log(f"\n-> identify.log, identify.json ({res['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
