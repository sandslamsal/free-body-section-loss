"""Summary tables of the comparison on the fields re-converged to 4 N.

Assembles the stored phase A, B and C outputs into tables of means, standard
deviations and counts; no new estimates are computed. Missing files are
skipped.

Reads validation/femu/phaseA_csfm.json, phaseA_fx.json,
freebody_floor0_4N.json, freebody_floor0_4N_cross.json,
femu_same_solver_r4N.json, femu_same_solver_point4N.json,
femu_same_solver_uni4N.json, femu_load_levels_r4N.json, femu_cross_r4N.json,
phaseC_station_check.json.

Run:  python validation/femu/compare_summary_4N.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TH = [0.0, 0.10, 0.20, 0.30, 0.40]
MODELS = ("independent", "correlated", "dropout")


def J(name):
    p = HERE / name
    return json.loads(p.read_text()) if p.exists() else None


def cell(g):
    g = np.asarray(g, float)
    g = g[np.isfinite(g)]
    return f"{g.mean():.3f}+-{g.std():.3f} ({g.size})" if g.size else "none"


def nf(v, p=3):
    return "none" if v is None or not np.isfinite(v) else f"{v:.{p}f}"


def table1(rows, title):
    print(f"\n   {title}")
    print(f"   {'imposed':>8}{'no noise':>10}" + "".join(
        f"{m:>22}" for m in MODELS))
    for ti, t in enumerate(TH):
        print(f"   {t:>8.2f}{nf(rows['nn'][ti]):>10}" + "".join(
            f"{cell(rows['rec'][mi][ti]):>22}" for mi in range(3)))


def main():
    a1, a2 = J("phaseA_csfm.json"), J("phaseA_fx.json")
    print("A. RE-CONVERGENCE OF THE STORED FIELDS TO 4 N")
    if a1:
        print(f"   CSFM fields ({len(a1['states'])} states, "
              f"{a1['minutes']:.1f} min): load factor change "
              f"{min(100 * (s['lam_new'] / s['lam_old'] - 1) for s in a1['states']):+.2f} "
              f"to {max(100 * (s['lam_new'] / s['lam_old'] - 1) for s in a1['states']):+.2f} %, "
              f"residual {max(s['resid_old_N'] for s in a1['states']):.0f} -> "
              f"{max(s['resid_new_N'] for s in a1['states']):.2f} N, strip "
              f"strain change max {max(s['strip_max_pct'] for s in a1['states']):.1f} %, "
              f"rms up to {max(s['strip_rms_pct'] for s in a1['states']):.2f} % "
              f"of the mean band strain; "
              f"{sum(1 for s in a1['states'] if not s['converged'])} states short "
              f"of 4 N")
        for s in a1["states"]:
            print(f"      {s['state']:<34} lam {s['lam_old']:.5f} -> "
                  f"{s['lam_new']:.5f}  resid {s['resid_old_N']:6.0f} -> "
                  f"{s['resid_new_N']:5.2f} N  strip max {s['strip_max_pct']:5.1f} % "
                  f"rms {s['strip_rms_pct']:4.2f} %")
    if a2:
        bad = [s for s in a2["states"] if not s["conv_new"]]
        print(f"\n   fixed-crack cross-model fields ({len(a2['states'])} "
              f"states, {a2['minutes']:.1f} min): "
              f"{sum(1 for s in a2['states'] if s.get('replay', {}).get('max_du_vs_stored', -1) == 0)}"
              f" of {sum(1 for s in a2['states'] if 'replay' in s)} replays "
              f"reproduce the stored field exactly "
              f"({len(a2['states']) - sum(1 for s in a2['states'] if 'replay' in s)}"
              f" states were re-converged in an earlier run of the same "
              f"script and are reported from the stored files, their replays "
              f"in phaseA_fx.log); {len(bad)} states still short of 4 N")
        for s in a2["states"]:
            print(f"      {s['file'][:-4]:<26} {s['key']:<15} lam "
                  f"{s['lam_old']:.4f} -> {s['lam_new']:.4f}  resid "
                  f"{s['resid_old']:7.0f} -> {s['resid_new']:7.2f} N  "
                  f"{'ok' if s['conv_new'] else 'SHORT'}  "
                  + (f"strip max {s['strip_max_pct']:5.1f} % rms "
                     f"{s['strip_rms_pct']:4.2f} %  " if "strip_max_pct" in s
                     else "")
                  + f"[{s['route']}]")

    fb = J("freebody_floor0_4N.json")
    ss = J("femu_same_solver_r4N.json")
    print("\n\nB. RECOVERY-TABLE LAYOUT ON THE 4 N FIELDS, 3.5 mm, trial range "
          "[0, 0.70]")
    if fb:
        st = fb["stations"]["3.5"]
        print(f"   free-body arms (own reaction centroid): "
              + ", ".join(f"{a:.1f}" for a in st["own"]["arms_mm"]) + " mm")
        for rule in ("own", "370"):
            r = st[rule]
            table1(dict(nn=r["no_noise"], rec=r["rec"]),
                   f"free body, P4_STRESS_FLOOR=0, arm: "
                   + ("each field's own centroid" if rule == "own"
                      else "constant 370 mm"))
            print(f"      no-noise |bias| at 0.10..0.40 "
                  f"{r['bias_range_pp'][0]:.1f} to {r['bias_range_pp'][1]:.1f} pp;"
                  f" noise effect " + ", ".join(
                      f"{m} {c['max_pp']:.1f}" if c["max_pp"] is not None
                      else f"{m} n/a" for m, c in r["noise_cost"].items())
                  + f" pp; mean |error| over the {r['n_estimates']} noisy "
                  f"estimates {r['mae_noisy_pp']:.2f} pp")
    if ss:
        for v in ss["variants"]:
            nn = [ss["noise_free"][f"{v}|load"][f"{t:.2f}"]["paper"] for t in TH]
            table1(dict(nn=nn, rec=ss["noise"][v]["rec"]),
                   f"FEMU {v}, at the measured load, forward model r4N")
            print(f"      mean |error| over all 750 noisy estimates "
                  f"{ss['noise'][v]['mean_abs_err_pp']:.2f} pp "
                  f"({ss['noise'][v]['n_nan']} without an estimate)")
        print("   largest trial value whose path reaches the measured load: "
              + ", ".join(f"{v['theta_max_feasible']:+.3f}"
                          for v in ss["feasibility"].values()))

    ll = J("femu_load_levels_r4N.json")
    if ll and fb:
        print("\n\nB2. LOAD LEVEL on the 4 N fields: mean |error| over all "
              "noisy estimates (pp), estimates of 750 in brackets")
        keys = ["C_strip_all|load", "G_member_all|load", "C_strip_all|free",
                "G_member_all|free"]
        print(f"   {'station':>8}{'free body own':>16}{'free body 370':>16}"
              + "".join(f"{k:>22}" for k in keys))
        for s in ("1.0", "2.0", "3.5", "5.0", "7.0"):
            line = f"   {s:>8}"
            for rule in ("own", "370"):
                r = fb["stations"][s][rule]
                line += f"{r['mae_noisy_pp']:>10.2f} ({r['n_estimates']:>3})"
            for k in keys:
                sm = ll[s]["summary"][k]
                line += f"{sm['mae_noisy_pp']:>16.2f} ({sm['n_estimates']:>3})"
            print(line)

    cx = J("femu_cross_r4N.json")
    fbx = J("freebody_floor0_4N_cross.json") or fb
    if cx and fbx:
        print("\n\nB3. MODEL FORM on the 4 N cross-model fields: mean |error| "
              "over imposed 0.10..0.40 (pp), wide trial range")
        for name, fam in cx["families"].items():
            c = fbx["cross"].get(name, {})
            print(f"\n   {name}")
            print(f"      free body, own centroid: uncalibrated "
                  f"{nf(c.get('mae_raw_pp'), 1)}, calibrated "
                  f"{nf(c.get('mae_cal_pp'), 1)};  at 370 mm: "
                  f"{nf(c.get('mae_raw_pp_arm370'), 1)} / "
                  f"{nf(c.get('mae_cal_pp_arm370'), 1)};  uncal "
                  + " ".join(nf(v) for v in c.get("raw", []))
                  + " | cal " + " ".join(nf(v) for v in c.get("cal", [])))
            for v, s in fam["summary"].items():
                rec = fam["uncal"][f"{v}|load|wide"]["rec"]
                print(f"      FEMU {v:>13}, load: uncalibrated "
                      f"{nf(s['uncal'], 1)}, calibrated offset "
                      f"{nf(s['cal_offset'], 1)}, load-scale "
                      f"{nf(s['cal_load'], 1)};   uncal "
                      + " ".join(nf(x) for x in rec))
            print("      largest trial value reaching the measured load: "
                  + ", ".join(f"{x:+.3f}" for x in fam["max_feasible_theta"]))

    print("\n\nC. FEMU WITH A WRONG BEARING MODEL (data: the 4 N fields, "
          "bilateral plates)")
    sc = J("phaseC_station_check.json")
    if sc:
        d = [abs(v["diff_pp"]) for v in sc.values()]
        print(f"   station check: reading the r4N grid at 0.25 mm instead of "
              f"0.125 mm moves the recovered value by {min(d):.2f} to "
              f"{max(d):.2f} pp")
    for tag, label in (("point4N", "point supports at the plate centers"),
                       ("uni4N", "compression-only plates (active set)")):
        z = J(f"femu_same_solver_{tag}.json")
        if not z:
            continue
        print(f"\n   {label}")
        print("   largest trial value whose path reaches the measured load: "
              + ", ".join(f"{v['theta_max_feasible']:+.3f}"
                          for v in z["feasibility"].values()))
        for v in z["variants"]:
            for rk in ("paper", "wide"):
                key = f"rec" if rk == "paper" else "rec_wide"
                nn = [z["noise_free"][f"{v}|load"][f"{t:.2f}"][rk] for t in TH]
                table1(dict(nn=nn, rec=z["noise"][v][key]),
                       f"FEMU {v}, at the measured load, range "
                       + ("[0, 0.70]" if rk == "paper" else "whole grid"))
        if ss:
            for v in z["variants"]:
                a = [ss["noise_free"][f"{v}|load"][f"{t:.2f}"]["paper"]
                     for t in TH]
                b = [z["noise_free"][f"{v}|load"][f"{t:.2f}"]["wide"]
                     for t in TH]
                sh = [100 * (y - x) for x, y in zip(a, b)
                      if np.isfinite(x) and np.isfinite(y)]
                print(f"   {v}: shift from the right bearing, no noise, "
                      f"whole grid: " + " ".join(f"{s:+.1f}" for s in sh)
                      + " pp")


if __name__ == "__main__":
    main()
