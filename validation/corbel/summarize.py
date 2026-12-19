"""Summary ranges of the corbel identification results.

Collects stored-field properties, load levels, error ranges per family and
form, and the sensitivity to load position, horizontal bearing force, cut
station, strip half-width and strain noise.

Reads validation/corbel/identify.json, validation/corbel/inventory.json and
validation/corbel/trace_check.json.
Writes validation/corbel/summary.log.

Run:  python validation/corbel/summarize.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def rng(v):
    v = [x for x in v if x is not None]
    return f"[{min(v):+.2f}, {max(v):+.2f}]" if v else "none"


def main() -> None:
    idf = json.loads((HERE / "identify.json").read_text())
    inv = json.loads((HERE / "inventory.json").read_text())
    trc = json.loads((HERE / "trace_check.json").read_text())
    lines = []

    def log(s):
        print(s)
        lines.append(s)

    cases = idf["cases"]
    fams = list(dict.fromkeys(c["src"] for c in cases))

    log("1. stored fields (inventory.json)")
    for L in inv["levels"]:
        log(f"  theta {L['loss']:.2f}: lam_s {L['lam_service']:.5f} = "
            f"{L['lam_service'] / L['lam_peak'] * 100:.1f} % of peak {L['lam_peak']:.4f} "
            f"at {L['d_peak_mm']:.3f} mm; delta_s {L['delta_service_mm']:.4f}; resid "
            f"{L['resid_norm_N']:.1f} N = {L['resid_rel_V'] * 100:.3f} % V; lam(pad)/lam_s - 1 = "
            f"{(L['lam_from_pad'] / L['lam_service'] - 1) * 100:+.3f} %; x_V {L['x_V_mm']:.2f}; "
            f"uplift {L['uplift_kN']:.2f} kN; strip closure N "
            f"{L['strip_closure'][0]['N_kN']:+.2f} kN, V_cut/V "
            f"{-L['strip_closure'][0]['Vcut_kN'] / L['strip_closure'][0]['V_kN']:.4f}, "
            f"M/Va {L['strip_closure'][0]['M_kNm'] / L['strip_closure'][0]['Mreq_kNm']:.4f}")

    d_eff = inv["model"]["H"] - inv["model"]["H"] / inv["model"]["ny"] * 2.5
    xs = [L["x_V_mm"] for L in inv["levels"]]
    log(f"  a/d with a = x_V (bilateral, stored) and d = {d_eff:.1f} mm: "
        f"{min(xs) / d_eff:.2f} to {max(xs) / d_eff:.2f}; with a = 400 mm "
        f"(compression-only pad): {400.0 / d_eff:.2f}")

    log("\n2. load level of each regenerated family (lam / own peak, trace_check.json)")
    peaks = {L["level"]: L["lam_peak"] for L in trc["levels"]}
    for f in fams:
        rows = [c for c in cases if c["src"] == f]
        log(f"  {f:>11}: " + ", ".join(
            f"{c['lam']:.3f} ({c['lam'] / peaks[c['level']] * 100:.0f} %)" for c in rows))

    log("\n2b. recovered theta per field (signed roots; BC status on [0, 0.70])")
    log(f"  {'family':>11}{'imposed':>8}{'lam':>7}{'x_V':>7}{'CF-N':>8}{'CF-M':>8}{'FC':>8}"
        f"{'BC':>8}{'BC-P4':>8}{'BC@450':>8}  status BC / BC@450")
    for c in cases:
        f4 = lambda v: "   none" if v is None else f"{v:+8.4f}"
        log(f"  {c['src']:>11}{c['loss']:>8.2f}{c['lam']:>7.3f}{c['x_V_mm']:>7.1f}"
            + "".join(f4(c[k]) for k in ("cfn", "cfm", "fc", "bc", "bc_p4", "bc_pad"))
            + f"  {c['bc_status'].split(' (')[0]} / {c['bc_pad_status'].split(' (')[0]}")

    log("\n3. error ranges, % of section, per family and form (all four states)")
    for f in fams:
        rows = [c for c in cases if c["src"] == f]
        s = f"  {f:>11}:"
        for k in ("cfn", "cfm", "fc", "bc", "bc_p4"):
            e = [(c[k] - c["loss"]) * 100 if c[k] is not None else None for c in rows]
            s += f"  {k} {rng(e)}"
        log(s)

    log("\n4. load-position sensitivity |d theta / d x_V|, % per mm (BC), per family")
    for f in fams:
        v = [abs(c["xv_sweep"]["bc"]["slope_per_mm"]) * 100 for c in cases if c["src"] == f]
        vf = [abs(c["xv_sweep"]["cfm"]["slope_per_mm"]) * 100 for c in cases if c["src"] == f]
        xv = [c["x_V_mm"] for c in cases if c["src"] == f]
        log(f"  {f:>11}: BC {min(v):.3f} to {max(v):.3f}; CF-M {min(vf):.3f} to "
            f"{max(vf):.3f}; x_V {min(xv):.1f} to {max(xv):.1f} mm, offset from "
            f"pad center {450 - max(xv):.1f} to {450 - min(xv):.1f} mm")
    all_bc = [abs(c["xv_sweep"]["bc"]["slope_per_mm"]) * 100 for c in cases]
    log(f"  all families BC: {min(all_bc):.3f} to {max(all_bc):.3f} % per mm")
    log("  load centroid tolerance for 5 % of section at the largest BC rate: "
        f"{5.0 / max(all_bc):.1f} mm; at the smallest: {5.0 / min(all_bc):.1f} mm")

    log("\n5. horizontal bearing force H = 0.2 V, BC and CF-N shift, % of section")
    for f in fams:
        rows = [c for c in cases if c["src"] == f]
        b = [c["H_sens"]["bc_shift"] * 100 for c in rows]
        n = [c["H_sens"]["cfn_shift"] * 100 for c in rows]
        pk = [c["H_sens"]["bc_per_kN"] * 100 for c in rows]
        log(f"  {f:>11}: BC {rng(b)}  CF-N {rng(n)}  BC per kN {rng(pk)}")

    log("\n6. station sensitivity, % of section (from identify.json 'stations')")
    for src, tab in idf["stations"].items():
        for lo, hi, lab in ((49, 101, "x_c 50-100"), (149, 301, "x_c 150-300"),
                            (199, 201, "x_c 200"), (349, 351, "x_c 350")):
            out = {}
            for k in ("cfn", "cfm", "fc", "bc"):
                e = [(s[k] - s["loss"]) * 100 for row in tab if lo <= row["x_c"] <= hi
                     for s in row["states"] if s[k] is not None]
                out[k] = rng(e)
            log(f"  {src:>10} {lab:>12}: " + "  ".join(f"{k} {v}" for k, v in out.items()))

    log("\n7. strip half-width at x_c = 200, BC and FC, % of section")
    for key, rows in idf["strips"].items():
        log(f"  {key:>22}: BC {rng([(r['bc'] - r['loss']) * 100 for r in rows])}  "
            f"FC {rng([(r['fc'] - r['loss']) * 100 for r in rows])}")

    log("\n8. noise (converged service, 5 % independent, 50 draws)")
    for r in idf["noise"]:
        b = np.array([v for v in r["bc"] if v is not None], float)
        n = np.array([v for v in r["cfn_signed"] if v is not None], float)
        log(f"  theta {r['loss']:.2f}: BC sd {b.std():.3f}, mean shift from noise-free "
            f"{(b.mean() - r['bc_noise_free']) * 100:+.2f} %, mean |disp| "
            f"{r['bc_mean_abs_disp'] * 100:.2f} %, admissible {b.size}/50;  CF-N sd "
            f"{n.std():.3f}, mean error {(n.mean() - r['loss']) * 100:+.2f} %")

    (HERE / "summary.log").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
