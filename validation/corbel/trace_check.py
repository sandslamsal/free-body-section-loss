"""Checks of the corbel solver copy and of the regenerated fields.

Compares the regenerated load-deflection trace of each level step by step
with the stored trace, and re-assembles every identified field (service
state and deflections of 1.0, 2.0 and 5.0 mm) for the free-DOF residual, the
load factor from the pad reactions and the tie strain against yield.
Compression-only pad fields are checked the same way when present.

Reads validation/corbel/stored/corbel_level_*.npz and
validation/corbel/fields/{fields,unilateral}_level_*.npz.
Writes validation/corbel/trace_check.log and
validation/corbel/trace_check.json.

Run:  python validation/corbel/trace_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import corbel_common as C

DELTAS = [1.0, 2.0, 5.0]


def check(md, u, lam):
    eps = md.strains(u)
    F = C.internal_forces(md, eps, md.loss)
    rn = float(np.linalg.norm(F[md.free]))
    V = -float(F[md.patch_y].sum())
    exb = eps[md.band, 0]
    cut = md.band & C.strip_sel(md)
    return {"lam": lam, "lam_pad": V / md.prob.P_ref, "resid_N": rn,
            "resid_rel_V": rn / V, "tie_eps_max": float(exb.max()),
            "tie_eps_cut": float(eps[cut, 0].mean()),
            "frac_band_yielded": float((exb > md.mat.eps_y).mean())}


def main() -> None:
    lines, out = [], {"levels": []}

    def log(s):
        print(s, flush=True)
        lines.append(s)

    for i, loss in enumerate(C.LEVELS):
        z = np.load(HERE / "stored" / f"corbel_level_{i}.npz")
        f = np.load(HERE / "fields" / f"fields_level_{i}.npz")
        md = C.Model(loss)
        both = z["trace_ok"] & f["converged"]
        dl = np.abs(z["trace_lam"] - f["lam"])
        rec = {"level": i, "loss": loss,
               "max_abs_dlam_converged": float(dl[both].max()),
               "max_abs_dlam_all": float(dl.max()),
               "same_converged_flags": bool((z["trace_ok"] == f["converged"]).all()),
               "n_converged": int(f["converged"].sum()),
               "lam_peak": float(f["lam"][f["converged"]].max()),
               "d_peak": float(f["delta"][f["converged"]][np.argmax(f["lam"][f["converged"]])]),
               "seconds": f["seconds"].tolist()}
        log(f"level {i} (loss {loss:.2f}): retrace vs stored trace, max |dlam| "
            f"{rec['max_abs_dlam_converged']:.2e} over steps converged in both "
            f"({int(both.sum())}), {rec['max_abs_dlam_all']:.2e} over all; "
            f"converged flags identical: {rec['same_converged_flags']}; peak lam "
            f"{rec['lam_peak']:.4f} at {rec['d_peak']:.3f} mm; "
            f"{f['seconds'][0]:.0f} + {f['seconds'][1]:.0f} s")
        nc = np.where(~f["converged"])[0]
        log(f"  unconverged steps at delta = "
            f"{', '.join(f'{f['delta'][k]:.3f}' for k in nc) or 'none'}")
        rows = [("service re-solve", f["svc_u"], float(f["svc_lam"][0]),
                 float(f["svc_delta"][0]), bool(f["svc_converged"][0]))]
        for D in DELTAS:
            k = int(np.argmin(np.abs(f["delta"] - D)))
            rows.append((f"step {D:.1f} mm", f["u"][k], float(f["lam"][k]),
                         float(f["delta"][k]), bool(f["converged"][k])))
        up = HERE / "fields" / f"unilateral_level_{i}.npz"
        if up.exists():
            g = np.load(up)
            rows.append(("unilateral pad", g["u"], float(g["lam"][0]),
                         float(g["delta"][0]), bool(g["converged"][0])))
        rec["fields"] = []
        for name, u, lam, dlt, conv in rows:
            if name == "unilateral pad":
                act = [int(a) for a in g["active"]]
                md_u = C.Model(loss)
                md_u.patch_nodes = np.array(act)
                md_u.patch_y = 2 * md_u.patch_nodes + 1
                pres = md_u.fixed.copy()
                pres[md_u.patch_y] = True
                md_u.free = ~pres
                c = check(md_u, u, lam)
            else:
                c = check(md, u, lam)
            c.update(name=name, delta=dlt, converged=conv)
            rec["fields"].append(c)
            log(f"  {name:>17}: delta {dlt:6.3f} mm, lam {lam:.5f} (pad "
                f"{c['lam_pad']:.5f}), converged {conv}, residual "
                f"{c['resid_N']:7.1f} N = {c['resid_rel_V'] * 100:.3f} % of V; tie "
                f"eps max {c['tie_eps_max'] * 1e6:6.0f} ue, at cut "
                f"{c['tie_eps_cut'] * 1e6:6.0f} ue, band yielded "
                f"{c['frac_band_yielded'] * 100:5.1f} %")
        out["levels"].append(rec)
    (HERE / "trace_check.log").write_text("\n".join(lines) + "\n")
    (HERE / "trace_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
