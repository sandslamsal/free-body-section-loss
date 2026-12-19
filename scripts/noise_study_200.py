"""Noise study repeated with two hundred samples per state.

Share of samples with a solution, and mean and standard deviation of the
recovered section loss, for each error model of scripts/noise_study.py.

Reads oracle/fields_theta.npz.
Writes figures/noise_study_200.json.

Run:  python scripts/noise_study_200.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "oracle"))

import noise_study as NS
from recover_utils import out_path

OUT = out_path(HERE.parent / "figures" / "noise_study_200.json")


def main() -> None:
    NS.N_REAL = 200
    thetas, rec = NS.run_models()
    out = {"n_real": NS.N_REAL}
    for mi, model in enumerate(NS.MODELS):
        out[model] = {}
        for ti, th in enumerate(thetas):
            v = rec[mi, ti]
            f = v[np.isfinite(v)]
            out[model][f"{th:.2f}"] = {
                "share_with_solution": f.size / v.size,
                "mean": float(f.mean()) if f.size else None,
                "sd": float(f.std()) if f.size > 1 else None}
            print(f"{model:>12} theta {th:.2f}: solution in "
                  f"{100 * f.size / v.size:5.1f} % of samples", flush=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
