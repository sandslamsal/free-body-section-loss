"""a90/95 detection thresholds from the probability-of-detection study.

For each noise model, the one-sided 95 % Clopper-Pearson lower bound on POD
is computed from k = round(POD * 200) detections in 200 trials. a90/95 is
the smallest tested section loss whose bound reaches 0.90; the value
interpolated between states is given beside it.

Reads figures/pod.json.
Writes figures/pod_a9095.json.

Run:  python scripts/a9095.py
"""

import json
import pathlib

from scipy.stats import beta

N_TRIALS = 200
HERE = pathlib.Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(HERE))
from recover_utils import out_path

POD_JSON = out_path(HERE.parent / "figures" / "pod.json")
OUT = out_path(HERE.parent / "figures" / "pod_a9095.json")


def lower_bound_95(k: int, n: int) -> float:
    """Exact one-sided lower 95 % bound on p from k of n successes."""
    if k == 0:
        return 0.0
    if k == n:
        return 0.05 ** (1.0 / n)
    return float(beta.ppf(0.05, k, n - k + 1))


def crossing(thetas_pct, values, target=0.90):
    """Loss (percent) where values reaches target, interpolated linearly.

    Returns (value, kind), kind in at_or_below_first, interpolated, never."""
    if values[0] >= target:
        return thetas_pct[0], "at_or_below_first"
    for (t0, v0), (t1, v1) in zip(zip(thetas_pct, values), zip(thetas_pct[1:], values[1:])):
        if v0 < target <= v1:
            return t0 + (t1 - t0) * (target - v0) / (v1 - v0), "interpolated"
    return None, "never"


def first_at(thetas_pct, values, target=0.90):
    """Smallest tested loss (percent) whose value reaches target, or None."""
    for t, v in zip(thetas_pct, values):
        if v >= target:
            return t
    return None


def main():
    data = json.loads(POD_JSON.read_text())
    models = [m for m in data if not m.startswith("_")]
    out = {}
    for model in models:
        pods = data[model]["pod"]
        thetas_pct = [float(t) * 100.0 for t in pods]
        pod_vals, lcb_vals, ks = [], [], []
        for t, p in pods.items():
            k = round(float(p) * N_TRIALS)
            ks.append(k)
            pod_vals.append(k / N_TRIALS)
            lcb_vals.append(lower_bound_95(k, N_TRIALS))

        print(f"\n=== {model} ===")
        for t, k, p, lo in zip(thetas_pct, ks, pod_vals, lcb_vals):
            print(f"  theta = {t:4.0f}% loss: k = {k:3d}/{N_TRIALS}, "
                  f"POD = {p:.3f}, 95% lower bound = {lo:.4f}")

        a90_t = first_at(thetas_pct, pod_vals)
        a9095_t = first_at(thetas_pct, lcb_vals)
        a90, kind90 = crossing(thetas_pct, pod_vals)
        a9095, kind95 = crossing(thetas_pct, lcb_vals)
        print(f"  a90    = {a90_t}% loss (smallest tested state; "
              f"interpolated {('%.1f' % a90) if a90 is not None else 'never'})")
        print(f"  a90/95 = {a9095_t}% loss (smallest tested state; "
              f"interpolated "
              f"{('%.1f' % a9095) if a9095 is not None else 'never'})")
        out[model] = {
            "a90_pct": a90_t,
            "a90_95_pct": a9095_t,
            "a90_pct_interpolated": a90,
            "a90_95_pct_interpolated": a9095,
            "kind_a90": kind90, "kind_a90_95": kind95,
            "theta_pct": thetas_pct,
            "pod": pod_vals,
            "lower_bound_95": lcb_vals,
            "n_trials": N_TRIALS,
        }
    out["_meta"] = {
        "convention": "a90/95 is the smallest TESTED loss whose one-sided "
                      "Clopper-Pearson lower 95 % bound on POD reaches 0.90 "
                      "(k = round(POD * n)); the interpolated value is given "
                      "beside it",
        "source": POD_JSON.name}
    OUT.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
