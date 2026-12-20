"""Two cuts and one cut after a baseline reading at a known state.

Five percent strain noise, independent and correlated, is drawn separately on
the baseline at theta = 0 and on the later reading. The two-cut root is
calibrated in theta, and the single cut by the missing concrete tension read
on the baseline, with the arm known, kept from the baseline or misplaced.

Reads oracle/fields_theta.npz.
Writes figures/two_cut_baseline.json.

Run:  python scripts/two_cut_baseline.py   (about 20 minutes)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "oracle"))

import arm_free as AF
from noise_study import correlated
from problem import DeepBeam
from recover_utils import bracket_root, element_strains, state_arm, out_path

OUT = out_path(HERE.parent / "figures" / "two_cut_baseline.json")

DELTA = AF.DELTA
THETAS = (0.0, 0.10, 0.20, 0.30, 0.40)
X_CUT = AF.X_PAPER
SPACINGS = (250.0, 300.0, 450.0)
ARM_ERRORS = (-100.0, -50.0, -20.0, 20.0, 50.0, 100.0)
N_REAL = 200
SEED = 23
GRID = AF.GRID
I0 = int(np.argmin(np.abs(GRID)))


def curves(prob, area, cx, cy, ex, ey, gxy):
    """T, z and C on the trial grid at every station (kN, mm, kN m)."""
    T = np.empty((len(AF.STATIONS), len(GRID)))
    z, C = np.empty_like(T), np.empty_like(T)
    for si, s in enumerate(AF.STATIONS):
        for gi, g in enumerate(GRID):
            T[si, gi], z[si, gi], C[si, gi] = AF.band_couple_at(
                prob, cx, cy, ex, ey, gxy, area, s, g)
    return T, z, C


def m_req(R, arm):
    return R * (X_CUT - arm) / 1e6


def tc_from(T, z, C, R, arm):
    """Missing tension read where theta = 0 is known (kN)."""
    si = AF.STATIONS.index(X_CUT)
    return (m_req(R, arm) - C[si, I0]) * 1e3 / z[si, I0]


def single_root(T, z, R, arm, tc=0.0):
    si = AF.STATIONS.index(X_CUT)
    return bracket_root((T[si] + tc) * z[si] / 1e3 - m_req(R, arm), GRID)


def two_root(C, R, a, b):
    ia, ib = AF.STATIONS.index(a), AF.STATIONS.index(b)
    return AF.root_two(C[ia], C[ib], R, a, b)


def summary(v, theta):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    lo, hi = AF.THETA_ADMISSIBLE
    if ok.sum() < 2:
        return {"n": int(ok.sum())}
    e = v[ok] - theta
    return {"n": int(ok.sum()), "mean_error": float(e.mean()),
            "sd": float(v[ok].std()), "rms_error": float(np.sqrt((e ** 2).mean())),
            "outside": float(np.mean(~((v >= lo) & (v <= hi))))}


def main() -> None:
    t0 = time.time()
    d = np.load(AF.FIELDS)
    prob = DeepBeam()
    area = (prob.L / AF.NX) * (prob.H / AF.NY) / 2.0
    st = {}
    for th in THETAS:
        key = f"{th:.2f}_{DELTA}"
        cx, cy, ex, ey, gxy = element_strains(d["xy"], d[f"u_{key}"], AF.NX, AF.NY)
        lam = float(d[f"lam_{key}"][0])
        st[th] = {"strain": (cx, cy, ex, ey, gxy), "R": lam * prob.P / 2.0,
                  "cent": state_arm(d, key),
                  "scale": float(np.abs(ex[cy < AF.BAND]).mean())}
        st[th]["clean"] = curves(prob, area, cx, cy, ex, ey, gxy)
    pairs = {sp: AF.pairs_at(sp) for sp in SPACINGS}
    b0 = st[0.0]

    clean = {"two_raw": {}, "two_cal": {}, "single_cal_own": {}}
    for sp, prs in pairs.items():
        raw = {th: np.mean([two_root(st[th]["clean"][2], st[th]["R"], a, b)
                            for a, b in prs]) for th in THETAS}
        clean["two_raw"][f"{sp:.0f}"] = {f"{th:.2f}": raw[th] for th in THETAS}
        clean["two_cal"][f"{sp:.0f}"] = {f"{th:.2f}": raw[th] - raw[0.0] for th in THETAS}
    tc0 = tc_from(*b0["clean"], b0["R"], b0["cent"])
    clean["single_cal_own"] = {f"{th:.2f}": single_root(st[th]["clean"][0], st[th]["clean"][1],
                                                        st[th]["R"], st[th]["cent"], tc0)
                               for th in THETAS}
    clean["single_raw_own"] = {f"{th:.2f}": single_root(st[th]["clean"][0], st[th]["clean"][1],
                                                        st[th]["R"], st[th]["cent"])
                               for th in THETAS}

    cases = (["single_raw_own", "single_cal_own", "single_cal_fixed"]
             + [f"single_cal_fixed{e:+.0f}" for e in ARM_ERRORS]
             + [f"two_raw_{sp:.0f}" for sp in SPACINGS]
             + [f"two_cal_{sp:.0f}" for sp in SPACINGS])
    result = {}
    for model in AF.MODELS:
        rng = np.random.default_rng(SEED)
        vals = {c: {th: [] for th in THETAS} for c in cases}

        def draw(th):
            cx, cy, ex, ey, gxy = st[th]["strain"]
            sd = AF.NOISE * st[th]["scale"]
            if model == "correlated":
                pert = [a + correlated(rng, cx, cy, sd) for a in (ex, ey, gxy)]
            else:
                pert = [a + rng.normal(0.0, sd, a.shape) for a in (ex, ey, gxy)]
            return curves(prob, area, cx, cy, *pert)

        for th in THETAS:
            s = st[th]
            for _ in range(N_REAL):
                Tb, zb, Cb = draw(0.0)
                T, z, C = draw(th)
                arm_b = b0["cent"]
                vals["single_raw_own"][th].append(single_root(T, z, s["R"], s["cent"]))
                tc = tc_from(Tb, zb, Cb, b0["R"], arm_b)
                vals["single_cal_own"][th].append(single_root(T, z, s["R"], s["cent"], tc))
                vals["single_cal_fixed"][th].append(single_root(T, z, s["R"], arm_b, tc))
                for e in ARM_ERRORS:
                    tce = tc_from(Tb, zb, Cb, b0["R"], arm_b + e)
                    vals[f"single_cal_fixed{e:+.0f}"][th].append(
                        single_root(T, z, s["R"], arm_b + e, tce))
                for sp, prs in pairs.items():
                    rr = [two_root(C, s["R"], a, b) for a, b in prs]
                    rb = [two_root(Cb, b0["R"], a, b) for a, b in prs]
                    vals[f"two_raw_{sp:.0f}"][th].append(rr)
                    vals[f"two_cal_{sp:.0f}"][th].append(
                        [x - y for x, y in zip(rr, rb)])
            print(f"  {model:>12} theta {th:.2f} done [{time.time() - t0:.0f} s]",
                  flush=True)

        out = {}
        for c in cases:
            out[c] = {}
            for th in THETAS:
                v = vals[c][th]
                if c.startswith("two_"):
                    per_pair = np.array(v, float).T
                    stats = [summary(p, th) for p in per_pair]
                    keys = ("mean_error", "sd", "rms_error", "outside")
                    out[c][f"{th:.2f}"] = {k: float(np.nanmean([s.get(k, np.nan) for s in stats]))
                                          for k in keys}
                    out[c][f"{th:.2f}"]["n_pairs"] = len(stats)
                else:
                    out[c][f"{th:.2f}"] = summary(v, th)
        result[model] = out

    payload = {
        "what": "two cuts and one cut after a baseline reading at theta = 0, "
                "5 % strain noise, independent draws on both readings",
        "delta_mm": float(DELTA), "n_real": N_REAL, "seed": SEED,
        "noise": AF.NOISE, "single_cut_mm": X_CUT,
        "spacings_mm": list(SPACINGS),
        "pairs": {f"{sp:.0f}": [list(p) for p in prs] for sp, prs in pairs.items()},
        "centroids_mm": {f"{th:.2f}": st[th]["cent"] for th in THETAS},
        "arm_errors_mm": list(ARM_ERRORS),
        "clean": clean, "noisy": result,
    }
    OUT.write_text(json.dumps(payload, indent=1))
    print(f"wrote {OUT}  [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
