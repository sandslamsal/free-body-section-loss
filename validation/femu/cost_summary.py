"""Computing time of the model-updating and free-body identifications.

Collects the forward-path timings (one trial value, 0.125 mm steps to 7 mm)
saved by the grid and diagnostic runs, scales the element-loop solver timing
to the same 56 steps, and times one free-body identification
(scripts/figdata.recover_band, 71 trial values).

Reads validation/femu/diag01_solver.json,
validation/femu/diag04_determinism.json,
validation/femu/grid/{loose,tight}/theta_*.npz and oracle/fields_theta.npz.
Writes validation/femu/cost_summary.json.

Run:  python validation/femu/cost_summary.py
"""
from __future__ import annotations

import json
import time

import numpy as np

import femu_forward as FF
from femu_grid import THETA_GRID, TIGHT_GRID, fname
from measure import FD, element_strains
from problem import DeepBeam


def grid_stats(tol, grid):
    w, it, nc, res, bad = [], [], 0, [], []
    for th in grid:
        f = fname(tol, th)
        if not f.exists():
            continue
        z = np.load(f)
        w.append(float(z["wall_s"]))
        it.append(float(z["iters"].mean()))
        nc += int((~z["conv"]).sum())
        res.append(z["resid"])
        k = np.where(z["resid"] > 2000.0)[0]
        if k.size:
            bad.append((float(th), float(z["delta"][k[0]]),
                        float(z["resid"][k].max())))
    if not w:
        return None
    r = np.concatenate(res)
    p50, p90, p99 = np.percentile(r, [50, 90, 99])
    print(f"{tol} grid: Newton residual over all {r.size} steps: median "
          f"{p50:.1f} N, 90th percentile {p90:.1f} N, 99th {p99:.1f} N, "
          f"max {r.max():.0f} N; paths with a state above 2000 N: "
          + (", ".join(f"theta {t:+.2f} from {dl:.3f} mm (max {m:.0f} N)"
                       for t, dl, m in bad) if bad else "none"))
    return dict(n_paths=len(w), n_steps=int(r.size),
                resid_percentiles_N=[float(p50), float(p90), float(p99)],
                resid_max_N=float(r.max()), paths_above_2000N=bad,
                wall_per_path_s_mean=float(np.mean(w)),
                wall_per_path_s_range=[float(min(w)), float(max(w))],
                cpu_total_h=float(sum(w) / 3600),
                newton_iters_per_step_mean=float(np.mean(it)),
                unconverged_steps=nc)


def main():
    out = {}
    d1 = json.loads((FF.HERE / "diag01_solver.json").read_text())
    d4 = json.loads((FF.HERE / "diag04_determinism.json").read_text())
    for tol, grid in (("loose", THETA_GRID), ("tight", TIGHT_GRID)):
        s = grid_stats(tol, grid)
        out[f"grid_{tol}"] = s
        if s:
            print(f"{tol} grid: {s['n_paths']} paths to 7 mm, "
                  f"{s['wall_per_path_s_mean']:.0f} s per path on average "
                  f"({s['wall_per_path_s_range'][0]:.0f}-"
                  f"{s['wall_per_path_s_range'][1]:.0f} s, ten concurrent "
                  f"workers), {s['cpu_total_h']:.1f} CPU-hours in total; "
                  f"{s['newton_iters_per_step_mean']:.0f} Newton iterations "
                  f"per step; {s['unconverged_steps']} steps short of "
                  f"tolerance")
    c = d1["cost"]
    print(f"one 0.125 mm step, one process: vectorized {c['step_fast_s']:.2f} s, "
          f"paper's element loops {c['step_oracle_s']:.1f} s "
          f"({c['step_oracle_iters']} Newton iterations each)")
    rr = d1["rerun"]
    print(f"generator schedule to 3.5 mm (28 steps), vectorized, one process: "
          f"{rr['time_s']:.0f} s")
    for k in ("0.00_oracle", "0.40_oracle"):
        v = d4[k]
        print(f"generator unchanged (element loops) to 3.5 mm at theta "
              f"{k[:4]}, run beside the 10-worker grid: "
              f"{v['time_s'] / 60:.1f} min for 28 steps, "
              f"= {v['time_s'] / 28:.1f} s per step; a 56-step path at that "
              f"rate: {v['time_s'] * 2 / 60:.0f} min")
    g = out["grid_loose"]
    it = g["newton_iters_per_step_mean"]
    per_it_o = c["step_oracle_s"] / c["step_oracle_iters"]
    per_it_f = c["step_fast_s"] / c["step_fast_iters"]
    est_o = per_it_o * it * 56
    est_f = per_it_f * it * 56
    print(f"single-process estimate per 56-step path ({it:.0f} iterations per "
          f"step): paper's element loops {est_o / 60:.0f} min, vectorized "
          f"{est_f:.0f} s; the {g['n_paths']}-path grid: element loops "
          f"{est_o * g['n_paths'] / 3600:.0f} CPU-hours, vectorized "
          f"{est_f * g['n_paths'] / 3600:.1f} CPU-hours")
    out["estimate_single_process"] = dict(
        path_oracle_min=est_o / 60, path_vectorized_s=est_f,
        grid_oracle_cpu_h=est_o * g["n_paths"] / 3600,
        grid_vectorized_cpu_h=est_f * g["n_paths"] / 3600)
    out["diag01_cost"] = c
    out["oracle_path_3p5mm_s"] = {k: d4[k]["time_s"]
                                  for k in ("0.00_oracle", "0.40_oracle")}

    prob = DeepBeam()
    area = (prob.L / FD.NX) * (prob.H / FD.NY) / 2.0
    fd = np.load(FF.P4 / "oracle" / "fields_theta.npz")
    cx, cy, ex, ey, gxy = element_strains(fd["xy"], fd["u_0.20_3.5"],
                                          FD.NX, FD.NY)
    lam = float(fd["lam_0.20_3.5"][0])
    FD.recover_band(prob, cx, cy, ex, ey, gxy, area, lam, 370.0)
    t = time.time()
    for _ in range(20):
        FD.recover_band(prob, cx, cy, ex, ey, gxy, area, lam, 370.0)
    t_fb = (time.time() - t) / 20
    print(f"free-body identification (recover_band, 71 trial values): "
          f"{1000 * t_fb:.0f} ms per measurement, no forward solve")
    out["free_body_s"] = t_fb
    (FF.HERE / "cost_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
