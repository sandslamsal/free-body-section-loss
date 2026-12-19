"""Trial section losses at which the phase C bearing grids are refined.

Runs FEMU (C_strip_all and G_member_all at the measured load, with and
without noise) on the coarse grid and lists the 0.005-step values within
+-0.05 of every estimate that are not yet computed.

Reads oracle/fields_theta.npz, validation/femu/noise4N_draws.npz,
validation/femu/grid/<point4N|uni4N>/theta_*.npz.
Writes validation/femu/phaseC_refine_<point4N|uni4N>.txt.

Run:  python validation/femu/phaseC_refine.py <point4N|uni4N>
"""
import sys

import numpy as np

import dataset as DS
import femu_core as FC
from measure import strip_masks, strains_of

tol = sys.argv[1]
P = FC.paths_for(tol)
d = np.load(DS.oracle("fields_theta.npz", "4N"))
z = np.load(DS.draws("3.5", "4N"))
masks = strip_masks(d["xy"])
lo, hi = float(P.theta[0]), float(P.theta[-1])
hits = []
for ti, th in enumerate([0.0, 0.1, 0.2, 0.3, 0.4]):
    lam = float(d[f"lam_{th:.2f}_3.5"][0])
    c = P.at_load(lam)
    feas = P.theta[np.unique(c.idx)] if len(c.idx) else np.array([])
    m = np.array(strains_of(d["xy"], d[f"u_{th:.2f}_3.5"]))
    for v in ("C_strip_all", "G_member_all"):
        r = FC.argmin_refined(P.theta, c.misfit(m, FC.sel_mask(masks, v))[0],
                              lo, hi)
        hits.append(r)
        noisy = []
        for mi in range(3):
            for j in range(50):
                sel = FC.sel_mask(masks, v, keep=z["keep"][mi, ti, j])
                noisy.append(FC.argmin_refined(
                    P.theta, c.misfit(z["eps"][mi, ti, j], sel)[0], lo, hi))
        noisy = np.array(noisy)
        hits += list(noisy[np.isfinite(noisy)])
        print(f"imposed {th:.2f} lam {lam:.4f}: feasible trial values "
              f"{feas.min() if feas.size else np.nan:+.2f}..."
              f"{feas.max() if feas.size else np.nan:+.2f}; {v}: no noise "
              f"{r:+.3f}, noisy {np.nanmin(noisy):+.3f}..{np.nanmax(noisy):+.3f}"
              f" ({np.isfinite(noisy).sum()} of 150)")
hits = np.array([h for h in hits if np.isfinite(h)])
grid = np.unique(np.concatenate([np.round(np.arange(h - 0.05, h + 0.05 + 1e-9,
                                                    0.005) / 0.005) * 0.005
                                 for h in hits])) if hits.size else []
grid = [g for g in np.round(grid, 3) if -1.0 - 1e-9 <= g <= 0.70 + 1e-9]
print("refine:", " ".join(f"{g:.3f}" for g in grid))
done = set(np.round(P.theta, 3))
todo = [g for g in grid if round(g, 3) not in done]
np.savetxt(DS.HERE / f"phaseC_refine_{tol}.txt", np.array(todo), fmt="%.3f")
print(f"{len(todo)} new trial values -> phaseC_refine_{tol}.txt")
