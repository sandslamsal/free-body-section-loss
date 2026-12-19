"""Corbel field at the service load from a displacement-controlled path.

The top tie band ratio is 0.012 (1 - theta), with theta = 0, 0.10, 0.20 or 0.30
for level 0 to 3. The path is traced by Newton iteration to 10 mm in 80 steps,
and the field at the service load factor lam_service, by default capacity /
exp(3.8 sqrt(0.15^2 + 0.20^2)) = capacity / 2.586, is interpolated on the
rising branch.

Writes validation/corbel/solver/corbel_level_<i>.npz.

Run:  python validation/corbel/solver/corbel_newton.py [level] [lam_service]
"""
from __future__ import annotations

import dataclasses
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arclength_oracle import build_mesh
from arclength_oracle_crisfield import newton_displacement_control
from corbel import corbel

LEVELS = [0.0, 0.10, 0.20, 0.30]
RHO_NOM = 0.012
TIE_BAND = 80.0
DELTA_MAX, N_STEPS = 10.0, 80
SERVICE_DIVISOR = 2.586
LAM_SERVICE = float(sys.argv[2]) if len(sys.argv) > 2 else None


def corbel_rho(rho_tie: float):
    """Corbel with rho_tie in the top 80 mm tie band, 0.001 elsewhere."""
    base = corbel()
    H, band, rho_min = base.H, TIE_BAND, 0.0010

    def rho_x(x: float, y: float) -> float:
        return rho_tie if (y > H - band) else rho_min

    return dataclasses.replace(base, rho_x=rho_x)


def tie_strain(u, prob, mesh):
    """Centroid x (mm) and axial strain of the top tie band, sorted by x."""
    xs, ex = [], []
    for k, (nodes, rx, ry) in enumerate(mesh.tris):
        c = mesh.xy[nodes].mean(axis=0)
        if c[1] < prob.H - TIE_BAND:
            continue
        dofs = np.array([2 * nodes[0], 2 * nodes[0] + 1,
                         2 * nodes[1], 2 * nodes[1] + 1,
                         2 * nodes[2], 2 * nodes[2] + 1])
        eps = mesh.B[k] @ u[dofs]
        xs.append(float(c[0])); ex.append(float(eps[0]))
    o = np.argsort(xs)
    return np.array(xs)[o], np.array(ex)[o]


def main() -> None:
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    loss = LEVELS[idx]
    prob = corbel_rho(RHO_NOM * (1.0 - loss))
    mesh = build_mesh(prob)
    print(f"corbel {prob.nx}x{prob.ny}, section loss {loss * 100:.0f} %, "
          f"{DELTA_MAX} mm in {N_STEPS} steps", flush=True)

    t0 = time.time()
    pts = newton_displacement_control(prob, mesh, delta_max=DELTA_MAX,
                                      n_steps=N_STEPS, verbose=False)
    d = np.array([p.delta for p in pts])
    l = np.array([p.lam for p in pts])
    ok = np.array([p.converged for p in pts])
    fields = np.array([p.u for p in pts])
    i = int(np.argmax(np.where(ok, l, -np.inf)))
    print(f"capacity {l[i]:.4f} at {d[i]:.2f} mm "
          f"({int(ok.sum())}/{len(ok)} converged, {time.time() - t0:.0f} s)")

    lam_s = LAM_SERVICE if LAM_SERVICE else l[i] / SERVICE_DIVISOR
    up_l, up_d, up_f = l[:i + 1], d[:i + 1], fields[:i + 1]
    j = max(int(np.searchsorted(up_l, lam_s)), 1)
    w = (lam_s - up_l[j - 1]) / (up_l[j] - up_l[j - 1])
    u = (1.0 - w) * up_f[j - 1] + w * up_f[j]
    d_s = (1.0 - w) * up_d[j - 1] + w * up_d[j]
    xs, ex = tie_strain(u, prob, mesh)
    print(f"service load factor {lam_s:.4f}, reached at {d_s:.3f} mm")
    print(f"tie strain along the band: max {ex.max() * 1e6:.0f} ue at "
          f"x = {xs[int(np.argmax(ex))]:.0f} mm, min {ex.min() * 1e6:.0f} ue "
          f"at x = {xs[int(np.argmin(ex))]:.0f} mm")

    here = Path(__file__).resolve().parent
    np.savez_compressed(
        here / f"corbel_level_{idx}.npz",
        xy=np.asarray(mesh.xy, dtype=float).reshape(-1, 2),
        u=u.reshape(-1, 2), delta=np.array([d_s]), loss=np.array([loss]),
        lam_service=np.array([lam_s]), lam_peak=np.array([l[i]]),
        d_peak=np.array([d[i]]), trace_delta=d, trace_lam=l, trace_ok=ok,
        tie_x=xs, tie_ex=ex)
    print(f"-> corbel_level_{idx}.npz")


if __name__ == "__main__":
    main()
