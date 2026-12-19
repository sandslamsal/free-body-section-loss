"""FEMU forward paths with point or compression-only bearings.

The data fields have bilateral 200 mm bearing plates; here the forward model
has point supports at the plate centers (point) or compression-only plates
found by an active set (uni). Each trial path is solved at 0.25 mm stations
to 7 mm, first to a 400 N and then to a 4 N residual, and stores the left
reaction centroid.

Writes validation/femu/grid/<point|uni>4N/theta_<t>.npz.

Run:  python validation/femu/phaseC_forward.py <point|uni> <lo> <hi> <step> [workers]
      python validation/femu/phaseC_forward.py <point|uni> --list=<file> [workers]
"""
from __future__ import annotations

import sys
import time
from multiprocessing import Pool

import numpy as np

import reconv_core as RC
from femu_grid import fname
from oracle_rho_sweep import deepbeam_rho, RHO_NOM

TOL_LOOSE, TOL = 400.0, 4.0
DELTA_MAX, STEPS_PER_MM = 7.0, 4
REL_KN = -1.0


def plates(mesh):
    """Bottom nodes under each plate and the node at each plate center."""
    xs = mesh.xy[:, 0]
    bot = mesh.xy[:, 1] < 1e-6
    left = np.where(bot & (np.abs(xs - 250.0) <= 100.0 + 1e-6))[0]
    right = np.where(bot & (np.abs(xs - 1750.0) <= 100.0 + 1e-6))[0]
    cl = left[np.argmin(np.abs(xs[left] - 250.0))]
    cr = right[np.argmin(np.abs(xs[right] - 1750.0))]
    return left, right, cl, cr


def point_fixed(mesh):
    left, right, cl, cr = plates(mesh)
    fx = np.asarray(mesh.fixed, bool).copy()
    for n in np.r_[left, right]:
        fx[2 * n] = fx[2 * n + 1] = False
    fx[2 * cl] = fx[2 * cl + 1] = True
    fx[2 * cr + 1] = True
    return fx


def solve_uni(kern, base_fixed, patch, u0, delta, tol, released, plate_nodes,
              max_sweeps=30):
    """Active-set solve at one deflection; returns the state, the released
    nodes and the restraint mask."""
    rel = set(released)
    for sweep in range(max_sweeps):
        fx = base_fixed.copy()
        for n in rel:
            fx[2 * n + 1] = False
        u, lam, rn, cv, nit = RC.newton_generic(kern.internal, kern.tangent,
                                                fx, patch, u0, delta, tol)
        F = kern.internal(u)
        act = [n for n in plate_nodes if n not in rel]
        tensile = {n for n in act if F[2 * n + 1] < REL_KN * 1e3}
        pen = {n for n in rel if u[2 * n + 1] < -1e-6}
        if not tensile and not pen:
            return u, lam, rn, cv, nit, rel, fx, sweep + 1
        rel = (rel | tensile) - pen
        u0 = u
    return u, lam, rn, cv, nit, rel, fx, max_sweeps


def x_reaction(kern, u, fx, left):
    F = kern.internal(u)
    ry = np.array([F[2 * n + 1] if fx[2 * n + 1] else 0.0 for n in left])
    xs = kern.mesh_xy[left, 0]
    return float((xs * ry).sum() / ry.sum()), ry


def job(args):
    model, th = args
    f = fname(f"{model}4N", th)
    if f.exists():
        return th, None, None
    t = time.time()
    mesh, kern, fixed0, patch = RC.cst(deepbeam_rho(RHO_NOM * (1.0 - th)))
    kern.mesh_xy = mesh.xy
    left, right, cl, cr = plates(mesh)
    stations = np.linspace(0.0, DELTA_MAX,
                           int(DELTA_MAX * STEPS_PER_MM) + 1)[1:]
    u_l = np.zeros(mesh.ndof)
    rel = set()
    U, L, R, C, I, XR, NREL = [], [], [], [], [], [], []
    for dl in stations:
        if model == "point":
            fx = point_fixed(mesh)
            u_l, *_ = RC.newton_generic(kern.internal, kern.tangent, fx,
                                        patch, u_l, dl, TOL_LOOSE,
                                        max_iter=120)
            u, lam, rn, cv, nit = RC.newton_generic(kern.internal,
                                                    kern.tangent, fx, patch,
                                                    u_l, dl, TOL)
        else:
            u_l, _, _, _, _, rel, fx, _ = solve_uni(
                kern, fixed0, patch, u_l, dl, TOL_LOOSE, rel,
                np.r_[left, right])
            u, lam, rn, cv, nit, rel, fx, _ = solve_uni(
                kern, fixed0, patch, u_l, dl, TOL, rel, np.r_[left, right])
        xr, _ = x_reaction(kern, u, fx, left)
        U.append(u); L.append(lam); R.append(rn); C.append(cv); I.append(nit)
        XR.append(xr); NREL.append(len(rel))
    dt = time.time() - t
    np.savez_compressed(f, theta=th, delta=stations, lam=np.array(L),
                        resid=np.array(R), conv=np.array(C),
                        iters=np.array(I), u=np.array(U), wall_s=dt,
                        x_react=np.array(XR), n_released=np.array(NREL))
    return th, dt, int((~np.array(C)).sum())


def main():
    model = sys.argv[1]
    if sys.argv[2].startswith("--list="):
        thetas = np.round(np.loadtxt(sys.argv[2].split("=", 1)[1],
                                     ndmin=1), 3)
        lo, hi, step = float(thetas.min()), float(thetas.max()), 0.0
        workers = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    else:
        lo, hi, step = (float(v) for v in sys.argv[2:5])
        workers = int(sys.argv[5]) if len(sys.argv) > 5 else 10
        thetas = np.round(np.arange(lo, hi + 1e-9, step), 3)
    (RC.HERE / "grid" / f"{model}4N").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n = 0
    with Pool(workers) as pool:
        for th, dt, nbad in pool.imap_unordered(job, [(model, t)
                                                      for t in thetas]):
            n += 1
            if dt is not None:
                print(f"  {model} theta {th:+.3f}: {dt:5.0f} s, {nbad} of {int(DELTA_MAX * STEPS_PER_MM)} "
                      f"stations short of 4 N   [{n}/{len(thetas)}, "
                      f"{(time.time() - t0) / 60:.1f} min]", flush=True)
    print(f"{model}: {len(thetas)} paths ({lo:+.3f}..{hi:+.3f} step {step}), "
          f"wall {(time.time() - t0) / 60:.1f} min on {workers} workers")


if __name__ == "__main__":
    main()
