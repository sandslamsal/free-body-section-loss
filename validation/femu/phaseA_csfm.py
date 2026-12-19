"""Re-convergence of the stored membrane fields to a 4 N residual.

Re-solves every stored state from its saved displacement at its own
prescribed deflection, verifies keys, shapes, dtypes, residual and load
factor, and replaces the file, keeping the previous one as
<name>_400N.npz. The support reactions of the asymmetric fields are
recomputed. The fields shipped in oracle/ are already re-converged.

Reads and rewrites oracle/fields_theta.npz, oracle/field_asym.npz,
oracle/field_asym_sound.npz, oracle/q4_fields_theta.npz,
oracle/field_60x30_020.npz and oracle/mesh_levels/field_*_020.npz.
Writes validation/femu/phaseA_csfm.json.

Run:  P4_STRESS_FLOOR=0 python validation/femu/phaseA_csfm.py
"""
from __future__ import annotations

import dataclasses
import json
import shutil
import time

import numpy as np

import reconv_core as RC
from oracle_rho_sweep import deepbeam_rho, RHO_NOM

TOL = 4.0
OR = RC.P4 / "oracle"
REPORT = []


def reconverge(label, mesh, kern, fixed, patch, u0, delta, xy_grid=None,
               nx=40, ny=20):
    """Newton re-solve of one state from u0 at prescribed deflection delta
    (mm); returns u, lambda, residual (N) and the convergence flag."""
    t = time.time()
    F0 = kern.internal(np.asarray(u0, float).ravel())
    pres = fixed.copy(); pres[patch] = True
    r0 = float(np.linalg.norm(F0[~pres]))
    lam0 = -float(F0[patch].sum()) / RC.P_REF
    u, lam, rn, cv, nit = RC.newton_generic(kern.internal, kern.tangent,
                                            fixed, patch, u0, delta, TOL)
    xy = mesh.xy if xy_grid is None else xy_grid
    mx, rms, scale = RC.strip_change(xy, u0, u, nx, ny)
    row = dict(state=label, lam_old=lam0, lam_new=lam, resid_old_N=r0,
               resid_new_N=rn, converged=bool(cv), iters=nit,
               strip_max_pct=mx, strip_rms_pct=rms, band_scale=scale,
               seconds=time.time() - t)
    REPORT.append(row)
    print(f"  {label:<34} lam {lam0:.5f} -> {lam:.5f} ({100 * (lam / lam0 - 1):+.2f} %)"
          f"  resid {r0:7.1f} -> {rn:5.2f} N  {'ok ' if cv else 'NOT CONVERGED'}"
          f" it {nit:4d}  strip max {mx:5.1f} % rms {rms:4.2f} %", flush=True)
    return u.reshape(np.shape(u0)), lam, rn, cv


def write_and_swap(name, old, new):
    """Writes <name>_4N.npz with the keys, shapes and dtypes of `old` plus
    tol_N, and returns its path."""
    src = OR / name
    tmp = src.with_name(src.stem + "_4N.npz")
    new = dict(new)
    new["tol_N"] = np.array(TOL)
    for k in old.files:
        assert k in new, (name, k)
        a, b = np.asarray(old[k]), np.asarray(new[k])
        assert a.shape == b.shape and a.dtype == b.dtype, (name, k, a.shape,
                                                          b.shape, a.dtype,
                                                          b.dtype)
    assert set(new) == set(old.files) | {"tol_N"}, name
    np.savez(tmp, **new)
    chk = np.load(tmp)
    assert set(chk.files) == set(new)
    return tmp


def verify_cst(tmp, states):
    """Asserts each saved displacement has residual below TOL and gives its
    saved load factor; returns the largest residual in N."""
    z = np.load(tmp)
    worst = 0.0
    for key_u, key_lam, prob, delta in states:
        mesh, kern, fixed, patch = RC.cst(prob)
        u = z[key_u].ravel()
        F = kern.internal(u)
        pres = fixed.copy(); pres[patch] = True
        r = float(np.linalg.norm(F[~pres]))
        lam = -float(F[patch].sum()) / RC.P_REF
        assert np.allclose(u[patch], -delta), key_u
        assert r < TOL, (key_u, r)
        assert abs(lam - float(np.ravel(z[key_lam])[0])) < 1e-12, key_u
        worst = max(worst, r)
    return worst


def swap(name, tmp):
    """Renames oracle/<name> to <name>_400N.npz and the new file to <name>."""
    src = OR / name
    bak = src.with_name(src.stem + "_400N.npz")
    assert not bak.exists(), bak
    shutil.move(src, bak)
    shutil.move(tmp, src)
    print(f"  swapped: {name} (old kept as {bak.name})", flush=True)


def fields_theta():
    name = "fields_theta.npz"
    d = np.load(OR / name)
    new = {k: d[k] for k in d.files}
    states = []
    print(f"\n{name}")
    for th in d["theta_true"]:
        prob = deepbeam_rho(RHO_NOM * (1.0 - float(th)))
        mesh, kern, fixed, patch = RC.cst(prob)
        for dl in d["deltas"]:
            key = f"{float(th):.2f}_{float(dl):.1f}"
            delta = float(d[f"delta_{key}"][0])
            u, lam, rn, cv = reconverge(f"theta {float(th):.2f} delta {dl:.1f}",
                                        mesh, kern, fixed, patch,
                                        d[f"u_{key}"], delta)
            assert cv, key
            new[f"u_{key}"] = u.astype(d[f"u_{key}"].dtype)
            new[f"lam_{key}"] = np.array([lam])
            new[f"resid_{key}"] = np.array([rn])
            states.append((f"u_{key}", f"lam_{key}", prob, delta))
    tmp = write_and_swap(name, d, new)
    w = verify_cst(tmp, states)
    print(f"  verified: {len(states)} states, largest residual {w:.2f} N")
    swap(name, tmp)


def asym():
    import two_parameter as TP
    for name in ("field_asym.npz", "field_asym_sound.npz"):
        d = np.load(OR / name)
        th1, th2 = (float(x) for x in d["theta_true"])
        prob = TP.deepbeam_two(th1, th2)
        mesh, kern, fixed, patch = RC.cst(prob)
        print(f"\n{name}  (theta1, theta2) = ({th1:.2f}, {th2:.2f})")
        delta = float(d["delta"][0])
        u, lam, rn, cv = reconverge(f"({th1:.2f}, {th2:.2f}) delta {delta:.1f}",
                                    mesh, kern, fixed, patch, d["u"], delta)
        assert cv
        rl, rr = TP.support_reactions(u.ravel(), prob, mesh, lam, th1, th2)
        rl0, rr0 = float(d["R_left_kN"][0]), float(d["R_right_kN"][0])
        print(f"  R_left {rl0:.2f} -> {rl:.2f} kN, R_right {rr0:.2f} -> "
              f"{rr:.2f} kN; (R_left + R_right) / (lam P) = "
              f"{(rl + rr) * 1e3 / (lam * RC.P_REF):.5f}")
        REPORT[-1].update(R_left_old=rl0, R_left_new=rl, R_right_old=rr0,
                          R_right_new=rr)
        new = {k: d[k] for k in d.files}
        new.update(u=u.astype(d["u"].dtype), lam=np.array([lam]),
                   resid=np.array([rn]), R_left_kN=np.array([rl]),
                   R_right_kN=np.array([rr]))
        tmp = write_and_swap(name, d, new)
        w = verify_cst(tmp, [("u", "lam", prob, delta)])
        print(f"  verified: residual {w:.2f} N")
        swap(name, tmp)


def q4():
    name = "q4_fields_theta.npz"
    d = np.load(OR / name)
    new = {k: d[k] for k in d.files}
    print(f"\n{name}")
    ver = []
    for th in d["theta_true"]:
        mesh, kern, fixed, patch = RC.q4(RHO_NOM * (1.0 - float(th)))
        for dl in d["deltas"]:
            key = f"{float(th):.2f}_{float(dl):.1f}"
            u, lam, rn, cv = reconverge(f"Q4 theta {float(th):.2f} delta {dl:.1f}",
                                        mesh, kern, fixed, patch,
                                        d[f"u_{key}"], float(dl))
            assert cv, key
            new[f"u_{key}"] = u.astype(d[f"u_{key}"].dtype)
            new[f"lam_{key}"] = np.array([lam])
            new[f"resid_{key}"] = np.array([rn])
            ver.append((key, float(th), float(dl)))
    tmp = write_and_swap(name, d, new)
    z = np.load(tmp)
    worst = 0.0
    for key, th, dl in ver:
        mesh, kern, fixed, patch = RC.q4(RHO_NOM * (1.0 - th))
        u = z[f"u_{key}"]
        F = kern.internal(u)
        pres = fixed.copy(); pres[patch] = True
        r = float(np.linalg.norm(F[~pres]))
        assert r < TOL and np.allclose(u[patch], -dl)
        assert abs(-F[patch].sum() / RC.P_REF - float(z[f"lam_{key}"][0])) < 1e-12
        worst = max(worst, r)
    print(f"  verified: {len(ver)} states, largest residual {worst:.2f} N")
    swap(name, tmp)


def refinement():
    items = [("field_60x30_020.npz", 60, 30)] + [
        (f"mesh_levels/field_{nx}x{ny}_020.npz", nx, ny)
        for nx, ny in ((20, 10), (30, 15), (50, 25))]
    for name, nx, ny in items:
        d = np.load(OR / name)
        prob = dataclasses.replace(deepbeam_rho(RHO_NOM * (1.0 - 0.20)),
                                   nx=nx, ny=ny)
        mesh, kern, fixed, patch = RC.cst(prob)
        assert np.allclose(mesh.xy, d["xy"])
        print(f"\n{name}")
        u, lam, rn, cv = reconverge(f"{nx}x{ny} theta 0.20 delta 3.5", mesh,
                                    kern, fixed, patch, d["u"], 3.5,
                                    nx=nx, ny=ny)
        assert cv
        new = {k: d[k] for k in d.files}
        new["u"] = u.astype(d["u"].dtype)
        new["lam"] = np.array(lam)
        if "resid" in d.files:
            new["resid"] = np.array(rn)
        tmp = write_and_swap(name, d, new)
        z = np.load(tmp)
        F = kern.internal(z["u"].ravel())
        pres = fixed.copy(); pres[patch] = True
        r = float(np.linalg.norm(F[~pres]))
        assert r < TOL and abs(-F[patch].sum() / RC.P_REF - float(z["lam"])) < 1e-12
        print(f"  verified: residual {r:.2f} N")
        swap(name, tmp)


def main():
    t0 = time.time()
    fields_theta()
    asym()
    q4()
    refinement()
    print(f"\nPhase A (CSFM fields): {len(REPORT)} states, "
          f"{(time.time() - t0) / 60:.1f} min")
    (RC.HERE / "phaseA_csfm.json").write_text(json.dumps(
        dict(tol_N=TOL, states=REPORT, minutes=(time.time() - t0) / 60),
        indent=1))


if __name__ == "__main__":
    main()
