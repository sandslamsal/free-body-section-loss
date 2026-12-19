"""Re-convergence of the fixed smeared-crack fields to a tighter tolerance.

The crack state is not stored, so the generator path is replayed to rebuild
it and the final station is re-solved under the crack state committed before
it, with finer increments if that stalls. The law 'reg' is the regularized
compressive descent of oracle/fixed_crack_oracle.py; 'old' is the
unregularized descent with which fields_crossmodel.npz, _prepeak.npz and
_low.npz were generated.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import spsolve
from scipy.sparse import diags

HERE = Path(__file__).resolve().parent
P4 = HERE.parent.parent
sys.path.insert(0, str(P4 / "oracle"))
import fixed_crack_oracle as FX

_REG_COMP = FX.comp_hognestad


def _old_comp(e_mag, fcp, gc_h):
    """Unregularized compressive stress magnitude (MPa).

    Hognestad parabola, then linear to 0.85 fcp at strain 0.0035, down to
    RESID_C fcp.
    """
    e = np.maximum(e_mag, 0.0)
    r = e / FX.EPS_C0
    asc = fcp * (2.0 * r - r * r)
    desc = fcp * (1.0 - 0.15 * (e - FX.EPS_C0) / (0.0035 - FX.EPS_C0))
    return np.where(e <= FX.EPS_C0, asc, np.maximum(desc, FX.RESID_C * fcp))


def set_law(law):
    FX.comp_hognestad = _REG_COMP if law == "reg" else _old_comp


def newton_step(u, g, state, d, free, patch, tol, max_it, lm_tries,
                thickness=300.0):
    """One station of FX.solve.

    Returns (u, F, crack state, resid_N, iters, converged).
    """
    u = u.copy()
    u[g.fixed] = 0.0
    u[patch] = -float(d)
    mu = 1e-3
    F, K, st = FX.assemble(u, g, state, thickness)
    rn = float(np.linalg.norm(F[free]))
    converged = rn < tol
    nit = 0
    while not converged and nit < max_it:
        nit += 1
        Kff = K[free][:, free]
        scale = float(np.abs(Kff.diagonal()).mean()) or 1.0
        ok = False
        for _ in range(lm_tries):
            A = Kff + diags(mu * scale * np.ones(Kff.shape[0]))
            du = spsolve(A.tocsc(), -F[free])
            ut = u.copy()
            ut[free] += du
            F2, _, _ = FX.assemble(ut, g, state, thickness, tangent=False)
            r2 = float(np.linalg.norm(F2[free]))
            if np.isfinite(r2) and r2 < rn:
                ok = True
                mu = max(mu * 0.5, 1e-9)
                break
            mu *= 3.0
        if not ok:
            break
        u = ut
        F, K, st = FX.assemble(u, g, state, thickness)
        rn = float(np.linalg.norm(F[free]))
        converged = rn < tol
    return u, F, st, rn, nit, converged


def replay(rho_tie, delta, nx, ny, law, cache=None, P_ref=800.0e3):
    """Stage 1: the generator path at 400 N per station, cached in `cache`.

    Keeps the history, the final displacement, and the displacement and crack
    state before the final station and at the last converged station.
    """
    set_law(law)
    if cache is not None and Path(cache).exists():
        z = np.load(cache, allow_pickle=False)
        return {k: z[k] for k in z.files}
    t0 = time.time()
    g = FX.build_grid(rho_tie, nx=nx, ny=ny)
    patch = 2 * g.load_nodes + 1
    prescribed = g.fixed.copy()
    prescribed[patch] = True
    free = ~prescribed
    stations = FX.schedule(delta)
    ne = g.dofs.shape[0]
    state = {"cracked": np.zeros((ne, 4), bool), "theta": np.zeros((ne, 4))}
    u = np.zeros(g.ndof)
    hist = []
    k0, u_k0 = -1, np.zeros(g.ndof)
    s_k0 = {kk: v.copy() for kk, v in state.items()}
    for k, d in enumerate(stations):
        if k == len(stations) - 1:
            prev_state = {kk: v.copy() for kk, v in state.items()}
            prev_u = u.copy()
        u, F, st, rn, nit, cv = newton_step(u, g, state, d, free, patch,
                                            5e-4 * P_ref, 60, 20)
        state["cracked"], state["theta"] = st
        lam = -float(F[patch].sum()) / P_ref
        hist.append((float(d), lam, rn, nit, cv,
                     float(state["cracked"].mean())))
        if cv and k < len(stations) - 1:
            k0, u_k0 = k, u.copy()
            s_k0 = {kk: v.copy() for kk, v in state.items()}
    out = dict(hist=np.array(hist, float), u_final=u, u_prev=prev_u,
               cr_prev=prev_state["cracked"], th_prev=prev_state["theta"],
               cr_final=state["cracked"], th_final=state["theta"],
               k0=np.array(k0), u_k0=u_k0, cr_k0=s_k0["cracked"],
               th_k0=s_k0["theta"], stations=stations,
               seconds=np.array(time.time() - t0))
    if cache is not None:
        np.savez(cache, **out)
    return out


def reconverge_state(rho_tie, delta, nx, ny, law, tol_new, u_stored_full=None,
                     P_ref=800.0e3, max_it_new=3000, lm_tries_new=40,
                     cache=None, sub_div=(4, 16, 64)):
    """Stage 2: the final station re-solved to tol_new.

    Solved under the crack state committed before it; if that stalls, the last
    increment is re-traced at 1/4, 1/16 and 1/64 of the generator step, or from
    the last converged station at 1/4.
    """
    rp = replay(rho_tie, delta, nx, ny, law, cache, P_ref)
    set_law(law)
    t0 = time.time()
    g = FX.build_grid(rho_tie, nx=nx, ny=ny)
    patch = 2 * g.load_nodes + 1
    prescribed = g.fixed.copy()
    prescribed[patch] = True
    free = ~prescribed
    stations = rp["stations"]
    hist = [tuple(h) for h in rp["hist"]]
    replay_info = dict(lam=float(hist[-1][1]), resid=float(hist[-1][2]),
                       conv=bool(hist[-1][4]), seconds=float(rp["seconds"]))
    if u_stored_full is not None:
        replay_info["max_du_vs_stored"] = float(np.abs(
            rp["u_final"] - np.asarray(u_stored_full).ravel()).max())
    prev_state = {"cracked": rp["cr_prev"].astype(bool),
                  "theta": rp["th_prev"]}
    u2, F2, st2, rn2, nit2, cv2 = newton_step(rp["u_final"], g, prev_state,
                                              stations[-1], free, patch,
                                              tol_new, max_it_new,
                                              lm_tries_new)
    best = dict(u=u2, F=F2, st=st2, rn=rn2, nit=nit2, cv=cv2,
                eq_state=prev_state, route="final station re-converged",
                inter=[])
    attempts = [("final station", rn2)]
    k0 = int(rp["k0"])
    plans = []
    for div in sub_div:
        plans.append((f"last increment at 1/{div}", float(stations[-2]),
                      div, {"cracked": rp["cr_prev"].astype(bool),
                            "theta": rp["th_prev"]}, rp["u_prev"]))
    d_k0 = float(stations[k0]) if k0 >= 0 else 0.0
    if int(round((stations[-1] - d_k0) / (FX.STEP / 4))) <= 400:
        plans.append((f"from station {k0 + 1} at 1/4", d_k0, 4,
                      {"cracked": rp["cr_k0"].astype(bool),
                       "theta": rp["th_k0"]}, rp["u_k0"]))
    for label, d0, div, state0, u_start in (plans if not cv2 else ()):
        n_sub = max(1, int(round((stations[-1] - d0) / (FX.STEP / div))))
        sub = np.linspace(d0, stations[-1], n_sub + 1)[1:]
        stt = {kk: v.copy() for kk, v in state0.items()}
        uu = np.asarray(u_start).copy()
        inter = []
        for i, d in enumerate(sub):
            last = i == len(sub) - 1
            if last:
                eq = {kk: v.copy() for kk, v in stt.items()}
            uu, Fc, stc, rnc, nitc, cvc = newton_step(
                uu, g, stt, d, free, patch, tol_new,
                max_it_new if last else 300, lm_tries_new)
            if not last:
                stt["cracked"], stt["theta"] = stc
                inter.append(rnc)
        attempts.append((label, rnc))
        if rnc < best["rn"]:
            n_bad = int(sum(1 for r in inter if r >= tol_new))
            best = dict(u=uu, F=Fc, st=stc, rn=rnc, nit=nitc, cv=cvc,
                        eq_state=eq, inter=inter,
                        route=(f"{label} from {d0:.5f} mm, {len(sub)} "
                               f"stations, {n_bad} intermediate stations "
                               f"short of tolerance (worst "
                               f"{max(inter) if inter else 0:.0f} N)"))
        if cvc:
            break
    lam2 = -float(best["F"][patch].sum()) / P_ref
    st2 = best["st"]
    hist_new = list(hist[:-1]) + [(float(stations[-1]), lam2, best["rn"],
                                   best["nit"], best["cv"],
                                   float(st2[0].mean()))]
    Fc, _, _ = FX.assemble(best["u"], g, best["eq_state"], 300.0,
                           tangent=False)
    return dict(u=best["u"], g=g, state={"cracked": st2[0], "theta": st2[1]},
                hist=hist_new, replay=replay_info, lam=lam2, resid=best["rn"],
                resid_check=float(np.linalg.norm(Fc[free])),
                conv=bool(best["cv"]), iters=best["nit"],
                route=best["route"], attempts=attempts,
                seconds=time.time() - t0 + float(rp["seconds"]),
                intermediate_resid_N=[float(r) for r in best["inter"]],
                replay_unconverged=int(sum(1 for h in hist if not h[4])),
                last_converged_station=k0 + 1, n_stations=len(stations))
