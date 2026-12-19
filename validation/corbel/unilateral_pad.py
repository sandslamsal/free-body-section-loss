"""Corbel fields re-solved with a compression-only loading pad, by active set.

Pad nodes in tension are released, released nodes that would penetrate the pad
are restored, and the solve is repeated until the contact set settles. The
deflection is rescaled until the load factor is within 1 % of the stored
service value.

Reads validation/corbel/stored/corbel_level_<i>.npz.
Writes validation/corbel/fields/unilateral_level_<i>.npz and
unilateral_level_<i>.log.

Run:  python validation/corbel/unilateral_pad.py <level 0-3>
"""
from __future__ import annotations

import dataclasses
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "solver"))
from arclength_oracle import build_mesh
from arclength_oracle_crisfield import (newton_displacement_control,
                                        assemble_internal)
from corbel_newton import corbel_rho, LEVELS, RHO_NOM

STEP = 0.125


def solve(prob, mesh, active, delta):
    m2 = dataclasses.replace(mesh, load_dofs=list(active))
    n = max(2, int(np.ceil(delta / STEP)))
    pts = newton_displacement_control(prob, m2, delta_max=delta, n_steps=n,
                                      verbose=False)
    p = pts[-1]
    F = assemble_internal(p.u, prob, m2)
    return p, F


def active_set(prob, mesh, delta, log):
    active = list(mesh.load_dofs)
    for it in range(12):
        p, F = solve(prob, mesh, active, delta)
        u = np.asarray(p.u)
        V_n = {n: -F[2 * n + 1] for n in active}
        released = [n for n in mesh.load_dofs if n not in active]
        pen = [n for n in released if u[2 * n + 1] > -delta + 1e-9]
        new = sorted([n for n in active if V_n[n] > 0.0] + pen)
        log(f"    pass {it}: contact x = "
            f"{[round(float(mesh.xy[n, 0]), 1) for n in active]}, lam "
            f"{p.lam:.5f}, conv {p.converged}, resid {p.resid:.1f} N, "
            f"uplift {sum(v for v in V_n.values() if v < 0) / 1e3:+.3f} kN, "
            f"penetrating released {len(pen)}")
        if set(new) == set(active):
            return active, p, F
        active = new
    raise RuntimeError("contact set did not settle")


def main() -> None:
    idx = int(sys.argv[1])
    loss = LEVELS[idx]
    stored = np.load(HERE / "stored" / f"corbel_level_{idx}.npz")
    lam_t = float(stored["lam_service"][0])
    prob = corbel_rho(RHO_NOM * (1.0 - loss))
    mesh = build_mesh(prob)
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    t0 = time.time()
    log(f"level {idx}, section loss {loss:.2f}, target lam {lam_t:.5f}")
    delta = float(stored["delta"][0])
    for rescale in range(3):
        log(f"  delta {delta:.5f} mm")
        active, p, F = active_set(prob, mesh, delta, log)
        if abs(p.lam / lam_t - 1.0) < 0.01:
            break
        delta *= lam_t / p.lam
    x = mesh.xy[active, 0]
    V_n = np.array([-F[2 * n + 1] for n in active])
    xV = float((x * V_n).sum() / V_n.sum())
    log(f"  settled: contact at x = {x.tolist()}, nodal loads "
        f"{(V_n / 1e3).round(3).tolist()} kN, x_V = {xV:.2f} mm, lam "
        f"{p.lam:.5f}, delta {p.delta:.5f}, converged {p.converged}, resid "
        f"{p.resid:.2f} N, {time.time() - t0:.0f} s")
    np.savez_compressed(HERE / "fields" / f"unilateral_level_{idx}.npz",
                        u=np.asarray(p.u).reshape(-1, 2), lam=np.array([p.lam]),
                        delta=np.array([p.delta]), resid=np.array([p.resid]),
                        converged=np.array([p.converged]),
                        active=np.array(active), x_V=np.array([xV]),
                        loss=np.array([loss]))
    (HERE / "fields" / f"unilateral_level_{idx}.log").write_text(
        "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
