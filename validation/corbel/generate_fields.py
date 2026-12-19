"""Converged corbel fields at every displacement step, per deterioration level.

Traces the corbel from 0 to 10 mm in 80 steps with the Newton
displacement-controlled solver in validation/corbel/solver/, keeps every
converged step, and adds one converged solve at the stored service
deflection.

Reads validation/corbel/stored/corbel_level_<i>.npz.
Writes validation/corbel/fields/fields_level_<i>.npz and
validation/corbel/fields/generate_level_<i>.log.

Run:  python validation/corbel/generate_fields.py <level index 0-3>
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "solver"))
from arclength_oracle import build_mesh
from arclength_oracle_crisfield import newton_displacement_control
from corbel_newton import corbel_rho, LEVELS, RHO_NOM, DELTA_MAX, N_STEPS

SERVICE_SUBSTEPS = 4


def main() -> None:
    idx = int(sys.argv[1])
    loss = LEVELS[idx]
    out_dir = HERE / "fields"
    out_dir.mkdir(exist_ok=True)
    stored = np.load(HERE / "stored" / f"corbel_level_{idx}.npz")
    d_s = float(stored["delta"][0])

    prob = corbel_rho(RHO_NOM * (1.0 - loss))
    mesh = build_mesh(prob)
    t0 = time.time()
    pts = newton_displacement_control(prob, mesh, delta_max=DELTA_MAX,
                                      n_steps=N_STEPS, verbose=False)
    t_trace = time.time() - t0

    t1 = time.time()
    svc = newton_displacement_control(prob, mesh, delta_max=d_s,
                                      n_steps=SERVICE_SUBSTEPS, verbose=False)
    t_svc = time.time() - t1
    s = svc[-1]

    np.savez_compressed(
        out_dir / f"fields_level_{idx}.npz",
        xy=np.asarray(mesh.xy, float),
        loss=np.array([loss]),
        delta=np.array([p.delta for p in pts]),
        lam=np.array([p.lam for p in pts]),
        converged=np.array([p.converged for p in pts]),
        resid=np.array([p.resid for p in pts]),
        iters=np.array([p.newton_iters for p in pts]),
        u=np.array([np.asarray(p.u).reshape(-1, 2) for p in pts]),
        svc_delta=np.array([s.delta]), svc_lam=np.array([s.lam]),
        svc_converged=np.array([s.converged]), svc_resid=np.array([s.resid]),
        svc_u=np.asarray(s.u).reshape(-1, 2),
        seconds=np.array([t_trace, t_svc]))

    ok = np.array([p.converged for p in pts])
    lam = np.array([p.lam for p in pts])
    i = int(np.argmax(np.where(ok, lam, -np.inf)))
    with open(out_dir / f"generate_level_{idx}.log", "w") as f:
        f.write(f"corbel level {idx}: section loss {loss:.2f}, rho_tie "
                f"{RHO_NOM * (1 - loss):.5f}, mesh {prob.nx}x{prob.ny} CST\n")
        f.write(f"trace 0-{DELTA_MAX} mm in {N_STEPS} steps: "
                f"{int(ok.sum())}/{ok.size} converged, peak lam {lam[i]:.4f} "
                f"at {pts[i].delta:.3f} mm, {t_trace:.0f} s\n")
        f.write(f"service re-solve at delta {d_s:.5f} mm: lam {s.lam:.5f} "
                f"(stored interpolated lam {float(stored['lam_service'][0]):.5f}), "
                f"converged {s.converged}, resid {s.resid:.2f} N, {t_svc:.0f} s\n")
        for p in pts:
            f.write(f"  delta {p.delta:7.3f}  lam {p.lam:+.5f}  newton "
                    f"{p.newton_iters:3d}  resid {p.resid:9.2f} N  "
                    f"{'ok' if p.converged else 'NOT CONVERGED'}\n")
    print(f"level {idx} done: {t_trace + t_svc:.0f} s")


if __name__ == "__main__":
    main()
