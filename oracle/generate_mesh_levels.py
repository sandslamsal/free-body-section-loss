"""Reference field at theta = 0.20, delta = 3.5 mm on one refinement level.

Each level is written to its own file and skipped if already present; a
60x30 solve takes about an hour. The stored levels were afterwards
re-converged to a 4 N residual by validation/femu/phaseA_csfm.py, which
keeps the output of this script as *_400N.npz.

Writes oracle/mesh_levels/field_<NX>x<NY>_020.npz.

Run:  python oracle/generate_mesh_levels.py NX NY
"""
from __future__ import annotations

import dataclasses
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from arclength_oracle import build_mesh
from arclength_oracle_crisfield import newton_displacement_control
from oracle_rho_sweep import deepbeam_rho, RHO_NOM

THETA, DELTA = 0.20, 3.5
OUTDIR = HERE / "mesh_levels"


def solve(nx: int, ny: int):
    out = OUTDIR / f"field_{nx}x{ny}_020.npz"
    if out.exists():
        print(f"{nx}x{ny} already cached", flush=True)
        return
    p = dataclasses.replace(deepbeam_rho(RHO_NOM * (1.0 - THETA)), nx=nx, ny=ny)
    mesh = build_mesh(p)
    print(f"solving {nx}x{ny} ...", flush=True)
    t0 = time.time()
    hist = newton_displacement_control(p, mesh, delta_max=DELTA,
                                       n_steps=max(6, int(DELTA * 8)),
                                       verbose=False)
    secs = time.time() - t0
    last = hist[-1]
    OUTDIR.mkdir(exist_ok=True)
    np.savez_compressed(out, xy=mesh.xy, u=np.asarray(last.u).reshape(-1, 2),
                        lam=float(last.lam), seconds=secs,
                        resid=float(last.resid))
    print(f"{nx}x{ny}: {secs:.0f} s, lam = {float(last.lam):.4f}, "
          f"resid = {float(last.resid):.2e}", flush=True)


if __name__ == "__main__":
    solve(int(sys.argv[1]), int(sys.argv[2]))
