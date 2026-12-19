"""Cross-model reference fields from the fixed smeared-crack model.

Solves the deep beam with oracle/fixed_crack_oracle.py for section loss
theta = 0 to 0.40 at a load-patch deflection of 3.5 mm, on 80 by 40 and
40 by 20 grids, and samples the nodal displacements on the 41 by 21
measurement grid without interpolation. The stored file was generated with
the unregularized compressive descent (law 'old' in
validation/femu/fx_reconv.py) and re-converged to a 4 N residual by
validation/femu/phaseA_fx.py, which keeps the earlier file as
fields_crossmodel_400N.npz.

Reads oracle/fields_theta.npz.
Writes oracle/fields_crossmodel.npz.

Run:  python oracle/generate_crossmodel_fields.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixed_crack_oracle as FX

RHO_NOM = 0.012
THETA = [0.0, 0.10, 0.20, 0.30, 0.40]
DELTA = 3.5
MESHES = [(80, 40), (40, 20)]
REF_NX, REF_NY = 40, 20
OUT = HERE / "fields_crossmodel.npz"


def sample_indices(nx: int, ny: int) -> np.ndarray:
    """Generator node numbers on the 41 by 21 measurement grid.

    Nodes are numbered row by row from the origin; nx and ny must be integer
    multiples of 40 and 20.
    """
    rx, ry = nx // REF_NX, ny // REF_NY
    assert rx * REF_NX == nx and ry * REF_NY == ny, (nx, ny)
    return np.array([(j * ry) * (nx + 1) + i * rx
                     for j in range(REF_NY + 1) for i in range(REF_NX + 1)])


def main() -> None:
    ref = np.load(HERE / "fields_theta.npz")
    xy_ref = ref["xy"]
    out = {"xy": xy_ref, "theta_true": np.array(THETA),
           "deltas": np.array([DELTA]), "rho_nom": np.array([RHO_NOM])}
    t0 = time.time()
    for nx, ny in MESHES:
        idx = sample_indices(nx, ny)
        tag = f"{nx}x{ny}"
        for th in THETA:
            u, g, st, hist = FX.solve(RHO_NOM * (1.0 - th), DELTA,
                                      nx=nx, ny=ny, verbose=False)
            assert np.allclose(g.xy[idx], xy_ref), "measurement grid mismatch"
            d, lam, rn, nit, cv, fr = hist[-1]
            chk = FX.section_check(u, g, st)
            key = f"{tag}_{th:.2f}_{DELTA:.1f}"
            for kk, vv in chk.items():
                out[f"chk_{kk}_{key}"] = np.array([vv])
            out[f"curve_{key}"] = np.array([[h[0], h[1]] for h in hist])
            out[f"unconv_{key}"] = np.array([sum(1 for h in hist if not h[4]),
                                             len(hist)])
            out[f"u_{key}"] = u.reshape(-1, 2)[idx]
            out[f"lam_{key}"] = np.array([lam])
            out[f"resid_{key}"] = np.array([rn])
            out[f"conv_{key}"] = np.array([float(cv)])
            out[f"crack_{key}"] = np.array([fr])
            out[f"ufull_{key}"] = u.reshape(-1, 2)
            out[f"xyfull_{tag}"] = g.xy
            print(f"  {tag}  theta={th:.2f}  lam={lam:.4f}  resid={rn:.2e} N"
                  f" ({rn / (lam * 800.0e3):.2%})  cracked={fr:.1%}"
                  f"  x_R={chk['x_reaction_mm']:.0f} mm"
                  f"  M closure={100 * chk['M_cut_kNm'] / chk['M_statics_kNm']:.1f} %"
                  f"  [{(time.time() - t0) / 60:.1f} min]", flush=True)
    np.savez(OUT, **out)
    print(f"\n-> {OUT.name}  ({len(MESHES) * len(THETA)} fields, "
          f"{(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
