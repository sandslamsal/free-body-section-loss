"""Cross-model reference fields at a load-patch deflection of 1.0 mm.

Solves the fixed smeared-crack model on the 40 by 20 grid for the same
section losses as oracle/generate_crossmodel_fields.py, at about two thirds
of the peak load, for identification on the change between two load levels.
The stored file was generated with the unregularized compressive descent
(law 'old' in validation/femu/fx_reconv.py) and re-converged to a 4 N
residual by validation/femu/phaseA_fx.py, which keeps the earlier file as
fields_crossmodel_low_400N.npz.

Reads oracle/fields_theta.npz.
Writes oracle/fields_crossmodel_low.npz.

Run:  python oracle/generate_crossmodel_low.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixed_crack_oracle as FX
from generate_crossmodel_fields import RHO_NOM, THETA, sample_indices

DELTA = 1.0
NX, NY = 40, 20
OUT = HERE / "fields_crossmodel_low.npz"


def main() -> None:
    xy_ref = np.load(HERE / "fields_theta.npz")["xy"]
    idx = sample_indices(NX, NY)
    tag = f"{NX}x{NY}"
    out = {"xy": xy_ref, "theta_true": np.array(THETA),
           "deltas": np.array([DELTA]), "rho_nom": np.array([RHO_NOM])}
    t0 = time.time()
    for th in THETA:
        u, g, st, hist = FX.solve(RHO_NOM * (1.0 - th), DELTA, nx=NX, ny=NY)
        assert np.allclose(g.xy[idx], xy_ref), "measurement grid mismatch"
        d, lam, rn, nit, cv, fr = hist[-1]
        chk = FX.section_check(u, g, st)
        key = f"{tag}_{th:.2f}_{DELTA:.1f}"
        out[f"u_{key}"] = u.reshape(-1, 2)[idx]
        out[f"lam_{key}"] = np.array([lam])
        out[f"resid_{key}"] = np.array([rn])
        out[f"conv_{key}"] = np.array([float(cv)])
        out[f"crack_{key}"] = np.array([fr])
        out[f"curve_{key}"] = np.array([[h[0], h[1]] for h in hist])
        out[f"unconv_{key}"] = np.array([sum(1 for h in hist if not h[4]),
                                         len(hist)])
        for kk, vv in chk.items():
            out[f"chk_{kk}_{key}"] = np.array([vv])
        print(f"  {tag}  theta={th:.2f}  lam={lam:.4f}  resid={rn:.2e} N"
              f" ({rn / (lam * 800.0e3):.2%})  cracked={fr:.1%}"
              f"  x_R={chk['x_reaction_mm']:.0f} mm"
              f"  M closure={100 * chk['M_cut_kNm'] / chk['M_statics_kNm']:.1f} %"
              f"  unconv={sum(1 for h in hist if not h[4])}/{len(hist)}"
              f"  [{(time.time() - t0) / 60:.1f} min]", flush=True)
    np.savez(OUT, **out)
    print(f"\n-> {OUT.name}  ({len(THETA)} fields, "
          f"{(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
