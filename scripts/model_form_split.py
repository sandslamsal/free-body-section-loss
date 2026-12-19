"""Origin of the constitutive-model error at the cut.

Solves the fixed-crack model on the 40 x 20 quadrilateral mesh at the
reference deflection, sound and at 20 % loss, evaluates the reference law on
the same strains, and splits the difference in the moment at the cut into
concrete tension in the band, tension above the band and the lever arm.

Reads nothing. Prints the split for both states (about two minutes).

Run:  python scripts/model_form_split.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "oracle"))
sys.path.insert(0, str(HERE))

import fixed_crack_oracle as FC                                            # noqa: E402
from csfm_constitutive import membrane                                     # noqa: E402
from problem import DeepBeam                                              # noqa: E402

RHO_TIE, DELTA, NX, NY = 0.012, 3.5, 40, 20
X_LO, X_HI, BAND, ABOVE = 650.0, 750.0, 150.0, 400.0
T, DY = 300.0, 25.0


def split(u, state, rho_tie):
    """Forces at the cut (kN) and the three parts of the moment gap."""
    g = FC.build_grid(rho_tie, nx=NX, ny=NY)
    mat = DeepBeam().mat
    eps_soft = FC.GF / (g.h_band * FC.FCT)
    gc_h = FC.GC / g.h_band
    U = u[g.dofs]
    ge = g.xy[g.dofs[:, 0::2] // 2]
    X, Y, ALT, REF = [], [], [], []
    for k, (xi, eta) in enumerate(FC.GAUSS):
        N = 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta),
                             (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
        x, y = ge[:, :, 0] @ N, ge[:, :, 1] @ N
        eps = U @ g.Be[k].T
        sig, _, _ = FC._response(eps, state["cracked"][:, k],
                                 state["theta"][:, k], g.rho_x, g.rho_y,
                                 eps_soft, gc_h)

        def t_(v):
            return torch.tensor(np.asarray(v, float)).unsqueeze(-1)
        rx = np.broadcast_to(g.rho_x, x.shape).astype(float)
        ry = np.broadcast_to(g.rho_y, x.shape).astype(float)
        ref = membrane(t_(eps[:, 0]), t_(eps[:, 1]), t_(eps[:, 2]), t_(rx),
                       t_(ry), mat, soften=True)["sigma_x"].squeeze().numpy()
        X.append(x)
        Y.append(y)
        ALT.append(sig[:, 0])
        REF.append(ref)
    X, Y, ALT, REF = map(np.concatenate, (X, Y, ALT, REF))

    sel = (X > X_LO) & (X < X_HI)
    yv = np.unique(np.round(Y[sel], 2))
    row = [sel & (np.abs(Y - yy) < 0.5) for yy in yv]
    Fa = np.array([ALT[r].mean() for r in row]) * DY * T / 1e3
    Fr = np.array([REF[r].mean() for r in row]) * DY * T / 1e3
    band = yv < BAND

    def centroid(F, m):
        w = np.clip(F[m], 0, None)
        return (w * yv[m]).sum() / w.sum()

    T_ref, T_alt = Fr[band].sum(), Fa[band].sum()
    z_ref = centroid(-Fr, ~band) - centroid(Fr, band)
    yC_alt = centroid(-Fa, ~band)
    z_alt = yC_alt - centroid(Fa, band)
    web = ~band & (Fa > 0)
    T_web = Fa[web].sum()
    yT_web = (Fa[web] * yv[web]).sum() / T_web
    M_alt = T_alt * z_alt + T_web * (yC_alt - yT_web)
    return dict(T_ref=T_ref, gap=M_alt / z_ref - T_ref,
                band=T_alt - T_ref,
                above=T_web * (yC_alt - yT_web) / z_ref,
                arm=T_alt * (z_alt - z_ref) / z_ref,
                T_above=Fa[web & (yv < ABOVE)].sum(),
                yC_ref=centroid(-Fr, ~band), yC_alt=yC_alt)


def main() -> None:
    for name, theta in (("theta 0.00", 0.0), ("theta 0.20", 0.20)):
        rho = RHO_TIE * (1.0 - theta)
        u, _, state, _ = FC.solve(rho, DELTA, nx=NX, ny=NY)
        d = split(u, state, rho)
        print(f"{name}: steel band force {d['T_ref']:.0f} kN, gap "
              f"{d['gap']:.1f} kN = band {d['band']:.1f} + above band "
              f"{d['above']:.1f} + lever arm {d['arm']:.1f}; tension just "
              f"above the band {d['T_above']:.0f} kN; compression centroid "
              f"{d['yC_ref']:.0f} / {d['yC_alt']:.0f} mm", flush=True)


if __name__ == "__main__":
    main()
