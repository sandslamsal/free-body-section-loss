"""Strain tensor on the instrumented wall element from its fiber cables.

Takes the first monotonic loading ramp of the public dataset, subtracts the
initial reading of each cable, interpolates the horizontal, vertical and
diagonal cables onto one grid and solves the rosette for gamma_xy.

Reads data/data_matlab.mat. Writes data/wall_strain_gauges.csv and
data/wall_meta.npy.

Run:  python scripts/wall_strain.py
"""
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.interpolate import griddata

DATA = Path(__file__).resolve().parent.parent / "data"
RAMP_FRAC = 0.85

m = sio.loadmat(DATA / "data_matlab.mat", squeeze_me=True,
                struct_as_record=False)
FD, XX, YY, MTS = m["FD"], m["XX"], m["YY"], m["MTS"]
force = np.asarray(MTS.force, float)

p1 = 0
for i in range(2, force.size - 1):
    if force[i] > force[p1]:
        p1 = i
    if force[p1] - force[i] > 15.0 and force[p1] > 40.0:
        break
Ppeak = force[p1]
ti = int(np.argmin(np.abs(force[:p1 + 1] - RAMP_FRAC * Ppeak)))
P_here = float(force[ti])


def fam_points(names):
    xs, ys, es = [], [], []
    for nm in names:
        S = np.asarray(getattr(FD, nm), float)
        x = np.asarray(getattr(XX, nm), float)
        y = np.asarray(getattr(YY, nm), float)
        e = (S[ti] - S[0]) * 1e-6
        good = np.isfinite(e)
        xs.append(x[good])
        ys.append(y[good])
        es.append(e[good])
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(es)


hx, hy, he = fam_points([f"h{i}" for i in range(1, 6)])
vx, vy, ve = fam_points([f"v{i}" for i in range(1, 9)])
dx, dy, de = fam_points([f"d{i}" for i in range(1, 13)])

gx, gy = np.meshgrid(np.linspace(70, 730, 34), np.linspace(70, 430, 19))
EX = griddata((hx, hy), he, (gx, gy), method="linear")
EY = griddata((vx, vy), ve, (gx, gy), method="linear")
ED = griddata((dx, dy), de, (gx, gy), method="linear")
GXY = EX + EY - 2.0 * ED

mask = np.isfinite(EX) & np.isfinite(EY) & np.isfinite(ED)
out = np.column_stack([gx[mask], gy[mask], EX[mask], EY[mask], GXY[mask]])
np.savetxt(DATA / "wall_strain_gauges.csv", out, delimiter=",",
           header=f"x_mm,y_mm,eps_x,eps_y,gamma_xy  (P={P_here:.1f}kN, step={ti})",
           comments="")
np.save(DATA / "wall_meta.npy", {"P_kN": float(P_here), "Ppeak_kN": float(Ppeak),
                                 "step": ti, "L": 800.0, "H": 500.0},
        allow_pickle=True)
print(f"first ramp to {Ppeak:.0f} kN; step {ti} at {P_here:.1f} kN; "
      f"{out.shape[0]} grid points written")
