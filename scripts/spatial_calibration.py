"""Calibration of the concrete tension T_c from a sound zone of the member.

On the two-zone fields, takes T_c from the right-hand cut assuming that
zone is sound, adds it to the band couple at the left-hand cut and compares
the recovered section loss with and without it. The right-hand cut takes
its free body toward the right support, so its demand is
R_right (a_right - x_cut).

Reads oracle/field_asym_sound.npz (section losses 0.30 and 0.00) and
oracle/field_asym.npz (0.30 and 0.10), the asymmetric fields of
scripts/two_parameter.py.

Run:  python scripts/spatial_calibration.py
"""
import sys, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H)); sys.path.insert(0, str(H.parent / 'oracle'))
import two_parameter as TP
from problem import DeepBeam
from recover_utils import bracket_root

prob = DeepBeam()
GRID = np.linspace(-0.70, 0.70, 281)

def couple_at(sysm, x_cut, th_pair):
    return TP.band_couple_two(prob, sysm.cx, sysm.cy, sysm.ex, sysm.ey,
                              sysm.gxy, sysm.area, x_cut, *th_pair)

def scan(sysm, x_cut, which):
    """T, z and couple C over GRID, varying only the section loss of the zone
    the cut sees (which = 0 left, 1 right)."""
    T=[];z=[];C=[]
    for g in GRID:
        pair = (g, 0.0) if which == 0 else (0.0, g)
        t, zz, c = couple_at(sysm, x_cut, pair)
        T.append(t); z.append(zz); C.append(c)
    return map(np.array, (T, z, C))

for tag, f in (("sound zone   (0.30, 0.00)", 'field_asym_sound.npz'),
               ("both damaged (0.30, 0.10)", 'field_asym.npz')):
    p = H.parent / 'oracle' / f
    if not p.exists():
        print(f"{tag}: absent"); continue
    a = np.load(p)
    sysm = TP.CoupleSystem(prob, a['xy'], a['u'])
    th = [float(v) for v in a['theta_true']]
    RL, RR = float(a['R_left_kN'][0]), float(a['R_right_kN'][0])
    p2 = TP.deepbeam_two(*th)
    mesh2 = TP.build_mesh(p2)
    arms = TP.own_arms(a['u'], p2, mesh2, float(a['lam'][0]), *th)
    dem = TP.moment_demands(RL, RR, arms)
    print(f"  arms ({arms[0]:.2f}, {arms[1]:.2f}) mm from this field's own "
          f"reactions")
    print(f"\n{tag}   lambda {float(a['lam'][0]):.4f}   "
          f"R = ({RL:.1f}, {RR:.1f}) kN   demands {dem[0]:.1f}, {dem[1]:.1f} kN m")

    T1,z1,C1 = scan(sysm, TP.CUTS[0], 0)
    T2,z2,C2 = scan(sysm, TP.CUTS[1], 1)
    r1 = bracket_root(C1 - dem[0], GRID)
    r2 = bracket_root(C2 - dem[1], GRID)
    print(f"  uncalibrated:  cut1 {r1:+.4f} (err {100*(r1-th[0]):+5.1f} pp)"
          f"   cut2 {r2:+.4f} (err {100*(r2-th[1]):+5.1f} pp)")

    i0 = int(np.argmin(np.abs(GRID - 0.0)))
    tc = (dem[1] - C2[i0]) * 1e3 / z2[i0]
    r1c = bracket_root((T1 + tc) * z1 / 1e3 - dem[0], GRID)
    print(f"  T_c from cut 2 assuming it is sound: {tc:+7.2f} kN")
    print(f"  cut 1 calibrated in space: {r1c:+.4f} "
          f"(err {100*(r1c-th[0]):+5.1f} pp)")
