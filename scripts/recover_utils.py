"""Shared helpers: CST strains, root brackets, reaction centroids, file paths.

P4_FIELDS and P4_OUT_DIR redirect the field archive read and the output folder;
P4_ARM fixes the reaction arm in mm.
"""
from __future__ import annotations
import os
from pathlib import Path

import numpy as np


def element_strains(xy, u, nx=40, ny=20):
    """Constant strain of each CST element on an nx by ny grid, two per cell,
    cells row by row. Returns centroids cx, cy (mm) and ex, ey, gxy.
    """
    nnx = nx + 1
    cx, cy, ex, ey, gxy = [], [], [], [], []
    for j in range(ny):
        for i in range(nx):
            n00 = j * nnx + i
            for tri in ((n00, n00 + 1, n00 + nnx + 1),
                        (n00, n00 + nnx + 1, n00 + nnx)):
                p = xy[list(tri)]
                dsp = u[list(tri)]
                x1, y1 = p[0]; x2, y2 = p[1]; x3, y3 = p[2]
                A2 = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
                if abs(A2) < 1e-12:
                    continue
                b = np.array([y2 - y3, y3 - y1, y1 - y2]) / A2
                c = np.array([x3 - x2, x1 - x3, x2 - x1]) / A2
                ux, uy = dsp[:, 0], dsp[:, 1]
                ex.append(float(b @ ux)); ey.append(float(c @ uy))
                gxy.append(float(c @ ux + b @ uy))
                cx.append(float(p[:, 0].mean())); cy.append(float(p[:, 1].mean()))
    return (np.array(cx), np.array(cy), np.array(ex),
            np.array(ey), np.array(gxy))


def bracket_root(f, x):
    """Root of f on the grid x at the first sign change, by linear
    interpolation; NaN if there is none.
    """
    f = np.asarray(f, float)
    x = np.asarray(x, float)
    s = np.where(np.sign(f[:-1]) != np.sign(f[1:]))[0]
    if not len(s):
        return np.nan
    i = int(s[0])
    df = f[i + 1] - f[i]
    if df == 0.0:
        return float(x[i])
    return float(x[i] - f[i] * (x[i + 1] - x[i]) / df)


_CENT_CACHE: dict = {}


def _grid_shape(xy):
    """Cell counts (nx, ny) of a structured node grid."""
    nx = np.unique(np.round(np.asarray(xy)[:, 0], 6)).size - 1
    ny = np.unique(np.round(np.asarray(xy)[:, 1], 6)).size - 1
    return nx, ny


def support_centroids(R, mesh, x_left_max=600.0, x_right_min=1400.0):
    """{side: (centroid x in mm, resultant in kN)} of the vertical reaction
    at each support, from R = F_int - lam F_ref in N.
    """
    fx = np.asarray(mesh.fixed, bool)
    out = {}
    for side, pick in (("left", lambda x: x < x_left_max),
                       ("right", lambda x: x > x_right_min)):
        xs, rs = [], []
        for n in range(mesh.xy.shape[0]):
            if fx[2 * n + 1] and pick(mesh.xy[n, 0]):
                xs.append(mesh.xy[n, 0]); rs.append(R[2 * n + 1] / 1e3)
        xs, rs = np.array(xs), np.array(rs)
        out[side] = (float((xs * rs).sum() / rs.sum()) if xs.size else
                     float("nan"), float(rs.sum()) if xs.size else float("nan"))
    return out


def reaction_centroid(xy, u, theta, lam=0.0, side="left"):
    """x (mm) of the resultant of one support reaction of a deep-beam field
    with band ratio 0.012 (1 - theta); cached on the displacement bytes.
    """
    import dataclasses
    import hashlib
    import sys
    from pathlib import Path
    here = Path(__file__).resolve().parent
    for p in (str(here), str(here.parent / "oracle")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from arclength_oracle import build_mesh
    from oracle_rho_sweep import deepbeam_rho, RHO_NOM
    from recover_nodal import internal_forces

    u = np.asarray(u, float)
    key = (hashlib.sha1(u.tobytes()).hexdigest(), round(float(theta), 9),
           round(float(lam), 12), side, u.shape)
    if key in _CENT_CACHE:
        return _CENT_CACHE[key]
    nx, ny = _grid_shape(xy)
    pr = dataclasses.replace(deepbeam_rho(RHO_NOM * (1.0 - float(theta))),
                             nx=nx, ny=ny)
    mh = build_mesh(pr)
    assert np.allclose(mh.xy, np.asarray(xy)), "mesh does not match the field"
    Rv = internal_forces(u.ravel(), pr, mh, float(theta)) - float(lam) * mh.F_ref
    val = support_centroids(Rv, mh)[side][0]
    _CENT_CACHE[key] = val
    return val


def state_arm(d, key, arm=None):
    """Reaction arm (mm) for stored state `key` (e.g. '0.20_3.5'): `arm` or
    P4_ARM if set, else the field's own reaction centroid.
    """
    if arm is None and os.environ.get("P4_ARM"):
        arm = float(os.environ["P4_ARM"])
    if arm is not None:
        return float(arm)
    th = float(key.split("_")[0])
    lam = float(np.ravel(d[f"lam_{key}"])[0]) if f"lam_{key}" in d else 0.0
    return reaction_centroid(d["xy"], d[f"u_{key}"], th, lam)


def fields_path(default):
    """`default`, or the file named by P4_FIELDS when set."""
    return Path(os.environ.get("P4_FIELDS", str(default)))


def out_path(default):
    """`default`, or the same file name inside P4_OUT_DIR when set."""
    od = os.environ.get("P4_OUT_DIR")
    if not od:
        return Path(default)
    Path(od).mkdir(parents=True, exist_ok=True)
    return Path(od) / Path(default).name
