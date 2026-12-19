"""Measurement point sets and observation vectors for model updating.

Strain is the element strain of the constant-strain triangles on the 50 mm
grid (1600 elements, three components). Point sets: strip_all, the strip
|x - 700| < 50 mm over the full depth (80 elements); strip_band, the strip
within the tie band y < 150 mm (12); band_all, the tie band over the span
(240); all.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P4 = HERE.parent.parent
sys.path.insert(0, str(P4 / "scripts"))
sys.path.insert(0, str(P4 / "oracle"))

import figdata as FD
from recover_utils import element_strains

VARIANTS = {
    "A_stripband_ex":  ("strip_band", (0,)),
    "B_stripband_all": ("strip_band", (0, 1, 2)),
    "C_strip_all":     ("strip_all", (0, 1, 2)),
    "D_strip_ex":      ("strip_all", (0,)),
    "E_band_ex":       ("band_all", (0,)),
    "F_band_all":      ("band_all", (0, 1, 2)),
    "G_member_all":    ("all", (0, 1, 2)),
}
SAME_DATA = "C_strip_all"


def strains_of(xy, u):
    """Element strains (ex, ey, gxy) of the nodal displacement u."""
    cx, cy, ex, ey, gxy = element_strains(xy, np.asarray(u).reshape(-1, 2),
                                          FD.NX, FD.NY)
    return ex, ey, gxy


def centroids(xy):
    cx, cy, *_ = element_strains(xy, np.zeros((xy.shape[0], 2)),
                                 FD.NX, FD.NY)
    return cx, cy


def strip_masks(xy):
    cx, cy = centroids(xy)
    strip = np.abs(cx - FD.X_CUT) < FD.BAND_W
    band = cy < FD.BAND
    return {"strip_all": strip, "strip_band": strip & band,
            "band_all": band, "all": np.ones(cx.size, bool)}


def obs_vector(eps3, masks, variant, keep=None):
    """Selected strain components at the selected points, component-major."""
    pts, comps = VARIANTS[variant]
    m = masks[pts] if keep is None else (masks[pts] & keep)
    return np.concatenate([np.asarray(eps3[c])[m] for c in comps])
