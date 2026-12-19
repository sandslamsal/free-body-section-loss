"""Smeared horizontal reinforcement ratio as a function of the section loss.

The loss theta scales the tie band only, rho_tie (1 - theta); THETA_MAX is
the widest loss searched.
"""
from __future__ import annotations

import sys
from pathlib import Path

from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from problem import DeepBeam

THETA_MAX = 0.70


def rho_x_of_theta(prob: DeepBeam, x: Tensor, y: Tensor,
                   theta: Tensor) -> Tensor:
    """Smeared horizontal ratio with the tie band scaled by (1 - theta),
    theta kept in the autograd graph; rho_min is not scaled."""
    in_band = (y < prob.band).to(x.dtype)
    rho_tie = prob.rho_tie * (1.0 - theta)
    return prob.rho_min + (rho_tie - prob.rho_min) * in_band
