"""Corbel problem for the membrane solver.

A 500 x 400 mm region, 300 mm thick, clamped along its left face and loaded
vertically over a 100 mm bearing at the top-right end, with the tie
(rho = 0.012) in an 80 mm band along the top edge.
"""
from __future__ import annotations

from arclength_oracle import Material, Problem


def corbel(
    P_ref: float = 90.0e3,
    nx: int = 30, ny: int = 24,
) -> Problem:
    L, H, t = 500.0, 400.0, 300.0
    bearing = 100.0
    x_load = L - bearing / 2.0
    rho_tie = 0.012
    rho_stirrup = 0.0015
    rho_min = 0.0010
    band = 80.0

    def rho_x(x: float, y: float) -> float:
        in_band = (y > H - band)
        return rho_tie if in_band else rho_min

    def rho_y(x: float, y: float) -> float:
        return rho_min + rho_stirrup

    return Problem(
        L=L, H=H, thickness=t, nx=nx, ny=ny,
        rho_x=rho_x, rho_y=rho_y,
        x_load=x_load, bearing=bearing,
        P_ref=P_ref,
        supports=(),
        mat=Material(fc=30.0),
        clamped_left=True,
    )
