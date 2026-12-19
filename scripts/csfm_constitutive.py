"""Cracked-membrane constitutive map of the CSFM, batched and differentiable.

Returns the global stress (MPa) of the cracked rotating compression field
from (eps_x, eps_y, gamma_xy) and the smeared ratios (rho_x, rho_y): no
concrete tension, parabola-rectangle compression (n = 2) with softening
k_c2(eps_1), bilinear steel. P4_STRESS_FLOOR=1 adds a small linear tensile
stress, 0.002 Ec0 times the tensile principal strain, to the concrete; the
default 0 omits it.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import os as _os
STRESS_FLOOR = _os.environ.get('P4_STRESS_FLOOR', '0') == '1'
from torch import Tensor

_EPS = 1e-12


@dataclass(frozen=True)
class CsfmMaterial:
    """Material constants (MPa) for one design, broadcast over points."""
    fc: float
    lam: float = 1.0
    fy: float = 500.0
    ft: float = 550.0
    Es: float = 200000.0
    eps_u: float = 0.05

    @property
    def eta(self) -> float:
        return min(1.0, (30.0 / self.fc) ** (1.0 / 3.0))

    @property
    def Ec0(self) -> float:
        return 4700.0 * self.lam * (self.fc ** 0.5)

    @property
    def eps_c2(self) -> float:
        if self.fc <= 50.0:
            return 0.0020
        return (2.0 + 0.085 * (self.fc - 50.0) ** 0.53) / 1000.0

    @property
    def eps_y(self) -> float:
        return self.fy / self.Es


def softening_kc2(eps1: Tensor) -> Tensor:
    """Compression-softening factor k_c2 = min(1, 1 / (0.8 + 140 eps_1))
    for eps_1 > 0, else 1."""
    decayed = 1.0 / (0.8 + 140.0 * torch.clamp(eps1, min=0.0))
    kc2 = torch.clamp(decayed, max=1.0)
    return torch.where(eps1 > 0.0, kc2, torch.ones_like(eps1))


def comp_mag(eps_mag: Tensor, fce: Tensor | float, eps_c2: float) -> Tensor:
    """Parabola-rectangle compressive stress magnitude (MPa), n = 2, at the
    compressive strain magnitude eps_mag (negative values taken as 0)."""
    e = torch.clamp(eps_mag, min=0.0)
    parab = fce * (1.0 - (1.0 - e / eps_c2) ** 2)
    return torch.where(e >= eps_c2, fce * torch.ones_like(e), parab)


def steel_stress(eps: Tensor, mat: CsfmMaterial) -> Tensor:
    """Signed bilinear bare-bar steel stress (MPa)."""
    s = torch.abs(eps)
    ey = mat.eps_y
    esh = (mat.ft - mat.fy) / (mat.eps_u - ey)
    elastic = mat.Es * s
    harden = torch.clamp(mat.fy + esh * (s - ey), max=mat.ft)
    mag = torch.where(s <= ey, elastic, harden)
    return torch.sign(eps) * mag


def membrane(
    eps_x: Tensor,
    eps_y: Tensor,
    gam_xy: Tensor,
    rho_x: Tensor | float,
    rho_y: Tensor | float,
    mat: CsfmMaterial,
    soften: bool = True,
) -> dict[str, Tensor]:
    """Cracked rotating compression field; soften=False sets k_c2 = 1.
    Returns sigma_x, sigma_y, tau_xy (MPa), principal strains e1 >= e2, kc2,
    the principal angle theta (rad) and the principal concrete stress sc2."""
    eav = 0.5 * (eps_x + eps_y)
    rad = torch.sqrt((0.5 * (eps_x - eps_y)) ** 2 + (0.5 * gam_xy) ** 2 + _EPS)
    e1 = eav + rad
    e2 = eav - rad
    theta = 0.5 * torch.atan2(gam_xy, eps_x - eps_y)
    c, s = torch.cos(theta), torch.sin(theta)

    eta_fc = mat.eta * mat.fc
    biax = (e1 < 0.0) & (e2 < 0.0)
    comp2 = e2 < 0.0

    kc2 = softening_kc2(e1) if soften else torch.ones_like(e1)
    fce_soft = mat.eta * kc2 * mat.fc

    sc1_biax = -comp_mag(-e1, eta_fc, mat.eps_c2)
    sc2_biax = -comp_mag(-e2, eta_fc, mat.eps_c2)
    sc2_crack = -comp_mag(-e2, fce_soft, mat.eps_c2)

    zero = torch.zeros_like(e1)
    sc1 = torch.where(biax, sc1_biax, zero)
    sc2 = torch.where(biax, sc2_biax, torch.where(comp2, sc2_crack, zero))
    kc2_eff = torch.where(biax | ~comp2, torch.ones_like(kc2), kc2)

    e_t = (0.002 * mat.Ec0) if STRESS_FLOOR else 0.0
    sc1 = sc1 + e_t * torch.clamp(e1, min=0.0)
    sc2 = sc2 + e_t * torch.clamp(e2, min=0.0)

    c2, s2, cs = c * c, s * s, c * s
    sgx = c2 * sc1 + s2 * sc2
    sgy = s2 * sc1 + c2 * sc2
    sgxy = cs * sc1 - cs * sc2

    ssx = steel_stress(eps_x, mat)
    ssy = steel_stress(eps_y, mat)
    sigma_x = sgx + rho_x * ssx
    sigma_y = sgy + rho_y * ssy
    tau_xy = sgxy

    return {
        "sigma_x": sigma_x,
        "sigma_y": sigma_y,
        "tau_xy": tau_xy,
        "e1": e1,
        "e2": e2,
        "kc2": kc2_eff,
        "theta": theta,
        "sc2": sc2,
    }


def elastic_plane_stress(
    eps_x: Tensor, eps_y: Tensor, gam_xy: Tensor,
    rho_x: Tensor | float, rho_y: Tensor | float, mat: CsfmMaterial,
) -> dict[str, Tensor]:
    """Isotropic linear plane-stress concrete (nu = 0.2) plus smeared linear
    steel, the alpha = 0 end of the homotopy."""
    nu = 0.2
    coef = mat.Ec0 / (1.0 - nu * nu)
    sx = coef * (eps_x + nu * eps_y) + rho_x * mat.Es * eps_x
    sy = coef * (nu * eps_x + eps_y) + rho_y * mat.Es * eps_y
    txy = coef * (0.5 * (1.0 - nu)) * gam_xy
    return {"sigma_x": sx, "sigma_y": sy, "tau_xy": txy}


def _w_parab(e: Tensor, fce: Tensor | float, eps_c2: float) -> Tensor:
    """Strain-energy density of the parabola-rectangle law at the
    compressive strain magnitude e >= 0."""
    e = torch.clamp(e, min=0.0)
    r = 1.0 - e / eps_c2
    w_par = fce * e + fce * eps_c2 / 3.0 * (r ** 3 - 1.0)
    w_pl = fce * eps_c2 * (2.0 / 3.0) + fce * (e - eps_c2)
    return torch.where(e <= eps_c2, w_par, w_pl)


def _w_steel(eps: Tensor, rho: Tensor | float, mat: CsfmMaterial) -> Tensor:
    """Smeared-reinforcement strain-energy density (bilinear steel)."""
    s = torch.abs(eps)
    ey = mat.eps_y
    esh = (mat.ft - mat.fy) / (mat.eps_u - ey)
    w_el = 0.5 * mat.Es * s ** 2
    w_pl = (0.5 * mat.Es * ey ** 2 + mat.fy * (s - ey)
            + 0.5 * esh * (s - ey) ** 2)
    return rho * torch.where(s <= ey, w_el, w_pl)


def strain_energy_density(
    eps_x: Tensor, eps_y: Tensor, gam_xy: Tensor,
    rho_x: Tensor | float, rho_y: Tensor | float, mat: CsfmMaterial,
    alpha: float = 1.0, soften: bool = True,
) -> Tensor:
    """Strain-energy density W: CSFM energy with a small tensile term at
    alpha = 1, linear plane-stress elastic energy at alpha = 0, blended
    between."""
    eav = 0.5 * (eps_x + eps_y)
    rad = torch.sqrt((0.5 * (eps_x - eps_y)) ** 2 + (0.5 * gam_xy) ** 2 + _EPS)
    e1 = eav + rad
    e2 = eav - rad
    eta_fc = mat.eta * mat.fc
    biax = (e1 < 0.0) & (e2 < 0.0)
    kc2 = softening_kc2(e1) if soften else torch.ones_like(e1)
    fce2 = torch.where(biax, torch.full_like(e1, eta_fc),
                       mat.eta * kc2 * mat.fc)
    w_c2 = torch.where(e2 < 0.0, _w_parab(-e2, fce2, mat.eps_c2),
                       torch.zeros_like(e2))
    w_c1 = torch.where(e1 < 0.0, _w_parab(-e1, eta_fc, mat.eps_c2),
                       torch.zeros_like(e1))
    e_t = 0.002 * mat.Ec0
    w_ten = 0.5 * e_t * (torch.clamp(e1, min=0.0) ** 2
                         + torch.clamp(e2, min=0.0) ** 2)
    w_steel = (_w_steel(eps_x, rho_x, mat) + _w_steel(eps_y, rho_y, mat))
    w_csfm = w_c1 + w_c2 + w_ten + w_steel

    if alpha >= 1.0:
        return w_csfm

    el = elastic_plane_stress(eps_x, eps_y, gam_xy, rho_x, rho_y, mat)
    w_el = 0.5 * (el["sigma_x"] * eps_x + el["sigma_y"] * eps_y
                  + el["tau_xy"] * gam_xy)
    if alpha <= 0.0:
        return w_el
    return (1.0 - alpha) * w_el + alpha * w_csfm


def membrane_homotopy(
    eps_x: Tensor, eps_y: Tensor, gam_xy: Tensor,
    rho_x: Tensor | float, rho_y: Tensor | float, mat: CsfmMaterial,
    alpha: float, soften: bool = True,
) -> dict[str, Tensor]:
    """Stress of (1 - alpha) * linear elastic + alpha * CSFM."""
    el = elastic_plane_stress(eps_x, eps_y, gam_xy, rho_x, rho_y, mat)
    if alpha <= 0.0:
        return el
    cs = membrane(eps_x, eps_y, gam_xy, rho_x, rho_y, mat, soften=soften)
    if alpha >= 1.0:
        return cs
    return {
        "sigma_x": (1 - alpha) * el["sigma_x"] + alpha * cs["sigma_x"],
        "sigma_y": (1 - alpha) * el["sigma_y"] + alpha * cs["sigma_y"],
        "tau_xy": (1 - alpha) * el["tau_xy"] + alpha * cs["tau_xy"],
    }


if __name__ == "__main__":
    mat = CsfmMaterial(fc=30.0)
    ex = torch.linspace(-0.004, 0.001, 11)
    zeros = torch.zeros_like(ex)
    out = membrane(ex, zeros, zeros, 0.0, 0.0, mat)
    for e, sx, e1, kc2 in zip(ex, out["sigma_x"], out["e1"], out["kc2"]):
        print(f"eps_x={e:+.4f}  sigma_x={sx:+8.3f} MPa  "
              f"e1={e1:+.4f}  kc2={kc2:.3f}")
