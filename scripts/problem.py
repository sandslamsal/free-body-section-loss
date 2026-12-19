"""Problem definitions: deep beam, corbel and wall pier.

Each fixes the rectangular domain, the supports and loaded patch, the smeared
reinforcement ratios rho_x and rho_y, and the material. Coordinates in mm, x in
[0, L], y in [0, H], y up.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from csfm_constitutive import CsfmMaterial


@dataclass
class DeepBeam:
    L: float = 2000.0
    H: float = 1000.0
    t: float = 300.0
    a: float = 250.0  # support center from each end (mm)
    bearing: float = 200.0  # load and support plate width (mm)
    support_bearing: float | None = None
    P: float = 800.0e3  # total load (N), at top center
    mat: CsfmMaterial = field(default_factory=lambda: CsfmMaterial(fc=30.0))
    rho_tie: float = 0.012
    rho_stirrup: float = 0.0015
    rho_min: float = 0.0010
    band: float = 150.0  # tie band depth (mm)

    @property
    def pressure(self) -> float:
        """Bearing pressure under the load patch (MPa), positive magnitude."""
        return self.P / (self.bearing * self.t)

    @property
    def x_load(self) -> float:
        return self.L / 2.0

    @property
    def x_supp(self) -> tuple[float, float]:
        return self.a, self.L - self.a

    def inside(self, x: Tensor, y: Tensor) -> Tensor:
        return torch.ones_like(x)

    def rho_x(self, x: Tensor, y: Tensor) -> Tensor:
        """Smeared horizontal ratio: rho_tie in the soffit band, rho_min
        elsewhere."""
        in_band = (y < self.band).float()
        return self.rho_min + (self.rho_tie - self.rho_min) * in_band

    def rho_y(self, x: Tensor, y: Tensor) -> Tensor:
        """Smeared vertical ratio: stirrups plus rho_min."""
        return torch.full_like(x, self.rho_min + self.rho_stirrup)

    def support_residual(self, ux: Tensor, uy: Tensor, x: Tensor) -> Tensor:
        """Mean squared support displacement: u_y at both supports, u_x at
        the left (pinned) one only."""
        left = x < self.L / 2.0
        return (uy ** 2).mean() + (ux[left] ** 2).mean()

    def cut_xrange(self, y_cut: float) -> tuple[float, float]:
        """Extent (mm) over which sigma_y is integrated at height y_cut:
        self.cut_x if set, else the full width."""
        if getattr(self, "cut_x", None) is not None:
            return self.cut_x
        return 0.0, self.L

    def default_cuts(self) -> tuple[float, ...]:
        """Heights (mm) at which sigma_y is integrated to the applied load,
        clear of the bearing zones."""
        return (0.5 * self.H, 0.7 * self.H, 0.85 * self.H)

    def interior(self, n: int, gen: torch.Generator) -> tuple[Tensor, Tensor]:
        x = torch.rand(n, 1, generator=gen) * self.L
        y = torch.rand(n, 1, generator=gen) * self.H
        return x, y

    def near_features(self, n: int, gen: torch.Generator) -> tuple[Tensor, Tensor]:
        """Collocation points clustered at the load and the two supports."""
        centers = [(self.x_load, self.H),
                   (self.x_supp[0], 0.0), (self.x_supp[1], 0.0)]
        per = max(1, n // len(centers))
        spread = self.bearing
        xs, ys = [], []
        for cx, cy in centers:
            x = (cx + spread * torch.randn(per, 1, generator=gen)).clamp(0, self.L)
            y = (cy + spread * torch.randn(per, 1, generator=gen)).clamp(0, self.H)
            xs.append(x); ys.append(y)
        return torch.cat(xs), torch.cat(ys)

    def _edge(self, n, gen, x0, x1, y0, y1):
        s = torch.rand(n, 1, generator=gen)
        return x0 + (x1 - x0) * s, y0 + (y1 - y0) * s

    def supports(self, n: int, gen: torch.Generator) -> tuple[Tensor, Tensor]:
        """Points under the two soffit supports (y = 0)."""
        half = (self.support_bearing or self.bearing) / 2.0
        pts = []
        for xc in self.x_supp:
            x, y = self._edge(n // 2, gen, xc - half, xc + half, 0.0, 0.0)
            pts.append((x, y))
        x = torch.cat([p[0] for p in pts])
        y = torch.cat([p[1] for p in pts])
        return x, y

    def loaded_patch(self, n: int, gen: torch.Generator) -> tuple[Tensor, Tensor]:
        """Points under the top load patch (y = H)."""
        half = self.bearing / 2.0
        return self._edge(n, gen, self.x_load - half, self.x_load + half,
                          self.H, self.H)

    def free_edges(self, n: int, gen: torch.Generator) -> tuple[Tensor, Tensor, Tensor]:
        """Traction-free boundary points (x, y, normal), normal the outward
        unit normal [nx, ny]."""
        half = self.bearing / 2.0
        segs = []
        for (xa, xb) in (
            (0.0, self.x_supp[0] - half),
            (self.x_supp[0] + half, self.x_supp[1] - half),
            (self.x_supp[1] + half, self.L),
        ):
            if xb > xa:
                segs.append((xa, xb, 0.0, 0.0, 0.0, -1.0))
        for (xa, xb) in (
            (0.0, self.x_load - half),
            (self.x_load + half, self.L),
        ):
            if xb > xa:
                segs.append((xa, xb, self.H, self.H, 0.0, 1.0))
        segs.append((0.0, 0.0, 0.0, self.H, -1.0, 0.0))
        segs.append((self.L, self.L, 0.0, self.H, 1.0, 0.0))

        per = max(1, n // len(segs))
        xs, ys, nm = [], [], []
        for (x0, x1, y0, y1, nx, ny) in segs:
            x, y = self._edge(per, gen, x0, x1, y0, y1)
            xs.append(x); ys.append(y)
            nm.append(torch.tensor([[nx, ny]]).repeat(per, 1))
        return torch.cat(xs), torch.cat(ys), torch.cat(nm)


@dataclass
class Corbel:
    """Corbel as a cantilever bracket clamped along x = 0 and loaded on y =
    H over x in [L - bearing, L]; tie band along the top edge."""
    L: float = 500.0  # projection from the clamped face (mm)
    H: float = 400.0
    t: float = 300.0
    bearing: float = 100.0
    P: float = 90.0e3  # total load (N)
    mat: CsfmMaterial = field(default_factory=lambda: CsfmMaterial(fc=30.0))
    rho_tie: float = 0.012
    rho_stirrup: float = 0.0015
    rho_min: float = 0.0010
    band: float = 80.0  # top tie band depth (mm)

    @property
    def pressure(self) -> float:
        return self.P / (self.bearing * self.t)

    @property
    def x_load(self) -> float:
        return self.L - self.bearing / 2.0

    @property
    def x_supp(self) -> tuple[float, ...]:
        return (0.0,)

    def inside(self, x: Tensor, y: Tensor) -> Tensor:
        return torch.ones_like(x)

    def rho_x(self, x: Tensor, y: Tensor) -> Tensor:
        """Smeared horizontal ratio: rho_tie in the top band, rho_min
        elsewhere."""
        in_band = (y > self.H - self.band).float()
        return self.rho_min + (self.rho_tie - self.rho_min) * in_band

    def rho_y(self, x: Tensor, y: Tensor) -> Tensor:
        return torch.full_like(x, self.rho_min + self.rho_stirrup)

    def support_residual(self, ux: Tensor, uy: Tensor, x: Tensor) -> Tensor:
        """Left face fully clamped: u_x = u_y = 0."""
        return (uy ** 2).mean() + (ux ** 2).mean()

    def cut_xrange(self, y_cut: float) -> tuple[float, float]:
        """Full width of the rectangle, (0, L)."""
        return 0.0, self.L

    def default_cuts(self) -> tuple[float, ...]:
        """Three cut heights (mm) at which sigma_y is integrated to the
        load."""
        return (0.25 * self.H, 0.5 * self.H, 0.75 * self.H)

    def interior(self, n: int, gen: torch.Generator) -> tuple[Tensor, Tensor]:
        x = torch.rand(n, 1, generator=gen) * self.L
        y = torch.rand(n, 1, generator=gen) * self.H
        return x, y

    def _edge(self, n, gen, x0, x1, y0, y1):
        s = torch.rand(n, 1, generator=gen)
        return x0 + (x1 - x0) * s, y0 + (y1 - y0) * s

    def supports(self, n: int, gen: torch.Generator) -> tuple[Tensor, Tensor]:
        """Points on the clamped left face (x = 0, all y)."""
        return self._edge(n, gen, 0.0, 0.0, 0.0, self.H)

    def loaded_patch(self, n: int, gen: torch.Generator) -> tuple[Tensor, Tensor]:
        """Points on the top load patch (y = H, x in [L - bearing, L])."""
        return self._edge(n, gen, self.L - self.bearing, self.L,
                          self.H, self.H)

    def free_edges(self, n: int, gen: torch.Generator) -> tuple[Tensor, Tensor, Tensor]:
        """Traction-free boundary points (x, y, normal): top outside the
        load patch, right face and soffit."""
        segs = [
            (0.0, self.L - self.bearing, self.H, self.H, 0.0, 1.0),
            (self.L, self.L, 0.0, self.H, 1.0, 0.0),
            (0.0, self.L, 0.0, 0.0, 0.0, -1.0),
        ]
        per = max(1, n // len(segs))
        xs, ys, nm = [], [], []
        for (x0, x1, y0, y1, nx, ny) in segs:
            x, y = self._edge(per, gen, x0, x1, y0, y1)
            xs.append(x); ys.append(y)
            nm.append(torch.tensor([[nx, ny]]).repeat(per, 1))
        return torch.cat(xs), torch.cat(ys), torch.cat(nm)


@dataclass
class WallPier:
    """Wall-type bridge pier VK1 (Bimschas 2010): 1500 x 3700 x 350 mm,
    clamped at the base, axial force N at the top and horizontal force V
    at h_eff. Vertical ratio rho_l = 0.82 %, horizontal rho_t = 0.08 %."""
    L: float = 1500.0
    H: float = 3700.0
    t: float = 350.0
    h_eff: float = 3300.0  # height at which V acts (mm)
    bearing_top: float = 200.0  # half-width of the N patch (mm)
    bearing_V: float = 200.0  # half-height of the V patch (mm)
    N: float = 1370.0e3  # axial force (N), uniform at y = H
    P: float = 300.0e3  # horizontal force V (N)
    mat: CsfmMaterial = field(default_factory=lambda: CsfmMaterial(fc=35.0))
    rho_l: float = 0.0082
    rho_t: float = 0.0008
    rho_min: float = 0.0010

    @property
    def pressure(self) -> float:
        """Pressure under the horizontal load patch (MPa)."""
        return self.P / (2.0 * self.bearing_V * self.t)

    @property
    def x_load(self) -> float:
        return 0.0

    @property
    def x_supp(self) -> tuple[float, ...]:
        return (self.L / 2.0,)

    def inside(self, x: Tensor, y: Tensor) -> Tensor:
        return torch.ones_like(x)

    def rho_x(self, x: Tensor, y: Tensor) -> Tensor:
        """Horizontal ratio rho_t, raised to rho_t 200/75 over the top
        300 mm."""
        densified = (y > self.H - 300.0).float()
        rho_top = max(self.rho_t * 200.0 / 75.0, self.rho_min)
        return self.rho_min + (self.rho_t - self.rho_min) * (1 - densified) \
            + (rho_top - self.rho_min) * densified

    def rho_y(self, x: Tensor, y: Tensor) -> Tensor:
        """Vertical ratio rho_l, uniform."""
        return torch.full_like(x, self.rho_l)

    def support_residual(self, ux: Tensor, uy: Tensor, x: Tensor) -> Tensor:
        """Base fully clamped: u_x = u_y = 0."""
        return (uy ** 2).mean() + (ux ** 2).mean()

    def cut_xrange(self, y_cut: float) -> tuple[float, float]:
        return 0.0, self.L

    def default_cuts(self) -> tuple[float, ...]:
        """Three cut heights (mm) in the lower wall, clear of the V patch
        and the base."""
        return (0.25 * self.h_eff, 0.45 * self.h_eff, 0.70 * self.h_eff)

    def interior(self, n: int, gen: torch.Generator) -> tuple[Tensor, Tensor]:
        x = torch.rand(n, 1, generator=gen) * self.L
        y = torch.rand(n, 1, generator=gen) * self.H
        return x, y

    def _edge(self, n, gen, x0, x1, y0, y1):
        s = torch.rand(n, 1, generator=gen)
        return x0 + (x1 - x0) * s, y0 + (y1 - y0) * s

    def supports(self, n: int, gen: torch.Generator) -> tuple[Tensor, Tensor]:
        """Points on the clamped base (y = 0, all x)."""
        return self._edge(n, gen, 0.0, self.L, 0.0, 0.0)

    def loaded_patch(self, n: int, gen: torch.Generator) -> tuple[Tensor, Tensor]:
        """Points on the V patch: left face, y in [h_eff - bearing_V, h_eff
        + bearing_V]."""
        return self._edge(n, gen, 0.0, 0.0,
                          self.h_eff - self.bearing_V,
                          self.h_eff + self.bearing_V)

    def free_edges(self, n: int, gen: torch.Generator) -> tuple[Tensor, Tensor, Tensor]:
        """Traction-free boundary points (x, y, normal): right face, and
        left face above and below the V patch."""
        segs: list[tuple[float, float, float, float, float, float]] = []
        segs.append((self.L, self.L, 0.0, self.H, 1.0, 0.0))
        segs.append((0.0, 0.0, 0.0, self.h_eff - self.bearing_V, -1.0, 0.0))
        segs.append((0.0, 0.0, self.h_eff + self.bearing_V, self.H, -1.0, 0.0))
        per = max(1, n // len(segs))
        xs, ys, nm = [], [], []
        for (x0, x1, y0, y1, nx, ny) in segs:
            x, y = self._edge(per, gen, x0, x1, y0, y1)
            xs.append(x); ys.append(y)
            nm.append(torch.tensor([[nx, ny]]).repeat(per, 1))
        return torch.cat(xs), torch.cat(ys), torch.cat(nm)
