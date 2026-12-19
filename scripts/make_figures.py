"""Figures of the stress field, the objectives, the reaction and the recovery.

Draws the stress field with the band tie force and the implied lever arm,
the integrated and pointwise objectives, the bearing reaction and its
centroid, and the recovered section loss under the error models.

Reads figures/figdata.npz (written by scripts/figdata.py).
Writes figures/field.pdf, figures/observable_choice.pdf,
figures/reaction_centroid.pdf and figures/recovery.pdf.

Run:  python scripts/figdata.py && python scripts/make_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from recover_utils import bracket_root

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "oracle"))
import figstyle as F
import matplotlib.pyplot as plt

F.apply()
FIG = HERE.parent / "figures"
D = np.load(FIG / "figdata.npz")

L, H, BAND = 2000.0, 1000.0, 150.0
SER = [F.BLACK, F.VERM, F.SKY, F.GREEN, F.PURPLE]
X_CUT = 700.0


def _beam(ax, band=True):
    """Member outline, band line and bearing plates on a field panel."""
    ax.add_patch(plt.Rectangle((0, 0), L, H, fill=False, ec='0.25', lw=1.0,
                               zorder=5))
    if band:
        ax.axhline(BAND, color='0.25', lw=0.7, ls=(0, (4, 2)), zorder=5)
    for xs in (250.0, 1750.0):
        ax.add_patch(plt.Rectangle((xs - 100, -46), 200, 46, fc='0.35',
                                   ec='none', zorder=6, clip_on=False))
    ax.add_patch(plt.Rectangle((900, H), 200, 46, fc='0.35', ec='none',
                               zorder=6, clip_on=False))
    ax.set_xlim(-40, L + 40)
    ax.set_ylim(-70, H + 70)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xticks([0, 500, 1000, 1500, 2000])
    ax.set_yticks([0, 500, 1000])


def fig_field():
    cx, cy = D['cx'], D['cy']
    s3, ang = D['s3'], D['ang']
    fig = plt.figure(figsize=(F.FIG_W, 6.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 0.9], hspace=0.24,
                          wspace=0.24, left=0.080, right=0.975,
                          top=0.990, bottom=0.075)

    a = fig.add_subplot(gs[0, :])
    mag = np.clip(-s3, 0.0, None)
    from scipy.interpolate import RegularGridInterpolator
    itp = RegularGridInterpolator((cy[:, 0], cx[0, :]), mag,
                                  bounds_error=False, fill_value=None)
    XF, YF = np.meshgrid(np.linspace(0, L, 201), np.linspace(0, H, 101))
    fine = np.clip(itp(np.column_stack([YF.ravel(), XF.ravel()])
                       ).reshape(XF.shape), 0, None)
    vtop = float(np.percentile(mag, 99))
    im = a.contourf(XF, YF, np.clip(fine, 0, vtop * 0.999),
                    levels=np.linspace(0.5, vtop, 33), cmap='viridis_r',
                    zorder=1)
    st = 2
    u, v = np.cos(ang[::st, ::st]), np.sin(ang[::st, ::st])
    w = mag[::st, ::st] / max(mag.max(), 1e-9)
    keep = mag[::st, ::st] >= 0.5
    a.quiver(cx[::st, ::st][keep], cy[::st, ::st][keep], (u * w)[keep],
             (v * w)[keep],
             headwidth=0, headlength=0, headaxislength=0, pivot='mid',
             scale=13, width=0.0042, color='0.10', alpha=0.9)
    _beam(a)
    a.set_ylim(-70, H + 175)
    fig.canvas.draw()
    pos = a.get_position()
    cax = fig.add_axes([pos.x1 + 0.012, pos.y0 + 0.06 * pos.height,
                        0.016, 0.88 * pos.height])
    cb = fig.colorbar(im, cax=cax, ticks=[0.5, 4, 8, 12, 16])
    cb.ax.set_yticklabels(['0.5', '4', '8', '12', '16'])
    cb.set_label('compression  (MPa)', fontsize=7.5)
    cb.ax.tick_params(labelsize=7.5)
    a.set_ylim(-70, H + 175)
    a.set_ylabel('$y$  (mm)', fontsize=9.0)
    a.set_xlabel('$x$  (mm)', fontsize=9.0)
    a.tick_params(labelsize=8.0)
    a.set_anchor('W')
    a.annotate('compression spreads\ninto a fan',
               xy=(790, 700), xytext=(1000, 560), fontsize=7.5,
               color='0.15', ha='center', va='center', bbox=dict(fc='white', ec='none', alpha=0.78, pad=1.5), zorder=7,
               arrowprops=dict(arrowstyle='->', lw=0.9, color='0.35',
                               connectionstyle='arc3,rad=0.25',
                               shrinkA=2, shrinkB=4))
    a.annotate('anchored by the tie', xy=(360, 75), xytext=(720, 210),
               fontsize=7.5, color='0.15', ha='center', bbox=dict(fc='white', ec='none', alpha=0.78, pad=1.5), zorder=7,
               arrowprops=dict(arrowstyle='->', lw=0.9, color='0.35',
                               connectionstyle='arc3,rad=0.25',
                               shrinkA=2, shrinkB=4))
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)

    b = fig.add_subplot(gs[1, 0])
    x, T, M = D['prof_x'], D['prof_T'], D['prof_Mapp']
    inner = (x > 300) & (x < 1000)
    z_nom = 0.85 * (H - BAND / 2.0)
    beam = M * 1e3 / z_nom
    xi, Ti, Bi = x[inner], T[inner], beam[inner]
    b.axvline(X_CUT, color=F.GREY, lw=0.9, ls=':', zorder=1)
    b.text(X_CUT + 14, 420, r'cut at $x$ = 700 mm', fontsize=F.FS_ANNOT, color=F.INK,
           va='center')
    b.plot(xi, Bi, **F.mk(F.KEY, 's', ls='--', open_=True, ms=4.6),
           label='sectional model, $M/z$', zorder=4)
    b.plot(xi, Ti, **F.mk(F.C[0], 'o', ms=4.6), label='band resultant from the field',
           zorder=5)
    dff = Ti - Bi
    xx = bracket_root(dff, xi)
    if np.isfinite(xx):
        yy = float(np.interp(xx, xi, Ti))
        b.plot([xx], [yy], marker='o', ms=8.5, mfc='none', mec=F.INK,
               mew=1.2, zorder=7)
    b.set_xlabel('$x$  (mm)')
    b.set_ylabel('tie force  (kN)')
    b.set_xlim(290, 1010)
    b.set_yticks([0, 100, 200, 300, 400])
    b.set_ylim(-25, 470)
    b.legend(loc='upper left', bbox_to_anchor=(0.0, 0.875))
    F.clean(b, grid=True)

    c = fig.add_subplot(gs[1, 1])
    zc = D['prof_z']
    z_code = 0.85 * (H - BAND / 2.0)
    zi = zc[inner]
    c.axhspan(0.8 * z_code, 1.2 * z_code, color=F.GREY, alpha=0.18, lw=0,
              zorder=1, label=r'$0.85d \pm 20\,\%$')
    c.axhline(H, color=F.INK, lw=0.9, ls=':', zorder=2)
    c.text(310, H + 28, 'member depth, 1000 mm', fontsize=F.FS_ANNOT,
           color=F.INK, va='bottom', ha='left', zorder=8)
    c.plot(xi, np.full_like(xi, z_code),
           **F.mk(F.KEY, 's', ls='--', open_=True, ms=4.6),
           label='constant lever arm, $0.85d$', zorder=4)
    c.plot(xi, zi, **F.mk(F.C[0], 'o', ms=4.6),
           label='lever arm from statics', zorder=5)
    xcross = float(np.interp(z_code, zi, xi))
    c.plot([xcross], [z_code], marker='o', ms=8.5, mfc='none', mec=F.INK,
           mew=1.2, zorder=7)
    lo, hi = float(np.nanmin(zi[xi > 400])), float(np.nanmax(zi))
    c.set_xlabel('$x$  (mm)')
    c.set_ylabel('lever arm  (mm)')
    c.set_xlim(290, 1010)
    c.set_ylim(-80, 1330)
    c.set_yticks([0, 200, 400, 600, 800, 1000, 1200])
    c.legend(loc='lower right')
    F.clean(c, grid=True)

    fig.canvas.draw()
    yt, yb = a.get_position().y1 + 0.020, b.get_position().y1 + 0.014
    F.fig_panel(fig, a, 'a', 'principal compression field', y=yt)
    F.fig_panel(fig, b, 'b', 'tie force and sectional prediction', y=yb)
    F.fig_panel(fig, c, 'c', 'lever arm required by statics', y=yb)
    F.save(fig, FIG / 'field.pdf')
    plt.close(fig)
    print(f'  implied arm {lo:.0f} to {hi:.0f} mm '
          f'({hi/max(lo,1e-9):.1f} times) across the shear span')


def _refined_argmin(y, t):
    """Minimizer of a sampled objective, refined by the vertex of the parabola
    through the grid minimum and its two neighbors."""
    i = int(np.clip(np.argmin(y), 1, len(t) - 2))
    y0, y1, y2 = y[i - 1], y[i], y[i + 1]
    return t[i] + 0.5 * (t[1] - t[0]) * (y0 - y2) / (y0 - 2 * y1 + y2)


def fig_observable():
    """Integrated and pointwise objectives on the same fields."""
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    from matplotlib.lines import Line2D
    C_T, C_P = F.C[0], F.KEY
    ST_T = dict(color=C_T, ls='-', marker='o', mfc=C_T, mec=C_T, mew=1.0)
    ST_P = dict(color=C_P, ls='--', marker='s', mfc='white', mec=C_P, mew=1.1)
    ST_M = dict(ls='none', marker='v', ms=8.0, mfc=C_P, mec='white', mew=0.8)
    trial, pw, tie = D['obs_trial'], D['obs_pw'], D['obs_tie']
    ths = D['obs_theta']
    amin = np.array([_refined_argmin(pw[m], trial) for m in range(len(ths))])
    fig = plt.figure(figsize=(F.FIG_W, 5.25))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.92], hspace=0.26,
                          wspace=0.36, left=0.085, right=0.975, top=0.990,
                          bottom=0.135)
    LW, MS = 1.6, 4.4

    a = fig.add_subplot(gs[0, 0])
    k = int(np.argmin(np.abs(ths - 0.20)))
    p = pw[k] / pw[k].max()
    t = np.abs(tie[k]) / np.abs(tie[k]).max()
    a.axvline(ths[k], color=F.INK, lw=1.0, zorder=2)
    a.plot(trial, t, lw=LW, ms=MS, markevery=4, zorder=4, **ST_T)
    a.plot(trial, p, lw=LW, ms=MS, markevery=4, zorder=4, **ST_P)
    pmin = float(np.interp(amin[k], trial, p))
    a.plot([amin[k]], [pmin], zorder=6, **ST_M)
    a.annotate('', xy=(ths[k], 1.08), xytext=(amin[k], 1.08),
               arrowprops=dict(arrowstyle='<->', lw=0.9, color=F.INK,
                               shrinkA=0, shrinkB=0))
    a.text(ths[k] + 0.012, 1.12,
           f'offset {100 * (amin[k] - ths[k]):.0f} % of section',
           fontsize=F.FS_ANNOT, ha='left', va='bottom', color=F.INK)
    a.text(ths[k] - 0.012, 1.12, r'imposed $\theta$', fontsize=F.FS_ANNOT,
           ha='right', va='bottom', color=F.INK)
    a.set_xlabel(r'trial section loss  $\hat\theta$')
    a.set_ylabel('objective, normalized')
    a.set_xlim(-0.02, 0.72)
    a.set_ylim(0.0, 1.28)
    a.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    F.clean(a, grid=True)

    b = fig.add_subplot(gs[0, 1])
    b.plot([0, 0.72], [0, 0.72], color=F.INK, lw=1.0, zorder=3)
    for x_, y_ in zip(ths, amin):
        b.plot([x_, x_], [x_, y_], color=C_P, lw=0.8, ls=':', zorder=2)
        b.text(x_ + 0.014, 0.5 * (x_ + y_), f'+{100 * (y_ - x_):.0f}',
               fontsize=F.FS_ANNOT, color=C_P, ha='left', va='center')
    b.plot(ths, amin, color=C_P, lw=LW, ls='--', zorder=4)
    b.plot(ths, amin, zorder=5, **ST_M)
    b.text(0.60, 0.555, '1:1', fontsize=F.FS_ANNOT, color=F.INK,
           ha='left', va='top', rotation=45, rotation_mode='anchor')
    b.set_xlabel(r'imposed section loss  $\theta$')
    b.set_ylabel(r'$\hat\theta$ at the minimum')
    b.set_xlim(-0.02, 0.72)
    b.set_ylim(0.0, 0.72)
    b.set_xticks([0, 0.2, 0.4, 0.6])
    b.set_yticks([0, 0.2, 0.4, 0.6])
    F.clean(b, grid=True)

    c = fig.add_subplot(gs[1, 0])
    sm = D['sens_map']
    nrm = sm / max(sm.max(), 1e-12)
    from scipy.interpolate import RegularGridInterpolator
    xc, yc = D['cx'][0, :], D['cy'][:, 0]
    itp = RegularGridInterpolator((yc, xc), nrm, bounds_error=False,
                                  fill_value=None)
    xf, yf = np.linspace(0, L, 201), np.linspace(0, H, 101)
    XF, YF = np.meshgrid(xf, yf)
    fine = np.clip(itp(np.column_stack([YF.ravel(), XF.ravel()])).reshape(XF.shape), 0, 1)
    lev = np.linspace(0.05, 1.0, 39)
    cf = c.contourf(XF, YF, fine, levels=lev, cmap='magma_r',
                    extend='neither', zorder=1)
    _beam(c)
    c.set_ylim(-70, H + 200)
    c.text(1985, BAND + 22, 'top of tie band', fontsize=F.FS_ANNOT, color=F.INK,
           ha='right', va='bottom')
    c.set_xlabel('$x$  (mm)')
    c.set_ylabel('$y$  (mm)')
    F.no_grid(c)
    cax = make_axes_locatable(c).append_axes('right', size='3.5%', pad=0.06)
    cb = fig.colorbar(cf, cax=cax, ticks=[0.05, 0.5, 1.0])
    cb.ax.set_yticklabels(['0', '0.5', '1'])
    cb.ax.tick_params(labelsize=F.FS_ANNOT, direction='in', length=2.5)
    cb.outline.set_linewidth(0.6)
    cb.solids.set_rasterized(False)
    cb.set_label('normalized sensitivity', fontsize=F.FS_ANNOT, labelpad=2)

    d = fig.add_subplot(gs[1, 1])
    gp = np.gradient(pw[k] / pw[k].max(), trial)
    gt = np.gradient(np.abs(tie[k]) / np.abs(tie[k]).max(), trial)
    d.axhline(0, color=F.INK, lw=0.8, zorder=2)
    d.plot(trial, gt, lw=LW, ms=MS, markevery=4, zorder=4, **ST_T)
    d.plot(trial, gp, lw=LW, ms=MS, markevery=4, zorder=4, **ST_P)
    zc_ = bracket_root(gp, trial)
    d.plot([zc_], [0.0], zorder=6, **ST_M)
    d.annotate(rf'$\hat\theta = {zc_:.2f}$', xy=(zc_, 0.0),
               xytext=(0.36, 0.50), fontsize=F.FS_ANNOT, color=C_P,
               ha='center', va='bottom',
               arrowprops=dict(arrowstyle='->', lw=0.8, color=C_P,
                               shrinkA=1, shrinkB=6))
    d.set_xlabel(r'trial section loss  $\hat\theta$')
    d.set_ylabel(r'slope  $\mathrm{d}J/\mathrm{d}\hat\theta$, normalized')
    d.set_xlim(-0.02, 0.72)
    d.set_ylim(-1.25, 0.85)
    F.clean(d, grid=True)

    hd = [Line2D([], [], lw=LW, ms=MS, label='integrated resultant', **ST_T),
          Line2D([], [], lw=LW, ms=MS, label='pointwise residual', **ST_P),
          Line2D([], [], label='minimum of the pointwise residual', **ST_M),
          Line2D([], [], color=F.INK, lw=1.0,
                 label='imposed section loss (1:1)')]
    F.fig_legend_below(fig, hd, ncol=2)

    F.panel(a, 'a'); F.panel(b, 'b'); F.panel(c, 'c'); F.panel(d, 'd')
    F.save(fig, FIG / 'observable_choice.pdf')
    plt.close(fig)
    dpp = (amin - ths) * 100
    sw = 100 * float((pw[k].max() - pw[k].min()) / pw[k].mean())
    tie_sw = 100 * float((np.nanmax(np.abs(tie[k])) - np.nanmin(np.abs(tie[k])))
                         / np.nanmean(np.abs(tie[k])))
    print(f'  pointwise minimizer displaced {dpp.min():.1f} to {dpp.max():.1f} pp '
          f'({", ".join(f"{v:.1f}" for v in dpp)}); swing {sw:.1f} % '
          f'against {tie_sw:.0f} % for the resultant; sign change at {zc_:.3f}')


def fig_reaction():
    """Bearing reaction distribution and its centroid."""
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(F.FIG_W, 4.75))
    gs = fig.add_gridspec(2, 2, wspace=0.28, hspace=0.30, left=0.085,
                          right=0.985, top=0.990, bottom=0.080)
    xs, rs = D['react_x'], D['react_r']
    xc = float((xs * rs).sum() / rs.sum())
    C_CEN = F.C[4]

    a = fig.add_subplot(gs[0, 0])
    a.plot([150, 350], [-182, -182], color='0.30', lw=5.0,
           solid_capstyle='butt', zorder=3)
    up = rs < 0
    a.bar(xs[~up], rs[~up], width=34, color=F.C[0], ec='white', lw=0.5,
          label='bearing', zorder=3)
    a.bar(xs[up], rs[up], width=34, color=F.KEY, ec='white', lw=0.5,
          label='uplift', zorder=3)
    a.axhline(0, color=F.INK, lw=0.8, zorder=2)
    a.axvline(250, color=F.GREY, ls='--', lw=1.2, zorder=2)
    a.axvline(xc, color=C_CEN, lw=2.0, zorder=4)
    a.axvline(350, color=F.INK, lw=1.4, ls=':', zorder=4)
    a.text(152, -160, 'bearing plate', fontsize=F.FS_ANNOT, color='0.30',
           ha='left', va='bottom', zorder=8)
    a.text(244, 120, 'plate center', fontsize=F.FS_ANNOT, color='0.40',
           rotation=90, ha='right', va='bottom', zorder=8)
    a.text(344, 520, 'plate inner edge', fontsize=F.FS_ANNOT, color=F.INK,
           rotation=90, ha='right', va='bottom', zorder=8,
           bbox=dict(fc='white', ec='none', pad=1.0, alpha=0.9))
    a.text(xc + 6, 40, f'reaction centroid, {xc:.0f} mm', fontsize=F.FS_ANNOT,
           color=C_CEN, rotation=90, ha='left', va='bottom', zorder=8)
    a.text(203, 60, f'uplift, {abs(rs[up].sum()):.0f} kN',
           fontsize=F.FS_ANNOT, color=F.KEY, rotation=90,
           ha='center', va='bottom', zorder=8)
    a.set_xlim(115, 425)
    a.set_ylim(-190, 1210)
    a.set_yticks([0, 200, 400, 600, 800, 1000, 1200])
    a.set_xticks([150, 200, 250, 300, 350, 400])
    a.set_xlabel('position on the bearing  (mm)')
    a.set_ylabel('nodal reaction  (kN)')
    a.legend(loc='upper left', bbox_to_anchor=(0.0, 0.875), handlelength=1.2)
    F.clean(a, grid=True)

    b = fig.add_subplot(gs[0, 1])
    cent, cth, cdl = D['cent'], D['cent_theta'], D['cent_delta']
    fam_d, mk_d = F.family_colors(len(cdl)), F.family_markers(len(cdl))
    b.axhline(250, color=F.GREY, ls='--', lw=1.2, zorder=2)
    b.text(2, 256, 'plate center', fontsize=F.FS_ANNOT, color='0.40')
    for j, dl in enumerate(cdl):
        b.plot(cth * 100, cent[:, j], **F.mk(fam_d[j], mk_d[j], ms=4.6),
               label=f'{dl:g}', zorder=4)
    b.set_xlabel('tie section loss  (%)')
    b.set_ylabel('centroid  (mm)')
    b.set_xticks([0, 10, 20, 30, 40])
    b.set_ylim(235, 412)
    b.legend(loc='center right', title='deflection (mm)',
             handlelength=1.6, labelspacing=0.25)
    F.clean(b)

    c = fig.add_subplot(gs[1, 0])
    xm = D['mom_x']
    sel = (xm > 260) & (xm < 1010)
    fld = np.abs(D['mom_int'][sel])
    m370, m250 = D['mom_a370'][sel], D['mom_a250'][sel]
    c.plot(xm[sel], m250, **F.mk(F.KEY, 's', ls='--', open_=True, ms=4.4),
           label='statics, reaction at plate center', zorder=4)
    c.plot(xm[sel], m370, **F.mk(C_CEN, '^', ls='-.', open_=True, ms=4.8,
                                 markevery=(1, 2)),
           label='statics, reaction at centroid', zorder=6)
    c.plot(xm[sel], fld, **F.mk(F.C[0], 'o', ms=4.4, markevery=(0, 2)),
           label='integrated field', zorder=5)
    xg = float(xm[sel][-2]); hi = float(m250[-2]); lo = float(fld[-2])
    c.annotate('', xy=(xg, hi), xytext=(xg, lo),
               arrowprops=dict(arrowstyle='<->', lw=0.9, color=F.INK,
                               shrinkA=4, shrinkB=4))
    c.annotate(f'{hi-lo:.0f} kN m', xy=(xg, 0.5 * (hi + lo)),
               xytext=(-10, 14), textcoords='offset points',
               fontsize=F.FS_ANNOT, color=F.INK, ha='right', va='bottom')
    c.set_xlabel('cut position  (mm)')
    c.set_ylabel('moment  (kN m)')
    c.legend(loc='lower right')
    c.set_ylim(-20, 430)
    c.set_yticks([0, 100, 200, 300, 400])
    c.set_xticks([300, 400, 500, 600, 700, 800, 900, 1000])
    F.clean(c, grid=True)

    d = fig.add_subplot(gs[1, 1])
    arms, arec = D['arm_a'], D['arm_rec']
    ths_a = D['cent_theta']
    for i, th in enumerate(ths_a):
        if not np.isfinite(arec[i]).any():
            continue
        col, mrk = F.family_color(th), F.family_marker(th)
        d.axhline(th, color=col, lw=0.7, ls=':', zorder=1)
        d.plot(arms, arec[i], color=col, lw=1.6, zorder=4,
               label=f'{th*100:.0f}')
        d.plot([350], [np.interp(350, arms, arec[i])], ls='none',
               **{k_: v_ for k_, v_ in F.mk(col, mrk, ms=5.2).items()
                  if k_ not in ('ls', 'lw')}, zorder=6)
    d.axvline(350, color=F.INK, lw=1.4, ls=':', zorder=2)
    d.axvline(250, color=F.GREY, lw=1.2, ls='--', zorder=2)
    d.text(354, 0.30, 'plate inner edge', fontsize=F.FS_ANNOT, color=F.INK,
           rotation=90, va='bottom', ha='left')
    d.text(246, 0.36, 'plate center', fontsize=F.FS_ANNOT, color='0.40',
           rotation=90, va='bottom', ha='right')
    d.annotate('', xy=(250, 0.635), xytext=(350, 0.635),
               arrowprops=dict(arrowstyle='<->', lw=0.9, color=F.KEY,
                               shrinkA=0, shrinkB=0))
    d.text(300, 0.648, '25 % of section', fontsize=F.FS_ANNOT,
           color=F.KEY, ha='center', va='bottom')
    d.set_xlabel('assumed position of the reaction  (mm)')
    d.set_ylabel(r'recovered  $\hat\theta$')
    d.set_xlim(235, 445)
    d.set_ylim(0, 0.70)
    hd = [Line2D([], [], **F.mk(F.family_color(t), F.family_marker(t),
                                ms=4.6), label=f'{t*100:.0f}')
          for t in ths_a if np.isfinite(arec[list(ths_a).index(t)]).any()]
    d.legend(handles=hd, loc='upper left', ncol=2, bbox_to_anchor=(0.10, 0.86),
             title='imposed loss (%)', handlelength=1.6, labelspacing=0.25,
             columnspacing=0.8, borderaxespad=0.6)
    F.clean(d, grid=True)

    F.panel(a, 'a'); F.panel(b, 'b'); F.panel(c, 'c')
    F.panel(d, 'd', where='upper right')
    F.save(fig, FIG / 'reaction_centroid.pdf')
    plt.close(fig)
    print(f'  centroid {D["cent"].min():.0f} to {D["cent"].max():.0f} mm '
          f'over the grid')


def fig_recovery():
    """Recovered section loss against the imposed value (left) and under the
    error models (right)."""
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(F.FIG_W, 5.35))
    gs = fig.add_gridspec(2, 2, hspace=0.28, wspace=0.28,
                          left=0.090, right=0.985, top=0.990, bottom=0.150)
    ths, grid, fc = D['rec_theta'], D['rec_grid'], D['rec_f']
    rec = D['rec']
    nm = D['nm_rec']
    nmsty = [('independent', 's', F.C[0], -0.010),
             ('correlated 150 mm', '^', F.KEY, 0.0),
             ('15 % gauges lost', 'D', F.C[1], 0.010)]
    fam = [F.family_color(t) for t in ths]
    fmk = [F.family_marker(t) for t in ths]

    a = fig.add_subplot(gs[0, 0])
    a.axhline(0, color=F.INK, lw=0.8, zorder=2)
    for i, th in enumerate(ths):
        if not np.isfinite(fc[i]).any():
            continue
        a.plot(grid, fc[i], lw=1.6, color=fam[i], marker=fmk[i], ms=4.2,
               mfc=fam[i], mec=fam[i], markevery=max(1, len(grid) // 8),
               zorder=4)
    for i, th in enumerate(ths):
        r = rec[i, 0, 0]
        if np.isfinite(r):
            a.plot([r], [0], marker=fmk[i], ms=7.0, mfc='white', mew=1.4,
                   mec=fam[i], ls='none', zorder=6)
    a.set_xlabel(r'trial section loss  $\hat\theta$')
    a.set_ylabel('couple minus required moment  (kN m)')
    fmin = min(float(np.nanmin(f)) for f in fc if np.isfinite(f).any())
    fmax = max(float(np.nanmax(f)) for f in fc if np.isfinite(f).any())
    a.set_ylim(fmin - 0.12 * (fmax - fmin), fmax + 0.30 * (fmax - fmin))
    a.set_xlim(-0.02, 0.72)
    a.set_xticks([0.0, 0.2, 0.4, 0.6])
    F.clean(a)

    b = fig.add_subplot(gs[0, 1])
    b.plot([-0.03, 0.46], [-0.03, 0.46], color=F.INK, lw=1.0, zorder=2)
    base = rec[:, 0, 0]
    b.plot(ths, base, ls='none', marker='o', ms=6.0, mfc='white',
           mec=F.INK, mew=1.3, zorder=6)
    for j, (lab, mk_, colr, dx) in enumerate(nmsty):
        m = np.nanmean(nm[j], axis=1)
        e = np.nanstd(nm[j], axis=1)
        b.errorbar(ths + dx, m, yerr=e, marker=mk_, ms=4.8, lw=1.2,
                   ls='none', capsize=2.2, color=colr, mfc=colr, mec=colr,
                   zorder=4)
    b.set_xlabel(r'imposed section loss  $\theta$')
    b.set_ylabel(r'recovered  $\hat\theta$')
    lo_b = min(-0.03, float(np.nanmin([np.nanmin(np.nanmean(nm[j], axis=1))
                                        for j in range(len(nmsty))])) - 0.04)
    b.set_xlim(-0.03, 0.46)
    b.set_ylim(lo_b, 0.46)
    F.clean(b)

    c = fig.add_subplot(gs[1, 0])
    rd, dl = D['rec_dl'], D['cent_delta']
    c.axhline(0, color=F.INK, lw=0.8, zorder=2)
    for i, th in enumerate(ths):
        if not np.isfinite(rd[i]).any():
            continue
        c.plot(dl, (rd[i] - th) * 100, **F.mk(fam[i], fmk[i], ms=4.6),
               zorder=4)
    errs = np.concatenate([(rd[i] - th) * 100 for i, th in enumerate(ths)
                           if np.isfinite(rd[i]).any()])
    errs = errs[np.isfinite(errs)]
    ylo = 5.0 * np.floor((errs.min() - 3.5) / 5.0)
    yhi = max(2.5, errs.max() + 4.0)
    c.set_xlabel('deflection at measurement  (mm)')
    c.set_ylabel('error  (% of section)')
    c.set_xlim(0.5, 7.5)
    c.set_xticks([1, 2, 3, 4, 5, 6, 7])
    c.set_ylim(ylo, yhi)
    F.clean(c)

    d = fig.add_subplot(gs[1, 1])
    bias = np.abs(base - ths) * 100
    shift = np.full((len(nmsty), len(ths)), np.nan)
    for j in range(len(nmsty)):
        for i in range(len(ths)):
            if np.isfinite(base[i]):
                shift[j, i] = np.nanmean(np.abs(nm[j, i] - base[i])) * 100
    idx = np.arange(len(ths))
    step = 0.19
    d.vlines(idx - 1.5 * step, 0, bias, color=F.INK, lw=1.3)
    d.plot(idx - 1.5 * step, bias, ls='none', marker='o', ms=5.6,
           mfc=F.INK, mec=F.INK)
    for j, (lab, mk_, colr, dx) in enumerate(nmsty):
        xx = idx + (j - 0.5) * step
        d.vlines(xx, 0, shift[j], color=colr, lw=1.3)
        d.plot(xx, shift[j], ls='none', marker=mk_, ms=5.4, color=colr,
               mfc=colr, mec=colr)
    d.set_xticks(idx)
    d.set_xticklabels([f'{t*100:.0f}' for t in ths])
    d.set_xlim(-0.55, 4.55)
    d.set_xlabel('imposed section loss  (%)')
    d.set_ylabel('error  (% of section)')
    top = max(float(np.nanmax(bias)), float(np.nanmax(shift)))
    d.set_ylim(0, 1.18 * top)
    F.clean(d)

    yb = F.below_axes(fig, [c, d])
    hl = [Line2D([], [], **F.mk(fam[i], fmk[i], ms=4.6),
                 label=f'{th*100:.0f} %') for i, th in enumerate(ths)]
    pa = c.get_position()
    lg1 = fig.legend(handles=hl, loc='upper center', ncol=5,
                     bbox_to_anchor=(0.5 * (pa.x0 + pa.x1), yb),
                     title='imposed section loss', fontsize=F.FS_LEGEND,
                     handlelength=1.6, columnspacing=0.9)
    hr = [Line2D([], [], color=F.INK, lw=1.0, label='1:1'),
          Line2D([], [], ls='none', marker='o', ms=6.0, mfc='white',
                 mec=F.INK, mew=1.3, label='noise-free'),
          Line2D([], [], ls='none', marker='o', ms=5.6, mfc=F.INK,
                 mec=F.INK, label='systematic bias')]
    hr += [Line2D([], [], ls='-', lw=1.2, marker=mk_, ms=4.8, color=colr,
                  mfc=colr, mec=colr, label=lab)
           for lab, mk_, colr, dx in nmsty]
    pd = d.get_position()
    lg2 = fig.legend(handles=hr, loc='upper center', ncol=3,
                     bbox_to_anchor=(0.5 * (pd.x0 + pd.x1), yb),
                     fontsize=F.FS_LEGEND, handlelength=1.6,
                     columnspacing=0.9)
    for lg in (lg1, lg2):
        lg.get_frame().set_linewidth(0.6)

    F.panel(a, 'a'); F.panel(b, 'b'); F.panel(c, 'c'); F.panel(d, 'd')
    F.save(fig, FIG / 'recovery.pdf')
    plt.close(fig)
    mx = [float(np.nanmax(shift[j])) for j in range(len(nmsty))]
    print(f'  bias {np.nanmin(bias):.1f} to {np.nanmax(bias):.1f} pp; '
          f'error due to 5 % noise at most: independent {mx[0]:.1f} pp, '
          f'correlated {mx[1]:.1f} pp, dropout {mx[2]:.1f} pp')


if __name__ == '__main__':
    fig_field(); fig_observable(); fig_reaction(); fig_recovery()
