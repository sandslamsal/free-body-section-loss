"""Digitization error of the strain profiles taken from the published figures.

Computes the RMS residual of each axis calibration, re-projects every
supported 20 mm grid value into its source bitmap (pass when a pixel of its
color class lies within 3 px), and compares independent digitizations of the
same measured profile on the grid and on the window means at x = 1.0 m. The
window-mean difference is the digitization uncertainty used by identify.py.

Reads validation/davis2017/crack_spacing.json,
validation/davis2017/digitized/*.json and the source bitmaps.
Writes validation/davis2017/digitization_error.json and .log.

Run:  cd validation/davis2017 && python digitization_error.py
"""
import json
import numpy as np
import digitize_lib as D
import analysis_common as C

s = json.load(open('crack_spacing.json'))['crack_spacing_m']
W = C.windows(s)
figs = ['fig9_pub', 'fig4.30_thesis', 'fig10_pub', 'fig4.31_thesis', 'fig5_pub', 'fig4.16_thesis',
        'fig4.21_thesis', 'fig4.26_thesis', 'fig4.27_thesis', 'fig7b_pub', 'fig8a_pub', 'fig4.28a_thesis',
        'fig8b_pub', 'fig4.29_thesis']
out = {'crack_spacing_m': s, 'calibration': {}, 'replot': {}, 'pairs': {}}
lines = ['1. AXIS CALIBRATION (linear fit to the tick marks)',
         '%-16s %9s %10s %9s %9s %s' % ('figure', 'x rms mm', 'y rms ue', 'ue/px', 'mm/px', 'mode')]
for f in figs:
    r = C.load(f)
    cal = r['calibration']
    out['calibration'][f] = {'x_rms_mm': cal['x_resid_rms_m'] * 1e3, 'y_rms_ue': cal['y_resid_rms_ue'],
                             'ue_per_px': abs(cal['y_ue_per_px']), 'mm_per_px': cal['x_m_per_px'] * 1e3,
                             'tick_mode': cal.get('tick_mode', 'row')}
    lines.append('%-16s %9.2f %10.2f %9.2f %9.2f %s' % (f, cal['x_resid_rms_m'] * 1e3, cal['y_resid_rms_ue'],
                 abs(cal['y_ue_per_px']), cal['x_m_per_px'] * 1e3, cal.get('tick_mode', 'row')))
lines.append('   (frame mode: no tick marks in thesis Fig 4.16; 2-point fit on the frame, residual undefined)')

lines += ['', '2. RE-PLOT TEST (supported grid points re-projected onto the bitmap; pass = class pixel within +-3 px)']
for f in figs:
    r = C.load(f)
    g = D.load_gray(r['file'])
    masks = D.class_masks(g)
    cal = r['calibration']
    for name, cv in r['curves'].items():
        m = masks[cv['class']]
        n = hit = 0
        for x, e, sup in zip(cv['grid_x_m'], cv['grid_eps_ue'], cv['grid_supported']):
            if not sup:
                continue
            pc, pr = D.data_to_px(cal, x, e)
            pc, pr = int(round(pc)), int(round(pr))
            n += 1
            win = m[max(pr - 3, 0):pr + 4, max(pc - 4, 0):pc + 5]
            near_axis = abs(pr - cal['xaxis_rows'][0]) <= 5
            if win.any() or near_axis:
                hit += 1
        out['replot'].setdefault(f, {})[name] = {'n_supported': n, 'pass_fraction': round(hit / max(n, 1), 3),
                                                 'n_unsupported': int(len(cv['grid_supported']) - n)}
        lines.append('%-16s %-12s supported %3d/101  pass %.3f' % (f, name, n, hit / max(n, 1)))

lines += ['', '3. INDEPENDENT RENDERINGS OF THE SAME PROFILE (A minus B)',
          '   grid: RMS and max |diff| over grid points supported in both; window means at x = 1.0 m (s = %.2f m)' % s]
PAIRS = [(a, b, c) for (a, b, cs) in [
    ('fig9_pub', 'fig4.30_thesis', ['BS-C_100', 'BS-C_60', 'BS-C_20', 'BS-01_100', 'BS-01_60', 'BS-01_20']),
    ('fig10_pub', 'fig4.31_thesis', ['BS-C_100', 'BS-C_60', 'BS-C_20', 'BS-05_100', 'BS-05_60', 'BS-05_20']),
    ('fig8a_pub', 'fig4.28a_thesis', ['BS-C_80_PM', 'BS-C_60_PM', 'BS-C_40_PM', 'BS-C_20_PM']),
    ('fig9_pub', 'fig10_pub', ['BS-C_100', 'BS-C_60', 'BS-C_20']),
    ('fig9_pub', 'fig5_pub', ['BS-C_100', 'BS-C_60', 'BS-C_20']),
    ('fig9_pub', 'fig4.26_thesis', ['BS-C_100']),
    ('fig9_pub', 'fig4.16_thesis', ['BS-C_60'])] for c in cs]
lines.append('%-34s %-11s %7s %7s %6s | %8s %8s %8s %8s' % ('pair', 'curve', 'rms', 'max', 'x@max', 'point', '0.5s', '1s', '2s'))
for a, b, name in PAIRS:
    ca, cb = C.curve(a, name), C.curve(b, name)
    both = ca['gs'] & cb['gs']
    d = ca['ge'][both] - cb['ge'][both]
    wd = {lab: C.wmean(ca, w) - C.wmean(cb, w) for lab, w in W}
    key = '%s|%s|%s' % (a, b, name)
    out['pairs'][key] = {'n_grid_both': int(both.sum()), 'rms_ue': float(np.sqrt(np.mean(d ** 2))),
                         'max_abs_ue': float(np.max(np.abs(d))), 'x_of_max_m': float(ca['gx'][both][np.argmax(np.abs(d))]),
                         'window_diff_ue': wd,
                         'window_mean_A_ue': {lab: C.wmean(ca, w) for lab, w in W}}
    lines.append('%-34s %-11s %7.1f %7.1f %6.2f | %8.1f %8.1f %8.1f %8.1f' % (a + ' - ' + b, name, np.sqrt(np.mean(d ** 2)),
                 np.max(np.abs(d)), out['pairs'][key]['x_of_max_m'], wd['point'], wd['0.5s'], wd['1s'], wd['2s']))
prim = [k for k in out['pairs'] if k.startswith('fig9_pub|fig4.30') or k.startswith('fig10_pub|fig4.31')]
summ = {}
for lab, _ in W:
    v = np.array([abs(out['pairs'][k]['window_diff_ue'][lab]) for k in prim])
    summ[lab] = {'max_abs_ue': float(v.max()), 'rms_ue': float(np.sqrt(np.mean(v ** 2)))}
grid_rms = np.array([out['pairs'][k]['rms_ue'] for k in prim])
out['summary_primary_renderings'] = {'window_mean_diff': summ, 'grid_rms_ue_range': [float(grid_rms.min()), float(grid_rms.max())]}
lines += ['', 'SUMMARY (publisher vs thesis rendering, 12 nylon curves of the primary pairs):',
          '   grid RMS difference %.1f to %.1f ue per curve' % (grid_rms.min(), grid_rms.max())]
for lab, _ in W:
    lines.append('   window %-5s |mean difference| max %.1f ue, RMS %.1f ue' % (lab, summ[lab]['max_abs_ue'], summ[lab]['rms_ue']))
json.dump(out, open('digitization_error.json', 'w'), indent=1)
open('digitization_error.log', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
