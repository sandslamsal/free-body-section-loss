"""Crack spacing estimated from the strain peaks of the control beam BS-C.

The value used is the median spacing of adjacent local maxima (prominence above
50 microstrain, 0.2 to 1.8 m) of the published BS-C nylon profile at 60 kN
(fig9_pub), rounded to 10 mm; the other digitized renderings at 60 and 100 kN
are evaluated for comparison.

Reads validation/davis2017/digitized/<figure>.json.
Writes validation/davis2017/crack_spacing.json and crack_spacing.log.

Run:  cd validation/davis2017 && python crack_spacing.py
"""
import json
import numpy as np
from scipy.signal import find_peaks
import analysis_common as C

rows = []
out = {}
for fig in ['fig9_pub', 'fig10_pub', 'fig5_pub', 'fig4.30_thesis', 'fig4.31_thesis']:
    for load in (60, 100):
        cv = C.curve(fig, 'BS-C_%d' % load)
        m = (cv['gx'] >= 0.2 - 1e-9) & (cv['gx'] <= 1.8 + 1e-9)
        x, e = cv['gx'][m], cv['ge'][m]
        pk, _ = find_peaks(e, prominence=50.0)
        xp = x[pk]
        sp = np.diff(xp)
        med = float(np.median(sp)) if len(sp) else float('nan')
        out['%s/BS-C_%d' % (fig, load)] = {'peaks_m': [round(float(v), 3) for v in xp],
                                           'spacings_m': [round(float(v), 3) for v in sp],
                                           'median_m': round(med, 3), 'mean_m': round(float(np.mean(sp)), 3)}
        rows.append('%-16s BS-C %3d kN  peaks at %s\n%36s spacings %s  median %.3f m  mean %.3f m' % (
            fig, load, ' '.join('%.2f' % v for v in xp), '', ' '.join('%.2f' % v for v in sp), med, np.mean(sp)))
rule = out['fig9_pub/BS-C_60']['median_m']
s = round(rule, 2)
res = {'rule': 'median peak spacing, BS-C nylon 60 kN, article Fig 9, 0.2-1.8 m, prominence > 50 ue, rounded to 10 mm',
       'crack_spacing_m': s, 'stirrup_spacing_m': 0.150, 'all': out,
       'source_statement': 'none: neither the article nor the thesis states a crack spacing (text search logged in check_source.log)'}
json.dump(res, open('crack_spacing.json', 'w'), indent=1)
txt = '\n'.join(rows) + '\n\nRULE VALUE (article Fig 9, 60 kN): s = %.2f m (median %.3f m); stirrup spacing 0.150 m.\n' % (s, rule)
open('crack_spacing.log', 'w').write(txt)
print(txt)
