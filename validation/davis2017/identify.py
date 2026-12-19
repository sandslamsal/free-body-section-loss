"""Section loss of corroded bars recovered from the published fiber strain.

theta_hat = 1 - eps_ref / eps_test, where eps is the fiber strain averaged
over a window centered at x = 1.000 m (point, 0.5 s, 1 s, 2 s; s the crack
spacing) and the reference is the control beam of the same sleeve series at
the same load. Rows: P primary pairs, N null test of the two controls, R
repeat scan, S1a and S1b references interpolated or scaled to 80 kN, S2
polyimide fiber with and without dropouts. The digitization uncertainty is
d_theta = (1 - theta_hat) sqrt((d_ref/eps_ref)^2 + (d_test/eps_test)^2).

Reads validation/davis2017/crack_spacing.json,
validation/davis2017/digitization_error.json,
validation/davis2017/digitized/*.json.
Writes validation/davis2017/identify.json and .log.

Run:  cd validation/davis2017 && python identify.py
"""
import json
import numpy as np
import analysis_common as C

S = json.load(open('crack_spacing.json'))['crack_spacing_m']
W = C.windows(S)
DE = json.load(open('digitization_error.json'))['pairs']
WEIGHED = {'BS-01': (1.3, 1.1, 1.2), 'BS-05': (4.2, 3.9, 4.0), 'BL-01': (1.3, 1.5, 1.4), 'BL-05': (4.0, 3.5, 3.8),
           'BS-C': (0.0, 0.0, 0.0), 'BL-C': (0.0, 0.0, 0.0)}
D_FLOOR = 2.0


def dig_err(key_pair, name, lab):
    k = '%s|%s' % (key_pair, name)
    if k in DE:
        return max(abs(DE[k]['window_diff_ue'][lab]), D_FLOOR)
    return D_FLOOR


def row(rid, test_name, test_cv, ref_cv, load, lab, w, weighed, d_test, d_ref, note='', mask=None):
    if mask is None:
        et, er = C.wmean(test_cv, w), C.wmean(ref_cv, w)
    else:
        et, er = mask(test_cv, ref_cv, w)
    th = 1.0 - er / et
    dth = (1.0 - th) * np.sqrt((d_ref / er) ** 2 + (d_test / et) ** 2)
    return {'id': rid, 'beam': test_name, 'load_kN': load, 'window': lab, 'window_m': round(w, 3),
            'eps_test_ue': round(et, 1), 'eps_ref_ue': round(er, 1), 'theta_hat_pct': round(100 * th, 2),
            'digitization_unc_pct': round(100 * dth, 2),
            'weighed_barA_pct': weighed[0], 'weighed_barB_pct': weighed[1], 'weighed_avg_pct': weighed[2],
            'error_vs_weighed_avg_pp': round(100 * th - weighed[2], 2),
            'strain_change_expected_from_weighed_avg_pct': round(100 * (1.0 / (1 - weighed[2] / 100.0) - 1), 2),
            'strain_change_observed_pct': round(100 * (et / er - 1), 2), 'note': note}


rows = []
for beam, fig, thesis in [('BS-01', 'fig9_pub', 'fig4.30_thesis'), ('BS-05', 'fig10_pub', 'fig4.31_thesis')]:
    for L in (20, 60, 100):
        t = C.curve(fig, '%s_%d' % (beam, L))
        ref = C.bsc_consensus(L)
        own = C.curve(fig, 'BS-C_%d' % L)
        for lab, w in W:
            dt = dig_err('%s|%s' % (fig, thesis), '%s_%d' % (beam, L), lab)
            dr = dig_err('%s|%s' % (fig, thesis), 'BS-C_%d' % L, lab)
            rows.append(row('P', beam, t, ref, L, lab, w, WEIGHED[beam], dt, dr))
            rows.append(row('P-own', beam, t, own, L, lab, w, WEIGHED[beam], dt, dr, note='BS-C traced in the same figure'))
for fig in ('fig4.26_thesis', 'fig4.21_thesis'):
    t, ref = C.curve(fig, 'BL-C_100'), C.curve(fig, 'BS-C_100')
    for lab, w in W:
        rows.append(row('N', 'BL-C', t, ref, 100, lab, w, WEIGHED['BL-C'], D_FLOOR, D_FLOOR, note='null test, %s' % fig))
for fig in ('fig4.21_thesis', 'fig7b_pub'):
    t = C.curve(fig, 'BS-C_100')
    for lab, w in W:
        rows.append(row('R', 'BS-C', t, C.bsc_consensus(100), 100, lab, w, WEIGHED['BS-C'], D_FLOOR, D_FLOOR,
                        note='repeat scan: %s BS-C 100 kN vs Figs 5/9/10 BS-C 100 kN' % fig))
c60, c100 = C.bsc_consensus(60), C.bsc_consensus(100)
bsc80 = C.grid_curve(c60['gx'], 0.5 * (c60['ge'] + c100['ge']), 'BS-C_80 interpolated')
t = C.curve('fig4.27_thesis', 'BS-01_80')
for lab, w in W:
    rows.append(row('S1a', 'BS-01', t, bsc80, 80, lab, w, WEIGHED['BS-01'], D_FLOOR, D_FLOOR,
                    note='reference interpolated in load (deviation: no BS-C reading at 80 kN published)'))
t = C.curve('fig4.27_thesis', 'BL-01_80')
for fig in ('fig4.26_thesis', 'fig4.21_thesis'):
    b = C.curve(fig, 'BL-C_100')
    bl80 = {'x': b['x'], 'eps': 0.8 * b['eps']}
    for lab, w in W:
        rows.append(row('S1b', 'BL-01', t, bl80, 80, lab, w, WEIGHED['BL-01'], D_FLOOR, D_FLOOR,
                        note='reference = 0.8 x BL-C 100 kN (%s) (deviation: no BL-C reading at 80 kN published)' % fig))
scal = {lab: round(100 * (C.wmean(c60, w) / (0.6 * C.wmean(c100, w)) - 1), 2) for lab, w in W}
def dropout_mask(test_cv, ref_cv, w):
    a, b = 1.0 - w / 2, 1.0 + w / 2
    xs = np.linspace(a, b, max(int(round((b - a) / 0.0005)) + 1, 1)) if w > 0 else np.array([1.0])
    et = np.interp(xs, test_cv['x'], test_cv['eps']); er = np.interp(xs, ref_cv['x'], ref_cv['eps'])
    keep = ~((et < 20.0) & (er > 300.0))
    if not keep.any():
        return float('nan'), float('nan')
    return float(np.mean(et[keep])), float(np.mean(er[keep]))
for beam, fig, loads in [('BS-01', 'fig8b_pub', (20, 40, 60, 80)), ('BS-05', 'fig4.29_thesis', (20, 40))]:
    for L in loads:
        t = C.curve(fig, '%s_%d_PM' % (beam, L)); ref = C.curve('fig8a_pub', 'BS-C_%d_PM' % L)
        for lab, w in W:
            dr = dig_err('fig8a_pub|fig4.28a_thesis', 'BS-C_%d_PM' % L, lab)
            rows.append(row('S2', beam, t, ref, L, lab, w, WEIGHED[beam], D_FLOOR, dr, note='polyimide, as plotted'))
            rows.append(row('S2-drop', beam, t, ref, L, lab, w, WEIGHED[beam], D_FLOOR, dr,
                            note='polyimide, dropouts (<20 ue where control >300 ue) removed', mask=dropout_mask))

out = {'crack_spacing_m': S, 'windows_m': {lab: w for lab, w in W}, 'rows': rows,
       'S1b_scaling_check_on_BS-C_pct': scal,
       'not_identifiable': {'BL-05': 'no strain profile published (article or thesis)'}}
json.dump(out, open('identify.json', 'w'), indent=1)

L = ['IDENTIFICATION (protocol.json). theta_hat = 1 - eps_ref/eps_test, window centred at x = 1.000 m, s = %.2f m' % S,
     'windows: point = value at 1.000 m; 0.5s = %.3f m; 1s = %.3f m; 2s = %.3f m' % (0.5 * S, S, 2 * S),
     'weighed loss (Table 1): BS-01 A 1.3 / B 1.1 / avg 1.2 %; BS-05 A 4.2 / B 3.9 / avg 4.0 %; BL-01 A 1.3 / B 1.5 / avg 1.4 %',
     'err_pp = theta_hat minus the weighed average loss; +-dig = digitization uncertainty of theta_hat (pp)']
hdr = '%-7s %-6s %5s %-6s %9s %9s %10s %7s %8s | %s' % ('id', 'beam', 'kN', 'window', 'eps_test', 'eps_ref', 'theta_hat%', '+-dig', 'err_pp', 'note')
for gid in ['P', 'P-own', 'N', 'R', 'S1a', 'S1b', 'S2', 'S2-drop']:
    L += ['', hdr]
    for r in [r for r in rows if r['id'] == gid]:
        L.append('%-7s %-6s %5d %-6s %9.1f %9.1f %10.2f %7.2f %8.2f | %s' % (r['id'], r['beam'], r['load_kN'], r['window'], r['eps_test_ue'],
                 r['eps_ref_ue'], r['theta_hat_pct'], r['digitization_unc_pct'], r['error_vs_weighed_avg_pp'], r['note']))
L += ['', 'S1b reference check on BS-C: eps(60 kN) / (0.6 eps(100 kN)) - 1 = %s %%' % scal,
      'BL-05: not identifiable (no strain profile published).']
open('identify.log', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
