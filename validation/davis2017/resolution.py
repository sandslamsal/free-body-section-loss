"""Resolution of the published strain data against the weighed section loss.

Collects from identify.json the digitization floor and the repeat-scan and
null-test values at the 1 s and 2 s windows, and compares them with the
strain change the weighed losses of 1.2 and 4.0 % would produce and with
the recovered values, at 60 and 100 kN only (at 20 kN the control is only
at first cracking).

Reads validation/davis2017/identify.json.
Writes validation/davis2017/resolution.json and .log.

Run:  cd validation/davis2017 && python resolution.py
"""
import json
import numpy as np

R = json.load(open('identify.json'))['rows']
def sel(i, **kw):
    return [r for r in R if r['id'] == i and all(r[k] == v for k, v in kw.items())]
wins = ['1s', '2s']
dig = max(r['digitization_unc_pct'] for r in sel('P') if r['load_kN'] in (60, 100))
rep = [r['theta_hat_pct'] for r in sel('R') if r['window'] in wins]
nul = [r['theta_hat_pct'] for r in sel('N') if r['window'] in wins]
out = {'digitization_floor_pp': dig,
       'repeat_scan_theta_pct_1s_2s': rep, 'sister_beam_null_theta_pct_1s_2s': nul,
       'expected_strain_increase_pct': {'BS-01 (1.2 %)': round(100 * (1 / (1 - 0.012) - 1), 2), 'BS-05 (4.0 %)': round(100 * (1 / (1 - 0.040) - 1), 2),
                                        'bar extremes 1.1 / 4.2 %': [round(100 * (1 / (1 - 0.011) - 1), 2), round(100 * (1 / (1 - 0.042) - 1), 2)]},
       'recovered_theta_pct': {}}
for beam in ('BS-01', 'BS-05'):
    v = [r['theta_hat_pct'] for r in sel('P', beam=beam) if r['load_kN'] in (60, 100)]
    v12 = [r['theta_hat_pct'] for r in sel('P', beam=beam) if r['load_kN'] in (60, 100) and r['window'] in wins]
    out['recovered_theta_pct'][beam] = {'all_windows_60_100kN': [min(v), max(v)], '1s_2s_60_100kN': [min(v12), max(v12)]}
fac = 2300.0 / 2100.0
out['exposed_length_correction'] = {'factor_lower_bound': round(fac, 3),
                                    'BS-01_local_pct_lower_bound': round(1.2 * fac, 2), 'BS-05_local_pct_lower_bound': round(4.0 * fac, 2),
                                    'BS-01_bar_range_pct': [round(1.1 * fac, 2), round(1.3 * fac, 2)], 'BS-05_bar_range_pct': [round(3.9 * fac, 2), round(4.2 * fac, 2)]}
out['reading_100kN_over_ultimate'] = {'BS-01': round(100 / 136.1, 3), 'BS-05': round(100 / 108.2, 3)}
floor = max(abs(x) for x in nul + rep)
ratios = []
for beam, w in (('BS-01', 1.2), ('BS-05', 4.0)):
    ratios += [abs(x) / w for x in out['recovered_theta_pct'][beam]['all_windows_60_100kN']]
out['abs_recovered_over_weighed'] = [round(min(ratios), 1), round(max(ratios), 1)]
out['combined_floor_pp'] = round(float(np.sqrt(dig ** 2 + max(abs(x) for x in rep) ** 2 + max(abs(x) for x in nul) ** 2)), 2)
out['verdict'] = ('NOT RESOLVABLE. A 1.2 %% loss raises the bar strain by 1.2 %% and a 4.0 %% loss by 4.2 %%. Two controls that both have '
                  'zero loss already differ by %.1f to %.1f %% (sister-beam null test, 1s/2s windows), and two scans of one beam at one nominal load by '
                  '%.1f to %.1f %%; digitization adds at most %.2f pp. The recovered values (%.1f to %.1f %% for BS-01, %.1f to %.1f %% for BS-05 at 60-100 kN, '
                  'all windows) have the wrong sign and are %.1f to %.1f times the weighed loss in magnitude: at equal load the corroded bars read LOWER strain at midspan, '
                  'so the sister-control lever arm does not carry over. (The null test pairs the long-sleeve control with the short-sleeve one, '
                  'the only two zero-loss beams, so it mixes beam-to-beam scatter with the sleeve effect; no same-series zero-loss pair exists to separate them.)' % (
                      min(nul), max(nul), min(rep), max(rep), dig,
                      *out['recovered_theta_pct']['BS-01']['all_windows_60_100kN'], *out['recovered_theta_pct']['BS-05']['all_windows_60_100kN'],
                      *out['abs_recovered_over_weighed']))
json.dump(out, open('resolution.json', 'w'), indent=1)
txt = json.dumps(out, indent=1)
open('resolution.log', 'w').write(txt + '\n')
print(txt)
