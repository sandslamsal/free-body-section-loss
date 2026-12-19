"""Digitization of the Davis (2017) strain figures.

Each entry of FIGS gives the source bitmap, the axis tick values, the label
rectangles and arrow segments to mask, and the curves of each color class from
top to bottom with a seed point.

Reads validation/davis2017/img/ (source bitmaps named in FIGS).
Writes validation/davis2017/digitized/<fig>.json,
validation/davis2017/overlays/<fig>.pdf.

Run:  cd validation/davis2017 && python digitize_all.py [fig ...]
"""
import sys, json
import digitize_lib as D

XT = [round(0.2 * i, 1) for i in range(11)]
A = D.arrow


def varrow(x, y0, y1, hx=None, hw=3, hwh=5):
    """Mask segments (x0, y0, x1, y1, half-width), in pixels, of a bent
    label arrow: shaft at x from y0 to the tip y1, stub to hx at y0."""
    s = [(x, y0, x, y1, hw), (x, y1 - 10, x, y1, hwh)]
    if hx is not None:
        s.append((x, y0, hx, y0, hw))
    return s


FIGS = {
    'fig9_pub': {'file': 'img/els_gr9_lrg.jpg', 'xticks': XT, 'yticks': [2500, 2000, 1500, 1000, 500, 0],
        'mask_rects': [(378, 165, 666, 213), (1133, 154, 1440, 202), (230, 448, 496, 496),
                       (1303, 442, 1586, 491), (588, 754, 855, 800), (946, 754, 1231, 800)],
        'mask_segs': A(519, 222, 660, 367) + A(1274, 217, 1113, 411) + A(828, 400, 828, 467) +
                     A(356, 500, 482, 728) + A(1447, 502, 1336, 798) + A(709, 798, 772, 881) +
                     A(1086, 798, 1050, 920),
        'curves': [{'name': 'BS-C_100', 'class': 'black', 'seed': (1.0, 2170)},
                   {'name': 'BS-C_60', 'class': 'black', 'seed': (1.0, 1350)},
                   {'name': 'BS-C_20', 'class': 'black', 'seed': (1.0, 440)},
                   {'name': 'BS-01_100', 'class': 'grey', 'seed': (1.0, 1775)},
                   {'name': 'BS-01_60', 'class': 'grey', 'seed': (1.0, 1080)},
                   {'name': 'BS-01_20', 'class': 'grey', 'seed': (1.0, 205)}]},
    'fig4.30_thesis': {'file': 'img/thesis_p125_0.png', 'xticks': XT, 'yticks': [2500, 2000, 1500, 1000, 500, 0],
        'mask_rects': [(584, 52, 672, 79), (584, 211, 656, 237), (584, 401, 656, 427)],
        'mask_segs': varrow(561, 64, 101, 584) + varrow(561, 224, 255, 584) + varrow(561, 414, 442, 584),
        'curves': [{'name': 'BS-C_100', 'class': 'black', 'seed': (1.0, 2170)},
                   {'name': 'BS-C_60', 'class': 'black', 'seed': (1.0, 1350)},
                   {'name': 'BS-C_20', 'class': 'black', 'seed': (1.0, 440)},
                   {'name': 'BS-01_100', 'class': 'grey', 'seed': (1.0, 1775)},
                   {'name': 'BS-01_60', 'class': 'grey', 'seed': (1.0, 1080)},
                   {'name': 'BS-01_20', 'class': 'grey', 'seed': (1.0, 205)}]},
    'fig10_pub': {'file': 'img/els_gr10_lrg.jpg', 'xticks': XT, 'yticks': [2500, 2000, 1500, 1000, 500, 0],
        'mask_rects': [(387, 86, 679, 136), (1145, 75, 1455, 125), (259, 441, 527, 492),
                       (1317, 364, 1600, 414), (637, 739, 903, 786), (961, 764, 1244, 814)],
        'mask_segs': A(533, 144, 697, 353) + A(1291, 124, 1163, 426) + A(399, 489, 588, 696) +
                     A(1460, 422, 1321, 817) + A(722, 794, 791, 867) + A(1097, 820, 1063, 931),
        'curves': [{'name': 'BS-C_100', 'class': 'black', 'seed': (1.0, 2170)},
                   {'name': 'BS-C_60', 'class': 'black', 'seed': (1.0, 1350)},
                   {'name': 'BS-C_20', 'class': 'black', 'seed': (1.0, 440)},
                   {'name': 'BS-05_100', 'class': 'grey', 'seed': (1.0, 1780)},
                   {'name': 'BS-05_60', 'class': 'grey', 'seed': (1.0, 1050)},
                   {'name': 'BS-05_20', 'class': 'grey', 'seed': (1.0, 100)}]},
    'fig4.31_thesis': {'file': 'img/thesis_p127_0.png', 'xticks': XT, 'yticks': [2500, 2000, 1500, 1000, 500, 0],
        'mask_rects': [(627, 52, 710, 77), (627, 210, 698, 235), (627, 398, 698, 423)],
        'mask_segs': varrow(602, 62, 97, 626) + varrow(602, 218, 249, 626) + varrow(602, 407, 438, 626),
        'curves': [{'name': 'BS-C_100', 'class': 'black', 'seed': (1.0, 2170)},
                   {'name': 'BS-C_60', 'class': 'black', 'seed': (1.0, 1350)},
                   {'name': 'BS-C_20', 'class': 'black', 'seed': (1.0, 440)},
                   {'name': 'BS-05_100', 'class': 'grey', 'seed': (1.0, 1780)},
                   {'name': 'BS-05_60', 'class': 'grey', 'seed': (1.0, 1050)},
                   {'name': 'BS-05_20', 'class': 'grey', 'seed': (1.0, 100)}]},
    'fig5_pub': {'file': 'img/els_gr5_lrg.jpg', 'xticks': XT, 'yticks': [5000 - 500 * i for i in range(11)],
        'mask_rects': [(845, 45, 992, 87), (839, 470, 980, 511), (850, 618, 970, 657), (852, 774, 973, 814),
                       (856, 857, 973, 895)],
        'curves': [{'name': 'BS-C_137', 'class': 'black', 'seed': (0.8, 2780)},
                   {'name': 'BS-C_100', 'class': 'black', 'seed': (1.0, 2170)},
                   {'name': 'BS-C_60', 'class': 'black', 'seed': (1.0, 1350)},
                   {'name': 'BS-C_20', 'class': 'black', 'seed': (1.0, 440)},
                   {'name': 'BS-C_10', 'class': 'black', 'seed': (1.4, 70)}]},
    'fig4.16_thesis': {'file': 'img/thesis_p113_0.png', 'xticks': XT, 'yticks': [1600 - 200 * i for i in range(9)],
        'cal_kw': {'tick_mode': 'frame'},
        'mask_rects': [(755, 40, 925, 130)],
        'curves': [{'name': 'BS-C_60_PM', 'class': 'black', 'seed': (1.0, 1400)},
                   {'name': 'BS-C_60', 'class': 'grey', 'seed': (1.0, 1350)}]},
    'fig4.21_thesis': {'file': 'img/thesis_p118_0.png', 'xticks': XT, 'yticks': [2500 - 500 * i for i in range(8)],
        'cal_kw': {'xaxis_row_group': 1, 'tick_mode': 'persistent'},
        'mask_rects': [(785, 48, 1000, 175)],
        'curves': [{'name': 'BS-C_100', 'class': 'black', 'seed': (1.0, 2170)},
                   {'name': 'BL-C_100', 'class': 'grey', 'seed': (1.0, 2140)}]},
    'fig4.26_thesis': {'file': 'img/thesis_p121_0.png', 'xticks': XT, 'yticks': [2500 - 500 * i for i in range(6)],
        'mask_rects': [(703, 50, 770, 75), (703, 83, 766, 110)],
        'mask_segs': [(594, 65, 700, 65, 3), (594, 65, 594, 120, 3), (594, 108, 594, 120, 6),
                      (635, 96, 700, 96, 3), (635, 96, 635, 220, 3), (635, 207, 635, 220, 6)],
        'curves': [{'name': 'BS-C_100', 'class': 'black', 'seed': (1.0, 2170)},
                   {'name': 'BL-C_100', 'class': 'grey', 'seed': (1.0, 2120)}]},
    'fig4.27_thesis': {'file': 'img/thesis_p122_0.png', 'xticks': XT, 'yticks': [2500 - 500 * i for i in range(6)],
        'mask_rects': [(703, 52, 778, 79), (703, 86, 774, 114)],
        'mask_segs': [(638, 65, 702, 65, 3), (638, 65, 638, 274, 3), (638, 261, 638, 274, 6),
                      (676, 98, 702, 98, 3), (676, 98, 676, 274, 3), (676, 261, 676, 274, 6)],
        'curves': [{'name': 'BS-01_80', 'class': 'black', 'seed': (1.0, 1430)},
                   {'name': 'BL-01_80', 'class': 'grey', 'seed': (1.0, 1400)}]},
    'fig7b_pub': {'file': 'img/els_gr7b_crop.png', 'xticks': XT, 'yticks': [2500 - 500 * i for i in range(7)],
        'cal_kw': {'xaxis_row_group': 1, 'tick_mode': 'persistent'},
        'mask_rects': [(349, 68, 600, 114), (1254, 68, 1511, 114)],
        'mask_segs': A(488, 124, 751, 391) + A(1371, 118, 1201, 332) + A(433, 1041, 559, 876),
        'curves': [{'name': 'BS-C_100', 'class': 'black', 'seed': (1.0, 2200)},
                   {'name': 'BL-C_75', 'class': 'grey', 'seed': (1.0, 1780)}]},

    'fig8a_pub': {'file': 'img/els_gr8a_crop.png', 'xticks': XT, 'yticks': [2000 - 200 * i for i in range(11)],
        'mask_rects': [(225, 28, 335, 125), (1313, 63, 1432, 108), (1313, 174, 1432, 220),
                       (1313, 280, 1432, 326), (1313, 392, 1432, 437)],
        'mask_segs': A(1307, 85, 1039, 215) + A(1307, 214, 1174, 451) + A(1307, 320, 1174, 598) +
                     A(1378, 447, 1225, 904),
        'curves': [{'name': 'BS-C_80_PM', 'class': 'black', 'seed': (1.0, 1790)},
                   {'name': 'BS-C_60_PM', 'class': 'black', 'seed': (1.0, 1410)},
                   {'name': 'BS-C_40_PM', 'class': 'grey', 'seed': (1.0, 1030)},
                   {'name': 'BS-C_20_PM', 'class': 'grey', 'seed': (1.0, 540)}]},
    'fig8b_pub': {'file': 'img/els_gr8b_crop.png', 'xticks': XT, 'yticks': [2000 - 200 * i for i in range(11)],
        'mask_rects': [(237, 68, 329, 132), (1396, 63, 1517, 108), (1396, 168, 1517, 214),
                       (1396, 280, 1517, 326), (1396, 392, 1517, 437)],
        'mask_segs': A(1392, 73, 1100, 285) + A(1386, 200, 1121, 576) + A(1386, 318, 1162, 645) +
                     A(1448, 438, 1307, 935),
        'curves': [{'name': 'BS-01_80_PM', 'class': 'black', 'seed': (1.0, 1500)},
                   {'name': 'BS-01_60_PM', 'class': 'black', 'seed': (1.0, 1160)},
                   {'name': 'BS-01_40_PM', 'class': 'grey', 'seed': (1.0, 760)},
                   {'name': 'BS-01_20_PM', 'class': 'grey', 'seed': (1.0, 190)}]},
    'fig4.29_thesis': {'file': 'img/thesis_p124_0.png', 'xticks': XT, 'yticks': [1800 - 200 * i for i in range(10)],
        'mask_rects': [(862, 48, 986, 198)],
        'curves': [{'name': 'BS-05_40_PM', 'class': 'grey', 'seed': (0.9, 400)},
                   {'name': 'BS-05_20_PM', 'class': 'grey', 'seed': (0.9, 110)}]},
    'fig4.28a_thesis': {'file': 'img/thesis_p123_0.png', 'xticks': XT, 'yticks': [2000 - 200 * i for i in range(11)],
        'mask_rects': [(804, 47, 882, 170)],
        'mask_segs': varrow(632, 60, 99, 804) + varrow(683, 90, 239, 804) + varrow(715, 123, 294, 804) +
                     varrow(750, 154, 455, 804),
        'curves': [{'name': 'BS-C_80_PM', 'class': 'black', 'seed': (1.0, 1790)},
                   {'name': 'BS-C_60_PM', 'class': 'black', 'seed': (1.0, 1410)},
                   {'name': 'BS-C_40_PM', 'class': 'grey', 'seed': (1.0, 1030)},
                   {'name': 'BS-C_20_PM', 'class': 'grey', 'seed': (1.0, 540)}]},
}


def run(names):
    for name in names:
        cfg = FIGS[name]
        res, g = D.digitize(cfg)
        res['figure'] = name
        json.dump(res, open('digitized/%s.json' % name, 'w'))
        D.overlay(g, res, 'overlays/%s.pdf' % name)
        cal = res['calibration']
        print('%-16s cal: x rms %.4f m, y rms %.2f ue, %.2f ue/px, %.4f m/px' % (
            name, cal['x_resid_rms_m'], cal['y_resid_rms_ue'], abs(cal['y_ue_per_px']), cal['x_m_per_px']))
        for k, v in res['curves'].items():
            ge = v['grid_eps_ue']
            print('   %-10s seedoff %5.1f pts %4d rank %4d cover %.2f | x=0.0 %6.0f 0.5 %6.0f 1.0 %6.0f 1.5 %6.0f 2.0 %6.0f' % (
                k, v['seed_offset_px'], v['n_px_points'], v['n_rank_assigned'], v['column_coverage'], ge[0], ge[25], ge[50], ge[75], ge[100]))


if __name__ == '__main__':
    run(sys.argv[1:] or list(FIGS))
