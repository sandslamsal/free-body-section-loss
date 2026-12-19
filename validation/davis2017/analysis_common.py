"""Helpers shared by the Davis (2017) validation scripts.

Load the digitized strain curves from digitized/<fig>.json and average them
over windows centered at midspan.
"""
import json
import numpy as np

FINE = np.round(np.arange(0.0, 2.0 + 1e-9, 0.001), 3)  # x in m, 1 mm step


def load(fig):
    return json.load(open('digitized/%s.json' % fig))


def curve(fig, name):
    c = load(fig)['curves'][name]
    x = np.array(c['x_m']); e = np.array(c['eps_ue'])
    o = np.argsort(x)
    return {'fig': fig, 'name': name, 'x': x[o], 'eps': e[o],
            'gx': np.array(c['grid_x_m']), 'ge': np.array(c['grid_eps_ue']),
            'gs': np.array(c['grid_supported'], bool)}


def fine(cv):
    """Profile on the 1 mm grid FINE, held constant beyond the traced ends."""
    return np.interp(FINE, cv['x'], cv['eps'])


def point(cv, x0=1.0):
    return float(np.interp(x0, cv['x'], cv['eps']))


def wmean(cv, width, x0=1.0):
    """Mean strain over [x0 - width/2, x0 + width/2] (m) of the
    piecewise-linear profile."""
    if width <= 0:
        return point(cv, x0)
    a, b = x0 - width / 2.0, x0 + width / 2.0
    xs = np.linspace(a, b, int(round((b - a) / 0.0005)) + 1)
    return float(np.mean(np.interp(xs, cv['x'], cv['eps'])))


def windows(s):
    return [('point', 0.0), ('0.5s', 0.5 * s), ('1s', 1.0 * s), ('2s', 2.0 * s)]


def grid_curve(gx, ge, label):
    """A 20 mm grid profile as a curve dict, piecewise-linear between sensor
    points."""
    return {'fig': 'grid', 'name': label, 'x': np.asarray(gx, float), 'eps': np.asarray(ge, float),
            'gx': np.asarray(gx, float), 'ge': np.asarray(ge, float), 'gs': np.ones(len(gx), bool)}


def bsc_consensus(load):
    """BS-C grid profile at `load` kN: pointwise median of its three
    renderings (fig5_pub, fig9_pub, fig10_pub) over the supported 20 mm
    grid values."""
    figs = ['fig5_pub', 'fig9_pub', 'fig10_pub']
    G = []; S = []
    for f in figs:
        cv = curve(f, 'BS-C_%d' % load)
        G.append(cv['ge']); S.append(cv['gs'])
    G = np.array(G); S = np.array(S)
    gx = curve(figs[1], 'BS-C_%d' % load)['gx']
    med = np.array([np.median(G[S[:, i], i]) if S[:, i].any() else np.median(G[:, i]) for i in range(G.shape[1])])
    return grid_curve(gx, med, 'BS-C_%d consensus' % load)


def grid_of(fig, name):
    cv = curve(fig, name)
    return grid_curve(cv['gx'], cv['ge'], '%s %s grid' % (fig, name))
