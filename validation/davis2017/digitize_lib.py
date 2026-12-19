"""Raster digitizer for the Davis et al. (2017) and Davis (2015) strain plots.

Calibrates the axes on the tick marks, splits the image into black and gray
line classes, masks labels and arrows, assigns the non-crossing curves of each
class by rank and tracks them through gaps. Each curve is resampled on the
20 mm sensor grid in m and microstrain.
"""
import numpy as np
from PIL import Image

BLACK_MAX = 80
GREY_MIN, GREY_MAX = 85, 185
GREY_EXCL = 2
LAM = 1.0
BETA = 0.5
LAM_END = 10.0
GMAX = 70
REMOVE = 4
OUTLIER = 6.0
TOL = 6.0
PASSES = 4
MIN_SEP = 2.0


def load_gray(fn):
    return np.asarray(Image.open(fn).convert('L')).astype(float)


def _runs(b):
    d = np.diff(np.r_[0, b.astype(np.int8), 0])
    s = np.where(d == 1)[0]
    e = np.where(d == -1)[0]
    return list(zip(s, e))


def find_frame(g, dark=110):
    H, W = g.shape
    dk = g < dark
    rows = [r for r in range(H) if max([e - s for s, e in _runs(dk[r])] or [0]) > 0.5 * W]
    cols = [c for c in range(W) if max([e - s for s, e in _runs(dk[:, c])] or [0]) > 0.4 * H]
    def groups(ix):
        out, cur = [], [ix[0]]
        for i in ix[1:]:
            if i == cur[-1] + 1:
                cur.append(i)
            else:
                out.append(cur); cur = [i]
        out.append(cur)
        return out
    return groups(rows), groups(cols)


def _persistent(rows_runs, need):
    """Run centers present (within 1 px) in at least `need` probed rows."""
    allc = sorted(c for rr in rows_runs for c in rr)
    out = []
    for c in allc:
        if out and abs(c - out[-1]) <= 1.5:
            continue
        n = sum(any(abs(c - d) <= 1.0 for d in rr) for rr in rows_runs)
        if n >= need:
            out.append(c)
    return out


def calibrate(g, xvals, yvals, xaxis_row_group=None, yaxis_col_group=None, dark=110,
              probe=3, xlim=None, ylim=None, tick_mode='row'):
    """Pixel-to-data maps bx (m) and by (microstrain) with tick residuals.
    tick_mode 'row': ticks just outside the axis; 'persistent': in 4 of 6
    rows below it; 'frame': limits at the frame lines.
    """
    rg, cg = find_frame(g, dark)
    xr = rg[-1] if xaxis_row_group is None else rg[xaxis_row_group]
    yc = cg[0] if yaxis_col_group is None else cg[yaxis_col_group]
    dk = g < dark
    c0, c1 = (cg[0][0] - 3, cg[-1][-1] + 4) if xlim is None else xlim
    r0, r1 = (rg[0][0] - 3, rg[-1][-1] + 4) if ylim is None else ylim
    if tick_mode == 'frame':
        xt = [float(np.mean(cg[0])), float(np.mean(cg[-1]))]
        yt = [float(np.mean(rg[0])), float(np.mean(rg[-1]))]
        xvals = [xvals[0], xvals[-1]]
        yvals = [yvals[0], yvals[-1]]
    elif tick_mode == 'persistent':
        rr = [[(s + e - 1) / 2 for s, e in _runs(dk[xr[-1] + k]) if c0 <= s and e <= c1] for k in range(1, 7)]
        xt = _persistent(rr, 4)
        fl, fr_ = float(np.mean(cg[0])), float(np.mean(cg[-1]))
        xt = [fl] + [v for v in xt if fl + 5 < v < fr_ - 5] + [fr_]
        c = yc[0] - probe
        yt = [(s + e - 1) / 2 for s, e in _runs(dk[:, c]) if r0 <= s and e <= r1]
    else:
        r = xr[-1] + probe
        xt = [(s + e - 1) / 2 for s, e in _runs(dk[r]) if c0 <= s and e <= c1]
        c = yc[0] - probe
        yt = [(s + e - 1) / 2 for s, e in _runs(dk[:, c]) if r0 <= s and e <= r1]
    if len(xt) != len(xvals) or len(yt) != len(yvals):
        raise RuntimeError('tick count mismatch: x %d vs %d, y %d vs %d; xt=%s yt=%s' %
                           (len(xt), len(xvals), len(yt), len(yvals), xt, yt))
    bx = np.polyfit(xt, xvals, 1)
    by = np.polyfit(yt, yvals, 1)
    rx = np.array(xvals) - np.polyval(bx, xt)
    ry = np.array(yvals) - np.polyval(by, yt)
    return dict(frame_rows=[rg[0][0], rg[-1][-1]], frame_cols=[cg[0][0], cg[-1][-1]],
                xaxis_rows=[xr[0], xr[-1]], yaxis_cols=[yc[0], yc[-1]],
                xticks_px=xt, yticks_px=yt, bx=list(bx), by=list(by),
                x_resid_rms_m=float(np.sqrt(np.mean(rx ** 2))),
                y_resid_rms_ue=float(np.sqrt(np.mean(ry ** 2))),
                x_m_per_px=float(bx[0]), y_ue_per_px=float(by[0]), tick_mode=tick_mode)


def class_masks(g):
    black = g < BLACK_MAX
    near_black = black.copy()
    for dy in range(-GREY_EXCL, GREY_EXCL + 1):
        for dx in range(-GREY_EXCL, GREY_EXCL + 1):
            near_black |= np.roll(np.roll(black, dy, 0), dx, 1)
    grey = (g >= GREY_MIN) & (g <= GREY_MAX) & ~near_black
    return {'black': black, 'grey': grey}


def apply_masks(m, rects, frame_rows_cols, pad=3, segs=()):
    m = m.copy()
    for (x0, y0, x1, y1) in rects:
        m[y0:y1 + 1, x0:x1 + 1] = False
    if segs:
        H, W = m.shape
        yy, xx = np.mgrid[0:H, 0:W]
        for (x0, y0, x1, y1, hw) in segs:
            dx, dy = x1 - x0, y1 - y0
            L2 = float(dx * dx + dy * dy)
            t = np.clip(((xx - x0) * dx + (yy - y0) * dy) / L2, 0, 1)
            d2 = (xx - x0 - t * dx) ** 2 + (yy - y0 - t * dy) ** 2
            m[d2 <= hw * hw] = False
    for r in frame_rows_cols['rows']:
        m[max(r - pad, 0):r + pad + 1, :] = False
    for c in frame_rows_cols['cols']:
        m[:, max(c - pad, 0):c + pad + 1] = False
    return m


def column_candidates(m, c0, c1, r0, r1):
    cands = {}
    for c in range(c0, c1 + 1):
        rr = [((s + e - 1) / 2.0 + r0, e - s) for s, e in _runs(m[r0:r1 + 1, c])]
        cands[c] = rr
    return cands


def _dp(cands, cols, seed_y, lam=LAM, gmax=GMAX, beta=BETA, lam_end=LAM_END, seed_tol=15):
    """Lowest-cost path of run centers from the seed column outward along
    `cols`, as a list of (col, y).
    """
    n = len(cols)
    ys = [np.array([y for (y, L) in cands[c]], float) for c in cols]
    cost = [np.full(len(v), np.inf) for v in ys]
    slope = [np.zeros(len(v)) for v in ys]
    pred = [[None] * len(v) for v in ys]
    if len(ys[0]) == 0:
        raise RuntimeError('no candidate at seed column')
    k0 = int(np.argmin(np.abs(ys[0] - seed_y)))
    if abs(ys[0][k0] - seed_y) > seed_tol:
        raise RuntimeError('seed off curve by %.1f px' % (ys[0][k0] - seed_y))
    cost[0][k0] = 0.0
    for i in range(1, n):
        if len(ys[i]) == 0:
            continue
        for j in range(max(0, i - gmax), i):
            fin = np.isfinite(cost[j])
            if not fin.any():
                continue
            gap = i - j
            yj, cj, sj = ys[j][fin], cost[j][fin], slope[j][fin]
            idx = np.where(fin)[0]
            predy = yj + sj * gap
            v = cj[None, :] + np.abs(ys[i][:, None] - predy[None, :]) + lam * (gap - 1)
            kk = np.argmin(v, axis=1)
            vb = v[np.arange(len(ys[i])), kk]
            better = vb < cost[i]
            for k in np.where(better)[0]:
                jj = idx[kk[k]]
                cost[i][k] = vb[k]
                slope[i][k] = beta * slope[j][jj] + (1 - beta) * (ys[i][k] - ys[j][jj]) / gap
                pred[i][k] = (j, jj)
    bt, bn = np.inf, None
    for i in range(n):
        if len(cost[i]) == 0:
            continue
        k = int(np.argmin(cost[i]))
        v = cost[i][k] + lam_end * (n - 1 - i)
        if v < bt:
            bt, bn = v, (i, k)
    path = []
    node = bn
    while node is not None:
        i, k = node
        path.append((cols[i], float(ys[i][k])))
        node = pred[i][k]
    return path[::-1]


def trace(cands, c_left, c_right, seed_col, seed_row):
    right = _dp(cands, list(range(seed_col, c_right + 1)), seed_row)
    left = _dp(cands, list(range(seed_col, c_left - 1, -1)), seed_row)
    pts = sorted(set(left + right))
    return pts


def _walk(cands, known, cols, max_miss=40, nfit=8, span=24):
    """Tracks one curve along `cols` from the known points: predicts by a
    linear fit to the last nfit points within span columns, accepts the
    nearest run center within TOL plus half its length.
    """
    acc = dict(known)
    hist = sorted(known.items(), key=lambda p: abs(p[0] - cols[0]) if cols else 0)
    last = [p for p in sorted(known.items())]
    miss = 0
    out = {}
    for c in cols:
        near = [p for p in last if abs(p[0] - c) <= span][-nfit:] if cols[-1] > cols[0] else \
               [p for p in last if abs(p[0] - c) <= span][:nfit]
        if len(near) >= 2:
            cc = np.array([p[0] for p in near], float); yy = np.array([p[1] for p in near], float)
            yp = np.polyval(np.polyfit(cc, yy, 1), c)
        elif len(near) == 1:
            yp = near[0][1]
        else:
            break
        best = None
        for (y, L) in cands[c]:
            d = abs(y - yp)
            if d <= TOL + L / 2.0 and (best is None or d < best[0]):
                best = (d, y)
        if best is None:
            miss += 1
            if miss > max_miss:
                break
            continue
        miss = 0
        out[c] = best[1]
        last.append((c, best[1]))
        last.sort()
    return out


def _grow(cands, pts, cols_all):
    """Extends the rank-assigned points of one curve outward and through
    interior gaps; where the walks from both sides disagree, keeps the
    point nearer the straight interpolation.
    """
    if not pts:
        return pts
    res = dict(pts)
    cs = sorted(pts)
    lo, hi = cols_all[0], cols_all[-1]
    res.update(_walk(cands, {c: pts[c] for c in cs[:8]}, list(range(cs[0] - 1, lo - 1, -1))))
    res.update(_walk(cands, {c: pts[c] for c in cs[-8:]}, list(range(cs[-1] + 1, hi + 1))))
    for a, b in zip(cs[:-1], cs[1:]):
        if b - a <= 1:
            continue
        gap = list(range(a + 1, b))
        left = _walk(cands, {c: pts[c] for c in cs if a - 24 <= c <= a}, gap, max_miss=len(gap))
        right = _walk(cands, {c: pts[c] for c in cs if b <= c <= b + 24}, gap[::-1], max_miss=len(gap))
        for c in gap:
            yi = pts[a] + (pts[b] - pts[a]) * (c - a) / float(b - a)
            opts = [v for v in (left.get(c), right.get(c)) if v is not None]
            if opts:
                res[c] = min(opts, key=lambda v: abs(v - yi))
    return res


def assign_class(cands, K, cols_all):
    """Rank assignment of K non-crossing curves, index 0 at the image top."""
    pts = [dict() for _ in range(K)]
    for c in cols_all:
        lst = sorted(cands[c])
        if len(lst) == K:
            ys = [y for y, L in lst]
            if K == 1 or min(np.diff(ys)) > MIN_SEP:
                for k in range(K):
                    pts[k][c] = ys[k]
    for k in range(K):
        for _sweep in range(3):
            cs = np.array(sorted(pts[k]))
            if len(cs) < 5:
                break
            ys = np.array([pts[k][c] for c in cs])
            drop = []
            for i, c in enumerate(cs):
                nb = (np.abs(cs - c) <= 15) & (cs != c)
                if nb.sum() >= 4:
                    p = np.polyfit(cs[nb], ys[nb], 1)
                    r = ys[nb] - np.polyval(p, cs[nb])
                    good = np.abs(r) <= np.median(np.abs(r)) * 3 + 2
                    if good.sum() >= 3:
                        p = np.polyfit(cs[nb][good], ys[nb][good], 1)
                    if abs(np.polyval(p, c) - ys[i]) > OUTLIER:
                        drop.append(c)
            for c in drop:
                del pts[k][c]
            if not drop:
                break
    conf = [dict(p) for p in pts]
    for k in range(K):
        conf[k] = _grow(cands, conf[k], cols_all)
    return [sorted(conf[k].items()) for k in range(K)], [len(pts[k]) for k in range(K)]


def remove_near(cands, pts, tol=REMOVE):
    cols = np.array([p[0] for p in pts], float)
    ys = np.array([p[1] for p in pts], float)
    out = {}
    for c, lst in cands.items():
        if c < cols.min() or c > cols.max():
            out[c] = lst
            continue
        yc = np.interp(c, cols, ys)
        out[c] = [(y, L) for (y, L) in lst if abs(y - yc) > tol + L / 2.0]
    return out


def px_to_data(cal, col, row):
    return np.polyval(cal['bx'], col), np.polyval(cal['by'], row)


def data_to_px(cal, x, y):
    return (x - cal['bx'][1]) / cal['bx'][0], (y - cal['by'][1]) / cal['by'][0]


GRID = np.round(np.arange(0.0, 2.0 + 1e-9, 0.02), 2)


def digitize(cfg):
    g = load_gray(cfg['file'])
    cal = calibrate(g, cfg['xticks'], cfg['yticks'], **cfg.get('cal_kw', {}))
    masks = class_masks(g)
    fr = {'rows': list(range(cal['xaxis_rows'][0], cal['xaxis_rows'][1] + 1)) +
                  list(range(cal['frame_rows'][0], cal['frame_rows'][0] + 3)) + cfg.get('extra_rows', []),
          'cols': list(range(cal['yaxis_cols'][0], cal['yaxis_cols'][1] + 1)) +
                  list(range(cal['frame_cols'][1] - 3, cal['frame_cols'][1] + 1))}
    c_left = cal['yaxis_cols'][1] + 1
    c_right = cal['frame_cols'][1] - 4
    r_top = cal['frame_rows'][0] + 3
    r_bot = cfg.get('r_bot', cal['xaxis_rows'][1])
    x_lo, x_hi = cfg.get('x_range_m', (0.0, 2.0))
    cl, _ = data_to_px(cal, x_lo, 0.0)
    cr, _ = data_to_px(cal, x_hi, 0.0)
    c_left = max(c_left, int(np.ceil(cl)))
    c_right = min(c_right, int(np.floor(cr)))
    out = {'file': cfg['file'], 'calibration': cal, 'curves': {}, 'config': {
        'mask_rects': cfg.get('mask_rects', []), 'mask_segs': cfg.get('mask_segs', [])}}
    cols_all = list(range(c_left, c_right + 1))
    segs = []
    refined = []
    for sg in cfg.get('mask_segs', []):
        if sg[0] == 'arrow':
            _, x0, y0, x1, y1, hw, head, hwh = sg
            X0, Y0, X1, Y1 = refine_arrow(masks['black'], x0, y0, x1, y1)
            refined.append([round(v, 1) for v in (X0, Y0, X1, Y1)])
            Lr = np.hypot(X1 - X0, Y1 - Y0)
            tt = max(0.0, 1 - head / Lr)
            segs += [(X0, Y0, X1, Y1, hw), (X0 + tt * (X1 - X0), Y0 + tt * (Y1 - Y0), X1, Y1, hwh)]
        else:
            segs.append(sg)
    out['config']['arrows_refined_px'] = refined
    for cls in ('black', 'grey'):
        names = [cv for cv in cfg['curves'] if cv['class'] == cls]
        if not names:
            continue
        m = apply_masks(masks[cls], cfg.get('mask_rects', []), fr, segs=segs)
        cands = column_candidates(m, c_left, c_right, r_top, r_bot)
        tracks, n_conf = assign_class(cands, len(names), cols_all)
        for cv, tr, nc in zip(names, tracks, n_conf):
            cols = np.array([p[0] for p in tr], float)
            rows = np.array([p[1] for p in tr], float)
            xs, ys = px_to_data(cal, cols, rows)
            sc, sr = data_to_px(cal, cv['seed'][0], cv['seed'][1])
            yseed = np.interp(sc, cols, rows)
            if abs(yseed - sr) > 40 and not cfg.get('no_seed_check'):
                raise RuntimeError('%s: curve passes %.1f px from its seed' % (cv['name'], yseed - sr))
            grid_eps = np.interp(GRID, xs, ys)
            dmin = np.array([np.min(np.abs(xs - gx)) for gx in GRID])
            supported = (dmin <= 0.012).tolist()
            cover = len(cols) / float(len(cols_all))
            out['curves'][cv['name']] = {
                'class': cls, 'seed': cv['seed'], 'seed_offset_px': round(float(yseed - sr), 1),
                'n_px_points': int(len(cols)),
                'n_rank_assigned': int(nc),
                'x_span_m': [float(xs.min()), float(xs.max())], 'column_coverage': round(cover, 3),
                'px_cols': cols.tolist(), 'px_rows': rows.tolist(),
                'x_m': [round(float(v), 5) for v in xs], 'eps_ue': [round(float(v), 2) for v in ys],
                'grid_x_m': GRID.tolist(), 'grid_eps_ue': [round(float(v), 2) for v in grid_eps],
                'grid_supported': supported}
    return out, g


def overlay(g, res, fn, colors=None):
    """Writes the image with the traced and grid points in color to `fn`."""
    im = Image.fromarray(g.astype(np.uint8)).convert('RGB')
    a = np.asarray(im).copy()
    pal = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
           (70, 240, 240), (240, 50, 230), (128, 128, 0)]
    for i, (name, cv) in enumerate(res['curves'].items()):
        col = pal[i % len(pal)]
        for c, r in zip(cv['px_cols'], cv['px_rows']):
            r = int(round(r)); c = int(c)
            a[max(r - 1, 0):r + 1, c] = col
        cal = res['calibration']
        for x, y in zip(cv['grid_x_m'], cv['grid_eps_ue']):
            pc, pr = data_to_px(cal, x, y)
            pc, pr = int(round(pc)), int(round(pr))
            a[max(pr - 3, 0):pr + 4, pc] = (0, 0, 0) if False else col
            a[pr, max(pc - 3, 0):pc + 4] = col
    Image.fromarray(a).save(fn)


def arrow(x0, y0, x1, y1, hw=7, head=32, hw_head=14):
    """Mask entry for an arrow from tail (x0, y0) to tip (x1, y1), in
    approximate pixels; refined in digitize().
    """
    return [('arrow', x0, y0, x1, y1, hw, head, hw_head)]


def refine_arrow(black, x0, y0, x1, y1, corridor=18, iters=6):
    """Tail and tip of the arrow from a least-squares line through the dark
    pixels in a corridor, trimmed iteratively to within 3 px of the fit.
    """
    H, W = black.shape
    yy, xx = np.nonzero(black)
    dx, dy = x1 - x0, y1 - y0
    L = np.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    t = (xx - x0) * ux + (yy - y0) * uy
    d = -(xx - x0) * uy + (yy - y0) * ux
    sel = (t > 0) & (t < L) & (np.abs(d) < corridor)
    tt, dd = t[sel], d[sel]
    p = np.array([0.0, 0.0])
    for _ in range(iters):
        p = np.polyfit(tt, dd, 1)
        r = dd - np.polyval(p, tt)
        keep = np.abs(r) < max(3.0, corridor / (2 ** (_ + 1)))
        tt, dd = tt[keep], dd[keep]
    def pt(tv):
        dv = np.polyval(p, tv)
        return x0 + tv * ux - dv * uy, y0 + tv * uy + dv * ux
    X0, Y0 = pt(0.0)
    X1, Y1 = pt(L)
    return X0, Y0, X1, Y1
