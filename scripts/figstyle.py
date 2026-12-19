"""Shared matplotlib style for the figures.

Sets type sizes, colors, markers and the axis treatment, checks printed
type sizes, and writes every figure as a width-normalized vector PDF.
"""

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

C = ['#0072BD', '#D95319', '#EDB120', '#7E2F8E', '#77AC30', '#4DBEEE',
     '#A2142F']
KEY = '#A2142F'
GREY = '#8a8f98'
MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X']
LINES = ['-', '--', '-.', ':', (0, (5, 1, 1, 1))]

BLACK = '#1d1f23'
SKY = C[0]
VERM = KEY
GREEN = C[4]
ORANGE = C[1]
PURPLE = C[3]
BLUE = C[5]
GRAY = GREY

FAM = [C[0], C[1], C[2], C[3], C[4], C[5]]
FAM_MK = ['o', 's', '^', 'D', 'v', 'P']


def family_colors(n, lo=None, hi=None):
    """Colors of n family members in palette order; lo and hi are ignored."""
    return [FAM[i % len(FAM)] for i in range(n)]


def family_markers(n):
    return [FAM_MK[i % len(FAM_MK)] for i in range(n)]


CYCLE = [BLACK, KEY, SKY, GREEN, ORANGE, PURPLE, BLUE, GRAY]

FIG_W = 6.85
HALF_W = 3.35

FS_BASE = 8.5
FS_PANEL = 9.0
FS_TITLE = 8.5
FS_LABEL = 8.5
FS_TICK = 7.5
FS_LEGEND = 7.0
FS_ANNOT = 7.0
FS_SMALL = 7.0
MIN_FONT = 7.0
MIN_SUB = 5.5

MATH_MIN_FS = MIN_FONT / 0.7
INK = '#1d1f23'
EDGE = '#262626'
GRID = '#e5e5e5'

ENTITY = {
    'reference': dict(color=BLACK, ls='-', marker='o',
                      label='displacement-controlled reference',
                      label_math='displacement-controlled reference'),
    'pinn': dict(color=GREEN, ls='--', marker='s',
                 label='arc-length PINN',
                 label_math='arc-length PINN'),
    'loadctrl': dict(color=VERM, ls=(0, (1.4, 1.3)), marker='D',
                     label='load-controlled solver',
                     label_math='load-controlled solver'),
    'elastic': dict(color=GRAY, ls=(0, (5, 2)), marker='x',
                    label='elastic warm start',
                    label_math='elastic warm start'),
    'measured': dict(color=ORANGE, ls='-', marker='o',
                     label='measured backbone',
                     label_math='measured backbone'),
    'anchored': dict(color=SKY, ls=(0, (6, 2, 1.4, 2)), marker='^',
                     label='anchored trace',
                     label_math='anchored trace'),
    'crackband': dict(color=BLUE, ls=(0, (4, 2)), marker='v',
                      label='crack-band reference',
                      label_math='crack-band reference'),

    'l_eq': dict(color=BLACK, ls='-', marker='none',
                 label='equilibrium', label_math=r'$\mathcal{L}_{\mathrm{eq}}$'),
    'l_supp': dict(color=SKY, ls=(0, (4, 2)), marker='none',
                   label='support', label_math=r'$\mathcal{L}_{\mathrm{supp}}$'),
    'l_load': dict(color=VERM, ls=(0, (1.4, 1.3)), marker='none',
                   label='loaded patch', label_math=r'$\mathcal{L}_{\mathrm{load}}$'),
    'l_free': dict(color=GREEN, ls=(0, (6, 2, 1.4, 2)), marker='none',
                   label='free edge', label_math=r'$\mathcal{L}_{\mathrm{free}}$'),
    'l_arc': dict(color=PURPLE, ls=(0, (2.6, 1.6)), marker='none',
                  label='arc length', label_math=r'$\mathcal{L}_{\mathrm{arc}}$'),
}

LOSSES = ('l_eq', 'l_supp', 'l_load', 'l_free', 'l_arc')

MODELS = ('reference', 'pinn', 'loadctrl', 'elastic')


def family_color(loss_frac, lo=0.0, hi=0.70):
    """Color of one imposed section loss, the same in every figure:
    0 % blue, 10 % orange, 20 % yellow, 30 % purple, 40 % green."""
    k = int(round(float(loss_frac) / 0.10))
    return FAM[min(max(k, 0), len(FAM) - 1)]


def family_marker(loss_frac):
    k = int(round(float(loss_frac) / 0.10))
    return FAM_MK[min(max(k, 0), len(FAM_MK) - 1)]


def entity_label(key, fontsize=FS_LEGEND, math=None):
    """Label for `key`; mathtext only where it prints at or above the floor."""
    e = ENTITY[key]
    if math is None:
        math = fontsize >= MATH_MIN_FS - 1e-9
    return e['label_math'] if math else e['label']


def style(key, fontsize=FS_LEGEND, math=None, label=True, **over):
    """Plot keywords for a registered entity: color, line style, marker and
    label."""
    e = ENTITY[key]
    kw = dict(color=e['color'], ls=e['ls'], marker=e['marker'])
    if label:
        kw['label'] = entity_label(key, fontsize=fontsize, math=math)
    kw.update(over)
    return kw


def color(key):
    return ENTITY[key]['color']


def handle(key, fontsize=FS_LEGEND, math=None, **over):
    from matplotlib.lines import Line2D
    return Line2D([], [], **style(key, fontsize=fontsize, math=math, **over))


RC = {
    'font.size': FS_BASE,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica Neue', 'Helvetica', 'DejaVu Sans'],
    'mathtext.fontset': 'custom',
    'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
    'mathtext.bf': 'Arial:bold', 'mathtext.sf': 'Arial',
    'text.usetex': False,
    'axes.unicode_minus': True,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'text.color': INK,

    'axes.titlesize': FS_TITLE, 'axes.titleweight': 'normal',
    'axes.titlepad': 4.0,
    'axes.labelsize': FS_LABEL, 'axes.labelweight': 'normal',
    'axes.labelcolor': INK, 'axes.labelpad': 3.0,
    'axes.linewidth': 0.8, 'axes.edgecolor': EDGE,
    'axes.spines.top': True, 'axes.spines.right': True,
    'axes.grid': True, 'axes.axisbelow': True,
    'axes.xmargin': 0.04, 'axes.ymargin': 0.05,
    'axes.formatter.use_mathtext': True,
    'axes.prop_cycle': plt.cycler(color=CYCLE),

    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True,
    'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6,
    'xtick.major.size': 3.2, 'ytick.major.size': 3.2,
    'xtick.minor.size': 1.8, 'ytick.minor.size': 1.8,
    'xtick.major.pad': 3.0, 'ytick.major.pad': 3.0,
    'xtick.labelsize': FS_TICK, 'ytick.labelsize': FS_TICK,
    'xtick.color': INK, 'ytick.color': INK,

    'legend.frameon': True, 'legend.fontsize': FS_LEGEND,
    'legend.title_fontsize': FS_LEGEND,
    'legend.handlelength': 1.8, 'legend.handleheight': 0.7,
    'legend.handletextpad': 0.5,
    'legend.columnspacing': 1.2, 'legend.labelspacing': 0.30,
    'legend.borderpad': 0.40, 'legend.borderaxespad': 0.5,
    'legend.markerscale': 1.0, 'legend.numpoints': 1, 'legend.scatterpoints': 1,
    'legend.framealpha': 1.0, 'legend.facecolor': 'white',
    'legend.edgecolor': EDGE, 'legend.fancybox': False,

    'lines.linewidth': 1.6, 'lines.markersize': 5.5,
    'lines.markeredgewidth': 1.0,
    'patch.linewidth': 0.8, 'hatch.linewidth': 0.6,
    'errorbar.capsize': 2.0,
    'grid.color': GRID, 'grid.linewidth': 0.5, 'grid.linestyle': '-',
    'grid.alpha': 1.0,

    'figure.figsize': (FIG_W, 2.65),
    'figure.facecolor': 'white', 'figure.edgecolor': 'none',
    'figure.dpi': 200, 'figure.constrained_layout.use': False,
    'savefig.dpi': 600, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03,
    'savefig.facecolor': 'white', 'savefig.edgecolor': 'none',
    'savefig.transparent': False,
}


def apply(**overrides):
    plt.rcParams.update(RC)
    if overrides:
        plt.rcParams.update(overrides)


_CORNER = {'upper left': (0.025, 0.965, 'left', 'top'),
           'upper right': (0.975, 0.965, 'right', 'top'),
           'lower left': (0.025, 0.035, 'left', 'bottom'),
           'lower right': (0.975, 0.035, 'right', 'bottom')}


def panel(ax, letter, title='', dy=None, where='upper left', **_):
    """Bold panel label '(letter)' inside the axes on a white ground; `title`
    is ignored."""
    x, y, ha, va = _CORNER[where]
    ax.text(x, y, f'({letter})', transform=ax.transAxes, ha=ha, va=va,
            fontsize=FS_PANEL, fontweight='bold', color=INK, zorder=20,
            bbox=dict(boxstyle='square,pad=0.12', fc='white', ec='none',
                      alpha=0.9))


def fig_panel(fig, ax, letter, title='', y=None, where='upper left', **_):
    """Panel label as in panel(); `fig`, `title` and `y` are ignored."""
    panel(ax, letter, where=where)


def heading(ax, title, dy=1.03):
    """Returns None: single-panel figures carry no heading."""
    return None


def legend_below(ax, handles=None, ncol=1, dy=-0.22, fontsize=None, **kw):
    """Framed legend centered under one panel."""
    kw.setdefault('loc', 'upper center')
    kw.setdefault('bbox_to_anchor', (0.5, dy))
    kw.setdefault('handlelength', 1.8)
    kw.setdefault('columnspacing', 1.0)
    fs_ = fontsize or FS_LEGEND
    leg = (ax.legend(handles=handles, ncol=ncol, fontsize=fs_, **kw) if handles
           else ax.legend(ncol=ncol, fontsize=fs_, **kw))
    leg.get_frame().set_linewidth(0.6)
    return leg


LEGEND_GAP_PT = 5.0


def _data_axes(fig, axes=None):
    if axes is not None:
        return list(axes)
    return [a for a in fig.axes if a.get_visible() and a.axison
            and a.get_label() != '<colorbar>']


def below_axes(fig, axes=None, gap_pt=LEGEND_GAP_PT):
    """Figure-fraction height a fixed gap below the lowest drawn element
    (tick labels and axis label included) of the given axes."""
    fig.canvas.draw()
    r = _renderer(fig)
    ax_ = [a for a in fig.axes if a.get_visible() and a.axison] \
        if axes is None else list(axes)
    y = min(a.get_tightbbox(r).y0 for a in ax_) / fig.bbox.height
    return y - gap_pt / 72.0 / fig.get_figheight()


def axes_center(fig, axes=None):
    """Horizontal center, in figure fraction, of the span of the axes."""
    ax_ = _data_axes(fig, axes)
    x0 = min(a.get_position().x0 for a in ax_)
    x1 = max(a.get_position().x1 for a in ax_)
    return 0.5 * (x0 + x1)


def fig_legend_below(fig, handles, ncol=3, y=None, x=None, fontsize=None,
                     axes=None, gap_pt=LEGEND_GAP_PT, **kw):
    """Framed legend for a whole figure, centered under its panels, gap_pt
    points below the lowest tick labels. `y` is ignored."""
    kw.setdefault('handlelength', 1.8)
    kw.setdefault('columnspacing', 1.2)
    yb = below_axes(fig, axes, gap_pt)
    xc = axes_center(fig, axes) if x is None else x
    leg = fig.legend(handles=handles, loc='upper center', ncol=ncol,
                     bbox_to_anchor=(xc, yb), fontsize=fontsize or FS_LEGEND,
                     **kw)
    leg.get_frame().set_linewidth(0.6)
    return leg


def mk(color, marker='o', ls='-', open_=False, ms=5.5, lw=1.6, **kw):
    """Line and marker keywords: filled markers, or white-filled markers with
    open_=True."""
    d = dict(color=color, marker=marker, ls=ls, ms=ms, lw=lw,
             mfc='white' if open_ else color, mec=color, mew=1.1)
    d.update(kw)
    return d


def no_grid(ax):
    """Mark a schematic or field panel so that save() draws it without grid."""
    ax._no_grid = True
    ax.grid(False)
    return ax


def keep_open(ax):
    """Mark an axes that keeps its open frame (a dot plot, a marginal)."""
    ax._keep_open = True
    return ax


def clean(ax, grid=True):
    """Full box, ticks inside, light grid unless the axes is marked no_grid."""
    look(ax, grid=grid)
    return ax


def look(ax, grid=None):
    """Box on, ticks in on all four sides, light grid behind the data."""
    if getattr(ax, '_keep_open', False):
        return ax
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.8)
        sp.set_color(EDGE)
    xv, yv = ax.xaxis.get_visible(), ax.yaxis.get_visible()
    ax.tick_params(which='both', direction='in', top=xv, bottom=xv,
                   left=yv, right=yv)
    if grid is None:
        grid = not getattr(ax, '_no_grid', False)
    if grid and not getattr(ax, '_no_grid', False):
        ax.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)
    return ax


def headroom(ax, top=0.14, bottom=0.0):
    lo, hi = ax.get_ylim()
    span = hi - lo
    ax.set_ylim(lo - bottom * span, hi + top * span)


def _renderer(fig):
    try:
        return fig.canvas.get_renderer()
    except AttributeError:
        fig.canvas.draw()
        return fig.canvas.get_renderer()


def _mathtext_floor(text, size):
    """Smallest size mathtext renders in this string: subscripts at 0.7 and
    nested subscripts at 0.5 of `size`."""
    import re as _re
    smallest = size
    for seg in _re.findall(r'\$[^$]*\$', text):
        body = seg[1:-1]
        depth = 0
        for m in _re.finditer(r'[_^]', body):
            j = m.end()
            nested = body[j:j + 1] == '{' and _re.search(r'[_^]', body[j:j + 40])
            depth = max(depth, 2 if nested else 1)
        if depth:
            smallest = min(smallest, size * (0.5 if depth >= 2 else 0.7))
    return smallest


def audit(fig, min_fontsize=MIN_FONT, verbose=True, scale=1.0):
    """Lists type below the size floor and text that overlaps other text;
    returns the messages."""
    probs = []
    try:
        fig.canvas.draw()
        r = _renderer(fig)
    except Exception:
        return probs
    for i, ax in enumerate(fig.axes):
        boxes = []
        items = list(ax.texts) + [ax.xaxis.label, ax.yaxis.label, ax.title]
        items += list(ax.get_xticklabels()) + list(ax.get_yticklabels())
        lg = ax.get_legend()
        if lg is not None:
            items += list(lg.get_texts())
        for t in items:
            s = (t.get_text() or '').strip()
            if not s or not t.get_visible():
                continue
            base_sz = t.get_fontsize() * scale
            eff = _mathtext_floor(s, t.get_fontsize()) * scale
            floor = min_fontsize if eff >= base_sz - 1e-9 else MIN_SUB
            if base_sz < min_fontsize - 1e-6 or eff < floor - 1e-6:
                probs.append(f'ax{i}: {eff:.2f} pt printed < {min_fontsize} pt '
                             f'on "{s[:28]}"')
            try:
                bb = t.get_window_extent(renderer=r)
            except Exception:
                continue
            if bb.width > 0 and bb.height > 0:
                boxes.append((s, bb))
        for a in range(len(boxes)):
            for b in range(a + 1, len(boxes)):
                ba, bb_ = boxes[a][1], boxes[b][1]
                if ba.overlaps(bb_):
                    ov = (min(ba.x1, bb_.x1) - max(ba.x0, bb_.x0)) * \
                         (min(ba.y1, bb_.y1) - max(ba.y0, bb_.y0))
                    if ov > 0.12 * min(ba.width * ba.height,
                                       bb_.width * bb_.height):
                        probs.append(f'ax{i}: "{boxes[a][0][:20]}" overlaps '
                                     f'"{boxes[b][0][:20]}"')
    if verbose and probs:
        print('  [audit] ' + '\n  [audit] '.join(probs))
    return probs


def bbox_artists(fig, margin=0.5):
    """Artists the tight bbox must contain, including axis labels that
    Axes.get_tightbbox would crop."""
    extra = []
    try:
        extra += list(fig.get_default_bbox_extra_artists())
        for ax in fig.axes:
            extra += list(ax.get_default_bbox_extra_artists())
            for axis, lim, k in ((ax.xaxis, ax.get_xlim(), 0),
                                 (ax.yaxis, ax.get_ylim(), 1)):
                if not axis.get_visible():
                    continue
                if axis.label.get_text():
                    extra.append(axis.label)
                lo, hi = min(lim), max(lim)
                pad = 1e-9 + 1e-6 * abs(hi - lo)
                for t in axis.get_ticklabels():
                    try:
                        v = t.get_position()[k]
                    except Exception:
                        v = None
                    if v is None or (lo - pad) <= v <= (hi + pad):
                        extra.append(t)
                extra.append(axis.get_offset_text())
        extra = [a for a in extra if a.get_visible() and a.get_in_layout()]
        fig.canvas.draw()
        r = _renderer(fig)
        m = margin * fig.dpi
        x0, y0, x1, y1 = -m, -m, fig.bbox.width + m, fig.bbox.height + m
        keep = []
        for a in extra:
            try:
                bb = a.get_tightbbox(r)
            except Exception:
                bb = None
            if bb is None or (bb.x0 >= x0 and bb.x1 <= x1
                              and bb.y0 >= y0 and bb.y1 <= y1):
                keep.append(a)
    except Exception:
        return None
    return keep or None


def _to_axes_frac(ax, pts):
    """Data coordinates to axes fraction, dropping non-finite rows."""
    pts = np.asarray(pts, float)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return np.empty((0, 2))
    pts = pts[np.isfinite(pts).all(axis=1)]
    if pts.shape[0] == 0:
        return np.empty((0, 2))
    f = (ax.transData + ax.transAxes.inverted()).transform(pts)
    return f[np.isfinite(f).all(axis=1)]


def occupancy(ax):
    """Every plotted vertex of `ax`, expressed in axes fraction."""
    chunks = []
    for ln in ax.lines:
        try:
            d = ln.get_xydata()
        except Exception:
            continue
        if d is not None and len(d):
            chunks.append(np.asarray(d, float))
    for col in ax.collections:
        try:
            o = np.asarray(col.get_offsets(), float)
        except Exception:
            continue
        if o.ndim == 2 and len(o):
            chunks.append(o)
    for pa in ax.patches:
        try:
            chunks.append(np.asarray(pa.get_bbox().corners(), float))
        except Exception:
            continue
    if not chunks:
        return np.empty((0, 2))
    f = _to_axes_frac(ax, np.vstack(chunks))
    if f.shape[0] == 0:
        return f
    keep = ((f[:, 0] > -0.02) & (f[:, 0] < 1.02) &
            (f[:, 1] > -0.02) & (f[:, 1] < 1.02))
    return f[keep]


_ANCHOR = {'left': 0.0, 'right': 1.0, 'lower': 0.0, 'upper': 1.0,
           'center': 0.5}

LEGEND_LOCS = ['upper right', 'upper left', 'lower right', 'lower left',
               'center right', 'center left', 'upper center', 'lower center']


def loc_box(loc, size=(0.38, 0.32), pad=0.015):
    """(x0, y0, w, h) in axes fraction of the region a legend `loc` fills."""
    w, h = size
    v, _, u = loc.partition(' ')
    ya, xa = _ANCHOR.get(v, 0.5), _ANCHOR.get(u or 'center', 0.5)
    x0 = pad if xa == 0.0 else (1.0 - pad - w if xa == 1.0 else 0.5 - 0.5 * w)
    y0 = pad if ya == 0.0 else (1.0 - pad - h if ya == 1.0 else 0.5 - 0.5 * h)
    return max(x0, 0.0), max(y0, 0.0), w, h


def legend_loc(ax, size=(0.38, 0.32), pad=0.015, candidates=None):
    """Loc string for the emptiest region of `ax` (ties break by order)."""
    try:
        pts = occupancy(ax)
    except Exception:
        return 'best'
    order = list(candidates or LEGEND_LOCS)
    if pts.shape[0] == 0:
        return order[0]
    best, best_n = order[0], None
    for loc in order:
        x0, y0, w, h = loc_box(loc, size=size, pad=pad)
        inside = ((pts[:, 0] >= x0) & (pts[:, 0] <= x0 + w) &
                  (pts[:, 1] >= y0) & (pts[:, 1] <= y0 + h))
        n = int(inside.sum())
        if best_n is None or n < best_n:
            best, best_n = loc, n
        if best_n == 0:
            break
    return best


def place_legend(ax, *args, size=(0.38, 0.32), **kw):
    """ax.legend() dropped into the emptiest region instead of over data."""
    if 'loc' not in kw and 'bbox_to_anchor' not in kw:
        kw['loc'] = legend_loc(ax, size=size)
    kw.setdefault('fontsize', FS_ANNOT)
    kw.setdefault('labelspacing', 0.22)
    kw.setdefault('handletextpad', 0.45)
    return ax.legend(*args, **kw)


def keep_inside(artist, ax=None, pad=0.012):
    """Nudge a Text so its rendered box stays inside the axes."""
    ax = ax if ax is not None else getattr(artist, 'axes', None)
    if ax is None:
        return artist
    try:
        r = _renderer(ax.figure)
        bb = artist.get_window_extent(renderer=r)
        inv = ax.transAxes.inverted()
        (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
    except Exception:
        return artist
    dx = dy = 0.0
    if x1 - x0 < 1.0 - 2 * pad:
        if x0 < pad:
            dx = pad - x0
        elif x1 > 1.0 - pad:
            dx = (1.0 - pad) - x1
    if y1 - y0 < 1.0 - 2 * pad:
        if y0 < pad:
            dy = pad - y0
        elif y1 > 1.0 - pad:
            dy = (1.0 - pad) - y1
    if dx == 0.0 and dy == 0.0:
        return artist
    try:
        p0 = ax.transAxes.transform((0.0, 0.0))
        p1 = ax.transAxes.transform((dx, dy))
        tr = artist.get_transform()
        here = tr.transform(artist.get_position())
        artist.set_position(tr.inverted().transform(here + (p1 - p0)))
    except Exception:
        pass
    return artist


def note(ax, x, y, text, pad=0.012, **kw):
    """Annotation in axes fraction, nudged to stay inside the axes."""
    kw.setdefault('fontsize', FS_ANNOT)
    kw.setdefault('clip_on', False)
    kw.setdefault('transform', ax.transAxes)
    t = ax.text(x, y, text, **kw)
    return keep_inside(t, ax, pad=pad)


def _sentence(txt):
    """Axis label in sentence case with single spaces: 'Tie force (kN)'."""
    import re as _re
    t = _re.sub(r'(?<=\S) {2,}', ' ', txt)
    m = _re.match(r'^(\s*)([a-z])', t)
    if m and not t.lstrip().startswith('$'):
        t = t[:m.start(2)] + m.group(2).upper() + t[m.end(2):]
    return t


def house(fig):
    """Applies look() to every data axes, frames every legend and sets axis
    labels in sentence case."""
    from matplotlib.contour import ContourSet
    from matplotlib.quiver import Quiver
    for ax in fig.axes:
        if not ax.axison or ax.get_label() == '<colorbar>':
            if ax.get_label() == '<colorbar>':
                ax.tick_params(which='both', direction='in')
                for t in (ax.xaxis.label, ax.yaxis.label):
                    t.set_text(_sentence(t.get_text()))
            continue
        if any(isinstance(c, (ContourSet, Quiver)) for c in ax.collections) \
                or any(isinstance(c, ContourSet) for c in getattr(ax, 'containers', [])):
            ax._no_grid = True
        look(ax)
        if getattr(ax, '_keep_open', False):
            continue
        for t in (ax.xaxis.label, ax.yaxis.label):
            t.set_text(_sentence(t.get_text()))
        lg = ax.get_legend()
        if lg is not None:
            lg.set_frame_on(True)
            lg.get_frame().set_linewidth(0.6)
            lg.get_frame().set_edgecolor(EDGE)
            lg.get_frame().set_alpha(1.0)
    for lg in fig.legends:
        lg.set_frame_on(True)
        lg.get_frame().set_linewidth(0.6)
        lg.get_frame().set_edgecolor(EDGE)


def save(fig, path, check=True, normalize_width=True, target_w=None):
    """Writes the figure as a vector PDF, whatever suffix `path` carries. With
    normalize_width the tight crop is padded symmetrically to target_w inches
    (default FIG_W)."""
    house(fig)
    if check:
        audit(fig)
    kw = {}
    extra = bbox_artists(fig)
    if extra and plt.rcParams['savefig.bbox'] == 'tight':
        kw['bbox_extra_artists'] = extra
    if normalize_width and plt.rcParams['savefig.bbox'] == 'tight':
        from matplotlib.transforms import Bbox
        tw = FIG_W if target_w is None else target_w
        try:
            bb = fig.get_tightbbox(_renderer(fig), bbox_extra_artists=extra)
            bb = bb.padded(plt.rcParams.get('savefig.pad_inches', 0.02))
            if bb.width < tw:
                dx = 0.5 * (tw - bb.width)
                bb = Bbox.from_extents(bb.x0 - dx, bb.y0, bb.x1 + dx, bb.y1)
            kw = {'bbox_inches': bb}
        except Exception:
            pass
    pdf = str(path).rsplit('.', 1)[0] + '.pdf'
    fig.savefig(pdf, **kw)
    print(f'  wrote {pdf}')
