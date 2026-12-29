"""Figures of the flows of yang_flows.py, for figures.py:

yang_fields.png  hot beam, cavity with temperature gradients, square cylinder and plate: momentFoam R26 beside discrete velocities (reference/kinetic.npz)
square.png       square cylinder at the Reynolds number 40 from Mach 0.49 to 2.2, boltzmannFoam above and momentFoam below
yang2020.png     the same flows, the channel between two pressures and the cavity with a lid: lines against the DVM of Yang et al. (2019, 2020)"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import run
import yang_flows as Y

Y.run = run
WALL = '#D9D9D9'
centre = lambda e: (e[1:] + e[:-1])/2


def table(c):
    import csv
    q = [l for l in csv.DictReader(l for l in open(os.path.join(run.REF, 'square_kinetic.csv')) if l[0] != '#') if l['component'] == c]; return {k: [l[k] for l in q] for k in ('Kn', 's', 'value')}


class Kinetic:
    """solutions of the Shakhov model by discrete velocities (boltzmannFoam), made for this comparison: temperature and velocity on the cells of the same block meshes"""
    def __init__(self): self.d = np.load(os.path.join(run.REF, 'kinetic.npz'))
    def __call__(self, name): return {k: self.d[name + '_' + k] for k in ('xe', 'ye', 'rho', 'ux', 'uy', 'T')}


def on_blocks(r, mesh):
    """fields of a case of momentFoam on the grid of its block mesh, not a number in the body"""
    _, xe, ye = mesh; C = run.cell_centres(r['case']); i, j = np.searchsorted(xe, C[:, 0]) - 1, np.searchsorted(ye, C[:, 1]) - 1; o = dict(xe=xe, ye=ye)
    for k in ('rho', 'ux', 'uy', 'T'): f, c = run.COMP[k]; G = np.full((len(ye) - 1, len(xe) - 1), np.nan); G[j, i] = r['f'][f][''][:, c]; o[k] = G
    return o


def sample(F, k, x, y, body=None):
    """values at x (columns) and y (rows) from the cells: linear, next to a body from the cells of the gas"""
    G = F[k].copy(); a, b = centre(F['ye']), centre(F['xe']); hole = ~np.isfinite(G)
    if hole.any():                                                          # fill the body from its sides, only so that the interpolation next to it finds a number
        from scipy.ndimage import distance_transform_edt
        G = G[tuple(distance_transform_edt(hole, return_distances=False, return_indices=True))]
    Q = run.linear((a, b), G, np.meshgrid(y, x, indexing='ij'))
    if body: Yy, Xx = np.meshgrid(y, x, indexing='ij'); Q[(Xx > body[0]) & (Xx < body[2]) & (Yy > body[1]) & (Yy < body[3])] = np.nan
    return Q


def field(ax, x, y, V, u, v, levels, seeds=None, **o):
    im = ax.contourf(x, y, V, levels, cmap='jet', extend='both'); u, v = np.ma.masked_invalid(u), np.ma.masked_invalid(v)
    ax.streamplot(x, y, u, v, color='black', linewidth=.75, arrowsize=.8, **(dict(start_points=seeds, density=8, broken_streamlines=False) if seeds is not None else dict(density=o.get('density', .9), maxlength=1.3))); return im


def vortex(ax, F, x, y, s, L):
    """closed streamlines of the vortex behind the square cylinder, from the mass flow between the axis and y; s = 1: above the axis, -1: its mirror image"""
    x = np.linspace(.502, .5 + 1.02*L, 200); y = np.linspace(0, .6, 160); m = sample(F, 'rho', x, y)*sample(F, 'ux', x, y); m = np.where(y[:, None] < centre(F['ye'])[0], m[1], m); P = np.r_[np.zeros((1, len(x))), np.cumsum((m[1:] + m[:-1])/2*np.diff(y)[:, None], 0)]
    ax.contour(x, s*y, P, sorted(P.min()*q for q in (.25, .7)), colors='white', linewidths=.9, linestyles='-', zorder=5)


def axes(ax, x, y, xl, yl, xlim, ylim):
    f = lambda v: ('%g' % v).replace('-', '\u2212'); ax.set_xticks(x, [f(v) for v in x]); ax.set_yticks(y, [f(v) for v in y]); ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect('equal'); ax.set_xlabel(xl, labelpad=1); ax.set_ylabel(yl, labelpad=1)
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(.8)


def fields(cases):
    """temperature or speed with streamlines. In each flow one part is the solution by discrete velocities, the other R26"""
    K = Kinetic(); W, H = 10., 8.7; fig = plt.figure(figsize=(W, H)); box = lambda x, y, w, h: fig.add_axes([x/W, y/H, w/W, h/H]); TAG = dict(fontsize=9.5, bbox=dict(boxstyle='round,pad=.22', fc='white', ec='#555', lw=.7), zorder=9)
    def bar(im, x, y, w, ticks, text): c = fig.colorbar(im, cax=box(x, y, w, .1), orientation='horizontal', ticks=ticks); c.outline.set_linewidth(.6); c.ax.tick_params(pad=1.5, labelsize=9); fig.text((x + w/2)/W, (y - .34)/H, text, ha='center', va='center', fontsize=10)
    # the beam, twice
    B = (1, 1, 5, 3); x, y = np.linspace(.01, 9.99, 401), np.linspace(.01, 7.99, 321); lev = np.linspace(.75, 1.25, 26)
    for i, (F, name) in enumerate(((K('beam0.1'), 'boltzmannFoam'), (on_blocks(cases('beam0.1', 'R26'), Y.beam_mesh(1)), 'momentFoam R26'))):
        ax = box(.5 + 3.3*i, 5.92, 3., 2.4); im = field(ax, x, y, sample(F, 'T', x, y, B), sample(F, 'ux', x, y, B), sample(F, 'uy', x, y, B), lev, density=1.); ax.add_patch(Rectangle(B[:2], 4, 2, fc=WALL, ec='black', lw=.9, zorder=7))
        axes(ax, [0, 2, 4, 6, 8, 10], [0, 2, 4, 6, 8], 'x / L', 'y / L' if i == 0 else '', (0, 10), (0, 8)); ax.text(9.7, 7.65, name, ha='right', va='top', **TAG)
        if i == 0: ax.set_title('Hot beam in a cold chamber, Kn 0.1', fontsize=11.5)
    bar(im, 1.8, 5.24, 3.4, [.75, .85, .95, 1.05, 1.15, 1.25], 'temperature / $T_0$')
    # the cavity with temperature gradients, half and half
    F = K('gradient0.1'); n = 48; r = cases('gradient0.1', 'R26'); a = centre(Y.ratio(6, n, '-')[0])/2; ax = box(7.3, 5.92, 2.4, 2.4); y = np.linspace(.004, .996, 251); lev = np.linspace(.966, 1.02, 28); x = np.linspace(.004, .5, 126)
    im = field(ax, x, y, *(sample(F, k, x, y) for k in ('T', 'ux', 'uy')), lev, density=.75); x = 1 - x[::-1]; turn = dict(T=lambda X, Y_: 1, ux=lambda X, Y_: np.sign(.5 - X), uy=lambda X, Y_: np.sign(.5 - Y_)); Yy, Xx = np.meshgrid(y, x, indexing='ij')   # R26: a quarter of the cavity was solved
    field(ax, x, y, *(run.linear((a, a), run.cells(r, k, (n, n)), (np.minimum(Yy, 1 - Yy), np.minimum(Xx, 1 - Xx)))*turn[k](Xx, Yy) for k in ('T', 'ux', 'uy')), lev, density=.75)
    ax.axvline(.5, color='white', lw=1.6, zorder=6); axes(ax, [0, .5, 1], [0, .5, 1], 'x / L', 'y / L', (0, 1), (0, 1)); ax.text(.04, .96, 'boltzmannFoam', ha='left', va='top', **TAG); ax.text(.96, .96, 'R26', ha='right', va='top', **TAG)
    ax.set_title('Heated cavity, Kn 0.1', fontsize=11.5); bar(im, 7.4, 5.24, 2.2, [.97, .98, .99, 1, 1.01, 1.02], 'temperature / $T_0$')
    # the square cylinder, upper and lower half
    B = (-.5, -.5, .5, .5); x = np.linspace(-1.6, 3.6, 417); y = np.linspace(.004, 1.45, 117); U = 20*run.mu(.04); ax = box(.5, 1.16, 5.9, 5.9*2.9/5.2); lev = np.linspace(0, 1.3, 27)
    for s, F in ((1, K('square')), (-1, on_blocks(cases('square_Kn0.04_Re20', 'R26'), Y.square_mesh(1, True)))):
        u, v = (sample(F, k, x, y, (-.5, -1, .5, .5))/U for k in ('ux', 'uy')); o = slice(None, None, s); seeds = np.array([(-1.58, s*q) for q in (.12, .35, .6, .85, 1.1, 1.35)])
        im = field(ax, x, (s*y)[o], np.hypot(u, v)[o], u[o], (s*v)[o], lev, seeds=seeds); vortex(ax, F, x, y, s, 1.12)
    ax.axhline(0, color='white', lw=1.6, zorder=6); ax.add_patch(Rectangle(B[:2], 1, 1, fc=WALL, ec='black', lw=.9, zorder=7)); axes(ax, [-1, 0, 1, 2, 3], [-1, 0, 1], 'x / L', 'y / L', (-1.6, 3.6), (-1.45, 1.45))
    ax.text(3.5, 1.36, 'boltzmannFoam', ha='right', va='top', **TAG); ax.text(3.5, -1.36, 'momentFoam R26', ha='right', va='bottom', **TAG); ax.set_title('Square cylinder, Kn 0.04, Reynolds number 20, Mach 0.49', fontsize=11.5); bar(im, 1.75, .47, 3.4, np.arange(0, 1.31, .2), 'speed / speed of the stream')
    # the plate, upper and lower half
    w = .95/3.81/2; B = (-w, -1, w, .5); x = np.linspace(-1.25, 1.25, 251); y = np.linspace(.004, 1.45, 146); h = 5.9*2.9/5.2; ax = box(6.98, 1.16, h*2.5/2.9, h); lev = np.linspace(1.08, 1.34, 27)
    for s, F in ((1, K('plate0.1')), (-1, on_blocks(cases('radiometer0.1', 'R26'), Y.plate_mesh(1)))):
        T, u, v = (sample(F, k, x, y, B) for k in ('T', 'ux', 'uy')); o = slice(None, None, s); im = field(ax, x, (s*y)[o], T[o], u[o], (s*v)[o], lev, density=.7)
    ax.axhline(0, color='white', lw=1.6, zorder=6); ax.add_patch(Rectangle((-w, -.5), 2*w, 1, fc=WALL, ec='black', lw=.9, zorder=7)); axes(ax, [-1, 0, 1], [-1, 0, 1], 'x / L', 'y / L', (-1.25, 1.25), (-1.45, 1.45))
    ax.text(1.17, 1.36, 'boltzmannFoam', ha='right', va='top', **TAG); ax.text(1.17, -1.36, 'R26', ha='right', va='bottom', **TAG); ax.set_title('Plate, left side hotter, Kn 0.1', fontsize=11.5); bar(im, 7.3, .47, 2.2, [1.1, 1.2, 1.3], 'temperature / $T_0$')
    return fig


RED, BLUE = '#C7302E', '#2A6CB0'
OWN = dict(R13=dict(color=BLUE, ls=(0, (5, 2)), lw=1.8, label='momentFoam R13', zorder=4), R26=dict(color=RED, ls='-', lw=1.9, label='momentFoam R26', zorder=5))
THEIRS = dict(DVM=dict(ls='', marker='o', ms=4.4, mfc='white', mec='black', mew=.9, label='DVM of Yang et al.', zorder=3), R26=dict(ls='', marker='^', ms=5, mfc='white', mec='#2E7D32', mew=1., label='R26 of Yang et al.', zorder=6))


def few(s, v, n):
    """about n of the points, evenly along s"""
    k = np.argsort(s); s, v = s[k], v[k]; i = np.unique([np.argmin(abs(s - q)) for q in np.linspace(s[0], s[-1], n)]); return s[i], v[i]


def lines(cases):
    """channel between two pressures, cavity with a lid, cavity with temperature gradients, hot beam, plate and drag of the square cylinder on lines, against the DVM and the R26 of the articles"""
    fig = plt.figure(figsize=(10, 7.9), layout='constrained'); G = fig.add_gridspec(3, 12); keep = {}; done = lambda ax: keep.update(zip(*ax.get_legend_handles_labels()[::-1]))
    N, M = 48, 60; e = Y.ratio(4, N, '-+')[0]; y = centre(e) - .5
    for i, Kn in enumerate((.1, .3, .5, 1)):
        ax = fig.add_subplot(G[0, 3*i:3*i+3])
        for c, n in (('DVM', 15), ('R26', 9)):
            s, v = run.published('yang2020', flow='channel', Kn=Kn, component='ux', curve=c)
            if len(s): ax.plot(*few(s, 1e4*v, n), **THEIRS[c])
        for m in OWN: Q = run.cells(cases('pressure%g' % Kn, m), 'ux', (N, M)); ax.plot(y, 1e4*(Q[:, M//2 - 1] + Q[:, M//2])/2, **OWN[m])
        ax.set_title('Channel, Kn %g' % Kn); ax.set_xlabel('y / L'); ax.set_ylim(0, None); done(ax)
        if i == 0: ax.set_ylabel(r'$10^4\,u_x/\sqrt{RT_0}$')
    x = run.graded(64, 4)[0]; g = np.linspace(0, 1, 201); mid = np.full_like(g, .5); U = 10/np.sqrt(208*273)
    for i, (Kn, c) in enumerate(((.1, 'ux'), (.1, 'uy'), (.5, 'ux'), (.5, 'uy'))):
        ax = fig.add_subplot(G[1, 3*i:3*i+3])
        for k, n in (('DVM', 17), ('R26', 10)): ax.plot(*(lambda s, v: (s, v/U))(*few(*run.published('yang2020', flow='cavity', Kn=Kn, component=c, curve=k), n)), **THEIRS[k])
        for m in OWN: ax.plot(g, run.linear((x, x), run.cells(cases('lid%g' % Kn, m), c, (64, 64)), (g, mid) if c == 'ux' else (mid, g))/U, **OWN[m])
        ax.set_title('Lid cavity, Kn %g' % Kn); ax.set_xlabel('y / L' if c == 'ux' else 'x / L'); ax.set_ylabel(r'$u_%s$ / speed of the lid' % c[1], labelpad=1); done(ax)
    n = 48; e = Y.ratio(6, n, '-')[0]; a = centre(e)/2
    for i, Kn in enumerate((.1, .5)):
        ax = fig.add_subplot(G[2, 3*i:3*i+3])
        for k, l in (('DVM', 17), ('R26', 11)): ax.plot(*few(*run.published('yang2019_thermal', flow='gradient', Kn=Kn, component='Ty', curve=k), l), **THEIRS[k])
        for m in OWN: r = cases('gradient%g' % Kn, m); v = np.r_[run.wall(r, 'T', 'rising')[-1], run.cells(r, 'T', (n, n))[:, -1]]; ax.plot(np.r_[0, a, 1 - a[::-1], 1], np.r_[v, v[::-1]], **OWN[m])
        ax.set_title('Heated cavity, Kn %g' % Kn); ax.set_xlabel('y / L'); ax.set_ylabel(r'$T/T_0$', labelpad=1); done(ax)
    ax = fig.add_subplot(G[2, 6:9]); s, v = run.published('yang2020', flow='beam', Kn=.1, component='sxy', curve='DVM'); ax.plot(s, 1e3*v, **THEIRS['DVM'])
    for m in OWN:
        p, nn, t, _ = Y.surface(cases('beam0.1', m), ('beam',)); w = Y.way(p, (1, 1, 5, 3)); f = np.where(abs(nn[:, 0]) > .5, t[:, 1]*nn[:, 0], -t[:, 0]*nn[:, 1])
        for j, (lo, hi) in enumerate(((0, 2), (2, 6), (6, 8), (8, 12))): k = np.flatnonzero((w > lo) & (w < hi)); k = k[np.argsort(w[k])]; ax.plot(w[k], 1e3*f[k], **dict(OWN[m], label=OWN[m]['label'] if j == 0 else None))
    for q in (2, 6, 8): ax.axvline(q, color='#999', lw=.7, zorder=1)
    ax.set_title('Hot beam, Kn 0.1'); ax.set_xlabel('way along the beam / L'); ax.set_ylabel(r'$10^3\,\tau/p_0$', labelpad=1); ax.set_xticks([0, 2, 6, 8, 12]); ax.set_ylim(-4, 5); done(ax)
    ax = fig.add_subplot(G[2, 9:]); s, v = run.published('yang2019_thermal', flow='radiometer', Kn=.1, component='dpn', curve='DVM'); ax.plot(*few(s, 1e3*v, 13), **THEIRS['DVM'])
    for m in OWN:
        q = [Y.surface(cases('radiometer0.1', m), (p,)) for p in ('hot', 'cold')]; d = [(lambda k: (z[0][k, 1], (z[2]*z[1]).sum(1)[k]))(np.argsort(z[0][:, 1])) for z in q]; h = d[0][0]; w = 1e3*(d[0][1] - d[1][1]); ax.plot(np.r_[-h[::-1], h], np.r_[w[::-1], w], **OWN[m])
    ax.set_title('Plate, Kn 0.1'); ax.set_xlabel('y / L, along the plate'); ax.set_ylabel(r'$10^3\,\Delta p_n/p_0$', labelpad=1); ax.set_ylim(0, 17); done(ax)
    order = [k for k in ('momentFoam R26', 'momentFoam R13', 'R26 of Yang et al.', 'DVM of Yang et al.') if k in keep]; fig.legend([keep[k] for k in order], order, loc='outside upper center', ncols=4, handlelength=2.6, frameon=False); return fig


def square(cases):
    """square cylinder at the Reynolds number 40 from Mach 0.49 to 2.2: speed and streamlines, boltzmannFoam above and momentFoam below"""
    K = Kinetic(); W, H = 10., 7.35; fig = plt.figure(figsize=(W, H)); box = lambda x, y, w, h: fig.add_axes([x/W, y/H, w/W, h/H]); TAG = dict(fontsize=9.5, bbox=dict(boxstyle='round,pad=.22', fc='white', ec='#555', lw=.7), zorder=9); mesh = Y.square_mesh(1, True)
    x = np.linspace(-1.8, 3.7, 441); y = np.linspace(.004, 1.45, 117); lev = np.linspace(0, 1.3, 27); w = 4.55; h = w*2.9/5.5; q = table('drag'); drag = {(float(a), float(b)): float(v) for a, b, v in zip(q['Kn'], q['s'], q['value'])}
    for i, (Kn, m) in enumerate(((.02, 'R26'), (.04, 'R26'), (.06, 'R26'), (.09, 'R13'))):
        U = 40*run.mu(Kn); r = cases('square_Kn%g_Re40' % Kn, m); ax = box((.5, 5.35)[i % 2], (4.42, 1.2)[i//2], w, h); cd, L = Y.drag_and_wake(r, U, *mesh[1:]); seeds = lambda s: np.array([(-1.78, s*q) for q in (.12, .35, .6, .85, 1.1, 1.35)])
        for s, F, long in ((1, K('square%g' % Kn), run.published('square_kinetic', Kn=Kn, component='wake', s='40')[1][0]), (-1, on_blocks(r, mesh), L)):
            u, v = (sample(F, c, x, y, (-.5, -1, .5, .5))/U for c in ('ux', 'uy')); o = slice(None, None, s); im = field(ax, x, (s*y)[o], np.hypot(u, v)[o], u[o], (s*v)[o], lev, seeds=seeds(s)); vortex(ax, F, x, y, s, long)
        ax.axhline(0, color='white', lw=1.6, zorder=6); ax.add_patch(Rectangle((-.5, -.5), 1, 1, fc=WALL, ec='black', lw=.9, zorder=7)); axes(ax, [-1, 0, 1, 2, 3], [-1, 0, 1], 'x / L' if i > 1 else '', 'y / L' if i % 2 == 0 else '', (-1.8, 3.7), (-1.45, 1.45))
        ax.set_title('Mach %.2f, Kn %g' % (U/np.sqrt(5/3), Kn), fontsize=11.5); ax.text(3.6, 1.36, 'boltzmannFoam, drag %.3f' % drag[Kn, 40.], ha='right', va='top', **TAG); ax.text(3.6, -1.36, 'momentFoam %s, drag %.3f' % (m, cd), ha='right', va='bottom', **TAG)
    c = fig.colorbar(im, cax=box(3.3, .52, 3.4, .1), orientation='horizontal', ticks=np.arange(0, 1.31, .2)); c.outline.set_linewidth(.6); c.ax.tick_params(pad=1.5, labelsize=9); fig.text(5/W, .17/H, 'speed / speed of the stream', ha='center', va='center', fontsize=10); return fig
