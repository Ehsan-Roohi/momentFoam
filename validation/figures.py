#!/usr/bin/env python3
"""Draws the figures of the web page from the cases that run.py has kept:

    python3 validation/run.py --keep cases
    python3 validation/figures.py cases

cavity.png      temperature and heat flow in the square cavity with a moving lid, DSMC, R26 and R13, Kn 0.1 and 0.4
breakdown.png   the same cavity from Kn 0.05 to 5: differences in velocity and temperature, force on the lid, heat into it
fastlid.png     the same cavity with the lid at Mach 1, Kn 0.1 and 0.4: temperature and heat flow
validity.png    map over Knudsen and Mach number: differences of R13 and R26 in all flows with a reference (validity.csv, the cavity and the cylinder)
profiles.png    velocity, temperature and heat flux on the center lines at Kn 0.05 and 0.2
geometries.png  heated cavity, duct, cube, backward step and grain, R26 beside DSMC
yang2019.png    channel and cavity of Yang, Tang and Yang (2019) against their DVM, R26 and R13
gu2019.png      cylinder in a subsonic stream against DSMC, R13 and R26 of Gu, Barber, John and Emerson (2019)
yang2020.png, yang_fields.png, square.png   flows of yang_flows.py, drawn by yang_figures.py
grain_line.png  grain in a stream at Mach 0.31 and 2, R13, R26 and DSMC on lines through its middle (grain_slow.jpg, grain_Ma2.jpg: grain_picture.py)

Needs numpy, scipy and matplotlib. The maps of DSMC in the square cavity are smoothed (quadratic fit to 5 x 5 blocks of cells), the others are not; at the step means over three cells along x."""
import os, sys
import numpy as np
import matplotlib
if __name__ == '__main__': matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.path import Path
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run, yang_figures

RED, BLUE, GREY = '#C7302E', '#2A6CB0', '#D9D9D9'
STYLE = dict(R13=dict(color=BLUE, ls=(0, (5, 2)), lw=1.8), R26=dict(color=RED, ls='-', lw=1.9)); DOT = dict(ls='', marker='o', mfc='white', mec='black', ms=4.6, mew=1.0)
TAG = dict(fontsize=10, bbox=dict(boxstyle='round,pad=.25', fc='white', ec='#555', lw=.7), zorder=9)
SHEET = {'font.size': 10.5, 'axes.titlesize': 12, 'axes.titlelocation': 'left', 'axes.labelsize': 12, 'legend.fontsize': 10.5, 'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5, 'axes.spines.top': False,
         'axes.spines.right': False, 'legend.frameon': False}
GAMMA, SPEED = r'T/T_0', r'\sqrt{RT_0}'


def fine(axes, G, y, x):
    """values of cells on a finer grid that reaches the walls"""
    Y, X = np.meshgrid(y, x, indexing='ij'); return run.linear(axes, G, (Y, X))
def smooth(G, w=5):
    """quadratic least-squares fit to w x w values around each value"""
    n, m = G.shape; o = np.empty_like(G, dtype=float); s = np.arange(w); J, I = np.meshgrid(s, s, indexing='ij'); A = np.stack([J*0 + 1, I, J, I*I, I*J, J*J], -1).reshape(-1, 6); P = np.linalg.pinv(A)
    for j in range(n):
        for i in range(m): b, a = min(max(j - w//2, 0), n - w), min(max(i - w//2, 0), m - w); c = P@G[b:b+w, a:a+w].ravel(); v, u = j - b, i - a; o[j, i] = c@(1, u, v, u*u, u*v, v*v)
    return o
def frame(ax, x, y, xl=True, yl=True):
    f = lambda v: ('%g' % v).replace('-', '\u2212'); ax.set_xticks(x, [f(v) if xl else '' for v in x]); ax.set_yticks(y, [f(v) if yl else '' for v in y]); ax.set_aspect('equal')
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(.8)
def tag(ax, text, x=.04, y=.955): ax.text(x, y, text, transform=ax.transAxes, ha='left' if x < .5 else 'right', va='top' if y > .5 else 'bottom', **TAG)


class Cases:
    def __init__(self, folder): self.folder = folder
    def __call__(self, name, model): return run.read_case(os.path.join(self.folder, name + '_' + model), 'momentFoam' + model.rstrip('g'))
    def field(self, name, model, shape, layer=None): r = self(name, model); return lambda c: run.cells(r, c, shape) if layer is None else run.cells(r, c, shape)[layer]


def cavity(cases, Kns=(0.1, 0.4), levels={0.1: np.linspace(.980, 1.040, 31), 0.4: np.linspace(.970, 1.050, 33)}, Ma=None, step=.01, model='R26'):
    rows, mach = len(Kns), '_Ma%g' % Ma if Ma else ''; s, W, H = 2.6, 10.0, .72 + 3.08*len(Kns); fig = plt.figure(figsize=(W, H)); g = np.linspace(0, 1, 161); half = [0, .5, 1]
    for i, Kn in enumerate(Kns):
        D = run.reference('cavity_Kn%g' % Kn + mach); y0 = H - .42 - s - i*3.08; lv = levels[Kn]
        for j, m in enumerate(('DSMC', 'R26', 'R13')):
            ax = fig.add_axes([(.62 + j*2.85)/W, y0/H, s/W, s/H]); a, f = (D['x'], lambda c: smooth(D[c])) if m == 'DSMC' else (run.centres(64), cases.field('cavity%g' % Kn + mach, model if m == 'R26' else m, (64, 64)))
            T, qx, qy = (fine((a, a), f(c), g, g) for c in ('T', 'qx', 'qy')); im = ax.contourf(g, g, T, lv, cmap='jet', extend='both'); ax.streamplot(g, g, qx, qy, color='black', linewidth=.75, density=.85, arrowsize=.8)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1); frame(ax, half, half, i == rows - 1, j == 0); tag(ax, m, y=.045)
            if i == rows - 1: ax.set_xlabel('x / L', labelpad=1)
            if j == 0: ax.set_ylabel('y / L', labelpad=1); ax.set_title('Lid moving to the right, Kn %g' % Kn + (', Mach %g' % Ma if Ma else ''))
        t = [v for v in np.arange(.5, 3, step) if lv[0] - 1e-9 <= v <= lv[-1] + 1e-9]; c = fig.colorbar(im, cax=fig.add_axes([9.15/W, (y0 + .1)/H, .14/W, (s - .2)/H]), ticks=t); c.set_label(r'temperature $%s$' % GAMMA); c.outline.set_linewidth(.6)
    return fig


def fastlid(cases): return cavity(cases, (0.1, 0.4), {k: np.linspace(.95, 1.35, 33) for k in (0.1, 0.4)}, Ma=1, step=.1, model='R26g')


def profiles(cases):
    P = {k: run.cavity_lines(k) for k in (0.05, 0.2)}; g = np.linspace(0, 1, 201); U = 0.40019264; x = run.centres(64); mid = np.full_like(g, .5); fig, A = plt.subplots(2, 3, figsize=(10, 6.3), layout='constrained')
    for (Kn, c, h, f, t, l), ax in zip(((0.05, 'ux', False, 1/U, 'Velocity, Kn 0.05', r'$u/U$'), (0.05, 'T', False, 1, 'Temperature, Kn 0.05', r'$%s$' % GAMMA), (0.05, 'qx', False, 1, 'Heat flux along the lid, Kn 0.05', r'$q_x/(p_0%s)$' % SPEED),
                                        (0.2, 'ux', False, 1/U, 'Velocity, Kn 0.2', r'$u/U$'), (0.2, 'T', False, 1, 'Temperature, Kn 0.2', r'$%s$' % GAMMA), (0.2, 'qx', False, 1, 'Heat flux along the lid, Kn 0.2', r'$q_x/(p_0%s)$' % SPEED)), A.ravel()):
        s, v, k = P[Kn][c]; k = k == h; ax.plot(s[k].reshape(-1, 4).mean(1), f*v[k].reshape(-1, 4).mean(1), **DOT, label='DSMC')
        for m in ('R13', 'R26'): ax.plot(g, f*run.linear((x, x), cases.field('cavity%g' % Kn, m, (64, 64))(c), (mid, g) if h else (g, mid)), label=m, **STYLE[m])
        ax.set_title(t); ax.set_ylabel(l); ax.set_xlabel('y / L, at x = L / 2'); ax.set_xlim(-.02, 1.02); ax.margins(y=.06); ax.ticklabel_format(axis='y', useOffset=False)
    A[0, 0].legend(loc='upper left', handlelength=2.6)
    return fig


def breakdown(cases):
    """square cavity, slow lid: R13, R26 as far as it has a solution, and R26 with the gradients alone in its closures (R26g), against the Knudsen number"""
    K = [k for k in run.CAVITY if run.cavity_lines(k)]; x = run.centres(64); D, F = {}, {}; fig, A = plt.subplots(2, 2, figsize=(10, 7.7), layout='constrained')
    for m in ('R13', 'R26', 'R26g'):
        for k in K:
            if not os.path.isdir(os.path.join(cases.folder, 'cavity%g_%s' % (k, m))): continue
            r = run.read_case(os.path.join(cases.folder, 'cavity%g_%s' % (k, m)), 'momentFoam' + m.rstrip('g')); P = run.cavity_lines(k); g = r['patches']['lid']; F[m, k] = -g['Fx'], g['heat']
            D[m, k] = [run.difference(run.linear((x, x), run.cells(r, c, (64, 64)), (np.where(h, .5, s), np.where(h, s, .5))), v) for c in ('ux', 'T') for s, v, h in (P[c],)]
    S = dict(R13=dict(STYLE['R13'], marker='s', ms=5, label='R13'), R26=dict(STYLE['R26'], marker='o', ms=5.5, label='R26'), R26g=dict(color=RED, ls=':', lw=1.8, marker='o', mfc='white', ms=5.5, label='R26, closureProducts 0'))
    R = {k: run.reference('cavity_Kn%g' % k) for k in K if os.path.exists(os.path.join(run.REF, 'cavity_Kn%g.npz' % k))}
    for ax, (T, i, name) in zip(A.ravel(), ((D, 0, 'Velocity along the lid'), (D, 1, 'Temperature'), (F, 0, 'Force on the lid'), (F, 1, 'Heat into the lid'))):
        for m in ('R26g', 'R13', 'R26'): k = [q for q in K if (m, q) in T]; ax.plot(k, [T[m, q][i] for q in k], zorder=3 + (m == 'R26'), **S[m])
        if T is F: ax.plot(list(R), [-R[k]['force'] if i == 0 else R[k]['heatLid'] for k in R], label='DSMC', zorder=6, **dict(DOT, ms=7, mew=1.3)); ax.set_ylabel(r'$F/(p_0L)$' if i == 0 else r'$Q/(p_0%sL)$' % SPEED)
        else: ax.set_ylabel('difference from DSMC, % of range'); ax.axhline(5, color='#888', lw=.8, ls=(0, (2, 3)), zorder=1)
        ax.set_ylim(bottom=0); ax.set_xscale('log'); ax.set_xticks(K, ['%g' % k for k in K]); ax.minorticks_off(); ax.set_xlabel('Knudsen number'); ax.set_title(name)
    h, l = A[1, 0].get_legend_handles_labels(); o = [l.index(n) for n in ('DSMC', 'R13', 'R26', 'R26, closureProducts 0')]; fig.legend([h[i] for i in o], [l[i] for i in o], loc='outside lower center', ncols=4, handlelength=2.8, columnspacing=2.4)
    return fig


def validity(cases):
    """difference in %, written into a marker, for each flow (rows, by the Mach number of the stream or the lid) against the Knudsen number"""
    import csv
    rows = [(d['flow'], float(d['Mach']), float(d['Kn']), d['model'], None if d['difference'] == 'no solution' else abs(float(d['difference']))) for d in csv.DictReader(l for l in open(os.path.join(HERE, 'validity.csv')) if l[0] != '#')]; x = run.centres(64)
    for Kn, Ma in [(k, None) for k in run.CAVITY] + run.FAST:
        tag = '_Ma%g' % Ma if Ma else ''; P = run.cavity_lines(Kn, tag)
        for m in ('R13', 'R26', 'R26g'):
            case = os.path.join(cases.folder, 'cavity%g%s_%s' % (Kn, tag, m))
            if not P or not os.path.isdir(case) or (m == 'R26g' and os.path.isdir(case[:-1])): continue
            r = run.read_case(case, 'momentFoam' + m.rstrip('g')); s, v, h = P['T']; rows.append(('cavity', Ma or .31, Kn, m, run.difference(run.linear((x, x), run.cells(r, 'T', (64, 64)), (np.where(h, .5, s), np.where(h, s, .5))), v)))
    for d in csv.DictReader(l for l in open(os.path.join(run.REF, 'cylinder.csv')) if l[0] != '#'):                     # the larger of the differences in drag and heat, without the solutions that keep 15 % of the first-order dissipation
        for m in ('R13', 'R26'):
            Kn, Ma = float(d['Kn']), float(d['Mach']); case = os.path.join(cases.folder, 'cylinder%g%s_%s' % (Kn, '' if Ma == 2 else '_Ma%g' % Ma, m))
            if os.path.isdir(case) and '0.15)' not in open(case + '/system/momentSolution').read(): g = run.read_case(case, 'momentFoam' + m)['patches']['cylinder']; k = np.pi/g['area']; rows.append(('cylinder', Ma, Kn, m, 100*max(abs(g['Fx']*k/float(d['drag']) - 1), abs(g['heat']*k/float(d['heat']) - 1))))
    S = {float(l['Kn']): float(l['CD']) for l in csv.DictReader(l for l in open(os.path.join(run.REF, 'gu2019_cylinder.csv')) if l[0] != '#') if l['CD'] and l['method'] == 'DSMC'}
    for Kn in S:                                                                                         # drag at Reynolds number 0.5
        for m in ('R13', 'R26'):
            case = os.path.join(cases.folder, 'slow_Kn%g_%s' % (Kn, m))
            if os.path.isdir(case): g = run.read_case(case, 'momentFoam' + m)['patches']['cylinder']; rows.append(('cylinder', 0., Kn, m, 100*abs(2*np.pi*g['Fx']/g['area']/(.5*run.mu(Kn))**2/S[Kn] - 1)))
    names = {('channel', 0): 'Channel, slow flow, flow rate', ('sphere', 0): 'Sphere, slow stream, drag', ('cylinder', 0): 'Cylinder, slow stream, drag', ('cavity', .31): 'Cavity, lid at Mach 0.31, temperature'}; order = {'cavity': 0, 'cylinder': 1, 'sphere': 2, 'normal shock': 3}
    keys = [k for k in names] + sorted({r[:2] for r in rows} - set(names), key=lambda k: (k[1], order[k[0]])); Y = {k: i for i, k in enumerate(keys)}
    for k in keys: names.setdefault(k, 'Cavity, lid at Mach %g, temperature' % k[1] if k[0] == 'cavity' else '%s, Mach %g, %s' % (k[0].capitalize(), k[1], 'thickness' if 'shock' in k[0] else 'drag and heat' if k[1] > 1 else 'drag'))
    fig, A = plt.subplots(1, 2, figsize=(10, 1.5 + .4*len(keys)), sharey=True, layout='constrained')
    for ax, m in zip(A, ('R13', 'R26')):
        place = {}                                                                                      # squares that would lie on each other are moved apart by equal parts
        for k in keys:
            K = sorted(r[2] for r in rows if r[:2] == k and r[3].rstrip('g') == m); x = np.log10(K)
            for _ in range(60):
                for i in range(len(x) - 1): e = max(0, .153 - x[i+1] + x[i])/2; x[i] -= e; x[i+1] += e
            place.update({(*k, a): 10**b for a, b in zip(K, x)})
        for f, Ma, Kn, q, d in rows:
            if q.rstrip('g') != m: continue
            y = Y[f, Ma]; Kn = place[f, Ma, Kn]
            if d is None: ax.plot(Kn, y, marker='x', ms=10, mew=2.4, color='#555', ls='', zorder=4); continue
            n = round(d); c = '#2E8B57' if n <= 5 else '#F5B335' if n <= 15 else '#C7302E'; ax.plot(Kn, y, marker='s', ms=17.5, mfc=c, mec='white', mew=1.2, ls='', zorder=3)
            ax.text(Kn, y - .02, '%d' % n + ('*' if q == 'R26g' else ''), ha='center', va='center', fontsize=7.6 if n > 9 and q == 'R26g' else 8.5, color='black' if c == '#F5B335' else 'white', zorder=5, fontweight='bold')
        for i in range(len(keys)): ax.axhline(i, color='#E4E4E4', lw=.8, zorder=1)
        ax.set_xscale('log'); ax.set_xlim(.04, 6.6); K = [.05, .1, .2, .5, 1, 2, 5]; ax.set_xticks(K, ['%g' % k for k in K]); ax.minorticks_off(); ax.set_ylim(-.6, len(keys) - .4); ax.set_title(m); ax.set_xlabel('Knudsen number')
        ax.set_yticks(range(len(keys)), [names[k] for k in keys]); ax.tick_params(axis='y', length=0)
    H = [plt.Line2D([], [], ls='', marker='s', ms=11, mfc=c, mec='white', label=n) for c, n in (('#2E8B57', 'within 5 %'), ('#F5B335', '6 to 15 %'), ('#C7302E', 'more than 15 %'))] + [plt.Line2D([], [], ls='', marker='x', ms=9, mew=2.4, color='#555', label='no solution')]
    fig.legend(handles=H, loc='outside lower center', ncols=4, columnspacing=1.6, handletextpad=.3)
    return fig


def section(stl):
    """outline of the grain in the plane z = 0"""
    T = np.array([[float(v) for v in l.split()[1:]] for l in open(stl) if l.strip().startswith('vertex')]).reshape(-1, 3, 3); o = []
    for t in T:
        z = t[:, 2]; p = [t[a, :2] + z[a]/(z[a] - z[b])*(t[b, :2] - t[a, :2]) for a, b in ((0, 1), (1, 2), (2, 0)) if (z[a] > 0) != (z[b] > 0)]
        if len(p) == 2: o.append((p[0] + p[1])/2)
    o = np.array(o); o = o[np.argsort(np.arctan2(o[:, 1], o[:, 0]))]; return np.vstack([o, o[:1]])


def plane(cases, model, g, names=('T', 'ux', 'uy')):
    """the grain: fields in the plane z = 0"""
    r = cases('grain', model); C = run.cell_centres(r['case']); V = np.stack([r['f'][run.COMP[c][0]][''][:, run.COMP[c][1]] for c in names], 1); X, Y = np.meshgrid(g, g); s = np.array([2.4, 0, 0])
    C, V = np.vstack([C, C - s, C + s]), np.vstack([V]*3); k = (abs(C[:, 0]) < 1.5) & (abs(C[:, 2]) < 0.35); return run.scattered(C[k], V[k], np.stack([X.ravel(), Y.ravel(), 0*X.ravel()], 1)).reshape(len(g), len(g), len(names))


def geometries(cases):
    W, H = 10.0, 10.36; fig = plt.figure(figsize=(W, H)); box = lambda x, y, w, h: fig.add_axes([x/W, (y + .16)/H, w/W, h/H]); line = dict(color='black', linewidth=.6, arrowsize=.65); s = 2.05
    A = dict(a=box(.55, 7.7, s, s), b=box(3.05, 7.7, s, s), c=box(5.55, 7.7, s, s), d=box(7.8, 7.7, s, s), e=box(.55, 4.6, 4.5, 1.6), f=box(5.35, 4.6, 4.5, 1.6), g=box(.55, .95, 2.2, 2.2), h=box(3.0, .95, 2.2, 2.2), i=box(6.55, .95, 3.3, 2.2))
    def bar(im, x, w, y, label, ticks): c = fig.colorbar(im, cax=box(x, y, w, .09), orientation='horizontal', ticks=ticks); c.set_label(label, labelpad=2); c.outline.set_linewidth(.6)
    N = run.centres; R = {k: run.reference(k) for k in ('heated', 'duct', 'cube', 'step', 'grain')}; g = np.linspace(0, 1, 121); half = [0, .5, 1]

    def halves(ax, left, a, right, b, c, levels, lines=None):
        L, Q = fine((a, a), left(c), g, g), fine((b, b), right[c], g, g); M = np.where(g[None] < .5, L, Q); M[:, 60] = (L[:, 60] + Q[:, 60])/2; im = ax.contourf(g, g, M, levels, cmap='jet', extend='both')
        for G, p, k in ((left, a, slice(0, 61)), (right.get, b, slice(60, 121))) if lines else (): u, v = (fine((p, p), G(q), g, g)[:, k] for q in lines); ax.streamplot(g[k], g, u, v, density=.62, zorder=4, **line)
        ax.plot([.5, .5], [0, 1], color='white', lw=3.2, zorder=5); ax.plot([.5, .5], [0, 1], color='black', lw=.9, zorder=6); ax.set_xlim(0, 1); ax.set_ylim(0, 1); return im
    im = halves(A['a'], cases.field('heated', 'R26', (64, 64)), N(64), R['heated'], N(40), 'T', np.linspace(1, 1.27, 28), ('qx', 'qy')); bar(im, .55, s, 7.12, r'temperature $%s$' % GAMMA, [1, 1.1, 1.2])
    im = halves(A['b'], cases.field('duct', 'R26', (2, 32, 32), 0), N(32), R['duct'], N(40), 'uz', np.linspace(0, .42, 29)); bar(im, 3.05, s, 7.12, r'axial velocity $u_z/%s$' % SPEED, [0, .1, .2, .3, .4])
    for k, f, a in (('c', cases.field('cube', 'R26', (16, 32, 32), -1), N(32)), ('d', lambda c: R['cube'][c][-1], N(20))):
        u, v = (fine((a, a), f(c), g, g) for c in ('ux', 'uy')); im = A[k].contourf(g, g, np.hypot(u, v), np.linspace(0, .28, 29), cmap='jet', extend='max'); A[k].streamplot(g, g, u, v, density=.75, **line); A[k].set_xlim(0, 1); A[k].set_ylim(0, 1)
    bar(im, 5.55, 4.3, 7.12, r'speed in the middle plane $|u|/%s$' % SPEED, [0, .05, .1, .15, .2, .25])

    n = 64; h, a, b = n//2, 3*n//2, 7*n//2; r = cases('step', 'R26'); S = R['step']; X, Y = np.meshgrid(S['x'], S['y']); solid = (X < 1.5) & (Y < .5)
    def G(c):
        f, i = run.COMP[c]; v = r['f'][f][''][:, i]; q = np.zeros((n, a + b)); q[h:, :a] = v[:a*h].reshape(h, a); q[:h, a:] = v[a*h:a*h + b*h].reshape(h, b); q[h:, a:] = v[a*h + b*h:].reshape(h, b); return q
    mean = lambda q: (np.roll(q, 1, 1) + q + np.roll(q, -1, 1))/3; D = lambda c: mean(np.where(solid, 0, S[c])); gx, gy = np.linspace(.8, 3.6, 141), np.linspace(.02, .98, 49)
    for k, xs, ys, u, v in (('e', N(5*n, 5.), N(n), G('ux'), G('uy')), ('f', S['x'], S['y'], D('ux'), D('uy'))):
        im = A[k].contourf(xs, ys, u, np.linspace(0, .28, 29), cmap='jet', extend='both'); p, q = (fine((ys, xs), w, gy, gx) for w in (u, v)); p[(gx[None] < 1.5) & (gy[:, None] < .5)] = np.nan; A[k].streamplot(gx, gy, p, q, density=(1.3, .55), **line)
        A[k].add_patch(Rectangle((0, -.1), 1.5, .6, fc=GREY, ec='black', lw=.9, zorder=7)); A[k].set_xlim(.8, 3.6); A[k].set_ylim(0, 1)
    bar(im, .55, 9.3, 4.02, r'velocity along the channel $u_x/%s$' % SPEED, [0, .05, .1, .15, .2, .25])

    O = section(os.path.join(HERE, '..', 'tutorials', 'particle', 'constant', 'triSurface', 'particle.stl')); D, j = R['grain'], 13; g = np.linspace(-1.2, 1.2, 97); e = D['x']; P = {m: plane(cases, m, g) for m in ('R13', 'R26')}; lv = np.linspace(1, 1.24, 25)
    im = A['g'].contourf(g, g, P['R26'][..., 0], lv, cmap='jet', extend='both'); A['h'].contourf(e, e, np.ma.masked_invalid(D['T'][j]), lv, cmap='jet', extend='both')
    q = P['R26'][..., 1:].copy(); q[Path(O).contains_points(np.stack([v.ravel() for v in np.meshgrid(g, g)], 1)).reshape(97, 97)] = np.nan; A['g'].streamplot(g, g, q[..., 0], q[..., 1], density=.8, **line)
    t = np.linspace(e[0], e[-1], len(e)); A['h'].streamplot(t, t, D['ux'][j], D['uy'][j], density=.8, **line)
    for k in 'gh': A[k].add_patch(Polygon(O, fc=GREY, ec='black', lw=1, zorder=7)); A[k].set_xlim(-1.2, 1.2); A[k].set_ylim(-1.2, 1.2)
    bar(im, .55, 4.65, .37, r'temperature $%s$' % GAMMA, [1, 1.05, 1.1, 1.15, 1.2]); w = O[np.abs(O[:, 0]) < .03][:, 1]; lo, hi = w.min(), w.max(); ax = A['i']
    for m in ('R13', 'R26'): v = P[m][:, 48, 0].copy(); v[(g > lo) & (g < hi)] = np.nan; ax.plot(g, v, label=m, **STYLE[m])
    ax.plot(e, D['T'][j][:, j], label='DSMC', **DOT); ax.axvspan(lo, hi, fc=GREY, ec='none'); ax.text((lo + hi)/2, 1.03, 'grain', ha='center', va='center'); ax.set_xlim(-1.25, 1.25); ax.set_ylim(1, 1.25)
    ax.set_xlabel('y / L, at x = z = 0'); ax.set_ylabel(r'temperature $%s$' % GAMMA); ax.legend(loc='upper center', bbox_to_anchor=(.51, .97), handlelength=2.6)
    for k in 'abcd': frame(A[k], half, half, yl=k == 'a')
    for k in 'ef': frame(A[k], [1, 1.5, 2, 2.5, 3, 3.5], half, yl=k == 'e')
    for k in 'gh': frame(A[k], [-1, 0, 1], [-1, 0, 1], yl=k == 'g')
    for k in 'abcdefgh': A[k].set_xlabel('x / L', labelpad=1)
    for k in 'aeg': A[k].set_ylabel('y / L', labelpad=1)
    for k, v in dict(a='Cavity heated from below', b='Square duct', c='Lid-driven cube', e='Backward step', g='Grain from an STL file, in a sliding tube', i='The same, through the grain').items(): A[k].set_title(v)
    for k in 'ab': tag(A[k], 'R26'); tag(A[k], 'DSMC', x=.96)
    for k, m in zip('cdgh', ('R26', 'DSMC')*2): tag(A[k], m, y=.045 if k in 'cd' else .955)
    for k, m in zip('ef', ('R26', 'DSMC')): tag(A[k], m, x=.985, y=.06)
    return fig


def yang(cases):
    """top: channel, velocity; below: cavity at Kn 0.1 and 0.01, velocity and heat flux on the center lines, units of the paper: sqrt(2 R T0) and 1e-4 rho0 (2 R T0)^1.5"""
    fig = plt.figure(figsize=(10, 7.7), layout='constrained'); G = fig.add_gridspec(3, 12); U, Q = 1/2**.5, 1e4/2**1.5; own = {m: dict(STYLE[m], label='momentFoam ' + m, zorder=5) for m in STYLE}
    paper = dict(DVM=dict(color='#444444', lw=1.3, label='DVM (2019)', zorder=3), R26=dict(ls='', marker='^', ms=5, mfc='white', mec='black', mew=.9, label='R26 (2019)', zorder=6), R13=dict(ls='', marker='s', ms=4.2, mfc='white', mec='#2E7D32', mew=.9, label='R13 (2019)', zorder=6),
                 DSMC=dict(color='#E07B00', lw=1.3, label='DSMC (Roohi)', zorder=2)); x = run.centres(128); keep = {}
    for i, Kn in enumerate((0.1, 0.5, 1)):
        ax = fig.add_subplot(G[0, 3*i:3*i+3]); d = np.loadtxt(os.path.join(run.REF, 'channel_dvm_Kn%g.csv' % Kn), delimiter=',', comments='#'); ax.plot(d[:, 0], 100*d[:, 1], **paper['DVM'])
        for m in ('R13', 'R26'):
            s, v = run.published('yang2019_channel', Kn=Kn, curve=m); ax.plot(s, 100*v, **paper[m]); r = cases('channel%g' % Kn, m); w = 100*U*run.wall(r, 'ux', 'top')[0]
            ax.plot(np.r_[0, x, 1], np.r_[w, 100*U*run.cells(r, 'ux', (128, 2))[:, 0], w], **own[m])
        ax.set_title('Channel, Kn %g' % Kn); ax.set_xlabel('y / L'); keep.update(zip(*ax.get_legend_handles_labels()[::-1]))
        if i == 0: ax.set_ylabel(r'$100\,u_x/\sqrt{2RT_0}$')
    g = np.linspace(0, 1, 201); mid = np.full_like(g, .5)
    for j, Kn in enumerate((0.1, 0.01)):
        a = run.graded(64, 4 if Kn > .05 else 10)[0]; R = {m: cases('yang%g' % Kn, m) for m in ('R13', 'R26')}
        for i, (c, f, l) in enumerate((('ux', U, r'$u_x/\sqrt{2RT_0}$'), ('uy', U, r'$u_y/\sqrt{2RT_0}$'), ('qx', Q, r'$10^4q_x/\rho_0(2RT_0)^{3/2}$'), ('qy', Q, r'$10^4q_y/\rho_0(2RT_0)^{3/2}$'))):
            ax = fig.add_subplot(G[1 + j, 3*i:3*i+3])
            for k in ('DSMC', 'DVM', 'R13', 'R26'):
                s, v = run.published('yang2019_cavity', Kn=Kn, component=c, curve=k)
                if len(s): ax.plot(s, f*v, **paper[k])
            for m in ('R13', 'R26'): ax.plot(g, f*run.linear((a, a), run.cells(R[m], c, (64, 64)), (g, mid) if c in ('ux', 'qx') else (mid, g)), **own[m])
            ax.set_title('Cavity, Kn %g' % Kn if i == 0 else ''); ax.set_ylabel(l); ax.set_xlabel('y / L' if c in ('ux', 'qx') else 'x / L'); keep.update(zip(*ax.get_legend_handles_labels()[::-1]))
    ax = fig.add_subplot(G[0, 9:]); ax.axis('off'); order = ['momentFoam R26', 'momentFoam R13', 'R26 (2019)', 'R13 (2019)', 'DVM (2019)', 'DSMC (Roohi)']; ax.legend([keep[k] for k in order], order, loc='center', handlelength=2.6)
    return fig


def subsonic(cases):
    """a cylinder in a subsonic stream against Gu, Barber, John and Emerson (2019). Top: length of the wake, angle of separation, drag at Re 0.5; below: speed and streamlines of R26 at Kn 0.05"""
    import csv
    from scipy.interpolate import PchipInterpolator
    P = [l for l in csv.DictReader(l for l in open(os.path.join(run.REF, 'gu2019_cylinder.csv')) if l[0] != '#')]; n = 80; e = run.rings(n)[1]; m = len(e) - 1; W, H = 10., 6.85; fig = plt.figure(figsize=(W, H)); box = lambda x, y, w, h: fig.add_axes([x/W, y/H, w/W, h/H]); N = {}
    A = [box(x, 3.5, 2.68, 2.55) for x in (.62, 3.88, 7.14)]; paper = dict(R26=dict(color='#777', lw=1.2, label='R26 of the paper'), R13=dict(color='#777', lw=1.2, ls=(0, (4, 2)), label='R13 of the paper')); there = lambda name, M: os.path.isdir(os.path.join(cases.folder, name + '_' + M))
    def curve(ax, x, y, **o): s = np.linspace(x[0], x[-1], 300); ax.plot(s, PchipInterpolator(x, y)(s), **o)
    for i, (ax, c) in enumerate(zip(A, ('wakeLength', 'separationAngle'))):
        for Kn, mark in ((.05, 'o'), (.07, 's')):
            for M in ('R13', 'R26'):
                curve(ax, *np.array(sorted((float(l['Re']), float(l[c])) for l in P if l[c] and l['method'] == M and float(l['Kn']) == Kn)).T, zorder=2, **paper[M]); name = lambda Re: 'subsonic_Kn%g_Re%g' % (Kn, Re)
                v = N.setdefault((M, Kn), sorted((Re, *run.wake(cases(name(Re), M), n)) for Re in run.SUBSONIC[Kn] if there(name(Re), M)))
                if len(v) > 2: R, y = np.array(v).T[[0, 1 + i]]; curve(ax, R, y, zorder=4, label='momentFoam ' + M, **STYLE[M])
            ax.plot(*np.array([(float(l['Re']), float(l[c])) for l in P if l[c] and l['method'] == 'DSMC' and float(l['Kn']) == Kn]).T, zorder=6, **dict(DOT, marker=mark, ms=5.6, mew=1.2, label='DSMC of the paper'))
        ax.set_xlabel('Reynolds number'); ax.set_xlim(9, 30); ax.set_ylim(0, (.75, 42)[i]); ax.set_ylabel(('length / D', 'degrees from the rear')[i]); ax.set_title(('Length of the wake', 'Where the flow separates')[i])
        for s, x, y in (('Kn 0.05', *((24.3, .66), (24.6, 37.9))[i]), ('Kn 0.07', *((19.4, .19), (11.6, 14.2))[i])): ax.text(x, y, s)
    ax = A[2]
    for M in ('R13', 'R26'):
        curve(ax, *np.array(sorted((float(l['Kn']), float(l['CD'])) for l in P if l['CD'] and l['method'] == M)).T, zorder=2, **paper[M]); v = []
        for Kn in run.SLOW:
            if there('slow_Kn%g' % Kn, M): q = cases('slow_Kn%g' % Kn, M)['patches']['cylinder']; U = .5*run.mu(Kn); v.append((Kn, 2*q['Fx']*np.pi/2/q['area']/(U*U/2)))
        if len(v) > 2: curve(ax, *np.array(v).T, zorder=4, **STYLE[M])
    ax.plot(*np.array([(float(l['Kn']), float(l['CD'])) for l in P if l['CD'] and l['method'] == 'DSMC']).T, zorder=6, **dict(DOT, ms=5.6, mew=1.2)); ax.set_xlabel('Knudsen number'); ax.set_xlim(0, 1.05); ax.set_ylim(4, 17); ax.set_ylabel('drag coefficient'); ax.set_title('Drag at Reynolds number 0.5')
    h, l = A[0].get_legend_handles_labels(); o = [l.index(k) for k in ('momentFoam R26', 'momentFoam R13', 'R26 of the paper', 'R13 of the paper', 'DSMC of the paper')]; fig.legend([h[k] for k in o], [l[k] for k in o], loc='upper center', bbox_to_anchor=(.5, 1.0), ncols=5, handlelength=2.4, columnspacing=1.6)
    x, y = np.linspace(-.8, 2.3, 311), np.linspace(-1, 1, 201); X, Y = np.meshgrid(x, y); r_, t_ = np.hypot(X, Y), np.arctan2(abs(Y), X); a = ((np.arange(n) + .5)*np.pi/n, (e[1:] + e[:-1])/2)
    for i, Re in enumerate((14, 22, 28)):
        ax = box((.62, 3.88, 7.14)[i], .98, 2.68, 2.68*2/3.1); f = cases.field('subsonic_Kn0.05_Re%g' % Re, 'R26', (n, m)); U = Re*run.mu(.05); u, v = (run.linear(a, f(c), (t_, r_))/U for c in ('ux', 'uy')); v = v*np.sign(Y); u[r_ < .5] = v[r_ < .5] = np.nan
        im = ax.contourf(x, y, np.hypot(u, v), np.linspace(0, 1.3, 27), cmap='jet', extend='max'); ax.streamplot(x, y, u, v, color='black', linewidth=.8, density=6, arrowsize=.8, start_points=np.stack([np.full(9, -.79), np.linspace(-.92, .92, 9)], 1), broken_streamlines=False)
        ur = f('rho')*(f('ux')*np.cos(a[0])[:, None] + f('uy')*np.sin(a[0])[:, None])*a[1]*np.pi/n; psi = np.cumsum(ur, 0)[:n//2, :60]; b, r = np.meshgrid(a[0][:n//2] + np.pi/2/n, a[1][:60], indexing='ij')                    # stream function from the axis on: negative inside the vortices
        for s in (1, -1): ax.contour(r*np.cos(b), s*r*np.sin(b), psi, sorted(psi.min()*q for q in (.02, .3, .7)), colors='white', linewidths=.9, linestyles='-')
        ax.add_patch(plt.Circle((0, 0), .5, fc=GREY, ec='black', lw=.9, zorder=7)); ax.set_xlim(-.8, 2.3); ax.set_ylim(-1, 1); frame(ax, [0, 1, 2], [-1, 0, 1], yl=i == 0); ax.set_xlabel('x / D', labelpad=1); ax.set_title('R26, Kn 0.05, Re %g, Mach %.2f' % (Re, U/np.sqrt(5/3)), fontsize=10)
        if i == 0: ax.set_ylabel('y / D', labelpad=1)
    c = fig.colorbar(im, cax=box(3.9, .36, 3.4, .1), orientation='horizontal', ticks=np.arange(0, 1.31, .2)); c.outline.set_linewidth(.6); c.ax.tick_params(pad=1.5); fig.text(3.8/W, .41/H, 'speed / speed of the stream', ha='right', va='center'); return fig


def stream(cases):
    """the grain in a stream at Mach 0.31 and 2, as far as run.py has kept these cases: on the line through its middle along the stream, and for the slow stream also on the line across it at x = 0"""
    from grain_mesh import radius
    F = [f for f in (('grain_slow', ('R13', 'R26'), (('x', 'ux'), ('x', 'p'), ('z', 'ux'))), ('grain_Ma2', ('R13', 'R26'), (('x', 'T'), ('x', 'rho'), ('x', 'ux')))) if os.path.isdir(os.path.join(cases.folder, f[0] + '_R13'))]
    fig, A = plt.subplots(len(F), 3, figsize=(10, 3.05*len(F)), layout='constrained', squeeze=False); NAMES = dict(T='temperature', rho='density', ux='velocity', p='pressure'); FIELDS = ('ux', 'rho', 'T'); end = lambda *d: float(radius(np.array([d], float))[0])
    for axes, (flow, models, names) in zip(A, F):
        R = run.reference(flow); U = float(R['Mach'])*np.sqrt(5/3); column = np.argsort(abs(R['x']))[:2]; gas = {}
        for M in models: r = cases(flow, M); gas[M] = run.cell_centres(r['case']), np.stack([r['f'][run.COMP[f][0]][''][:, run.COMP[f][1]] for f in FIELDS], 1)
        for ax, (along, c) in zip(axes, names):
            lo, hi, (a, b) = (-end(-1, 0, 0), end(1, 0, 0), (-1.95, 2.45)) if along == 'x' else (-end(0, 0, -1), end(0, 0, 1), (-2.3, 2.3)); s = R[along]; v = (R['axis_' + c] if along == 'x' else R[c][column].mean(0))/(U if c == 'ux' else 1)
            k = np.isfinite(v) & (s > a) & (s < b) & ((s < lo - .025) | (s > hi + .025)); ax.plot(s[k], v[k], zorder=3, label='DSMC', **dict(DOT, ms=3.8, mew=.9)); ax.axvspan(lo, hi, color=GREY, lw=0)
            for M, (C, V) in gas.items():
                near = (np.hypot(C[:, 1], C[:, 2 if along == 'x' else 0]) < 1.2) & (abs(C[:, 0 if along == 'x' else 2]) < 4)
                for j, g in enumerate((np.linspace(a, lo, 140), np.linspace(hi, b, 140))):
                    w = run.scattered(C[near], V[near], np.stack([g, 0*g, 0*g] if along == 'x' else [0*g, 0*g, g], 1)); ax.plot(g, dict(ux=w[:, 0]/U, rho=w[:, 1], T=w[:, 2], p=w[:, 1]*w[:, 2])[c], zorder=4, label='momentFoam ' + M if j == 0 else None, **STYLE[M])
            ax.set_title('Mach %.2g, %s' % (float(R['Mach']), NAMES[c]), fontsize=11); ax.set_xlabel('x / length, along the stream' if along == 'x' else 'z / length, across the stream'); ax.set_xlim(a, b)
    A[0, 1].legend(loc='upper right', borderaxespad=.1, handlelength=2.3); return fig


if __name__ == '__main__':
    if len(sys.argv) != 2: sys.exit(__doc__)
    with plt.rc_context(SHEET):
        names = dict(yang='yang2019', subsonic='gu2019', stream='grain_line', lines='yang2020', fields='yang_fields')
        for f in (cavity, breakdown, fastlid, validity, profiles, geometries, yang, subsonic, stream, yang_figures.lines, yang_figures.fields, yang_figures.square):
            fig = f(Cases(sys.argv[1])); out = os.path.join(HERE, names.get(f.__name__, f.__name__) + '.png'); fig.savefig(out, dpi=200); plt.close(fig); print(out)
