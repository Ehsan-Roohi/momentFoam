#!/usr/bin/env python3
"""Draws r13_r26_dsmc.png, R13 and R26 against the references in seven flows, from the cases that run.py has kept:

    python3 validation/run.py channel couette heated duct step cube grain --keep cases
    python3 validation/figure.py cases

Needs numpy and matplotlib. The lines go through the middle of each flow; the step is cut at x/L = 1, 1.75, 2.5 and 4."""
import csv, os, sys
import numpy as np
import matplotlib
if __name__ == '__main__': matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run

MODELS = ('R13', 'R26'); COLOR = dict(R13='#B4590F', R26='#1F5FBF'); STYLE = dict(R13=(0, (5, 2)), R26='-'); WIDTH = dict(R13=1.6, R26=2.2); GREY = '#D5D5D5'
STYLESHEET = {'font.size': 11, 'axes.titlesize': 11, 'axes.titlelocation': 'left', 'axes.labelsize': 11, 'legend.fontsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'axes.spines.top': False, 'axes.spines.right': False,
              'legend.frameon': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight'}
y = np.linspace(0, 1, 201); middle = lambda A: A[:, A.shape[1]//2 - 1:A.shape[1]//2 + 1].mean(1)


def lines(cases):
    """panel -> {'ref': (x, value), 'R13': (x, value), 'R26': (x, value)}; for the step one such dictionary for every cut"""
    P = {k: {} for k in 'abcdefhi'}; ref = run.reference; get = lambda name, m: run.read_case(os.path.join(cases, name + '_' + m), 'momentFoam' + m)
    table = lambda name: np.loadtxt(os.path.join(run.REF, name), delimiter=',', comments='#'); across = lambda r, c, N, s=0.5: run.linear((run.centres(N), run.centres(N)), run.cells(r, c, (N, N)), (y, np.full_like(y, s)))
    d = table('channel_dvm_Kn1.csv'); P['a']['ref'] = d[:, 0], 100*d[:, 1]
    qx, qy = table('couette_dsmc_Kn0.5_qx.csv'), table('couette_dsmc_Kn0.5_qy.csv'); P['b']['ref'] = qx[:, 0] + 0.5, qx[:, 1]/abs(qy[-1, 1])
    R = ref('heated'); P['c']['ref'] = R['y'], middle(R['qy']); R = ref('duct'); P['d']['ref'] = R['y'], middle(R['uz'])
    R = ref('step'); cuts = (1.0, 1.75, 2.5, 4.0); P['e'] = {x: {'ref': (R['y'], np.where((x < 1.5) & (R['y'] < 0.5), np.nan, R['ux'][:, abs(R['x'] - x) < 0.021].mean(1)))} for x in cuts}
    R = ref('cube'); P['f']['ref'] = run.centres(20), R['sxy'][-1, :, 9:11].mean(1)                                     # layer of blocks at the plane of symmetry
    R = ref('grain'); j = len(R['x'])//2
    for k, c in (('h', 'T'), ('i', 'ux')): g = np.isfinite(R[c][j, :, j]); P[k]['ref'] = R['x'][g], R[c][j, g, j]
    top = max(R['x'][np.isfinite(R['T'][j, :, j]) & (R['x'] < 0)]), min(R['x'][np.isfinite(R['T'][j, :, j]) & (R['x'] > 0)])
    for m in MODELS:
        r = get('channel1', m); u, w = run.cells(r, 'ux', (128, 2))[:, 0], run.wall(r, 'ux', 'top')[0]; P['a'][m] = np.r_[0, run.centres(128), 1], 100/np.sqrt(2)*np.r_[w, u, w]
        r = get('couetteDSMC0.5', m); q = [run.cells(r, c, (128, 2))[:, 0] for c in ('qx', 'qy')]; P['b'][m] = run.centres(128), q[0]/abs(np.interp(qy[-1, 0] + 0.5, run.centres(128), q[1]))
        P['c'][m] = y, across(get('heated', m), 'qy', 64); r = get('duct', m); P['d'][m] = y, run.linear((run.centres(32),)*2, run.cells(r, 'uz', (2, 32, 32))[0], (y, np.full_like(y, .5)))
        v = get('step', m)['f']['U'][''][:, 0]; n = 64; h, a, b = n//2, 3*n//2, 7*n//2; g = np.full((n, a + b), np.nan); g[h:, :a] = v[:a*h].reshape(h, a); g[:h, a:] = v[a*h:a*h + b*h].reshape(h, b); g[h:, a:] = v[a*h + b*h:].reshape(h, b)
        for x in cuts: P['e'][x][m] = run.centres(n), g[:, int(round(x*n)) - 1:int(round(x*n)) + 1].mean(1)
        r = get('cube', m); P['f'][m] = y, run.linear((run.centres(16, .5), run.centres(32), run.centres(32)), run.cells(r, 'sxy', (16, 32, 32)), (np.full_like(y, .475), y, np.full_like(y, .5)))
        r = get('grain', m); C = run.cell_centres(r['case']); S = surface(r['case'], m); s = np.linspace(-1.2, 1.2, 241)                          # cells, and the gas at the walls
        V = np.stack([r['f']['T'][''][:, 0], r['f']['U'][''][:, 0]], 1); v = run.scattered(np.vstack([C, S['c']]), np.vstack([V, np.stack([S['T'], S['Ux']], 1)]), np.stack([0*s, s, 0*s], 1), 12)
        b = S['patch'] == 'body'; e = [S['c'][b][np.argmin(np.hypot(S['c'][b][:, 0], S['c'][b][:, 2]) + 9*(S['c'][b][:, 1]*z < 0)), 1] for z in (-1, 1)]; v[(s > e[0]) & (s < e[1])] = np.nan
        P['h'][m], P['i'][m] = (s, v[:, 0]), (s, v[:, 1]); P['grain'] = e
    P['surface'] = S; assert top[0] < e[0] and top[1] > e[1]
    return P


def surface(case, m):
    d = os.path.join(case, 'postProcessing', 'momentFoam' + m); R = list(csv.DictReader(open(os.path.join(d, max(os.listdir(d), key=float), 'surface.csv'))))
    S = {k: np.array([float(r[k]) for r in R]) for k in ('x', 'y', 'z', 'T', 'Ux', 'q')}; S['patch'] = np.array([r['patch'] for r in R]); S['c'] = np.stack([S['x'], S['y'], S['z']], 1); return S


def distance(p, step=False):
    """rms difference of the lines from the reference, in per cent of the range of the reference"""
    o = {}
    for m in MODELS:
        e, z = [], []
        for q in (p.values() if step else [p]): x, v = q['ref']; g = np.isfinite(q[m][1]); k = np.isfinite(v); e.append(np.interp(x[k], q[m][0][g], q[m][1][g]) - v[k]); z.append(v[k])
        o[m] = 100*np.sqrt(np.mean(np.concatenate(e)**2))/np.ptp(np.concatenate(z))
    return o


def draw(P):
    title = dict(a='Channel, Kn 1', b='Couette flow, Kn 0.5', c='Cavity heated from below, Kn 0.1', d='Square duct, Kn 0.1', e='Backward step, Kn 0.05', f='Lid-driven cube, Kn 0.1', h='Grain in a sliding tube, Kn 0.1', i='The same')
    xl = dict(a='y/L', b='y/L', c='height y/L, at x = L/2', d='y/L, at x = L/2', f='height y/L, on the centre line', h='y/L, through the grain', i='y/L, through the grain')
    yl = dict(a=r'velocity $100\,u/\sqrt{2RT_0}$', b=r'heat flux $q_x/|q_y|_{\rm wall}$', c=r'heat flux $q_y/(p_0\sqrt{RT_0})$', d=r'axial velocity $u_z/\sqrt{RT_0}$', f=r'shear stress $\sigma_{xy}/p_0$', h='temperature $T/T_0$', i=r'velocity $u_x/\sqrt{RT_0}$')
    fig = plt.figure(figsize=(10.0, 9.6), layout='constrained'); gs = fig.add_gridspec(3, 3); ax = {k: fig.add_subplot(gs[n//3, n % 3], projection='3d' if k == 'g' else None) for n, k in enumerate('abcdefghi')}; dots = dict(ls='', marker='o', mfc='white', mec='black', ms=4.5, mew=0.9, zorder=2)
    for k in 'abcdfhi':
        x, v = P[k]['ref']; s = max(1, len(x)//20); ax[k].plot(x[::s], v[::s], **dots)
        for m in MODELS: ax[k].plot(*P[k][m], color=COLOR[m], ls=STYLE[m], lw=WIDTH[m], zorder=3)
        ax[k].set_xlabel(xl[k]); ax[k].set_ylabel(yl[k]); ax[k].margins(y=0.06)
        if k in 'hi': ax[k].set_xlim(-1.26, 1.26); ax[k].set_xticks([-1.2, -.6, 0, .6, 1.2], ['-1.2', '-0.6', '0', '0.6', '1.2']); ax[k].axvspan(*P['grain'], fc=GREY, ec='none', zorder=0); ax[k].text(sum(P['grain'])/2, .5, 'grain', transform=ax[k].get_xaxis_transform(), ha='center', va='center', fontsize=10)
        else: ax[k].set_xlim(-0.03, 1.03); ax[k].set_xticks([0, .25, .5, .75, 1], ['0', '0.25', '0.5', '0.75', '1'])
    e = ax['e']; e.add_patch(Rectangle((0, 0), 1.5, .5, fc=GREY, ec='#6B6B6B', lw=0.8)); scale = 2.6
    for w in (0, 1): e.axhline(w, color='#6B6B6B', lw=0.8)
    for x, p in P['e'].items():
        s, v = p['ref']; g = np.isfinite(v); e.plot([x, x], [.5 if x < 1.5 else 0, 1], color='#8A8A8A', lw=0.7, zorder=1); e.plot(x + scale*v[g][::3], s[g][::3], **dots)
        for m in MODELS: g = np.isfinite(p[m][1]); e.plot(x + scale*p[m][1][g], p[m][0][g], color=COLOR[m], ls=STYLE[m], lw=WIDTH[m], zorder=3)
    e.set_xlim(0.6, 5); e.set_ylim(-0.03, 1.03); e.set_xlabel('x/L'); e.set_ylabel('y/L'); e.set_yticks([0, .25, .5, .75, 1], ['0', '0.25', '0.5', '0.75', '1']); e.set_xticks([1, 2, 3, 4, 5])
    e.plot([3.2, 3.2 + scale*0.2], [.07, .07], color='black', lw=1.2); e.text(3.44, .1, r'$0.2\sqrt{RT_0}$', ha='center', va='bottom', fontsize=9); e.text(1.05, .25, 'step', ha='center', va='center', fontsize=10)
    T = np.array([[float(v) for v in l.split()[1:]] for l in open(os.path.join(run.HERE, '..', 'tutorials', 'particle', 'constant', 'triSurface', 'particle.stl')) if l.strip().startswith('vertex')]).reshape(-1, 3, 3)
    S = P['surface']; b = S['patch'] == 'body'; d = np.linalg.norm(T.mean(1)[:, None] - S['c'][b][None], axis=2); n = np.argpartition(d, 4, axis=1)[:, :4]; w = 1/(np.take_along_axis(d, n, 1) + 1e-3); q = (-S['q'][b][n]*w).sum(1)/w.sum(1)
    norm, cm = plt.Normalize(q.min(), q.max()), plt.get_cmap('cividis'); c = cm(norm(q)); g = ax['g']; g.add_collection3d(Poly3DCollection(T[:, :, [0, 2, 1]], facecolors=c, edgecolors=c, linewidths=0.25))
    for s in (g.set_xlim, g.set_ylim, g.set_zlim): s(-.46, .46)
    g.set_box_aspect((1, 1, 1), zoom=1.12); g.set_axis_off(); g.view_init(16, -62); fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cm), ax=g, shrink=.8, pad=.01, location='bottom', aspect=22).set_label(r'heat flux of R26, $q_n/(p_0\sqrt{RT_0})$')
    for k in title: ax[k].set_title(title[k]); ax[k].text(-0.18, 1.02, k, transform=ax[k].transAxes, fontsize=12, fontweight='bold', ha='left', va='bottom')
    fig.suptitle('In the mean square R26 is nearer to the kinetic reference than R13 on these lines in all seven flows', x=0.01, ha='left', fontsize=11)
    fig.legend(handles=[Line2D([], [], label='DSMC (a: discrete velocities)', **dots)] + [Line2D([], [], color=COLOR[m], ls=STYLE[m], lw=WIDTH[m], label='momentFoam ' + m) for m in MODELS], loc='outside lower center', ncols=3)
    fig.canvas.draw(); left = ax['d'].get_position().x0; high = fig.transFigure.inverted().transform(ax['h'].title.get_window_extent().get_points())[0, 1]; letter = fig.transFigure.inverted().transform(ax['d'].transAxes.transform((-0.18, 0)))[0]; fig.set_layout_engine('none')
    fig.text(left, high, 'Grain from an STL file', ha='left', va='bottom', fontsize=11); fig.text(letter, high, 'g', ha='left', va='bottom', fontsize=12, fontweight='bold')
    return fig


if __name__ == '__main__':
    if len(sys.argv) != 2: sys.exit(__doc__)
    P = lines(sys.argv[1]); out = os.path.join(run.HERE, 'r13_r26_dsmc.png')
    for k in 'abcdefhi': print(k, ', '.join('%s %.1f %%' % a for a in distance(P[k], k == 'e').items()))
    with plt.rc_context(STYLESHEET): fig = draw(P); fig.savefig(out)
    print(out)
