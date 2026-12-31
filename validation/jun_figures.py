#!/usr/bin/env python3
"""Figures of the flows of jun_flows.py against the slides of E. Jun's short course, from the cases that run.py keeps:

    python3 validation/run.py jun10 --models DSMC ESFP cubicFP quadraticEFP SBGK ESBGK BGK --keep cases
    python3 validation/run.py jun25 --models DSMC ESFP cubicFP quadraticEFP --effort 0.5 --keep cases
    python3 validation/run.py jun2 --models DSMC ESFP cubicFP quadraticEFP --effort 0.3 --keep cases
    python3 validation/run.py juncavity --models R13 DSMC ESFP-2-constant ESFP-2-polynomial1 ESFP-2-polynomial2 ESFP-2-polynomial4 ESFP-2-gradient --keep cases
    python3 validation/jun_figures.py cases [folder for the figures]

jun_mach10.png   cylinder at Mach 10: temperature on the line in front of it, shock of the BGK models, heat flux and shear stress on it; symbols: slides 98 and 122
jun_slide68.png  temperature around the cylinder at Mach 2, 10 and 25 with three Fokker-Planck models below and DSMC above, at the levels of slide 68
jun_cavity.png   cavity at Reynolds number 1000 on 50 x 50 cells: velocity along the centre lines, on slide 105 and here"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import run
import jun_flows as J

J.run = run
MM = J.D*1000                                                                                       # diameter in mm
LINE = {'DSMC': ('black', '-', 'DSMC'), 'ESFP': ('#1D4ED8', '-', 'ES-FP'), 'SBGK': ('#DC2626', '-', 'Shakhov (S-BGK)'), 'BGK': ('#6B4F2A', (0, (1, 1)), 'BGK'), 'ESBGK': ('#B45309', '--', 'ES-BGK')}
# levels of the pictures on slide 68, their number, the part of the plane, and the level drawn as a line
SLIDE68 = {2: (100, 450, 15, (-1.62, 1.52), 1.06, 5), 10: (0, 6600, 15, (-1.0, 1.55), .9, 1), 25: (0, 40000, 15, (-1.0, 1.55), .9, 1)}
STYLE = {'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.frameon': False, 'axes.spines.top': False, 'axes.spines.right': False,
         'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 3, 'ytick.major.size': 3, 'axes.titlelocation': 'left', 'savefig.dpi': 300, 'savefig.bbox': 'tight'}


def in_front(r, Ma):
    """distance from the surface in diameters, temperature on the line in front of the cylinder and its standard error: means over the first three rows of cells"""
    _, m, S, _ = J.CASES[Ma]; F, x = J.unfold(r, m, S); return x, F['T'][:3, :, 0].mean(0), np.sqrt((F['TError'][:3, :, 0]**2).sum(0))/3


def shock(r, Ma, L):
    """distance in mm at which the temperature passes L in the shock, and its standard error"""
    x, T, e = in_front(r, Ma); y = float(J.crossing(x, T, L, True)); i = np.argmin(abs(x - y)); return y*MM, float(e[i]/abs(np.gradient(T, x)[i]))*MM


def on_slide(t, L):
    """the same on slide 122"""
    k = (t['x'] > -.15) & (t['x'] < -.09); o = np.argsort(t['x'][k]); return -float(np.interp(L, np.maximum.accumulate(t['T'][k][o]), t['x'][k][o]))*1000


def mach10(get, path):
    slide = {m: J.table('jun_stagnation', curve=m) for m in ('DSMC', 'BGK', 'ESBGK', 'SBGK')}; C = {m: get('jun10_' + m) for m in LINE}
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.9)); a, b, c, d = axs.flat
    t = slide['DSMC']; a.plot(t['x']*1000, t['T'], 'o', mfc='white', mec='black', ms=4, lw=0, label='DSMC, slide 122', zorder=3); x, T, _ = in_front(C['DSMC'], 10); a.plot(-x*MM, T, color='black', lw=1.2, label='DSMC, momentFoam')
    a.set_xlim(-160, 4); a.set_ylim(-250, 7400); a.set_xlabel('position in front of the cylinder (mm)'); a.set_ylabel('temperature (K)'); a.legend(loc='lower center', bbox_to_anchor=(.63, .1)); a.set_title('Temperature on the line in front, DSMC')
    L = np.array([700, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500]); base = [shock(C['DSMC'], 10, q) for q in L]; mark = {'BGK': 's', 'ESBGK': '^', 'SBGK': 'o'}; b.axvline(0, color='black', lw=1.2, zorder=1)
    for m in mark:
        v = [shock(C[m], 10, q) for q in L]; colour, dash, _ = LINE[m]
        b.errorbar([p[0] - q[0] for p, q in zip(v, base)], L, xerr=[np.hypot(p[1], q[1]) for p, q in zip(v, base)], color=colour, ls=dash, lw=1.3, elinewidth=.7, capsize=0)
        b.plot([on_slide(slide[m], q) - on_slide(slide['DSMC'], q) for q in L], L, mark[m], mfc='white', mec=colour, ms=4, lw=0, zorder=4)
    b.legend([Line2D([], [], color='black', lw=1.2)] + [Line2D([], [], color=LINE[m][0], ls=LINE[m][1], lw=1.3, marker=mark[m], mfc='white', ms=4) for m in mark], ['DSMC'] + [LINE[m][2] for m in mark], loc='upper right',
             title='lines: momentFoam\nsymbols: slide 122', handlelength=3)
    b.set_ylim(350, 6000); b.set_xlim(-3.2, 10); b.set_xlabel('distance ahead of the DSMC shock (mm)'); b.set_ylabel('temperature (K)'); b.set_title('Shock of the BGK models'); s = J.table('jun_surface')
    for ax, key, label, title in ((c, 'heat', 'heat flux (kW/m$^2$)', 'Heat flux on the cylinder'), (d, 'shear', 'shear stress (Pa)', 'Shear stress on the cylinder')):
        h = ax.plot(s['angle'], s[key], 's', mfc='white', mec='black', ms=3.6, lw=0, zorder=3)
        for m in ('DSMC', 'ESFP', 'SBGK', 'BGK'):
            angle, tau, q, _ = J.surface(C[m]); y = q/1000 if key == 'heat' else tau; h += ax.plot(angle, np.r_[y[0], np.convolve(y, np.ones(3)/3, 'valid'), y[-1]], color=LINE[m][0], ls=LINE[m][1], lw=1.2)       # means over three faces
        ax.set_xlabel('angle from the front (degrees)'); ax.set_ylabel(label); ax.set_xticks(range(0, 181, 30)); ax.set_xlim(-5, 185); ax.set_title(title)
        ax.legend(h, ['DSMC', 'DSMC', 'ES-FP', 'Shakhov', 'BGK'], loc='upper right', title='lines: momentFoam\nsymbols: slide 98')
    for ax, l in zip(axs.flat, 'abcd'): ax.text(-.17, 1.02, l, transform=ax.transAxes, fontsize=10, fontweight='bold', ha='left', va='bottom')
    fig.tight_layout(w_pad=2.2, h_pad=1.8); fig.savefig(path); return fig


def closed(Ma, T):
    """middles of the cells and the temperature there, with a row on the axis before and behind the cylinder and one on its surface"""
    _, m, S, (c, far) = J.CASES[Ma]; e = [0.]
    for L, k, g in S: d = g**(np.arange(k)/(k - 1)); e += list(e[-1] + L*np.cumsum(d)/d.sum())
    s = np.array(e)/e[-1]; t = np.linspace(0, np.pi, m + 1)[:, None]; X, Y = (1 - s)*(-.5*np.cos(t)) + s*(c - far*np.cos(t)), (1 - s)*.5*np.sin(t) + s*far*np.sin(t)
    middle = lambda a: np.hstack([(a[1:, :1] + a[:-1, :1])/2, (a[1:, 1:] + a[:-1, 1:] + a[1:, :-1] + a[:-1, :-1])/4]); x, y, T = middle(X), middle(Y), np.hstack([T[:, :1], T]); r = np.hypot(x, y)
    x, y, T = (np.vstack([a[:1], a, a[-1:]]) for a in (x, y, T)); x[0], y[0], x[-1], y[-1] = -r[0], 0, r[-1], 0; return x, y, T


def slide68(get, path, numbers=(2, 10, 25), models=(('cubicFP', 'Cubic-FP'), ('ESFP', 'ES-FP'), ('quadraticEFP', 'Quad-EFP'))):
    n = len(numbers); fig = plt.figure(figsize=(7.2, 1.5*n + .1)); grid = fig.add_gridspec(n, 4, width_ratios=[1, 1, 1, .035], wspace=.04, hspace=.1, left=.045, right=.9, top=.98, bottom=.02); t = np.linspace(0, 2*np.pi, 200)
    for i, Ma in enumerate(numbers):
        lo, hi, k, xl, yl, first = SLIDE68[Ma]; L = np.linspace(lo, hi, k + 1); _, m, S, _ = J.CASES[Ma]; field = lambda name: closed(Ma, J.unfold(get('jun%d_%s' % (Ma, name)), m, S)[0]['T'][:, :, 0]); above = field('DSMC')
        for j, (model, label) in enumerate(models):
            ax = fig.add_subplot(grid[i, j]); ax.set_facecolor(plt.get_cmap('inferno')((200 - lo)/(hi - lo) if Ma == 2 else 0.))
            for (x, y, T), sign in ((above, 1), (field(model), -1)):
                h = ax.contourf(x, sign*y, np.clip(T, lo, hi), levels=L, cmap='inferno'); ax.contour(x, sign*y, np.where(x < 0, T, np.nan), levels=[L[first]], colors='white', linewidths=.8)
            ax.fill(.5*np.cos(t), .5*np.sin(t), color='#C8C4BC', zorder=5); ax.plot([-3, -.5], [0, 0], color='white', lw=.4); ax.plot([.5, 3], [0, 0], color='white', lw=.4)
            ax.set_xlim(*xl); ax.set_ylim(-yl, yl); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
            ax.text(.98, .96, 'DSMC', transform=ax.transAxes, color='white', fontsize=8, va='top', ha='right', zorder=9); ax.text(.98, .04, label, transform=ax.transAxes, color='white', fontsize=8, va='bottom', ha='right', zorder=9)
            if j == 0: ax.text(-.03, .5, 'Mach %d' % Ma, transform=ax.transAxes, rotation=90, ha='right', va='center', fontsize=9)
        bar = fig.colorbar(h, cax=fig.add_subplot(grid[i, 3]), ticks=[lo, (lo + hi)/2, hi]); bar.set_label('temperature (K)'); bar.outline.set_visible(False)
    fig.savefig(path); return fig


# method -> colour, dashes, name; name of its curve on slide 105 (reference/jun_cavity.csv)
LID = [('DSMC', '#6B7280', '-', 'DSMC'), ('ESFP-2-constant', '#DC2626', '-', 'means of the cells'), ('ESFP-2-polynomial1', '#15803D', (0, (4, 1.5)), 'polynomials, degree 1'), ('ESFP-2-polynomial2', '#1D4ED8', '-', 'polynomials, degree 2'),
       ('ESFP-2-polynomial4', '#A21CAF', (0, (1, 1)), 'polynomials, degree 4'), ('ESFP-2-gradient', '#EA580C', '-', 'gradients of the cells'), ('R13', 'black', (0, (5, 2)), 'R13')]


def cavity(get, path, N=50):
    x = (np.arange(N) + .5)/N; U = 100/np.sqrt(J.R*273); m = slice(N//2 - 1, N//2 + 1); fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.6), sharex='row', sharey='row')
    for row, (c, way) in enumerate((('ux', 'vertical'), ('uy', 'horizontal'))):
        ref = J.table('jun_cavity', line=way, curve='DSMC 2000 x 2000 cells')
        for col, ax in enumerate(axs[row]):
            pair = (lambda s, v: (v, s)) if row == 0 else (lambda s, v: (s, v)); ax.axhline(0, color='#D1D5DB', lw=.6, zorder=0); ax.axvline(0, color='#D1D5DB', lw=.6, zorder=0)
            ax.plot(*pair(ref['s'], ref['value']), 'o', mfc='white', mec='black', ms=4, mew=.8, lw=0, zorder=5)
            for name, colour, dash, _ in LID:
                if col == 0:
                    if name not in J.SLIDE105: continue
                    t = J.table('jun_cavity', line=way, curve=J.SLIDE105[name]); k = np.array([isinstance(q, (int, float)) or str(q).replace('.', '').isdigit() for q in t['s']]); s, v = t['s'][k].astype(float), t['value'][k].astype(float)
                else: v = run.cells(get('juncavity_' + name), c, (N, N))/U; s, v = x, v[:, m].mean(1) if c == 'ux' else v[m].mean(0)
                ax.plot(*pair(s, v), color=colour, ls=dash, lw=1.3, zorder=4 if name == 'ESFP-2-gradient' else 3)
        axs[row, 0].set_ylabel('y / L' if row == 0 else 'U$_y$ / U of the lid')
        for ax in axs[row]: ax.set_xlabel('U$_x$ / U of the lid' if row == 0 else 'x / L')
    axs[0, 0].set_title('Slide 105, vertical centre line'); axs[0, 1].set_title('momentFoam, vertical centre line'); axs[1, 0].set_title('Slide 105, horizontal centre line'); axs[1, 1].set_title('momentFoam, horizontal centre line')
    for ax, l in zip(axs.flat, 'abcd'): ax.text(-.13, 1.02, l, transform=ax.transAxes, fontsize=10, fontweight='bold', ha='left', va='bottom')
    h = [Line2D([], [], color='black', marker='o', mfc='white', ms=4, mew=.8, lw=0)] + [Line2D([], [], color=q[1], ls=q[2], lw=1.3) for q in LID]
    fig.tight_layout(w_pad=1.6, h_pad=1.6, rect=(0, .1, 1, 1)); fig.legend(h, ['DSMC, 2000 x 2000 cells (slide)'] + [q[3] for q in LID], loc='lower center', ncol=3, handlelength=2.6, columnspacing=1.8); fig.savefig(path); return fig


if __name__ == '__main__':
    if len(sys.argv) < 2: sys.exit(__doc__)
    folder, out = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else run.HERE; plt.rcParams.update(STYLE); get = lambda name: run.read_case(os.path.join(folder, name), 'momentFoamKinetic')
    has = lambda *names: all(os.path.isdir(os.path.join(folder, n)) for n in names)
    if has('jun10_DSMC'): mach10(get, os.path.join(out, 'jun_mach10.png'))
    if has('jun25_ESFP'): slide68(get, os.path.join(out, 'jun_slide68.png'))
    if has(*('juncavity_' + q[0] for q in LID)): cavity(lambda n: run.read_case(os.path.join(folder, n), 'momentFoamR13' if n.endswith('R13') else 'momentFoamKinetic'), os.path.join(out, 'jun_cavity.png'))
