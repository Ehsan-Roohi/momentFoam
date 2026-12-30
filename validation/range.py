#!/usr/bin/env python3
"""From which Knudsen and Mach numbers on do the solutions of R13 and R26 around a cylinder hold moments that no gas can have?

    python3 validation/range.py                        draws range.png from range.csv, range_error.csv and range_fields.npz
    . <OpenFOAM>/etc/bashrc
    python3 validation/range.py --sweep R13 0.5        solves one column of the map again and prints it beside range.csv (R13: about a minute)

range.csv: steady solutions for a cylinder with the wall at the temperature of the stream, 48 x 64 cells, outer boundary at ten diameters, no first-order dissipation. At every Knudsen number the Mach number rises in steps
of 0.25, from 2.5 on of 0.5, each solution from the one before; a step without a solution is halved twice (ok = 0: none found). R26 has solutions beyond the end of such a sweep at several Knudsen numbers: they come from
runs that start from the stream, with `dissipationStages (4 1 0.3 0.1 0)`, or from the one at Mach 2 and Kn 0.25 of run.py in steps of the Knudsen number, then of the Mach number up and down. drag, heat: in units of p D and p sqrt(R T) D; least: least value of the field `realizability` (1 in equilibrium, below 0 for moments
that no distribution function has) in the cells and on their faces; x, y: where; below: number of cells below 0.
range_error.csv: mean of |T/T(DSMC) - 1| over the cells of DSMC in which `realizability` of the solution is between low and high; for the cylinder those behind it (R26 with 15 % of the first-order dissipation there)."""
import argparse, csv, os, re, shutil, subprocess, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', 'results')]
N, M, TOP = 48, 16, 5.25


def load():
    """{model: {Kn: [(Mach, least value, drag, heat), ...]}}"""
    o = {}
    for r in csv.DictReader(open(HERE + '/range.csv')):
        if r['ok'] == '1': o.setdefault(r['model'], {}).setdefault(float(r['Kn']), []).append(tuple(float(r[k]) for k in ('Mach', 'least', 'drag', 'heat')))
    return {m: {k: sorted(v) for k, v in d.items()} for m, d in o.items()}


def limit(v):
    """Mach number at which the least value passes 0, between two neighbouring solutions"""
    for a, b in zip(v, v[1:]):
        if a[1] >= 0 > b[1] and b[0] - a[0] < .51: return a[0] + (b[0] - a[0])*a[1]/(a[1] - b[1])
    return np.nan


def sweep(model, Kn, threads):
    import run
    old = {a[0]: a for a in load()[model].get(Kn, [])}; Ma, done, start = .25, 0., None; print('Mach   drag, heat, least value       in range.csv')
    with tempfile.TemporaryDirectory() as folder:
        while Ma <= 5 + 1e-9:
            c = '%s/%g' % (folder, Ma); os.makedirs(c + '/system'); os.makedirs(c + '/constant'); solution = 'tolerance 1e-8; preconditioner lu; ' + ('startMach 100; dissipationStages (0);\n' if start else '\n')
            for f, t in {**{'system/' + k: v for k, v in run.SYSTEM.items()}, 'system/blockMeshDict': run.ring(N, M, 10., 80.), 'system/momentSolution': solution, 'constant/momentProperties': 'gas { viscosity %.12g; }\n' % run.mu(Kn)
                         + 'boundary { cylinder { type wall; T 1; } stream { type freeStream; p 1; T 1; U (%.12g 0 0); } }\n' % (Ma*np.sqrt(5/3))}.items(): open('%s/%s' % (c, f), 'w').write(run.HEAD % f.split('/')[1] + t)
            subprocess.run(['blockMesh'], cwd=c, check=True, stdout=subprocess.DEVNULL)
            if start: shutil.copytree(start + '/1', c + '/0')
            try: s = subprocess.run(['momentFoam' + model, '-threads', str(threads)], cwd=c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120).stdout
            except subprocess.TimeoutExpired: s = ''
            if re.search(r'momentFoam\w+ converged:', s):
                g = run.read_case(c, 'momentFoam' + model)['patches']['cylinder']; k = np.pi/g['area']; z = float(re.search(r'realizability: least value (\S+)', s).group(1))
                print('%-6g %.5f %.5f %6.3f        %s' % (Ma, g['Fx']*k, g['heat']*k, z, '%.5f %.5f %6.3f' % (old[Ma][2], old[Ma][3], old[Ma][1]) if Ma in old else 'not there'), flush=True)
                if start: shutil.rmtree(start)
                start, done = c, Ma; step = .25 if Ma < 2.5 - 1e-9 else .5; Ma = step*(np.floor(Ma/step + 1e-9) + 1)
            else:
                print('%-6g no solution found' % Ma, flush=True); shutil.rmtree(c)
                if start is None or Ma - done < .1: break
                Ma = done + (Ma - done)/2


def draw():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 11, 'legend.fontsize': 9, 'legend.frameon': False, 'axes.titlelocation': 'left', 'axes.spines.top': False, 'axes.spines.right': False})
    D, P, cmap, norm = load(), np.load(HERE + '/range_fields.npz'), plt.get_cmap('jet'), plt.Normalize(-1, 1); D['R26'][.4].append((2., float(P['fine'].min()), 0, 0))
    fig = plt.figure(figsize=(10, 8.2), layout='constrained'); G = fig.add_gridspec(2, 6, height_ratios=(1.15, 1)); A = [fig.add_subplot(G[0, :3]), fig.add_subplot(G[0, 3:])]; B = [fig.add_subplot(G[1, i:i + 2]) for i in (0, 2, 4)]
    for ax, m in zip(A, ('R13', 'R26')):
        K = sorted(D[m]); ax.add_patch(plt.Rectangle((-.5, 0), len(K), TOP, fc='#e2e2e2', ec='none'))
        for i, k in enumerate(K):
            a = [x[0] for x in D[m][k]]
            for j, x in enumerate(D[m][k]):
                lo = 0 if j == 0 else (a[j-1] + a[j])/2 if a[j] - a[j-1] <= .51 else a[j] - .125
                hi = min(TOP, a[j] + (.125 if a[j] < 2.5 - 1e-9 else .25)) if j == len(a) - 1 else (a[j+1] + a[j])/2 if a[j+1] - a[j] <= .51 else a[j] + .125
                ax.add_patch(plt.Rectangle((i - .5, lo), 1, hi - lo, fc=cmap(norm(max(x[1], -1))), ec='white', lw=.45))
        ax.stairs([limit(D[m][k]) for k in K], np.arange(len(K) + 1) - .5, color='k', lw=2.4, baseline=None); ax.set_xlim(-.5, len(K) - .5); ax.set_ylim(0, TOP); ax.set_xticks(range(len(K)), ['%g' % k for k in K]); ax.set_yticks(range(6))
        ax.set_xlabel('Knudsen number'); ax.set_ylabel('Mach number'); ax.set_title('%s: least realizability around a cylinder' % m)
    A[1].plot(4, 2, 'o', ms=5, mfc='white', mec='white'); A[1].text(4, 2.42, '12 288 cells', ha='center', fontsize=9, color='#333333'); A[0].text(-.35, .15, 'black line: 0', fontsize=9, color='white', fontweight='bold')
    for ax, x, y in ((A[0], 5.4, 4.6), (A[1], 4.6, 3.8)): ax.text(x, y, 'no solution found', ha='center', color='#444444', fontsize=9)
    for ax, f, title in ((B[0], 'fine', 'R26, Kn 0.4, Mach 2, 12 288 cells'), (B[1], 'coarse', 'same flow on 3 072 cells')):
        z, e = P[f], P[f + '_edges']; n = len(z); t = np.arange(n + 1)*2*np.pi/n; p = ax.pcolormesh(e*np.cos(t)[:, None], e*np.sin(t)[:, None], np.clip(z, -1, 1), cmap=cmap, norm=norm, rasterized=True); c, r = (np.arange(-1, n + 1) + .5)*2*np.pi/n, (e[1:] + e[:-1])/2
        ax.contour(r*np.cos(c)[:, None], r*np.sin(c)[:, None], np.concatenate([z[-1:], z, z[:1]]), [0], colors='k', linewidths=1.4); ax.add_patch(plt.Circle((0, 0), .5, fc='white', ec='k', lw=.8)); ax.set_title(title)
        ax.set_xlim(-.75, 1.65); ax.set_ylim(-1, 1); ax.set_aspect('equal'); ax.set_xticks([0, 1]); ax.set_yticks([-1, 0, 1]); ax.set_xlabel('x/D')
    B[0].set_ylabel('y/D'); E = list(csv.DictReader(open(HERE + '/range_error.csv')))
    for f, name, mk, ls in (('cylinder Mach 2 Kn 0.5', 'cylinder', 'o', ('--', '-')), ('cavity lid Mach 1 Kn 0.4', 'cavity', 's', (':', '-.'))):
        for m, c, l in zip(('R13', 'R26'), ('#2A6CB0', '#C7302E'), ls): B[2].plot(*zip(*[(max(float(r['low']), -.2) + .1, float(r['T_error_percent'])) for r in E if r['flow'] == f and r['model'] == m]), color=c, marker=mk, ls=l, lw=1.6, ms=5, label='%s, %s' % (name, m))
    B[2].axvline(0, color='k', lw=1.2); B[2].set_xlim(-.2, 1); B[2].set_ylim(0, 60); B[2].set_xticks([-.1, .1, .3, .5, .7, .9], ['< 0', '0.1', '0.3', '0.5', '0.7', '0.9']); B[2].set_xlabel('realizability of the cells'); B[2].set_ylabel('error of T against DSMC, %')
    B[2].set_title('Low values go with large errors'); B[2].legend(loc='upper right'); b = fig.colorbar(p, ax=A + B[:2], location='bottom', shrink=.6, aspect=45, extend='min', pad=.02); b.set_label('realizability: 1 in equilibrium, below 0 no gas can have these moments'); b.ax.axvline(0, color='k', lw=2)
    for ax, l in zip(A + B, 'abcde'): ax.text(-.12, 1.02, l, transform=ax.transAxes, fontsize=12, fontweight='bold')
    fig.savefig(HERE + '/range.png', dpi=170); return fig


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('--sweep', nargs=2, metavar=('MODEL', 'KN')); p.add_argument('--threads', type=int, default=2); a = p.parse_args()
    if a.sweep: sweep(a.sweep[0], float(a.sweep[1]), a.threads)
    else: draw()
