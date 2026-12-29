"""Channel with a ramp at Mach 3.2 (tutorials/rampMach3.2) against boltzmannFoam (full collision integral) and DSMC: python3 ramp.py <case> [picture]"""
import csv, os, re, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import foamio
case = sys.argv[1]; last, model = foamio.last(case), foamio.model(case)
W, L = (np.genfromtxt('%s/kinetic/ramp_%s.csv' % (HERE, n), delimiter=',', names=True) for n in ('walls', 'middle'))
S = [r for r in csv.DictReader(open('%s/postProcessing/momentFoam%s/%s/surface.csv' % (case, model, last))) if r['patch'] not in ('inlet', 'outlet')]; wall = {}
print('per metre of depth       %8s  boltzmannFoam      DSMC' % model)
for side, sign, name in (('low', -1, 'lower wall'), ('top', 1, 'upper wall')):
    R = sorted((r for r in S if sign*float(r['ny']) > 0), key=lambda r: float(r['x'])); g = lambda k: np.array([float(r[k]) for r in R]); A = g('area')
    wall[side] = {'x': g('x'), 'heat': g('q'), 'fx': g('tx'), 'fy': g('ty')}
    for k, text in (('fx', 'drag, N/m'), ('fy', 'normal force, N/m'), ('heat', 'heat, W/m')):
        v = (wall[side][k]*A).sum(); b, d = ((W['%s_%s_%s' % (side, k, r)]*W[side + '_length']).sum() for r in ('boltzmann', 'dsmc'))
        print('%-10s %-18s %8.3f  %8.3f (%+.1f %%)  %8.3f (%+.1f %%)' % (name, text, abs(v), abs(b), 100*(v/b - 1), abs(d), 100*(v/d - 1)))
# line half way between the walls: cells nearest to it
low = lambda x: np.interp(x, [0, 0.2, 1.2, 2.5, 3.5], [0, 0, 0.18, 0.41, 0.41])
def cells():                                            # centres of the cells: mean of the points on the front
    d = case + '/constant/polyMesh/'; body = lambda f: re.search(r'\n(\d+)\s*\n?\(\n(.*)\n\)', re.sub(r'//[^\n]*|/\*.*?\*/', '', open(d + f).read(), flags=re.S), re.S).group(2)
    P = np.array(re.sub(r'[()]', ' ', body('points')).split(), float).reshape(-1, 3); own = np.array(body('owner').split(), int); C = np.zeros((own.max() + 1, 3)); n = np.zeros(len(C))
    for f, o in zip((l for l in body('faces').split('\n') if '(' in l), own):
        q = P[[int(i) for i in f.split('(')[1].rstrip(')').split()]]
        if np.ptp(q[:, 2]) < 1e-9: C[o] += q.mean(0); n[o] += 1
    return C/n[:, None]
C = cells(); U, T = (foamio.read('%s/%s/%s' % (case, last, f))[''] for f in ('U', 'T')); M = np.linalg.norm(U, axis=1)/np.sqrt(5/3*208.2427*T[:, 0]); eta = (C[:, 1] - low(C[:, 0]))/(1 - low(C[:, 0]))
xs = np.unique(np.round(C[:, 0], 9)); line = []
for x in xs:
    i = np.where(np.abs(C[:, 0] - x) < 1e-7)[0]; o = i[np.argsort(eta[i])]; line.append(np.interp(0.484, eta[o], M[o]))
print('middle line, Mach number at x =' + ''.join('%7.2f' % x for x in (0.1, 0.5, 1, 1.5, 2, 2.5, 3, 3.3, 3.45)))
for n, a, b in ((model, xs, line), ('boltzmannFoam', L['x'], L['M_boltzmann']), ('DSMC', L['x'], L['M_dsmc'])): print('%-31s' % n + ''.join('%7.3f' % np.interp(x, a, b) for x in (0.1, 0.5, 1, 1.5, 2, 2.5, 3, 3.3, 3.45)))
if len(sys.argv) > 2:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    f, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, k, t in ((ax[0], 'heat', 'heat into the walls, W/m$^2$'), (ax[1], 'fx', 'force along the channel, N/m$^2$')):
        for side, c in (('low', 'C0'), ('top', 'C1')):
            a.plot(W['x'], W['%s_%s_dsmc' % (side, k)], '.', c=c, ms=3, alpha=.5); a.plot(W['x'], W['%s_%s_boltzmann' % (side, k)], '--', c=c); a.plot(wall[side]['x'], wall[side][k], '-', c=c, label={'low': 'lower wall', 'top': 'upper wall'}[side])
        a.set_xlabel('x, m'); a.set_title(t); a.legend()
    ax[0].set_yscale('log'); ax[1].set_ylim(0, 2)
    ax[2].plot(L['x'], L['M_dsmc'], '.k', ms=3, alpha=.5, label='DSMC'); ax[2].plot(L['x'], L['M_boltzmann'], '--k', label='boltzmannFoam'); ax[2].plot(xs, line, '-k', label=model); ax[2].set_xlabel('x, m'); ax[2].set_title('Mach number on the middle line'); ax[2].legend()
    f.tight_layout(); f.savefig(sys.argv[2], dpi=120)
