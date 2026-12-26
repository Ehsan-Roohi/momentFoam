"""Wall loads of a cylinder or a sphere of diameter 1 at Kn = 0.1 against DSMC (SPARTA, VHS molecules with omega = 1, diffuse
wall at the temperature of the stream): python3 bodies.py <case> [picture]. For a part of the body between planes of symmetry too."""
import csv, os, re, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import foamio
case = sys.argv[1]
t = open(case + '/constant/momentProperties').read(); U = [float(q) for q in re.search(r'freeStream;[^}]*U \(([^)]*)\)', t).group(1).split()]; M = round(np.linalg.norm(U)/(5/3)**.5, 2)
last, model = foamio.last(case), foamio.model(case)
log = case + '/log.momentFoam' + model; end = re.search(r'results are those of the stage Mach ([\d.]+)', open(log).read()) if os.path.exists(log) else None
if end: M = round(float(end.group(1)), 2); print('the run ended at Mach %g: the loads are those of this Mach number' % M)
S = list(csv.DictReader(open('%s/postProcessing/momentFoam%s/%s/surface.csv' % (case, model, last)))); S = [r for r in S if r['patch'] in ('cylinder', 'sphere', 'body')]; kind = 'cylinder' if S[0]['patch'] == 'cylinder' else 'sphere'
g = lambda *k: np.array([[float(r[q]) for q in k] for r in S]).squeeze()
X, n, tr, A, q = g('x', 'y', 'z'), g('nx', 'ny', 'nz'), g('tx', 'ty', 'tz'), g('area'), g('q')
if kind == 'cylinder': X[:, 2] = 0
r = np.linalg.norm(X, axis=1); th = np.arccos(np.clip(-X[:, 0]/r, -1, 1)); e = np.array([1., 0, 0]) - (X[:, :1]/r[:, None])*X/r[:, None]; e /= np.maximum(np.linalg.norm(e, axis=1), 1e-9)[:, None]     # along the wall, away from the front
N = (tr*n).sum(1); s = ((tr - N[:, None]*n)*e).sum(1); full = np.pi/A.sum()              # the area of both bodies is pi (cylinder: per unit depth)
F, Q = (tr[:, 0]*A).sum()*full, (q*A).sum()*full
print('%s at Mach %g: drag %.4f, heat %.4f (units p, p sqrt(RT))' % (kind, M, F, Q))
f = '%s/dsmc/%s_M%g_Kn0.1.csv' % (HERE, kind, M)
if os.path.exists(f):
    D = np.genfromtxt(f, delimiter=',', names=True); a = np.radians(D['angle']); da = np.pi/len(a); w = 2*np.sin(da/2)*(np.sin(a)*np.pi/2*np.cos(da/2) if kind == 'sphere' else 1.)
    Fd, Qd = ((D['normal']*np.cos(a) + D['shear']*np.sin(a))*w).sum(), (D['heat']*w).sum()
    print('DSMC: drag %.4f (%+.1f %%), heat %.4f (%+.1f %%)' % (Fd, 100*(F/Fd - 1), Qd, 100*(Q/Qd - 1)))
    print('angle from the front | normal stress, shear stress, heat flux: %s and DSMC' % model); b = np.radians(np.arange(0, 181, 15)); rows = []
    for i in range(12):
        v, z = (th >= b[i]) & (th < b[i + 1]), (a >= b[i]) & (a < b[i + 1]); W = np.sin(a) if kind == 'sphere' else 1 + 0*a
        rows.append([np.degrees(b[i] + b[i + 1])/2] + sum(([(p[v]*A[v]).sum()/A[v].sum(), (h[z]*W[z]).sum()/W[z].sum()] for p, h in ((N, D['normal']), (s, D['shear']), (q, D['heat']))), []))
        print('%6.1f | %7.3f %7.3f | %7.3f %7.3f | %7.3f %7.3f' % tuple(rows[-1]))
