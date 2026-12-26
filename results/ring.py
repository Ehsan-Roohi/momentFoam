"""Ring between two cylinders against the exact solution of the linear R13 equations (Theisen & Torrilhon 2021): python3 ring.py <case>"""
import os, sys, numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); import foamio
case, eps = sys.argv[1], 1e-4
E = np.genfromtxt(here + '/published/ring_Kn0.1.csv', delimiter=',', names=True); t = foamio.last(case); f = lambda k: foamio.read('%s/%s/%s' % (case, t, k))['']
# centres of the cells from the points of the mesh
rd = lambda n: open('%s/constant/polyMesh/%s' % (case, n)).read()
def lists(s): s = s[s.index('}') + 1:]; return s[s.index('(') + 1:s.rindex(')')]
P = np.array(lists(rd('points')).replace('(', ' ').replace(')', ' ').split(), float).reshape(-1, 3)
F = [np.array(x.split('(')[1].split(), int) for x in lists(rd('faces')).split(')') if '(' in x]; own = np.array(lists(rd('owner')).split(), int); nei = np.array(lists(rd('neighbour')).split(), int)
N = own.max() + 1; pts = [set() for _ in range(N)]
for i, q in enumerate(F):
    pts[own[i]].update(q)
    if i < len(nei): pts[nei[i]].update(q)
C = np.array([P[sorted(s)].mean(0) for s in pts]); r = np.hypot(C[:, 0], C[:, 1]); a = np.arctan2(C[:, 1], C[:, 0]); co, si = np.cos(a), np.sin(a)
# area of the cells: corners in the plane, in order of the angle about the centre
def area(s, c): Q = P[[i for i in s if P[i, 2] > 0], :2] - c[:2]; Q = Q[np.argsort(np.arctan2(Q[:, 1], Q[:, 0]))]; return .5*abs(np.sum(Q[:, 0]*np.roll(Q[:, 1], -1) - Q[:, 1]*np.roll(Q[:, 0], -1)))
A = np.array([area(sorted(s), c) for s, c in zip(pts, C)])
U, q, S = f('U')/eps, f('q')/eps, f('sigma')/eps; xx, xy, yy = S[:, 0], S[:, 1], S[:, 3]
rot = lambda v: (v[:, 0]*co + v[:, 1]*si, -v[:, 0]*si + v[:, 1]*co)
p = f('p')[:, 0]; p = (p - (p*A).sum()/A.sum())/eps
mine = {'temperature': [(f('T')[:, 0] - 1)/eps], 'velocity': [rot(U)[1]], 'heat flux': rot(q), 'stress': (xx*co**2 + 2*xy*co*si + yy*si**2, (yy - xx)*co*si + xy*(co**2 - si**2), xx*si**2 - 2*xy*co*si + yy*co**2), 'pressure': [p]}
names = {'temperature': ['theta'], 'velocity': ['u_phi'], 'heat flux': ['q_r', 'q_phi'], 'stress': ['sigma_rr', 'sigma_rphi', 'sigma_phiphi'], 'pressure': ['p']}
try: from scipy.interpolate import CubicSpline as S3; at = lambda n: S3(E['r'], E[n])(r)
except ImportError: at = lambda n: np.interp(r, E['r'], E[n])
print('Ring at Kn 0.1, %d cells, against the exact R13 solution (root of the mean square, over that of the solution):' % N)
for k in mine:
    ex = [at(n) for n in names[k]]; print('    %-12s %.3f %%' % (k, 100*np.sqrt(sum(((m - e)**2*A).sum() for m, e in zip(mine[k], ex))/sum((e**2*A).sum() for e in ex))))
