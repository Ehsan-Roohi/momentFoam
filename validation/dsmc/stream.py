"""Reference of the grain in a stream from the output of in.grain_stream: python3 stream.py <name> <Mach number> <grain.surf> <out.npz>
Units of the reference: length of the grain, density, pressure and temperature of the stream, sqrt(RT). In the plane y = 0: means over the two layers of cells beside it and over all finished blocks; axis_*: on the line y = z = 0.
compare: 1 where a cell is at least 0.05 away from the grain, within |z| < 1.6 and -1.9 < x < 2.4. *Error1, *Error4: standard error from the scatter of the blocks, root mean square over these cells, of one cell and of means over 4 x 4 cells.
Pressure and heat flux on the grain: means over the triangles within 0.055 of a vertex. Loads: means over all blocks of 100 steps with their standard errors."""
import glob, sys
import numpy as np
from scipy.spatial import cKDTree
name, Ma, surface, out = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
kB, m, n0, T0 = 1.380649e-23, 6.6335e-26, 1.726920512219e19, 300.; c, p0 = np.sqrt(kB*T0/m), n0*kB*T0


def dump(f):
    """last snapshot in a file"""
    s = open(f).read().split('ITEM: TIMESTEP\n')[-1].split('\n'); k = next(i for i, l in enumerate(s) if l.startswith(('ITEM: CELLS', 'ITEM: SURFS'))); return np.array([l.split() for l in s[k+1:] if l], float)
def files(kind): return sorted((f for f in glob.glob(name + '.%s.*' % kind) if not f.endswith('.0')), key=lambda f: int(f.rsplit('.', 1)[1]))
def blocks(v): a = v[:, :v.shape[1]//4*4, :v.shape[2]//4*4]; return a.reshape(len(a), a.shape[1]//4, 4, a.shape[2]//4, 4).mean((2, 4))


# the grain
s = open(surface).read().split('\n'); a, b = s.index('Points'), s.index('Triangles'); P = np.array([l.split()[1:4] for l in s[a+2:b] if l.strip()], float); tri = np.array([l.split()[1:4] for l in s[b+2:] if l.strip()], int) - 1
V = P[tri]; A = np.linalg.norm(np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]), axis=1)/2; C = V.mean(1); q = np.zeros((len(tri), 2)); F = files('surf')
for d in map(dump, F): i = d[:, 0].astype(int) - 1; q[i, 0] += d[:, 1]/p0/len(F); q[i, 1] += d[:, 5]/(p0*c)/len(F)
wall = np.array([(q[k]*A[k, None]).sum(0)/A[k].sum() for k in cKDTree(C).query_ball_point(P, .055)])
l = np.loadtxt(name + '.loads'); F, Q = l[:, 1:4]/p0, l[:, 4]/(p0*c); error = lambda v: v.std(0, ddof=1)/np.sqrt(len(v))
# the plane; columns of the dump: id, corners (6), molecules per cell, number density, velocity (3), temperature, pressure
W = []
for f in files('grid'):
    d = dump(f); d = d[abs(d[:, 2] + d[:, 5]) < .11]; e = [np.unique(d[:, k]) for k in (1, 2, 3)]; v = np.full((*map(len, e), 7), np.nan); at = tuple(np.searchsorted(a, d[:, k] - 1e-6) for k, a in zip((1, 2, 3), e))
    v[at] = np.where(d[:, 7:8] > .5, d[:, 7:14], np.nan); W.append(v); x, z = (np.unique((d[:, k] + d[:, k + 3])/2) for k in (1, 3))
W = np.array(W); assert W.shape[2] == 2                                                             # block, x, two layers, z, quantity
X, Z = np.meshgrid(x, z, indexing='ij'); near = cKDTree(np.concatenate([P, C, (V[:, 0] + V[:, 1])/2])).query(np.stack([X.ravel(), 0*X.ravel(), Z.ravel()], 1))[0].reshape(X.shape); r = {}
gas = np.isfinite(W[..., 5]).all((0, 2)) & (near > .05) & (abs(Z) < 1.6) & (X > -1.9) & (X < 2.4); i = np.argsort(abs(z))[:2]
import warnings; warnings.simplefilter('ignore', RuntimeWarning)                                      # means over cells that are all inside the grain
for k, (column, scale) in dict(T=(5, 1/T0), rho=(1, 1/n0), ux=(2, 1/c), uy=(3, 1/c), uz=(4, 1/c), p=(6, 1/p0)).items():
    f = np.nanmean(W[..., column]*scale, 2); r[k] = np.nanmean(f, 0).astype(np.float32); r['axis_' + k] = np.nanmean(f[:, :, i], (0, 2)).astype(np.float32); f = np.where(gas, f, np.nan)
    for n, g in ((1, f), (4, blocks(f))): r['%sError%d' % (k, n)] = np.float32(np.sqrt(np.nanmean(g.var(0, ddof=1)/len(g)))) if len(g) > 1 else np.float32(np.nan)
np.savez_compressed(out, x=x.astype(np.float32), z=z.astype(np.float32), compare=gas.astype(np.int8), wallPoints=P.astype(np.float32), wallTriangles=tri.astype(np.int16), wallPressure=wall[:, 0].astype(np.float32), wallHeat=wall[:, 1].astype(np.float32),
                    force=F.mean(0), forceError=error(F), heat=Q.mean(), heatError=error(Q), Mach=Ma, blocks=len(W), **r)
print(len(W), 'blocks; force', F.mean(0), '+-', error(F), 'heat %.4f +- %.4f;' % (Q.mean(), error(Q)), gas.sum(), 'cells to compare;', ' '.join('%s %.4f' % (k, v) for k, v in r.items() if 'Error' in k))
