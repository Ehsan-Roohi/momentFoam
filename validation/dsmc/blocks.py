#!/usr/bin/env python3
"""Mean and statistical error of the blocks that in.cavity writes, in the units of ../run.py:

    python3 blocks.py cavity_Kn0.1 [folder with the files of SPARTA]        makes ../reference/cavity_Kn0.1.npz

A name that ends in _Ma<number> gives the Mach number of the lid; without it the lid moves at 100 m/s.

Fields: means over 2 x 2 cells of SPARTA. Errors: standard error of the mean from the scatter of the blocks. Walls: force of the gas on the lid along x and heat that goes into the lid
(with the work of the shear stress on the slip, as momentFoam counts it) and into the other walls, for unit depth."""
import glob, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); name = sys.argv[1]; D = sys.argv[2] if len(sys.argv) > 2 else '.'; Kn, Ma = re.fullmatch(r'cavity_Kn([\d.]+)(?:_Ma([\d.]+))?', name).groups()
kB, m, T0, L = 1.380649e-23, 6.6335e-26, 300.0, 1e-6; U = float(Ma)*np.sqrt(5/3*kB/m*T0) if Ma else 100.0
n0 = 1.726920512219e24/float(Kn); c = np.sqrt(kB/m*T0); p0 = n0*kB*T0
files = sorted(glob.glob(os.path.join(D, name + '.grid.*')), key=lambda f: int(f.rsplit('.', 1)[1])); files = [f for f in files if not f.endswith('.0')]
B = []
for f in files:
    s = open(f).read().split('ITEM: '); a = np.array(' '.join(s[-1].split('\n', 1)[1].split()).split(), float); k = len(s[-1].split('\n', 1)[0].split()) - 1
    a = a.reshape(-1, k); a = a[np.lexsort((a[:, 1], a[:, 2]))]; N = int(round(len(a)**0.5)); v = a[:, 3:].reshape(N, N, -1)
    n, ux, uy, uz, T, qx, qy, qz, pxx, pyy, pzz, pxy, pyz, pxz = np.moveaxis(v, 2, 0); p = (pxx + pyy + pzz)/3
    f = np.stack([n/n0, ux/c, uy/c, T/T0, qx/(p0*c), qy/(p0*c), (pxx - p)/p0, pxy/p0, (pyy - p)/p0])
    B.append(f.reshape(9, N//2, 2, N//2, 2).mean((2, 4)))
B = np.array(B); K = len(B); mean, error = B.mean(0), B.std(0, ddof=1)/np.sqrt(K)
W = []                                                                                            # rows xlo xhi ylo yhi; columns press shx shy shz etot
for l in open(os.path.join(D, name + '.walls')):
    v = l.split()
    if l[0] == '#' or len(v) == 2: continue
    if v[0] == '1': W.append([])
    W[-1].append([float(x) for x in v[1:]])
W = np.array([w[:4] for w in W]); lid = W[:, 3]; F = lid[:, 1]/p0; heat = (lid[:, 4] - lid[:, 1]*U)/(p0*c); rest = W[:, :3, 4].sum(1)/(p0*c)
s = lambda x: (x.mean(), x.std(ddof=1)/np.sqrt(len(x)))
x = (np.arange(mean.shape[1]) + 0.5)/mean.shape[1]; names = ('rho', 'ux', 'uy', 'T', 'qx', 'qy', 'sxx', 'sxy', 'syy')
out = dict(x=x, y=x, Kn=float(Kn), lid=U/c, blocks=K, force=s(F)[0], forceError=s(F)[1], heatLid=s(heat)[0], heatLidError=s(heat)[1], heatRest=s(rest)[0], heatRestError=s(rest)[1])
out.update({k: mean[i].astype(np.float32) for i, k in enumerate(names)}); out.update({k + 'Error': error[i].astype(np.float32) for i, k in enumerate(names)})
np.savez_compressed(os.path.join(HERE, '..', 'reference', name + '.npz'), **out)
print('%s: %d blocks; force on the lid %.5f +- %.5f, heat into the lid %.5f +- %.5f, into the other walls %.5f +- %.5f; lid: work %.5f, energy %.5f'
      % ((name, K) + s(F) + s(heat) + s(rest) + ((lid[:, 1]*U).mean()/(p0*c), lid[:, 4].mean()/(p0*c))))
for i, k in enumerate(names): print('  %-4s from %8.4f to %8.4f, error %.4f (rms), %.2f %% of the range' % (k, mean[i].min(), mean[i].max(), np.sqrt((error[i]**2).mean()), 100*np.sqrt((error[i]**2).mean())/np.ptp(mean[i])))
