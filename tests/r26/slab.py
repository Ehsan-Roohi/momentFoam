#!/usr/bin/env python3
"""Channel and Couette flow by the R26 equations with a second method: collocation in Chebyshev points across the gap, with the kernels of
src/kernels26.H and Newton's method. At small amplitudes the results are compared with exact solutions of the linear equations that were
derived independently (E. Roohi, 28 November 2026, NUMBERS_1D.md, model A). validation/run.py compares momentFoamR26 with the same numbers."""
import sys
import numpy as np
from exact import *

lib = library(); KG = np.array([2.097, 0.291, 1.698, 1.203, 0.854, 0.0])
P17 = [0, 1, 2, 4, 5, 6, 8, 9, 11, 14, 15, 17, 20, 24, 25, 27, 30]                    # the planar unknowns in the list of 31


def full31(x):
    o = np.zeros(x.shape[:-1] + (31,)); o[..., P17] = x
    o[..., 13] = -x[..., 6] - x[..., 8]; o[..., 19] = -x[..., 9] - x[..., 11]; o[..., 22] = -x[..., 10] - x[..., 12]; o[..., 29] = -x[..., 13] - x[..., 15]; return o


class Slab:
    def __init__(s, mu, n=24, force=0.0, uw=(0.0, 0.0), Tw=(1.0, 1.0), chi=1.0):
        x = np.cos(np.pi*np.arange(n + 1)/n); c = np.r_[2, np.ones(n - 1), 2]*(-1.0)**np.arange(n + 1); X = np.tile(x, (n + 1, 1)).T; dX = X - X.T
        D = np.outer(c, 1/c)/(dX + np.eye(n + 1)); D -= np.diag(D.sum(1)); s.D = D[::-1, ::-1]*2; s.y = (1 + x[::-1])/2; s.n = n + 1
        s.w = np.linalg.solve(np.polynomial.legendre.legvander(2*s.y - 1, n).T, np.r_[1.0, np.zeros(n)])          # weights of the integral over the gap
        s.mu, s.a, s.uw, s.Tw, s.chi = mu, force, uw, Tw, chi; s.x = np.zeros((s.n, 17)); s.x[:, 0] = s.x[:, 3] = 1

    def residual(s, v):
        x = v.reshape(s.n, 17); X = full31(x); G = np.zeros((s.n, 3, 31)); G[:, 1] = s.D@X; mu = s.mu*x[:, 3]
        C = [call(lib, 'closure_', 28, X[j], G[j], float(mu[j]), KG) for j in range(s.n)]
        F = np.array([call(lib, 'flux_', 31, X[j], C[j], np.eye(3)[1]) for j in range(s.n)]); r = s.D@F + np.array([call(lib, 'sources_', 31, X[j], G[j], C[j], float(mu[j]), KG) for j in range(s.n)])
        r[:, 1] -= x[:, 0]*s.a; r[:, 4] -= x[:, 0]*s.a*x[:, 1]; r[:, 0] = x[:, 2]; out = [r[:, P17].ravel()]          # nothing flows across
        for j, sg, u, T in ((0, 1.0, s.uw[0], s.Tw[0]), (s.n - 1, -1.0, s.uw[1], s.Tw[1])):
            o = np.zeros(26); p = [np.array(a, float) for a in (X[j], C[j], [0, sg, 0], [sg, 0, 0], [0, 0, 1], [u, 0, 0])]; D = ctypes.POINTER(ctypes.c_double); q = [a.ctypes.data_as(D) for a in p]
            lib.wall_(2, q[0], q[1], q[2], q[3], q[4], ctypes.c_double(T), ctypes.c_double(s.chi), q[5], 0, o.ctypes.data_as(D)); out.append(10*o[:11])
        return np.concatenate(out + [[10*(s.w@x[:, 0] - 1)]])

    def solve(s):
        v = s.x.ravel().copy(); r = s.residual(v)
        for k in range(20):
            J = np.empty((r.size, v.size)); h = 1e-7
            for i in range(v.size): w = v.copy(); w[i] += h; J[:, i] = (s.residual(w) - r)/h
            dv = np.linalg.lstsq(J, -r, rcond=1e-13)[0]; v += dv; r = s.residual(v)
            if abs(dv).max() < 1e-12: break
        s.x = v.reshape(s.n, 17); return s


if __name__ == '__main__':
    k = np.sqrt(2/np.pi); bad = 0; e = 1e-4
    for Kn, a, b in ((0.1, 0.8436, 3.3397), (0.5, 1.0286, 1.7174), (1.0, 1.1927, 1.5831)):
        s = Slab(Kn*k, force=e).solve(); c = 0.02/e/np.sqrt(2)*100; u = c*s.x[-1, 1], c*s.x[s.n//2, 1]; ok = max(abs(u[0] - a), abs(u[1] - b)) < 2e-4; bad += not ok
        print('channel Kn %-4g velocity at the wall %.4f, in the middle %.4f; independent exact solution %.4f, %.4f  %s' % (Kn, u[0], u[1], a, b, 'ok' if ok else 'DIFFERENT'))
    for Kn, a, b in ((0.1, 0.12346, 0.8550), (0.25, 0.10860, 0.7144), (0.5, 0.07157, 0.5714), (0.75, 0.04786, 0.4801), (1.0, 0.03389, 0.4151)):
        s = Slab(Kn*k, uw=(-e, e)).solve(); u = abs(s.x[-1, 4]/s.x[-1, 7]), s.x[-1, 1]/e; ok = abs(u[0] - a) < 1.5e-5 and abs(u[1] - b) < 1e-4; bad += not ok
        print('Couette Kn %-4g |q_x/sigma_xy| at the wall %.5f, velocity of the gas/of the wall %.4f; independent exact solution %.5f, %.4f  %s' % (Kn, u[0], u[1], a, b, 'ok' if ok else 'DIFFERENT'))
    sys.exit(1 if bad else 0)
