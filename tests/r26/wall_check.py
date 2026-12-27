#!/usr/bin/env python3
"""The wall rows of src/kernels26.H against half-range integrals.

Maxwell's model: the molecules that leave a wall are the fraction chi of a Maxwellian of the wall and the fraction 1 - chi of the mirror image
of those that arrive. For a function psi that is odd in the normal velocity this gives
    moment of psi = 2 chi/(2 - chi) int_{Cn > 0} psi (M_wall - f_even) dc,
with f the distribution of the state and the closure, f_even its part even in Cn, and the density of M_wall from zero flux of mass."""
import sys
import numpy as np
from exact import *

lib = library(); rng = np.random.default_rng(11); bad = 0


def half(psi, x, y, n, tg, tw, chi, uw):
    """2 chi/(2 - chi) int_{Cn > 0} psi (M_wall - f_even) dc for a list of functions psi(C) given in the frame (n, t0, t1)"""
    g, wg = np.polynomial.legendre.leggauss(80); h, wh = np.polynomial.hermite_e.hermegauss(8); Q = np.array([n, tg[0], tg[1]])

    def grid(th):                                                                    # nodes with Cn > 0 in the frame, weights without the Maxwellian
        a = 6.5*(g + 1)*np.sqrt(th); wa = 6.5*wg*np.sqrt(th); t = h*np.sqrt(th); wt = wh*np.exp(h*h/2)*np.sqrt(th)
        A = np.stack(np.meshgrid(a, t, t, indexing='ij'), -1).reshape(-1, 3); return A, np.einsum('i,j,k->ijk', wa, wt, wt).ravel()
    u, th = x[1:4], x[4]; A, w = grid(th); m = A*np.array([-1, 1, 1])
    fe = 0.5*(distribution(x, y, u + A@Q) + distribution(x, y, u + m@Q))*w; gas = np.array([(p(A)*fe).sum() for p in psi]); flux = (A[:, 0]*fe).sum()
    B, w = grid(tw); M = np.exp(-(B*B).sum(1)/(2*tw))*w; M *= flux/(B[:, 0]*M).sum(); C = B + Q@(uw - u)       # velocity of the gas has no normal part here
    return 2*chi/(2 - chi)*(np.array([(p(C)*M).sum() for p in psi]) - gas)


def full(psi, x, y, Q):
    c, W = nodes(x[1:4], x[4]); f = distribution(x, y, c)*W; C = (c - x[1:4])@Q.T; return np.array([(p(C)*f).sum() for p in psi])


def functions(dim, th):
    """in the order of the rows of wallRows26; components in the frame: 0 = n, 1 = t0, 2 = t1"""
    c2 = lambda C: (C*C).sum(1); S = lambda *t: (lambda C: stf(C, len(t))[:, {2: S2, 3: S3, 4: S4}[len(t)].index(tuple(sorted(t)))])
    tan = (1, 2)[:dim - 1]; L = [lambda C: C[:, 0]]
    L += [S(0, a) for a in tan] + [lambda C: 0.5*(c2(C) - 5*th)*C[:, 0]] + [(lambda C, a=a: (c2(C) - 7*th)*C[:, 0]*C[:, a]) for a in tan]
    L += [S(0, 0, 0), S(0, 1, 1)] + ([S(0, 1, 2)] if dim == 3 else []) + [S(0, 0, 0, a) for a in tan] + [S(0, 1, 1, 1)] + ([S(0, 1, 1, 2)] if dim == 3 else [])
    P = lambda *t: (lambda C, s=S(*t): (c2(C) - 9*th)*s(C))
    return L + [P(0, 0, 0), P(0, 1, 1)] + ([P(0, 1, 2)] if dim == 3 else []) + [lambda C: (c2(C)**2 - 14*th*c2(C) + 35*th*th)*C[:, 0]]


def planar(x, y):
    """mean of a state and of its mirror image at z = 0"""
    s = lambda t: 1.0 if sum(i == 2 for i in t) % 2 == 0 else 0.0
    a = np.array([1, 1, 1, 0, 1, 1, 1, 0] + [s(t) for t in S2] + [s(t) for t in S3] + [s(t) for t in S2] + [1.]); return a*x, np.array([s(t) for t in S4] + [s(t) for t in S3] + [1, 1, 0.])*y


for dim, gu, name in ((3, 0, 'three dimensions, 17 rows'), (2, 0, 'planar flow, 11 rows'), (2, 1, 'planar flow with C6, C7 of Gu & Emerson')):
    worst = 0
    for t in range(4):
        x, y = random_state(rng, 0.12), random_closure(rng, 0.08); tw = 0.7 + 0.8*rng.random(); chi = 0.4 + 0.6*rng.random()
        if dim == 3: Q = np.linalg.qr(rng.standard_normal((3, 3)))[0]
        else: a = 2*np.pi*rng.random(); x, y = planar(x, y); Q = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1.]])
        uw = 0.4*(rng.standard_normal(dim - 1)@Q[1:dim]); x[1:4] -= (x[1:4]@Q[0])*Q[0]                          # the gas does not cross the wall
        psi = functions(dim, x[4]); scale = np.ones(len(psi))
        if gu:                                                                       # half-range moments of Cn^5 and Cn Ct^4; scaled as the program has them, by the factor of q_n
            psi[-3:-1] = [lambda C: C[:, 0]**5, lambda C: C[:, 0]*C[:, 1]**4]
            e = np.zeros(31); e[5:8] = Q[0]; scale[-3:-1] = np.array([2.625, 28/15])/(full(psi[-3:-1], x + e, y, Q) - full(psi[-3:-1], x, y, Q))
        exact = scale*(full(psi, x, y, Q) - half(psi, x, y, Q[0], Q[1:], tw, chi, uw)); exact[0] = (x[1:4] - uw)@Q[0]
        o = np.zeros(26); D = ctypes.POINTER(ctypes.c_double); p = [np.ascontiguousarray(v, float) for v in (x, y, Q[0], Q[1], Q[2], uw)]; P = [v.ctypes.data_as(D) for v in p]
        k = lib.wall_(dim, P[0], P[1], P[2], P[3], P[4], ctypes.c_double(tw), ctypes.c_double(chi), P[5], gu, o.ctypes.data_as(D)); assert k == len(psi)
        worst = max(worst, abs(o[:k] - exact).max())
    ok = worst < 1e-11; bad += not ok; print('  %-50s largest difference %.1e  %s' % (name, worst, 'ok' if ok else 'TOO LARGE'))
sys.exit(1 if bad else print('all within the limits'))
