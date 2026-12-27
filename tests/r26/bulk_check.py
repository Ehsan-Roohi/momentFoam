#!/usr/bin/env python3
"""The R26 balances and the closure of src/kernels26.H against exact ones.

1. Balances. For any distribution that obeys the conservation laws, the transport of a moment is an exact expression of the state, its
   gradient and the next moments. Here: random distributions with all moments up to phi, psi, Omega; the left-hand sides of the program
   (divergence of flux(...) plus sources(...)) must equal the moments of c.grad f.
2. Closure. phi, psi and Omega follow from their own balances for the distribution of the 26 moments, with the rates C1, C2, Y1, Y2, Y3 and
   those of Omega: closure26(...) must equal that.
3. Rates. The scattering integral of Maxwell molecules, done with quadrature, must give the rates of Rates26: those of m, R, Delta and Omega
   for every law of scattering, C1, C2, Y1, Y2, Y3 as functions of r = int sin^4 / int sin^2 (function `scattering`)."""
import sys
import numpy as np
from exact import *

lib = library(); rng = np.random.default_rng(5); K = np.array([2.097, 0.291, 1.698, 1.203, 0.854, 0.0]); E = np.eye(3); bad = 0


def report(name, value, limit):
    global bad
    ok = value < limit; bad += not ok; print('  %-66s %.1e  %s' % (name, value, 'ok' if ok else 'TOO LARGE (limit %.0e)' % limit))


def gradient(x, y, with_closure, c, W):
    """random gradients of state and closure that obey the conservation laws at the point; returns them and the moments of c.grad f"""
    n = 31 + (28 if with_closure else 0); z = np.concatenate([x, y])[:n]; h = 1e-30

    def df(k, dz):                                                                  # derivative of f along dz in the direction k
        zz = z + 1j*h*dz; return distribution(zz[:31], zz[31:] if with_closure else 0*y + 0j, c).imag/h
    basis = []                                                                      # trace-free directions
    for i in range(n):
        e = np.zeros(59); e[i] = 1; e = np.concatenate([tracefree31(e[:31]), tf(e[31:46], 4), tf(e[46:56], 3), e[56:]])[:n]; basis.append(e)
    G = np.array([0.2*rng.standard_normal(n)@np.array(basis) for _ in range(3)])
    law = lambda f: np.array([(W*f*p).sum() for p in (np.ones(len(c)), c[:, 0], c[:, 1], c[:, 2], (c*c).sum(1))])
    r = sum(law(c[:, k]*df(k, G[k])) for k in range(3))
    pick = [(0, 1), (0, 0), (1, 0), (2, 0), (0, 4)]                                 # du/dx, grad rho, dtheta/dx are set by the five laws
    A = np.array([law(c[:, k]*df(k, basis[i])) for k, i in pick]).T; a = np.linalg.solve(A, -r)
    for (k, i), v in zip(pick, a): G[k] += v*basis[i]
    return G, sum(c[:, k]*df(k, G[k]) for k in range(3))


print('balances of the 26 moments, largest difference over 6 random distributions')
worst = np.zeros(5)
for t in range(6):
    x, y = random_state(rng), random_closure(rng); c, W = nodes(x[1:4], x[4]); X, Y = moments(distribution(x, y, c), c, W)
    if t == 0: report('moments of the distribution against the ones asked for', max(abs(X - x).max(), abs(Y - y).max()), 1e-11)
    G, st = gradient(x, y, True, c, W); C = c - x[1:4]; c2 = (C*C).sum(1); th = x[4]
    M = lambda A: ((W*st)[:, None]*A).sum(0)
    exact = np.concatenate([M(0.5*C*c2[:, None]), M(stf(C, 2)), M(stf(C, 3)), M(stf(C, 2)*(c2 - 7*th)[:, None]), [(W*st*c2*c2).sum()]])
    h = 2e-3; dF = 0
    for k in range(3):                                                              # sixth-order difference quotient of the flux
        for a, m in ((1, 45), (2, -9), (3, 1)):
            for sg in (1, -1): dF = dF + sg*m*call(lib, 'flux_', 31, x + sg*a*h*G[k][:31], y + sg*a*h*G[k][31:], E[k])/(60*h)
    lhs = dF + call(lib, 'sources_', 31, x, G[:, :31], y, 1e300, K)
    d_ = abs(lhs[5:31] - exact); worst = np.maximum(worst, [d_[0:3].max(), d_[3:9].max(), d_[9:19].max(), d_[19:25].max(), d_[25]])
for n, v in zip(('heat flux q', 'stress sigma', 'm', 'R', 'Delta'), worst): report(n, v, 2e-9)

print('closure, largest difference over 6 random states')
worst = np.zeros(3)
for t in range(6):
    x = random_state(rng); c, W = nodes(x[1:4], x[4]); G, st = gradient(x, np.zeros(28), False, c, W); C = c - x[1:4]; c2 = (C*C).sum(1); r, th = x[0], x[4]; mu = 0.05 + rng.random(); p = r*th
    M = lambda A: ((W*st)[:, None]*A).sum(0); s = np.zeros((3, 3)); q = x[5:8]; m = np.zeros((3, 3, 3))
    for n, (i, j) in enumerate(S2): s[i, j] = s[j, i] = x[8 + n]
    for n, t3 in enumerate(S3):
        for a in itertools.permutations(t3): m[a] = x[14 + n]
    k = K.copy(); k[:5] = 0.5 + 2*rng.random(5)                                      # any rates
    sym = lambda A, S, rank: tf(np.array([np.mean([A[a] for a in itertools.permutations(t)]) for t in S]), rank)
    ph = -(mu/p*M(stf(C, 4)) + k[1]*sym(np.einsum('ij,kl->ijkl', s, s), S4, 4)/r)/k[0]
    ps = -(mu/p*M(stf(C, 3)*(c2 - 9*th)[:, None]) + k[3]*sym(np.einsum('eij,ek->ijk', m, s), S3, 3)/r + k[4]*sym(np.einsum('ij,k->ijk', s, q), S3, 3)/r)/k[2]
    Om = -(mu/p*M(C*(c2*c2 - 14*th*c2)[:, None]) + 28/15*s@q/r + 2/3*np.einsum('ikl,kl->i', m, s)/r)
    d_ = abs(call(lib, 'closure_', 28, x, G, float(mu), k) - np.concatenate([ph, ps, Om])); worst = np.maximum(worst, [d_[:15].max(), d_[15:25].max(), d_[25:].max()])
for n, v in zip(('phi', 'psi', 'Omega'), worst): report(n, v, 1e-11)

print('rates from the scattering integral of Maxwell molecules')
cs, Ws = nodes(0.0, 1.0, 6); xg, wg = np.polynomial.legendre.leggauss(4); eps = 2*np.pi*(np.arange(8) + 0.5)/8
for name, B in (('B = 1', lambda z: 1 + 0*z), ('B = 1 + cos^2', lambda z: 1 + z*z), ('B = (1 + cos)^2', lambda z: (1 + z)**2)):
    s2, s4 = (wg*B(xg)*(1 - xg**2)).sum(), (wg*B(xg)*(1 - xg**2)**2).sum(); r_ = s4/s2; pm = 1.0                 # p/mu is set to 1 below through the stress
    x = random_state(rng, 0.3); x[0] = 1; x[1:4] = 0; x[4] = 1
    y = random_closure(rng, 0.2); F = distribution(x, y, cs)*Ws
    N = len(cs)

    def production(f, psi):                                                          # int psi Q(f, f): 1/2 of the change of psi + psi1
        out = 0
        for a in range(0, N, 36):
            g = cs[a:a+36, None] - cs[None]; mean = 0.5*(cs[a:a+36, None] + cs[None]); gn = np.sqrt((g*g).sum(-1)); e3 = np.where(gn[..., None] > 0, g, E[0])/np.where(gn > 0, gn, 1)[..., None]
            h_ = np.where(abs(e3[..., :1]) < 0.7, np.array([1., 0, 0]), np.array([0, 1., 0])); e1 = np.cross(e3, h_); e1 /= np.sqrt((e1*e1).sum(-1))[..., None]; e2 = np.cross(e3, e1)
            w2 = (f[a:a+36, None]*f[None]).ravel(); old = psi(np.broadcast_to(cs[a:a+36, None], g.shape).reshape(-1, 3))
            for z, wz in zip(xg, wg*B(xg)):
                for ep in eps:
                    gp = gn[..., None]*(z*e3 + np.sqrt(1 - z*z)*(np.cos(ep)*e1 + np.sin(ep)*e2)); out = out + wz*(2*np.pi/8)*(w2[:, None]*(psi((mean + 0.5*gp).reshape(-1, 3)) - old)).sum(0)
        return out
    P = lambda *n: (lambda C: np.concatenate([polynomials(C, 1.0)[k][0]*polynomials(C, 1.0)[k][1][:, None] for k in n], 1))
    o = production(F, P('s', 'q', 'm', 'R', 'D', 'ph', 'ps', 'Om')); s = np.zeros((3, 3)); q = x[5:8]; m = np.zeros((3, 3, 3))
    pm = -(o[:6]@x[8:14])/(x[8:14]@x[8:14]); o = o/pm; R6, ph, ps = x[24:30], y[:15], y[15:25]
    for n, (i, j) in enumerate(S2): s[i, j] = s[j, i] = x[8 + n]
    for n, t3 in enumerate(S3):
        for a in itertools.permutations(t3): m[a] = x[14 + n]
    C1, C2, Y1, Y2, Y3 = 7/3 - 35*r_/48, 1 - 35*r_/16, 11/6 - 5*r_/12, 1 + 0.625*r_, 1.8 - 4.5*r_
    want = np.concatenate([-x[8:14], -2*(2/3)*q, -1.5*x[14:24], -(7/6*R6 + 2/3*tf(np.array([(s@s)[i, j] for i, j in S2]), 2)), [-(2/3)*(x[30] + (s*s).sum())],
                           -(C1*ph + C2*sym(np.einsum('ij,kl->ijkl', s, s), S4, 4)),
                           -(Y1*ps + Y2*sym(np.einsum('eij,ek->ijk', m, s), S3, 3) + Y3*sym(np.einsum('ij,k->ijk', s, q), S3, 3)),
                           -(y[25:] + 28/15*s@q + 2/3*np.einsum('ikl,kl->i', m, s))])
    report('%s: r = %.4f, all rates' % (name, r_), abs(o - want).max(), 1e-10)
sys.exit(1 if bad else print('all within the limits'))
