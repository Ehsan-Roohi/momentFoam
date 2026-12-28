"""Molecules for the sides of the DSMC box of in.grain_stream from a solution of momentFoam in a far larger domain, so that both see the grain in an unbounded stream:
    python3 inflow.py <case of momentFoamR26> grain_slow.inflow          (the case: run.py grain_slow --models R26 --keep <folder>)
SPARTA (fix emit/face/file) lets molecules in with a Maxwell distribution. Its density, velocity and temperature are chosen at every point so that the mass, momentum and energy that come in are those of Grad's
distribution with the density, velocity, temperature, stress and heat flux of the solution. Units of the file: SI, for the gas of in.grain_stream."""
import os, sys
import numpy as np
from scipy.special import erf
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); import run
LO, HI, STEP = (-2., -2.4, -2.4), (3., 2.4, 2.4), .2; n0, T0, c = 1.726920512219e19, 300., np.sqrt(1.380649e-23*300./6.6335e-26)
PAIRS = {(0, 0): 0, (0, 1): 1, (0, 2): 2, (1, 1): 3, (1, 2): 4, (2, 2): 5}


def incoming(rho, w, T, s=None, q=None):
    """mass, momentum (3) and energy that cross a side with the normal (1 0 0) into the box, per unit area: integrals of v1 (1, v, v^2/2) f over v1 > 0. w: velocity in the frame of the side (first component into the box).
    f: Maxwell's distribution times 1 + s_ij C_i C_j/(2 p T) + q_i C_i (C^2/(5 T) - 1)/(p T). In the two directions along the side the integrals over the Gaussian are 1, 0, T, 0, 3 T^2; across it a rule of 400 points"""
    x, g = np.polynomial.legendre.leggauss(400); top = w[..., :1] + 9*np.sqrt(T)[..., None]; v = top*(x + 1)/2; dv = top*g/2; C = v - w[..., :1]; T = T[..., None]; r = rho[..., None]
    G = r*np.exp(-C*C/(2*T))/np.sqrt(2*np.pi*T)*dv; p = r*T; w2, w3 = w[..., 1:2], w[..., 2:3]
    if s is None: s, q = np.zeros(w.shape[:-1] + (6,)), np.zeros(w.shape)
    s11, s12, s13, s22, s23, s33 = (s[..., k:k+1] for k in range(6)); q1, q2, q3 = (q[..., k:k+1] for k in range(3)); a, b = 1/(2*p*T), 1/(p*T)
    # f = G(C1) N(C2) N(C3) (A + B2 C2 + B3 C3 + D2 C2^2 + D3 C3^2 + ... ); means over C2, C3 of f, f C2, f C3, f (C2^2 + C3^2)
    A = 1 + a*s11*C*C + b*q1*C*(C*C/(5*T) - 1); B2 = 2*a*s12*C + b*q2*(C*C/(5*T) - 1); B3 = 2*a*s13*C + b*q3*(C*C/(5*T) - 1); D2, D3 = a*s22 + b*q1*C/(5*T), a*s33 + b*q1*C/(5*T); H2, H3 = b*q2/(5*T), b*q3/(5*T)
    m0 = A + (D2 + D3)*T; m2, m3 = B2*T + H2*4*T*T, B3*T + H3*4*T*T; mm = 2*A*T + (D2 + D3)*4*T*T
    e = (v*v*m0 + (w2*w2 + w3*w3)*m0 + 2*(w2*m2 + w3*m3) + mm)/2; S = lambda y: (G*v*y).sum(-1); return np.stack([S(m0), S(v*m0), S(w2*m0 + m2), S(w3*m0 + m3), S(e)], -1)


def maxwell(rho, w, T, s, q):
    """density, velocity and temperature of the Maxwell distribution that brings the same mass, momentum and energy (Newton's method)"""
    goal = incoming(rho, w, T, s, q); X = np.concatenate([rho[..., None], w, T[..., None]], -1); F = lambda X: incoming(X[..., 0], X[..., 1:4], X[..., 4])
    for _ in range(6):
        r = F(X); J = np.stack([(F(X + 1e-6*np.eye(5)[k]) - F(X - 1e-6*np.eye(5)[k]))/2e-6 for k in range(5)], -1); X = X + np.linalg.solve(J, (goal - r)[..., None])[..., 0]
    print('   largest difference of the fluxes %.1e, of the values from those of the solution %.4f' % (abs(F(X) - goal).max(), abs(X - np.concatenate([rho[..., None], w, T[..., None]], -1)).max())); return X


def main(case, out):
    r = run.read_case(case, 'momentFoamR26'); C = run.cell_centres(case); f = r['f']; V = np.concatenate([f[k][''].reshape(len(C), -1) for k in ('rho', 'U', 'T', 'sigma', 'q')], 1); near = (abs(C - [.5, 0, 0]) < 4.5).all(1)
    with open(out, 'w') as o:
        o.write('# Sides of the box of in.grain_stream, made by inflow.py from the solution of momentFoamR26 in a domain of 64 lengths: number density, velocity and temperature of the molecules that come in\n')
        for d in range(3):
            for side, x in enumerate((LO[d], HI[d])):
                i, j = [k for k in range(3) if k != d]; a, b = (np.linspace(LO[k], HI[k], int(round((HI[k] - LO[k])/STEP)) + 1) for k in (i, j)); A, B = np.meshgrid(a, b, indexing='ij'); P = np.empty((A.size, 3)); P[:, d], P[:, i], P[:, j] = x, A.ravel(), B.ravel()
                v = run.scattered(C[near], V[near], P); sign = 1 - 2*side; e = np.zeros((3, 3)); e[0, d], e[1, i], e[2, j] = sign, 1, 1                                # frame of the side: first direction into the box
                s = np.empty((len(P), 3, 3))
                for (k, l), m in PAIRS.items(): s[:, k, l] = s[:, l, k] = v[:, 5 + m]
                s = np.einsum('ak,nkl,bl->nab', e, s, e); X = maxwell(v[:, 0], v[:, 1:4] @ e.T, v[:, 4], np.stack([s[:, k, l] for k, l in PAIRS], 1), v[:, 11:14] @ e.T); u = X[:, 1:4] @ e
                o.write('\n%s\nNIJ %d %d\nNV 5\nVALUES nrho vx vy vz temp\nIMESH %s\nJMESH %s\n\n' % ('xyz'[d] + ('lo', 'hi')[side], len(a), len(b), ' '.join('%g' % y for y in a), ' '.join('%g' % y for y in b)))
                for k in range(len(P)): o.write('%d %d %.7g %.5g %.5g %.5g %.6g\n' % (k//len(b) + 1, k % len(b) + 1, X[k, 0]*n0, *(u[k]*c), X[k, 4]*T0))
    print(out)


if __name__ == '__main__':
    if len(sys.argv) != 3: sys.exit(__doc__)
    main(*sys.argv[1:])
