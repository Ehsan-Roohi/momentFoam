"""Exact moments of a distribution "Maxwellian times polynomial", for the checks of src/kernels26.H.

All integrals over the velocities are done with Gauss-Hermite nodes, which are exact for polynomials, and all derivatives in space with a
complex step, so the numbers here are exact to round-off and owe nothing to the formulas that they check.

Layout, as in kernels26.cpp. State (31): rho u(3) theta q(3) sigma(6) m(10) R(6) Delta; closure (28): phi(15) psi(10) Omega(3)."""
import ctypes, itertools, os, subprocess, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); d = np.eye(3)
S2 = [(i, j) for i in range(3) for j in range(i, 3)]
S3 = [(i, j, k) for i in range(3) for j in range(i, 3) for k in range(j, 3)]
S4 = [(i, j, k, l) for i in range(3) for j in range(i, 3) for k in range(j, 3) for l in range(k, 3)]


def library(cxx=os.environ.get('CXX', 'g++')):
    out = os.path.join(tempfile.mkdtemp(), 'libkernels26.so')
    subprocess.run([cxx, '-O2', '-std=c++11', '-shared', '-fPIC', '-I' + os.path.join(HERE, '..', '..', 'src'), os.path.join(HERE, 'kernels26.cpp'), '-o', out], check=True)
    return ctypes.CDLL(out)


def call(lib, name, n, *args):
    """a kernel with double arrays, doubles and integers; returns its n results"""
    D = ctypes.POINTER(ctypes.c_double); o = np.zeros(n); x = [v if isinstance(v, (int, float)) else np.ascontiguousarray(v, float) for v in args]
    getattr(lib, name)(*[ctypes.c_int(v) if isinstance(v, int) else ctypes.c_double(v) if isinstance(v, float) else v.ctypes.data_as(D) for v in x], o.ctypes.data_as(D)); return o


# symmetric trace-free products of C, one column per component; C has the shape (nodes, 3)
def stf(C, rank):
    c2 = (C*C).sum(1)
    if rank == 0: return np.ones((len(C), 1), C.dtype)
    if rank == 1: return C
    if rank == 2: return np.stack([C[:, i]*C[:, j] - c2*d[i, j]/3 for i, j in S2], 1)
    if rank == 3: return np.stack([C[:, i]*C[:, j]*C[:, k] - c2*(d[i, j]*C[:, k] + d[i, k]*C[:, j] + d[j, k]*C[:, i])/5 for i, j, k in S3], 1)
    o = []
    for t in S4:
        x = np.prod(C[:, list(t)], 1)
        for a, b in itertools.combinations(range(4), 2):
            r = [t[n] for n in range(4) if n not in (a, b)]; x = x - c2*d[t[a], t[b]]*C[:, r[0]]*C[:, r[1]]/7
        i, j, k, l = t; o.append(x + c2*c2*(d[i, j]*d[k, l] + d[i, k]*d[j, l] + d[i, l]*d[j, k])/35)
    return np.stack(o, 1)
MULT = {0: np.ones(1), 1: np.ones(3), 2: np.array([1. if i == j else 2. for i, j in S2]),
        3: np.array([len(set(itertools.permutations(t))) for t in S3], float), 4: np.array([len(set(itertools.permutations(t))) for t in S4], float)}


def polynomials(C, th):
    """the functions of C whose moments are: sigma, 2q, m, phi | then with one more factor C^2: R, Omega' ..., with the Sonine polynomials"""
    x = (C*C).sum(1)/th
    return dict(s=(stf(C, 2), 1 + 0*x), q=(stf(C, 1), th*(x - 5)), m=(stf(C, 3), 1 + 0*x), R=(stf(C, 2), th*(x - 7)), D=(stf(C, 0), th*th*(x*x - 10*x + 15)),
                ph=(stf(C, 4), 1 + 0*x), ps=(stf(C, 3), th*(x - 9)), Om=(stf(C, 1), th*th*(x*x - 14*x + 35)))
RANK = dict(s=2, q=1, m=3, R=2, D=0, ph=4, ps=3, Om=1)
PLACE = dict(q=(0, 5, 8), s=(0, 8, 14), m=(0, 14, 24), R=(0, 24, 30), D=(0, 30, 31), ph=(1, 0, 15), ps=(1, 15, 25), Om=(1, 25, 28))


def distribution(state, closure, c, w=None):
    """f at the velocities c for a state and a closure: Maxwellian times the polynomial that has just these moments"""
    r, u, th = state[0], state[1:4], state[4]; C = c - u; x = (C*C).sum(1)/th
    P = 1 + 0*x
    for k, (T, S) in polynomials(C, th).items():
        w_, a, b = PLACE[k]; v = (closure if w_ else state)[a:b]*(2.0 if k == 'q' else 1.0); l = RANK[k]
        # norm of the polynomials: < (T.C^l) S C_<i..> S > = N T_i.. rho
        N = {('s', 2): 2*th**2, ('q', 1): 10*th**3, ('m', 3): 6*th**3, ('R', 2): 28*th**4, ('D', 0): 120*th**4, ('ph', 4): 24*th**4, ('ps', 3): 108*th**5, ('Om', 1): 280*th**5}[k, l]
        P = P + (T*(MULT[l]*v)).sum(1)*S/(N*r)
    return r*P*np.exp(-x/2)/(2*np.pi*th)**1.5


def nodes(u0, th0, n=8):
    """velocities and weights: exact for a Maxwellian at u0, th0 times a polynomial of degree 15 (n = 8) in every component"""
    x, w = np.polynomial.hermite_e.hermegauss(n); w = w*np.exp(x*x/2); s = np.sqrt(th0)                       # plain integral over c
    X = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1).reshape(-1, 3); W = np.einsum('i,j,k->ijk', w, w, w).ravel()
    return u0 + s*X, W*s**3


def moments(f, c, W):
    """state (31) and closure (28) of f"""
    g = f*W; r = g.sum(); u = (g[:, None]*c).sum(0)/r; C = c - u; x2 = (C*C).sum(1); th = (g*x2).sum()/(3*r)
    M = lambda A: (g[:, None]*A).sum(0)
    q = 0.5*M(C*x2[:, None]); s = M(stf(C, 2)); m = M(stf(C, 3)); R = M(stf(C, 2)*x2[:, None]) - 7*th*s; D = (g*x2*x2).sum() - 15*r*th*th
    ph = M(stf(C, 4)); ps = M(stf(C, 3)*x2[:, None]) - 9*th*m; Om = M(C*(x2*x2)[:, None]) - 28*th*q
    return np.concatenate([[r], u, [th], q, s, m, R, [D]]), np.concatenate([ph, ps, Om])


def random_state(rng, size=0.15):
    x = np.concatenate([[1 + 0.4*rng.random()], 0.3*rng.standard_normal(3), [0.8 + 0.4*rng.random()], size*rng.standard_normal(26)]); return tracefree31(x)
def tf(v, rank):
    """symmetric trace-free part of the symmetric tensor with the components v: the projection on the span of the stf(C, rank)"""
    g = np.sqrt(MULT[rank]); S, B = np.linalg.svd(stf(np.random.default_rng(1).standard_normal((60, 3)), rank)*g, full_matrices=False)[1:]
    B = B[S > 1e-9*S[0]]; return (B.T@(B@(g*v)))/g
def tracefree31(x):
    x = np.array(x, float)
    for a, b, k in ((8, 14, 2), (14, 24, 3), (24, 30, 2)): x[a:b] = tf(x[a:b], k)
    return x
def random_closure(rng, size=0.1):
    v = size*rng.standard_normal(28); v[:15] = tf(v[:15], 4); v[15:25] = tf(v[15:25], 3); return v
