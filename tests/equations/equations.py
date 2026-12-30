"""The R26 equations of src/kernels26.H against direct integration over the molecular velocity: python3 equations.py   (needs numpy and g++)

Distribution function: a Maxwellian times the polynomial that belongs to the 26 moments, phi, psi and Omega, with random numbers for all of them
and for their gradients. Density, velocity and temperature change in time as the conservation laws say.
1. Balances: the moments of df/dt + c.grad f against the transport parts of the balances of q, sigma, m, R and Delta.
2. Closure of the relaxation model (mu = 1): phi, psi and Omega are -mu/p times the moments of df/dt + c.grad f with phi = psi = Omega = 0 in f.
3. Walls: a state that satisfies the seventeen conditions satisfies Maxwell's boundary condition, integrated over the molecules that leave the wall,
   for the seventeen weights that belong to the odd moments.
4. Outlet to a vacuum: density, velocity, temperature, sigma, q, m, R, Delta, phi, psi and Omega of the half of a Maxwellian that runs outwards.
5. Realizability (src/realizability.H): the least eigenvalue of its two matrices against the matrices summed over beams of molecules; it is 1 in
   equilibrium, 0 for beams in one plane, never below 0 for beams, and below 0 for a heat flux that no gas can have."""
import itertools, os, subprocess, sys, tempfile, numpy as np
here = os.path.dirname(os.path.abspath(__file__)); tmp = tempfile.mkdtemp(); exe = tmp + '/kernels'
subprocess.check_call([os.environ.get('CXX', 'g++'), '-std=c++11', '-O1', '-o', exe, here + '/kernels.C'])
rng = np.random.default_rng(1); eye = np.eye(3)

def trace_free(t):
    r = t.ndim; t = sum(np.transpose(t, p) for p in itertools.permutations(range(r)))/np.prod(range(1, r + 1))
    if r == 2: return t - eye*np.trace(t)/3
    if r == 3:
        v = np.einsum('iik->k', t); return t - (np.einsum('ij,k->ijk', eye, v) + np.einsum('ik,j->ijk', eye, v) + np.einsum('jk,i->ijk', eye, v))/5
    v = np.einsum('iikl->kl', t); w = np.trace(v)
    p = [np.einsum(e, eye, v) for e in ('ij,kl->ijkl', 'ik,jl->ijkl', 'il,jk->ijkl', 'jk,il->ijkl', 'jl,ik->ijkl', 'kl,ij->ijkl')]
    return t - sum(p)/7 + w/35*(np.einsum('ij,kl->ijkl', eye, eye) + np.einsum('ik,jl->ijkl', eye, eye) + np.einsum('il,jk->ijkl', eye, eye))
S2 = [(i, j) for i in range(3) for j in range(i, 3)]; S3 = list(itertools.combinations_with_replacement(range(3), 3)); S4 = list(itertools.combinations_with_replacement(range(3), 4))
M7 = [(0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 1, 1), (0, 1, 2), (1, 1, 1), (1, 1, 2)]           # components of m that are stored

def random(a):
    T = lambda r: trace_free(rng.uniform(-1, 1, (3,)*r))*a
    return dict(r=rng.uniform(-1, 1)*a, u=rng.uniform(-1, 1, 3)*a, th=rng.uniform(-1, 1)*a, q=rng.uniform(-1, 1, 3)*a, s=T(2), R=T(2), m=T(3), D=rng.uniform(-1, 1)*a, f=T(4), y=T(3), o=rng.uniform(-1, 1, 3)*a)
def f26(y, c):                                              # at the velocities c; complex numbers allowed
    r, th = y['r'], y['th']; X = (c - y['u'][:, None])/np.sqrt(th); x2 = (X*X).sum(0); h = lambda t, k: t/(r*th**(k/2))
    P = 1 + np.einsum('ij,ia,ja->a', h(y['s'], 2), X, X)/2 + np.einsum('i,ia->a', h(y['q'], 3), X)*(x2 - 5)/5 + np.einsum('ijk,ia,ja,ka->a', h(y['m'], 3), X, X, X)/6 \
        + np.einsum('ij,ia,ja->a', h(y['R'], 4), X, X)*(x2 - 7)/28 + h(y['D'], 4)*(x2**2 - 10*x2 + 15)/120 + np.einsum('ijkl,ia,ja,ka,la->a', h(y['f'], 4), X, X, X, X)/24 \
        + np.einsum('ijk,ia,ja,ka->a', h(y['y'], 5), X, X, X)*(x2 - 9)/108 + np.einsum('i,ia->a', h(y['o'], 5), X)*(x2**2 - 14*x2 + 35)/280
    return r/(2*np.pi*th)**1.5*np.exp(-0.5*x2)*P
pack = lambda a: np.r_[a['r'], a['u'], a['th'], a['q'], [a['s'][i] for i in S2[:5]], [a['R'][i] for i in S2[:5]], [a['m'][i] for i in M7], a['D']]
pack_all = lambda a: np.r_[pack(a), [a['f'][i] for i in S4], [a['y'][i] for i in S3], a['o']]
def kernels(args, x): return np.array(subprocess.run([exe] + args, input=' '.join('%.17g' % v for v in x), capture_output=True, text=True, check=True).stdout.split(), float)

gx, gw = np.polynomial.hermite_e.hermegauss(12)
def transport(y, g):                                        # (df/dt + c.grad f) times the weights of the velocities
    st = np.sqrt(y['th']); c = np.array([a.ravel() for a in np.meshgrid(gx, gx, gx, indexing='ij')])*st
    w = np.prod(np.meshgrid(gw, gw, gw, indexing='ij'), axis=0).ravel()*st**3*np.exp(0.5*(c*c).sum(0)/y['th'])
    e = 1e-30; d = lambda z: f26({k: y[k] + 1j*e*z[k] for k in y}, c).imag/e                 # derivative of f in the direction z
    adv = sum(c[k]*d(g[k]) for k in range(3)); c2 = (c*c).sum(0); t = {k: 0*y[k] for k in y}
    t['r'] = -(w*adv).sum(); t['u'] = -(w*adv*c).sum(1)/y['r']; t['th'] = (-(w*adv*c2).sum()/2 - 1.5*y['th']*t['r'])/(1.5*y['r'])
    return c, c2, w*(adv + d(t))
bad = 0
def report(name, d, tol):
    global bad
    ok = max(d) < tol; bad += not ok; print('%-46s largest differences %s  %s' % (name, ' '.join('%.0e' % x for x in d), 'ok' if ok else 'FAILED'))

# ---- 1
D = np.zeros(5)
for _ in range(20):
    y = random(.3); y['r'] += 1; y['th'] += 1; y['u'] *= 0; g = [random(1.) for _ in range(3)]; c, c2, F = transport(y, g); th = y['th']
    T2 = trace_free(np.einsum('a,ia,ja->ij', F, c, c)); T4 = trace_free(np.einsum('a,ia,ja->ij', F*c2, c, c)); T3 = trace_free(np.einsum('a,ia,ja,ka->ijk', F, c, c, c))
    x = [(F*c2*c).sum(1)/2, [T2[i] for i in S2], [T3[i] for i in S3], [(T4 - 7*th*T2)[i] for i in S2], [(F*c2*c2).sum()]]
    k = np.split(kernels(['balances'], np.concatenate([pack_all(a) for a in [y] + g])), np.cumsum([3, 6, 10, 6])); D = np.maximum(D, [np.abs(np.array(a) - b).max() for a, b in zip(x, k)])
report('balances of q, sigma, m, R, Delta', D, 1e-12)
# ---- 2
D = np.zeros(3)
for _ in range(20):
    y = random(.2); y['r'] += 1; y['th'] += 1; y['u'] *= 0; g = [random(1.) for _ in range(3)]
    for a in [y] + g: a['f'] *= 0; a['y'] *= 0; a['o'] *= 0
    c, c2, F = transport(y, g); th = y['th']; F = -F/(y['r']*th)
    T4 = trace_free(np.einsum('a,ia,ja,ka,la->ijkl', F, c, c, c, c)); T3 = trace_free(np.einsum('a,ia,ja,ka->ijk', F*(c2 - 9*th), c, c, c)); x = [[T4[i] for i in S4], [T3[i] for i in S3], (F*(c2*c2 - 14*th*c2 + 35*th*th)*c).sum(1)]
    k = np.split(kernels(['closure', 'Shakhov'], np.concatenate([pack(a) for a in [y] + g])), [15, 25]); D = np.maximum(D, [np.abs(np.array(a) - b).max() for a, b in zip(x, k)])
report('closure of phi, psi, Omega', D, 1e-12)
# ---- 3: n = z. Molecules that leave the wall: chi of the wall Maxwellian at rest with the wall + (1 - chi) of those that came, reflected
gl, wl = np.polynomial.legendre.leggauss(120); L = 12.; cn = .5*L*(gl + 1); wn = .5*L*wl; hx, hw = np.polynomial.hermite_e.hermegauss(40); D = np.zeros(17)
for _ in range(20):
    y = random(.15); y['r'] += 1; y['th'] += 1; Tw, chi, uw = 1 + rng.uniform(-.4, .4), rng.uniform(.2, 1), np.r_[rng.uniform(-.3, .3, 2), 0]
    z = kernels(['walls'], np.r_[pack_all(y), Tw, chi, uw]); h2 = lambda v: {i: x for i, x in zip(S2, np.r_[v, -v[0] - v[3]])}
    full2 = lambda v: np.array([[h2(v)[tuple(sorted((i, j)))] for j in range(3)] for i in range(3)])
    m = dict(zip(M7, z[18:25])); m[(0, 2, 2)] = -m[(0, 0, 0)] - m[(0, 1, 1)]; m[(1, 2, 2)] = -m[(0, 0, 1)] - m[(1, 1, 1)]; m[(2, 2, 2)] = -m[(0, 0, 2)] - m[(1, 1, 2)]
    sym = lambda t, r: np.array([t[tuple(sorted(i))] for i in itertools.product(range(3), repeat=r)]).reshape((3,)*r)
    y = dict(r=z[0], u=z[1:4], th=z[4], q=z[5:8], s=full2(z[8:13]), R=full2(z[13:18]), m=sym(m, 3), D=z[25], f=sym(dict(zip(S4, z[26:41])), 4), y=sym(dict(zip(S3, z[41:51])), 3), o=z[51:54])
    st = np.sqrt(y['th']); A, B, C = np.meshgrid(hx*st, hx*st, cn, indexing='ij'); c = np.array([A.ravel() + y['u'][0], B.ravel() + y['u'][1], C.ravel()])        # tangential velocities about that of the gas
    w = (np.einsum('i,j,k->ijk', hw, hw, wn).ravel()*st*st*np.exp(.5*((c[0] - y['u'][0])**2 + (c[1] - y['u'][1])**2)/y['th']))
    out, came = f26(y, c), f26(y, c*np.array([[1.], [1.], [-1.]])); fw = np.exp(-.5*((c - uw[:, None])**2).sum(0)/Tw)/(2*np.pi*Tw)**1.5; rw = (w*c[2]*came).sum()/(w*c[2]*fw).sum()
    v = c - y['u'][:, None]; v2 = (v*v).sum(0); a, b, n = v; t = y['th']
    W = [n, n*a, n*b, n*v2, n**3 - .6*n*v2, n*a*a - .2*n*v2, n*a*b, n*a*v2, n*b*v2, n**3*a - 3/7*n*a*v2, n**3*b - 3/7*n*b*v2, n*a**3 - 3/7*n*a*v2, n*a*a*b - 1/7*n*b*v2, v2*(n**3 - .6*n*v2), v2*(n*a*a - .2*n*v2), v2*n*a*b, n*v2*v2]
    D = np.maximum(D, [abs((w*q*(out - came - chi*(rw*fw - came))).sum()) for q in W])     # odd part of f against what the wall makes of it
report('walls: Maxwell\'s condition, seventeen weights', D, 1e-10)
# ---- 4: f = Maxwellian for c.n > 0, else 0; the moments about its own mean velocity, with its own temperature
hx, hw = np.polynomial.hermite_e.hermegauss(12); D = np.zeros(9)
for k in range(20):
    r, th = rng.uniform(.5, 2, 2); n, a = rng.normal(size=(2, 3)); n /= np.linalg.norm(n); a -= (a@n)*n; a /= np.linalg.norm(a); b = np.cross(n, a); st = np.sqrt(th)
    u = rng.uniform(-.8, 3.5)*st*n + rng.uniform(-1, 1)*st*a + rng.uniform(-1, 1)*st*b; hi = max(u@n, 0) + 12*st; cn = .5*hi*(gl + 1)
    A, B, C = np.meshgrid(u@a + hx*st, u@b + hx*st, cn, indexing='ij'); c = a[:, None]*A.ravel() + b[:, None]*B.ravel() + n[:, None]*C.ravel()
    w = r/(2*np.pi)**1.5/st*np.einsum('i,j,k->ijk', hw, hw, .5*hi*wl*np.exp(-.5*(cn - u@n)**2/th)).ravel()
    R = w.sum(); U = (w*c).sum(1)/R; v = c - U[:, None]; v2 = (v*v).sum(0); t = (w*v2).sum()/(3*R); mom = lambda g, e: np.einsum('a,%s->%s' % (','.join(i + 'a' for i in e), e), w*g, *([v]*len(e)))
    T2 = trace_free(mom(1, 'ij')); T3 = trace_free(mom(v2 - 9*t, 'ijk')); T4 = trace_free(mom(1, 'ijkl')); m3 = trace_free(mom(1, 'ijk')); R2 = trace_free(mom(v2, 'ij')) - 7*t*T2
    x = [[R], U, [t], (w*v2*v).sum(1)/2, [T2[i] for i in S2[:5]], [R2[i] for i in S2[:5]], [m3[i] for i in M7], [(w*v2*v2).sum() - 15*R*t*t], np.r_[[T4[i] for i in S4], [T3[i] for i in S3], (w*(v2*v2 - 14*t*v2 + 35*t*t)*v).sum(1)]]
    k = np.split(kernels(['vacuum'], np.r_[r, u, th, n]), [1, 4, 5, 8, 13, 18, 25, 26]); D = np.maximum(D, [np.abs(np.array(p) - q).max() for p, q in zip(x, k)])
report('outlet to a vacuum: half of a Maxwellian', D, 1e-10)
# ---- 5: beams with random strengths w > 0 and velocities c
def beams(w, c):
    R = w.sum(); U = c@w/R; v = c - U[:, None]; v2 = (v*v).sum(0); t = (w*v2).sum()/(3*R); s = trace_free(np.einsum('a,ia,ja->ij', w, v, v))
    y = dict(r=R, u=U, th=t, q=v@(w*v2)/2, s=s, R=trace_free(np.einsum('a,ia,ja->ij', w*v2, v, v)) - 7*t*s, D=(w*v2*v2).sum() - 15*R*t*t, m=np.zeros((3, 3, 3)))
    b = np.vstack([v/np.sqrt(t), (v2 - 3*t)/np.sqrt(6)/t]); return pack(y), min(np.linalg.eigvalsh((w*b)@b.T/R)[0], np.linalg.eigvalsh((w*v2*v)@v.T/(5*R*t*t))[0])
D = np.zeros(4)
for n in (3, 4, 5, 8, 20, 100)*8:
    x, e = beams(rng.uniform(.01, 1, n), rng.normal(size=(3, n))*rng.uniform(.3, 2, (3, 1)) + rng.normal(size=(3, 1))); z = kernels(['realizability'], x)[0]
    D = np.maximum(D, [abs(z - e), abs(z) if n == 3 else 0, max(-z, 0), 0])
y = random(0); y['r'], y['th'] = 1.3, .7; D[3] = abs(kernels(['realizability'], pack(y))[0] - 1); y['q'] = np.array([1.3*.7**1.5*1.3, 0, 0])
report('realizability: sums over beams, one plane, never below 0, equilibrium', D, 1e-11); report('realizability: heat flux beyond the limit', np.array([max(kernels(['realizability'], pack(y))[0], 0)]), 1e-11)
sys.exit(bad)
