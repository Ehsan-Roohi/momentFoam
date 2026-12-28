#!/usr/bin/env python3
"""Mesh around the grain of tutorials/particle with cells that follow its surface: python3 grain_mesh.py <case> [n] [first cell] [ratio] [outer radius]
A cube of 6 x n x n squares is drawn on the unit sphere, then on the grain, and layers of cells lead out to a sphere around it, each thicker than the one below by the ratio. Writes <case>/constant/polyMesh
with the patches body (wall) and stream."""
import math, os, sys
import numpy as np


def radius(x):
    """the grain: distance of the surface from the origin in the direction x (unit vectors); formula of tutorials/particle/constant/triSurface/makeParticle.py"""
    a = np.arccos(np.clip(x[:, 0], -1, 1)); b = np.arctan2(x[:, 2], x[:, 1]); s = np.sin(a)
    return .5*(1 + .16*s*s*np.cos(2*b) + .12*np.cos(3*a + .4)*s + .10*s**3*np.sin(3*b + .7) - .14*np.cos(a)**2 + .06*s**2*np.sin(b)*np.cos(5*a))


def mesh(case, n=14, first=.012, ratio=1.16, R=4.):
    N = math.ceil(math.log(1 + (ratio - 1)*(R - .5)/first)/math.log(ratio)); t = np.tan(np.pi/4*np.linspace(-1, 1, n + 1)); number, D, Q = {}, [], []
    for axis in range(3):                                                                     # vertices and squares of the surface, counted outwards
        for sign in (1, -1):
            v = np.empty((n + 1, n + 1), int)
            for i in range(n + 1):
                for j in range(n + 1):
                    p = np.zeros(3); p[axis], p[(axis + 1) % 3], p[(axis + 2) % 3] = sign, t[i], t[j]; key = tuple(np.round(p, 9) + 0.)
                    if key not in number: number[key] = len(D); D.append(p/np.linalg.norm(p))
                    v[i, j] = number[key]
            for i in range(n):
                for j in range(n): q = [v[i, j], v[i+1, j], v[i+1, j+1], v[i, j+1]]; Q.append(q if sign > 0 else q[::-1])
    D, Q = np.array(D), np.array(Q); P, S = len(D), len(Q); r0 = radius(D); s = np.r_[0, np.cumsum(ratio**np.arange(N))]; s /= s[-1]
    points = np.concatenate([D*(r0 + s[k]*(R - r0))[:, None] for k in range(N + 1)]); edges, F = {}, []
    for q, w in enumerate(Q):
        for a, b in zip(w, np.roll(w, -1)): edges.setdefault((min(a, b), max(a, b)), []).append((q, a, b))
    for k in range(N):
        if k < N - 1: F += [(q + S*k, q + S*(k + 1), [p + P*(k + 1) for p in w]) for q, w in enumerate(Q)]
        for (q1, a, b), (q2, _, _) in edges.values(): F.append((q1 + S*k, q2 + S*k, [a + P*k, b + P*k, b + P*(k + 1), a + P*(k + 1)]))
    F.sort(key=lambda f: f[:2]); inner = len(F); F += [(q, None, list(w[::-1])) for q, w in enumerate(Q)] + [(q + S*(N - 1), None, [p + P*N for p in w]) for q, w in enumerate(Q)]
    d = os.path.join(case, 'constant', 'polyMesh'); os.makedirs(d, exist_ok=True); head = 'FoamFile { version 2.0; format ascii; class %s; location "constant/polyMesh"; object %s; }\n'
    def put(name, kind, rows): open(os.path.join(d, name), 'w').write(head % (kind, name) + '%d\n(\n' % len(rows) + '\n'.join(rows) + '\n)\n')
    put('points', 'vectorField', ['(%.12g %.12g %.12g)' % tuple(p) for p in points]); put('faces', 'faceList', ['4(%d %d %d %d)' % tuple(f[2]) for f in F]); put('owner', 'labelList', ['%d' % f[0] for f in F]); put('neighbour', 'labelList', ['%d' % f[1] for f in F[:inner]])
    open(os.path.join(d, 'boundary'), 'w').write(head % ('polyBoundaryMesh', 'boundary') + '2\n(\nbody { type wall; nFaces %d; startFace %d; }\nstream { type patch; nFaces %d; startFace %d; }\n)\n' % (S, inner, S, inner + S)); return S*N


if __name__ == '__main__':
    if len(sys.argv) < 2: sys.exit(__doc__)
    a = sys.argv[2:]; print('%d cells' % mesh(sys.argv[1], *[f(x) for f, x in zip((int, float, float, float), a)]))
