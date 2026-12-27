#!/usr/bin/env python3
"""Surface file for SPARTA from an STL file in ASCII: vertices closer than 1e-6 are merged, triangles without area left out, and every edge is checked for its opposite.
    python3 stl_to_surf.py ../../tutorials/particle/constant/triSurface/particle.stl grain.surf"""
import sys
from collections import Counter
import numpy as np
v = np.array([[float(x) for x in l.split()[1:]] for l in open(sys.argv[1]) if l.strip().startswith('vertex')])
_, first, inverse = np.unique(np.round(v/1e-6).astype(np.int64), axis=0, return_index=True, return_inverse=True); p, t = v[first], inverse.reshape(-1, 3)
t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
edges = Counter((a, b) for x in t for a, b in ((x[0], x[1]), (x[1], x[2]), (x[2], x[0])))
if any(c != 1 or (b, a) not in edges for (a, b), c in edges.items()): sys.exit('the surface is not closed')
with open(sys.argv[2], 'w') as f:
    f.write('from %s\n\n%d points\n%d triangles\n\nPoints\n\n' % (sys.argv[1].split('/')[-1], len(p), len(t))); f.writelines('%d %.9g %.9g %.9g\n' % (i + 1, *q) for i, q in enumerate(p))
    f.write('\nTriangles\n\n'); f.writelines('%d %d %d %d\n' % (i + 1, *(q + 1)) for i, q in enumerate(t))
print('%d points, %d triangles, closed' % (len(p), len(t)))
