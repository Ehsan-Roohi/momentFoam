"""References of run.py from fenicsR13, the linear R13 code of L. Theisen and M. Torrilhon (ACM Trans. Math. Softw. 47 (2021) 17), https://github.com/lamBOOO/fenicsR13:
the heated cavity and the backward step, kn = 0.1, chi~ = 1. Needs FEniCS 2019.1 (conda-forge: fenics) and a clone of fenicsR13:

    python3 make_references.py <folder of fenicsR13> [triangles per length, 64]

Writes fenicsR13_heated.npz and fenicsR13_step.npz into ../reference. Elements: P1 for theta, p and u, P2 for s and sigma, as in the example lid_driven_cavity."""
import copy, os, sys, tempfile, types
import numpy as np, yaml, dolfin as df
for m in ('matplotlib', 'matplotlib.pyplot'):                       # fenicsR13 uses it only for its convergence plots
    try: __import__(m)
    except ImportError: sys.modules[m] = types.ModuleType(m)
src, n = os.path.abspath(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 64; out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'reference'); sys.path.insert(0, src)
from fenicsR13.input import Input
from fenicsR13.meshes import H5Mesh
from fenicsR13.solver import Solver
df.set_log_level(40); df.parameters['ghost_mode'] = 'shared_vertex'; os.chdir(tempfile.mkdtemp())
BASE = yaml.safe_load(open(src + '/examples/lid_driven_cavity/input.yml'))


def solve(name, mesh, marks, bcs, kn=0.1):
    mesh.init(1, 2); sub = df.MeshFunction('size_t', mesh, 2, 4000); b = df.MeshFunction('size_t', mesh, 1, 0)
    for f in df.facets(mesh):
        if f.exterior(): b[f] = marks(f.midpoint().x(), f.midpoint().y())
    h = df.HDF5File(mesh.mpi_comm(), name + '.h5', 'w'); h.write(mesh, '/mesh'); h.write(sub, '/subdomains'); h.write(b, '/boundaries'); h.close()
    d = copy.deepcopy(BASE); d.update(output_folder=name, meshes=[name + '.h5'], regs={4000: {'kn': kn}}, polar_coord_syst=True)
    d['elements'] = {k: {'shape': 'Lagrange', 'degree': q} for k, q in dict(theta=1, s=2, p=1, u=1, sigma=2).items()}
    zero = dict(chi_tilde=1.0, theta_w=0, u_t_w=0, u_n_w=0, u_x_w=1e300, u_y_w=1e300, u_z_w=1e300, p_w=0, epsilon_w=0); d['bcs'] = {i: {**zero, **v} for i, v in bcs.items()}
    yaml.safe_dump(d, open(name + '.yml', 'w')); s = Solver(Input(name + '.yml').dict, H5Mesh(name + '.h5'), 0); s.assemble(); s.solve(); return s


def sample(s, x, y, inside=lambda a, b: True):
    o = {k: np.full((len(y), len(x)), np.nan) for k in ('T', 'p', 'ux', 'uy', 'qx', 'qy', 'sxx', 'sxy', 'syy')}
    for j, b in enumerate(y):
        for i, a in enumerate(x):
            if inside(a, b):
                P = df.Point(a, b); g = s.sol['sigma'](P); v = (s.sol['theta'](P), s.sol['p'](P), *s.sol['u'](P), *s.sol['s'](P), g[0], g[1], g[3])
                for k, w in zip(o, v): o[k][j, i] = w
    return o


y = (np.arange(32) + 0.5)/32; x = (np.arange(160) + 0.5)/32
s = solve('heated', df.UnitSquareMesh(n, n, 'crossed'), lambda a, b: 3000 if b < 1e-9 else 3100, {3000: dict(theta_w=1.0), 3100: {}})
heat = -df.assemble(df.dot(s.sol['s'], df.FacetNormal(s.mesh))*df.Measure('ds', domain=s.mesh, subdomain_data=s.boundaries)(3000))
np.savez_compressed(out + '/fenicsR13_heated.npz', x=y, y=y, heat=heat, triangles=n, **sample(s, y, y)); print('heated cavity: heat from the hot wall', heat)

m = df.RectangleMesh(df.Point(0, 0), df.Point(5, 1), 5*n, n, 'crossed'); f = df.MeshFunction('size_t', m, 2, 1)
for c in df.cells(m):
    if c.midpoint().x() < 1.5 and c.midpoint().y() < 0.5: f[c] = 0
s = solve('step', df.SubMesh(m, f, 1), lambda a, b: 3000 if a < 1e-9 else 3200 if a > 5 - 1e-9 else 3100, {3000: dict(p_w=1.0, epsilon_w=1e5), 3200: dict(p_w=-1.0, epsilon_w=1e5), 3100: {}})
o = sample(s, x, y, lambda a, b: a > 1.5 or b > 0.5); flow = float(np.median((np.nansum(o['ux'], 0)/32)[24:112]))
np.savez_compressed(out + '/fenicsR13_step.npz', x=x, y=y, flow=flow, triangles=n, **o); print('backward step: flow', flow)
