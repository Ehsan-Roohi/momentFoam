"""Flows of results/ and tutorials/ for run.py, solved by the models of momentFoamKinetic: cylinder at Kn 0.1 and Mach 0.8 to 10, sphere at Mach 2, both in Maxwell molecules with a diffuse wall at the temperature
of the stream, and the channel with a ramp that chokes a stream at Mach 3.2 (argon, SI units). References: DSMC of results/dsmc, DSMC and boltzmannFoam of results/kinetic. R13 and R26 on these flows: README.md."""
import csv, os, re
import numpy as np

run = None                                                                                                                                 # the module run.py, set by flows()
path = lambda *a: os.path.join(run.HERE, '..', *a)
text = lambda *a: re.sub(r'FoamFile\s*\{[^}]*\}', '', open(path(*a)).read(), count=1)


def surface(r):
    """surface.csv of the last time: patch names and columns"""
    d = os.path.join(r['case'], 'postProcessing', 'momentFoamKinetic'); S = list(csv.DictReader(open(os.path.join(d, max(os.listdir(d), key=float), 'surface.csv'))))
    return np.array([l['patch'] for l in S]), {k: np.array([float(l[k]) for l in S]) for k in S[0] if k != 'patch'}


def body(name, model, r, kind, Ma, cells):
    """drag, heat and their distribution against DSMC. The part of the body between planes of symmetry stands for all of it; the area of both bodies is pi (cylinder: per unit of depth)"""
    P, S = surface(r); k = (P == 'cylinder') | (P == 'body'); X = np.stack([S[c][k] for c in 'xyz'], 1); n, t = (np.stack([S[a + c][k] for c in 'xyz'], 1) for a in 'nt'); A, q = S['area'][k], S['q'][k]
    if kind == 'cylinder': X[:, 2] = 0
    e = np.linalg.norm(X, axis=1)[:, None]; X = X/e; a = np.arccos(np.clip(-X[:, 0], -1, 1)); e = np.array([1., 0, 0]) - X[:, :1]*X; e /= np.maximum(np.linalg.norm(e, axis=1), 1e-9)[:, None]; N = (t*n).sum(1); s = ((t - N[:, None]*n)*e).sum(1)
    D = np.genfromtxt(path('results', 'dsmc', '%s_M%g_Kn0.1.csv' % (kind, Ma)), delimiter=',', names=True); b = np.radians(D['angle']); w = 2*np.sin(np.pi/len(b)/2)*(np.sin(b)*np.pi/2*np.cos(np.pi/len(b)/2) if kind == 'sphere' else 1.)
    drag, heat = ((D['normal']*np.cos(b) + D['shear']*np.sin(b))*w).sum(), (D['heat']*w).sum(); g = [p for c, p in r['patches'].items() if c in ('cylinder', 'body')][0]; full = np.pi/g['area']; flow = '%s Mach %g Kn 0.1' % (kind, Ma); o = []
    for c, v, d, f in (('drag', g['Fx'], drag, g['FxError']), ('heat', g['heat'], heat, g['heatError'])):
        run.result(flow, model, cells, r, c, v*full, d, 'p D, DSMC' if c == 'drag' else 'p sqrt(RT) D, DSMC'); run.result(flow, model, cells, r, c + ', standard error of the particles', f*full, unit='as above'); o.append('%s %.4f +- %.4f (DSMC %.4f, %+.1f %%)' % (c, v*full, f*full, d, 100*(v*full/d - 1)))
    h = np.radians(np.arange(0, 181, 15 if kind == 'sphere' else 10)); W = np.sin(b) if kind == 'sphere' else np.ones_like(b)                 # means over sectors, from the front on
    for c, v, d in (('normal stress', N, D['normal']), ('shear stress', s, D['shear']), ('heat flux', q, D['heat'])):
        m = [((v[i]*A[i]).sum()/A[i].sum(), (d[j]*W[j]).sum()/W[j].sum()) for i, j in (((a >= x) & (a < y), (b >= x) & (b < y)) for x, y in zip(h[:-1], h[1:])) if i.any() and j.any()]
        m = np.array(m); z = run.difference(m[:, 0], m[:, 1]); run.result(flow, model, cells, r, c + ' along the surface', z, unit='% of range, DSMC'); o.append('%s %.1f' % (c, z))
    run.line(name, model, cells, r, ', '.join(o[:2]) + '; along the surface, %: ' + ' '.join(o[2:]))


# Mach number -> layers of cells, radius of the outer boundary as far away as in DSMC, growth of the layers, steps before and in the means. First cell 1, 0.6, 0.3 and 0.1 % of the diameter
CYLINDER = {0.8: (111, 10, 30, 12000, 24000), 1.2: (111, 10, 30, 10000, 20000), 1.8: (78, 4, 25, 6000, 12000), 2: (78, 4, 25, 6000, 12000), 5: (110, 4, 40, 9000, 9000), 10: (139, 4, 120, 13000, 9000)}
def cylinder(model, Ma):
    """upper half of the flow past a cylinder at Kn 0.1, 96 cells around it"""
    if model not in run.KINETIC: return
    n = run.OPT.cells or 96; m, R, g, first, steps = CYLINDER[Ma]; name = 'cylinder0.1_Ma%g' % Ma
    r = run.solve(name, model, run.half_ring(n, m, R, g), 'gas { viscosity %.12g; }\nboundary { cylinder { type wall; T 1; } stream { type freeStream; p 1; T 1; U (%.12g 0 0); } }\n' % (run.mu(.1), Ma*np.sqrt(5/3)), kinetic=run.particles(100, first, steps))
    if r: body(name, model, r, 'cylinder', Ma, n*m)


def sphere(model):
    """a quarter of the flow past a sphere at Mach 2 and Kn 0.1 on the mesh of the tutorial with cells of 3/4 of the size"""
    if model not in run.KINETIC: return
    mesh = text('tutorials', 'sphereMach2', 'system', 'blockMeshDict'); assert '(18 9 9)' in mesh
    r = run.solve('sphere0.1_Ma2', model, mesh.replace('(18 9 9)', '(24 12 12)'), 'gas { viscosity %.12g; }\nboundary { body { type wall; T 1; } stream { type freeStream; p 1; T 1; U (%.12g 0 0); } }\n' % (run.mu(.1), 2*np.sqrt(5/3)),
                  snappy=text('tutorials', 'sphereMach2', 'system', 'snappyHexMeshDict'), kinetic=run.particles(100, 5000, 8000))
    if r: body('sphere', model, r, 'sphere', 2, len(r['f']['U']['']))


def ramp(model):
    """the channel of tutorials/rampMach3.2 on its mesh with 1.5 times as many cells each way: 9 720 cells, 8 to 60 mean free paths wide behind the shock at the inlet. For the step of second order; DSMC and ESFP of
    first order show what such cells do to them. From the solution of R13. Loads of the walls and Mach number half way between them against DSMC with resolved cells and boltzmannFoam"""
    if model not in ('DSMC', 'ESFP', 'ESFP-2', 'ESFP-2-gradient', 'ESFP-2-polynomial2'): return
    mesh = re.sub(r'\((\d+) (\d+) 1\) simpleGrading', lambda m: '(%d %d 1) simpleGrading' % (int(m.group(1))*3//2, int(m.group(2))*3//2), text('tutorials', 'rampMach3.2', 'system', 'blockMeshDict')); props = text('tutorials', 'rampMach3.2', 'constant', 'momentProperties')
    s = None if run.OPT.finished else run.solve('ramp', 'R13', mesh, props, solution=text('tutorials', 'rampMach3.2', 'system', 'momentSolution'))
    if not s and not run.OPT.finished: return
    r = run.solve('ramp', model, mesh, props, start=s, kinetic='particlesPerCell 30; timeStep 4e-6; startSteps 12000; steps %d; blocks 10; coefficientMean 200;' % max(int(12000*run.OPT.effort), 100))
    if not r: return
    W, L = (np.genfromtxt(path('results', 'kinetic', 'ramp_%s.csv' % n), delimiter=',', names=True) for n in ('walls', 'middle')); P, S = surface(r); k = (P != 'inlet') & (P != 'outlet'); n = len(r['f']['U']['']); flow = 'channel with a ramp, Mach 3.2, 0.5 Pa'; o = []
    for side, sign, name in (('low', -1, 'lower walls'), ('top', 1, 'upper wall')):
        i = k & (sign*S['ny'] > 0)
        for c, q, unit in (('fx', 'drag', 'N/m'), ('fy', 'normal force', 'N/m'), ('heat', 'heat', 'W/m')):
            v = (S[dict(fx='tx', fy='ty', heat='q')[c]][i]*S['area'][i]).sum(); d, b = ((W['%s_%s_%s' % (side, c, z)]*W[side + '_length']).sum() for z in ('dsmc', 'boltzmann'))
            run.result(flow, model, n, r, '%s: %s' % (name, q), abs(v), abs(d), unit + ', DSMC'); o.append('%s %s %.4g (DSMC %+.1f %%, boltzmannFoam %+.1f %%)' % (name, q, abs(v), 100*(v/d - 1), 100*(v/b - 1)))
    C = run.cell_centres(r['case']); low = lambda x: np.interp(x, [0, .2, 1.2, 2.5, 3.5], [0, 0, .18, .41, .41]); eta = (C[:, 1] - low(C[:, 0]))/(1 - low(C[:, 0])); M = np.linalg.norm(r['f']['U'][''], axis=1)/np.sqrt(5/3*208.2427*r['f']['T'][''][:, 0])
    c = np.unique(np.round(C[:, 0], 6)); v = []                                               # columns of cells
    for x in c: i = np.flatnonzero(abs(C[:, 0] - x) < 2e-6); i = i[np.argsort(eta[i])]; v.append(np.interp(.484, eta[i], M[i]))
    i = (L['x'] > .05) & (L['x'] < 3.45); z = [run.difference(np.interp(L['x'][i], c, v), L['M_' + b][i]) for b in ('dsmc', 'boltzmann')]
    for b, d in zip(('DSMC', 'boltzmannFoam'), z): run.result(flow, model, n, r, 'Mach number half way between the walls', d, unit='% of range, ' + b)
    run.line('ramp', model, n, r, ', '.join(o) + '; Mach number half way between the walls, %%: %.2f from DSMC, %.2f from boltzmannFoam' % tuple(z))


def flows(module):
    global run
    run = module; return {**{'cylinder0.1_Ma%g' % M: (lambda model, M=M: cylinder(model, M)) for M in CYLINDER}, 'sphere0.1_Ma2': sphere, 'ramp': ramp}
