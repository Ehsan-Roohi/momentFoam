"""Flows that W. Yang and others solved by discrete velocities (DVM) and with R26, for run.py: channel between two pressures, cavity with a moving lid up to Kn 1, hot beam in a cold chamber and square
cylinder of J. Comput. Phys. 410 (2020) 109397; plate with a hot and a cold side of Entropy 21 (2019) 816; cavity with temperature gradients along its walls of Appl. Sci. 9 (2019) 2733. They are in chapters 7 to 10
of W. Yang, J. Men, J. Li, Rarefied Gas Flows, Springer (2026), too. The relaxation model of each article, viscosity of argon by Sutherland's law. The square cylinder up to Mach 2.2 (squares0.02 to squares0.09) is
compared with solutions made for this validation with boltzmannFoam."""
import csv, os
import numpy as np

run = None                                                                                                                                 # the module run.py, set by flows()
S = 144.                                                                                                                                   # K, argon
gas = lambda Kn, T0, model='Shakhov': 'gas { viscosity %.12g; Sutherland %.12g; collisions %s; }\n' % (run.mu(Kn), S/T0, model)
def published(file, **k): return run.published(file, **k)
def percent(v, r): return 100*np.sqrt(np.mean((v - r)**2))/np.ptp(r)
def compare(flow, model, n, r, quantity, v, ref, against):
    d = percent(v, ref); run.result(flow, model, n, r, '%s against %s' % (quantity, against), d, unit='% of range'); return '%s %.1f' % (quantity, d)


def ratio(a, n, side):
    """edges of n cells from 0 to 1 that grow by the factor a from the walls to the other end or the middle, and the entry of blockMesh; side: which ends are walls, '-', '+', '-+' or ''"""
    if side == '-+': m = n//2; d = a**(np.arange(m)/(m - 1)); d = np.r_[d, d[::-1]]; g = '((0.5 0.5 %g) (0.5 0.5 %.12g))' % (a, 1/a)
    else: q = {'-': a, '+': 1/a, '': 1}[side]; d = q**(np.arange(n)/(n - 1)); g = '%.12g' % q
    e = np.r_[0, np.cumsum(d)]; return e/e[-1], g


def blocks(X, Y, solid, patch, empty='frontAndBack'):
    """block mesh of a rectangle with a rectangular body. X, Y: lists of (length to, number of cells, growth, side) after the first coordinate; solid: index of the block that is the body; patch(side, i, j):
    name and type of the boundary face of block (i, j) that looks to side = x0, x1, y0 or y1. Returns the mesh and the x and y edges of the cells"""
    ends = lambda A: [A[0]] + [a[0] for a in A[1:]]; xe, ye = ends(X), ends(Y); nx, ny = len(xe), len(ye); v = lambda i, j, k: i + nx*(j + ny*k); P = {}
    V = ' '.join('(%.12g %.12g %g)' % (x, y, z) for z in (0, .1) for y in ye for x in xe); B = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            if (i, j) == solid: continue
            a, b = X[i+1], Y[j+1]; B.append('hex (%s) (%d %d 1) simpleGrading (%s %s 1)' % (' '.join(str(v(p, q, k)) for k in (0, 1) for p, q in ((i, j), (i+1, j), (i+1, j+1), (i, j+1))), a[1], b[1], ratio(a[2], a[1], a[3])[1], ratio(b[2], b[1], b[3])[1]))
            P.setdefault((empty, 'empty'), []).extend('(%d %d %d %d)' % tuple(v(p, q, k) for p, q in ((i, j), (i+1, j), (i+1, j+1), (i, j+1))) for k in (0, 1))
            for side, (di, dj), (p, q) in (('x0', (-1, 0), ((i, j), (i, j+1))), ('x1', (1, 0), ((i+1, j), (i+1, j+1))), ('y0', (0, -1), ((i, j), (i+1, j))), ('y1', (0, 1), ((i, j+1), (i+1, j+1)))):
                a_, b_ = i + di, j + dj
                if 0 <= a_ < nx - 1 and 0 <= b_ < ny - 1 and (a_, b_) != solid: continue
                P.setdefault(patch(side, i, j), []).append('(%d %d %d %d)' % (v(*p, 0), v(*p, 1), v(*q, 1), v(*q, 0)))
    edges = lambda A, e: np.unique(np.concatenate([e[k] + (e[k+1] - e[k])*ratio(A[k+1][2], A[k+1][1], A[k+1][3])[0] for k in range(len(A) - 1)]).round(12))
    return 'scale 1; vertices ( %s );\nblocks ( %s );\nboundary ( %s );\n' % (V, ' '.join(B), ' '.join('%s { type %s; faces ( %s ); }' % (n, t, ' '.join(f)) for (n, t), f in P.items())), edges(X, xe), edges(Y, ye)


def surface(r, patches):
    """centres, normals into the gas, traction of the gas and velocity on the faces of these patches"""
    d = os.path.join(r['case'], 'postProcessing'); d = os.path.join(d, os.listdir(d)[0]); f = os.path.join(d, max(os.listdir(d), key=float), 'surface.csv'); o = [l for l in csv.DictReader(open(f)) if l['patch'] in patches]
    g = lambda *k: np.array([[float(l[a]) for a in k] for l in o]); return g('x', 'y'), g('nx', 'ny'), g('tx', 'ty'), g('Ux', 'Uy')
def way(x, box):
    """way along the rectangle box = (x0, y0, x1, y1) from its upper left corner, down first"""
    x0, y0, x1, y1 = box; a, h = x1 - x0, y1 - y0; e = 1e-6; X, Y = x[:, 0], x[:, 1]
    return np.where(abs(X - x0) < e, y1 - Y, np.where(abs(Y - y0) < e, h + X - x0, np.where(abs(X - x1) < e, h + a + Y - y0, 2*h + a + x1 - X)))


def pressure(model):
    """channel of 20 heights between 1.01 and 1 times the pressure p0, T0 = 273 K: velocity across it at half its length, at Kn 0.1 stress and heat flux too"""
    N, M = run.OPT.cells or 48, 60; e, g = ratio(4, N, '-+'); y = (e[1:] + e[:-1])/2 - .5
    for Kn in (.1, .3, .5, .6, 1):
        r = run.solve('pressure%g' % Kn, model, run.box(M, N, 1, 20, 1, .1, dict(inlet=('patch', 'x0'), outlet=('patch', 'x1'), walls=('wall', 'y0 y1'), frontAndBack=('empty', 'z0 z1')), (0, -.5, 0), '1 %s 1' % g),
                      gas(Kn, 273) + 'boundary { inlet { type pressureInlet; p 1.01; T 1; } outlet { type pressureOutlet; p 1; } walls { type wall; T 1; } }\n', solution='tolerance 1e-9;\n')
        if not r: continue
        o = []; flow = 'channel between two pressures Kn %g' % Kn
        for c in ('ux', 'sxy', 'qx'):
            G = run.cells(r, c, (N, M)); v = (G[:, M//2 - 1] + G[:, M//2])/2
            for ref in ('DVM', model):
                s, w = published('yang2020', flow='channel', Kn=Kn, component=c, curve=ref); k = abs(s) < y[-1] + 1e-3
                if len(s): o.append(compare(flow, model, N*M, r, c, np.interp(s[k], y, v), w[k], ref if ref == 'DVM' else 'published ' + ref) + ' (%s)' % ref)
        run.line('pressure', model, N*M, r, 'Kn %-4g at half the length, %% of range: %s' % (Kn, ', '.join(o)))


def cavity(model, Kn):
    """cavity with a lid at 10 m/s, T0 = 273 K, on the lines through its middle"""
    N = run.OPT.cells or 64; x, g = run.graded(N, 4); flow = 'cavity, lid 10 m/s, Shakhov model, Kn %g' % Kn; o = []
    r = run.solve('lid%g' % Kn, model, run.box(N, N, 1, 1, 1, .1, dict(lid=('wall', 'y1'), walls=('wall', 'x0 x1 y0'), frontAndBack=('empty', 'z0 z1')), grading=g + ' ' + g + ' 1'),
                  gas(Kn, 273) + 'meanDensity 1;\nboundary { lid { type wall; T 1; U (%.12g 0 0); } walls { type wall; T 1; } }\n' % (10/np.sqrt(208*273)))
    if not r: return
    for c in ('ux', 'uy', 'qx', 'qy'):
        G = run.cells(r, c, (N, N))
        for ref in ('DVM', model):
            s, w = published('yang2020', flow='cavity', Kn=Kn, component=c, curve=ref); k = abs(s - .5) < .5 - x[0]; s, w = s[k], w[k]
            if len(s): h = np.full_like(s, .5); o.append(compare(flow, model, N*N, r, c, run.linear((x, x), G, (s, h) if c in ('ux', 'qx') else (h, s)), w, ref if ref == 'DVM' else 'published ' + ref) + ' (%s)' % ref)
    run.line('lid%g' % Kn, model, N*N, r, 'on the lines through the middle, %% of range: %s' % ', '.join(o))


def beam_mesh(n):
    """beam, 4 x 2, one length from the left and the lower wall of a chamber, 10 x 8. Mesh and edges of the cells"""
    m = lambda k: 2*round(k*n/2); wall = lambda side, i, j: ('chamber', 'wall') if (side, i) in (('x0', 0), ('x1', 2)) or (side, j) in (('y0', 0), ('y1', 2)) else ('beam', 'wall')
    return blocks([0, (1, m(24), 3, '-+'), (5, m(40), 6, '-+'), (10, m(44), 8, '-+')], [0, (1, m(24), 3, '-+'), (3, m(28), 4, '-+'), (8, m(44), 8, '-+')], (1, 1), wall)


def beam(model, Kn):
    """hot beam at 500 K in a chamber at 300 K: T0 = 400 K, L = 1 micrometre"""
    if model in run.KINETIC and model != 'SBGK': return                                                                                    # the model of the article is that of Shakhov
    mesh, xe, ye = beam_mesh((run.OPT.cells or 32)/32)
    r = run.solve('beam%g' % Kn, model, mesh, gas(Kn, 400) + 'meanDensity 1;\nboundary { chamber { type wall; T 0.75; } beam { type wall; T 1.25; } }\n', kinetic=run.particles(200, 6000, 30000))
    if not r: return
    x, nn, t, _ = surface(r, ('beam',)); s = way(x, (1, 1, 5, 3)); k = np.argsort(s); s, nn, t = s[k], nn[k], t[k]; pn = (t*nn).sum(1); sxy = np.where(abs(nn[:, 0]) > .5, t[:, 1]*nn[:, 0], -t[:, 0]*nn[:, 1]); o = []; N = len(run.cells(r, 'ux', (len(r['f']['U']['']),)))
    side = lambda q: np.searchsorted((2, 6, 8), q)
    for c, v in (('pn', pn), ('sxy', sxy)):
        a, w = published('yang2020', flow='beam', Kn=Kn, component=c, curve='DVM')
        if len(a): k = np.min(abs(a[:, None] - np.array([0, 2, 6, 8, 12])), 1) > .05; a, w = a[k], w[k]; f = np.array([np.interp(q, s[side(s) == side(q)], v[side(s) == side(q)]) for q in a]); o.append(compare('hot beam in a chamber Kn %g' % Kn, model, N, r, c, f - f.mean()*(c == 'pn'), w - w.mean()*(c == 'pn'), 'DVM'))
    u = np.sqrt((r['f']['U'][''][:, :2]**2).sum(1)).max(); run.result('hot beam in a chamber Kn %g' % Kn, model, N, r, 'largest velocity in a cell', u, unit='sqrt(RT)'); run.line('beam%g' % Kn, model, N, r, 'on the beam, %% of the range of DVM: %s; largest velocity %.5f sqrt(RT)' % (', '.join(o) or '-', u))


def square_mesh(n, far=False):
    """upper half of the flow past a square cylinder of side 1: outer boundary 20 lengths in front, 30 behind and above as in the article, or 60 and 90. Mesh and edges of the cells"""
    m = lambda k: 2*round(k*n/2); X, a, i, Y, b, j = (60, 1.1011**65, 66, 90, 1.1011**71, 72) if far else (20, 200, 56, 30, 200, 64)
    part = lambda side, i, j: ('axis', 'symmetryPlane') if (side, j) == ('y0', 0) else ('stream', 'patch') if (side, i) in (('x0', 0), ('x1', 2)) or (side, j) == ('y1', 1) else ('cylinder', 'wall')
    return blocks([-X, (-.5, m(i), a, '+'), (.5, m(40), 5, '-+'), (Y, m(j), b, '-')], [0, (.5, m(24), 8, '+'), (Y, m(j), b, '-')], (1, 0), part)


def drag_and_wake(r, U, xe, ye):
    """drag coefficient of the square cylinder and length of the vortices behind it, in sides (0: none)"""
    C = run.cell_centres(r['case']); k = (C[:, 1] < ye[1]) & (C[:, 0] > .5); i = np.argsort(C[k, 0]); ux = r['f']['U'][''][k][i, 0]; X = C[k, 0][i]; j = np.flatnonzero((ux[:-1] < 0) & (ux[1:] >= 0))
    return 2*r['patches']['cylinder']['Fx']/(U*U/2), X[j[-1]] - ux[j[-1]]*(X[j[-1]+1] - X[j[-1]])/(ux[j[-1]+1] - ux[j[-1]]) - .5 if len(j) else 0.


def square(model):
    """square cylinder, Kn 0.1 and Reynolds number 5 with its side, BGK model, the undisturbed stream on the outer boundary as in the article"""
    U = 5*run.mu(.1); mesh, xe, ye = square_mesh((run.OPT.cells or 32)/32)
    r = run.solve('square', model, mesh, gas(.1, 273, 'BGK') + 'farField fixed;\nboundary { cylinder { type wall; T 1; } stream { type freeStream; p 1; T 1; U (%.12g 0 0); } }\n' % U, solution='preconditioner lu;\n')
    if not r: return
    x, nn, t, u = surface(r, ('cylinder',)); s = way(x, (-.5, -.5, .5, .5)); along = np.abs(nn[:, ::-1]); N = len(r['f']['U']['']); o = []; side = lambda q: np.searchsorted((1, 2, 3), q); d = os.path.join(r['case'], 'postProcessing'); d = os.path.join(d, os.listdir(d)[0])
    p = np.array([float(l['p']) for l in csv.DictReader(open(os.path.join(d, max(os.listdir(d), key=float), 'surface.csv'))) if l['patch'] == 'cylinder'])
    # on the way round the cylinder from its upper corner in front, down first: velocity of the gas and shear stress in the direction of y on the front and the back and of x on the top and the bottom,
    # normal stress less the pressure; the lower half is the mirror image of the upper one
    for c, v, sign in (('ut', (u*along).sum(1), 1), ('stn', (t*along).sum(1), -1), ('snn', (t*nn).sum(1) - p, 1)):
        a, w = published('yang2020', flow='square', Kn=.1, component=c, curve='DVM'); k = (np.min(abs(a[:, None] - np.arange(5)), 1) > .015) & ((a < 2) | (a > 3)); a, w = a[k], w[k]; f = []
        for b in a:
            low = .5 < b < 2.5; q = (1 - b if b < 1 else 5 - b) if low else b; e = np.flatnonzero(side(s) == side(q)); e = e[np.argsort(s[e])]; f.append(np.interp(q, s[e], v[e])*(-1 if c != 'snn' and low and not 1 < b < 2 else 1)*sign)
        o.append(compare('square cylinder', model, N, r, c, np.array(f), w, 'DVM'))
    cd, L = drag_and_wake(r, U, xe, ye); run.result('square cylinder', model, N, r, 'drag coefficient', cd, 4.32, 'DVM'); run.result('square cylinder', model, N, r, 'wake length', L, .3, 'sides, DVM')
    run.line('square', model, N, r, 'drag coefficient %.3f (DVM 4.32), wake %.3f (0.300); on the front, the top and the bottom, %% of the range of DVM: %s' % (cd, L, ', '.join(o)))


def square_series(model, Kn):
    """square cylinder at this Kn and several Reynolds numbers, the flow of chapter 10 of the book, outer boundary 60 to 90 lengths away: drag coefficient and length of the vortices behind it against a
    solution of the Shakhov model by discrete velocities (boltzmannFoam) on the same mesh. At Mach 2.2 R26 has a solution only with a third of the first-order dissipation or more, and is left out"""
    mesh, xe, ye = square_mesh((run.OPT.cells or 32)/32, True); K = {c: dict(zip(*published('square_kinetic', Kn=Kn, component=c))) for c in ('drag', 'wake')}
    for Re in sorted(K['drag']):
        U = Re*run.mu(Kn); Ma = U/np.sqrt(5/3); flow = 'square cylinder Kn %g Re %g Ma %.3g' % (Kn, Re, Ma)
        if model == 'R26' and Ma > 2: continue
        r = run.solve('square_Kn%g_Re%g' % (Kn, Re), model, mesh, gas(Kn, 273) + 'boundary { cylinder { type wall; T 1; } stream { type freeStream; p 1; T 1; U (%.12g 0 0); } }\n' % U, solution='preconditioner lu;\n')
        if not r: continue
        cd, L = drag_and_wake(r, U, xe, ye); D, W = K['drag'][Re], K['wake'][Re]; N = len(r['f']['U']['']); run.result(flow, model, N, r, 'drag coefficient', cd, D, 'boltzmannFoam'); run.result(flow, model, N, r, 'wake length', L, W, 'sides, boltzmannFoam')
        run.line('squares%g' % Kn, model, N, r, 'Re %-2g Ma %.3f: drag coefficient %.3f (boltzmannFoam %.3f, %+.1f %%), wake %.3f (%.3f)' % (Re, Ma, cd, D, 100*(cd/D - 1), L, W))


def gradient(model, Kn):
    """cavity whose upper and lower wall are at 263 K in the corners and at 283 K in the middle, linear between, the others at 263 K, T0 = 273 K; a quarter of it"""
    if model in run.KINETIC and (model != 'BGK' or Kn < .1): return                                                                        # the model of the article is BGK
    N = run.OPT.cells or 48; e, g = ratio(6, N, '-'); x = (e[1:] + e[:-1])/4; flow = 'cavity with temperature gradients Kn %g' % Kn; o = []
    r = run.solve('gradient%g' % Kn, model, run.box(N, N, 1, .5, .5, .1, dict(cold=('wall', 'x0'), rising=('wall', 'y0'), middleX=('symmetryPlane', 'x1'), middleY=('symmetryPlane', 'y1'), frontAndBack=('empty', 'z0 z1')), grading=g + ' ' + g + ' 1'),
                  gas(Kn, 273, 'BGK') + 'meanDensity 1;\nboundary { cold { type wall; T %.12g; } rising { type wall; T %.12g; gradT (%.12g 0 0); } }\n' % (263/273, 263/273, 40/273), kinetic=run.particles(400, 6000, 40000))
    if not r: return
    G = run.cells(r, 'T', (N, N)); wall = {'Tx': run.wall(r, 'T', 'cold')[-1], 'Ty': run.wall(r, 'T', 'rising')[-1]}
    for c, v in (('Tx', G[-1]), ('Ty', G[:, -1])):
        for ref in ('DVM', model):
            s, w = published('yang2019_thermal', flow='gradient', Kn=Kn, component=c, curve=ref); s = np.minimum(np.clip(s, 0, 1), 1 - np.clip(s, 0, 1))
            if len(s): o.append(compare(flow, model, N*N, r, c, np.interp(s, np.r_[0, x], np.r_[wall[c], v]), w, ref if ref == 'DVM' else 'published ' + ref) + ' (%s)' % ref)
    run.line('gradient%g' % Kn, model, N*N, r, 'on the lines through the middle, %% of range: %s' % ', '.join(o))


def plate_mesh(n):
    """upper half of a plate, 0.95 x 3.81 cm, in the middle of a chamber of 45 x 45 cm, in heights of the plate. Mesh and edges of the cells"""
    m = lambda k: 2*round(k*n/2); w, H = .95/3.81/2, 45/3.81/2; names = {('x1', 0): 'hot', ('x0', 2): 'cold', ('y0', 1): 'end'}
    part = lambda side, i, j: ('axis', 'symmetryPlane') if (side, j) == ('y0', 0) else ('chamber', 'wall') if (side, i) in (('x0', 0), ('x1', 2)) or (side, j) == ('y1', 1) else (names[side, i], 'wall')
    return blocks([-H, (-w, m(56), 12, '-+'), (w, m(16), 2, '-+'), (H, m(56), 12, '-+')], [0, (.5, m(24), 6, '+'), (H, m(56), 12, '-+')], (1, 0), part)


def radiometer(model, Kn):
    """plate with sides at 419 K and 384 K and ends at 400 K in a chamber at T0 = 300 K. Difference of the normal stress between the two sides"""
    mesh, xe, ye = plate_mesh((run.OPT.cells or 32)/32)
    r = run.solve('radiometer%g' % Kn, model, mesh, gas(Kn, 300) + 'meanDensity 1;\nboundary { chamber { type wall; T 1; } hot { type wall; T %.12g; } cold { type wall; T %.12g; } end { type wall; T %.12g; } }\n' % (419/300, 384/300, 400/300))
    if not r: return
    d = []
    for p in ('hot', 'cold'): x, nn, t, _ = surface(r, (p,)); i = np.argsort(x[:, 1]); d.append((x[i, 1], (t*nn).sum(1)[i]))
    a, v = published('yang2019_thermal', flow='radiometer', Kn=Kn, component='dpn', curve='DVM'); f = np.interp(abs(a), d[0][0], d[0][1] - d[1][1]); N = len(r['f']['U']['']); flow = 'plate with a hot and a cold side Kn %g' % Kn
    q = [np.sum((z[1:] + z[:-1])/2*np.diff(a)) for z in (f, v)]; run.result(flow, model, N, r, 'mean difference of the normal stress', q[0]/np.ptp(a), q[1]/np.ptp(a), 'p0, DVM')
    run.line('radiometer%g' % Kn, model, N, r, 'normal stress on the hot side less that on the cold side: mean %.5f p0 (DVM %.5f, %+.1f %%), in the middle %.5f (%.5f)' % (q[0]/np.ptp(a), q[1]/np.ptp(a), 100*(q[0]/q[1] - 1), np.interp(0, a, f), np.interp(0, a, v)))


def flows(module):
    global run; run = module
    each = lambda f, name, K: {name % k: (lambda m, k=k: f(m, k)) for k in K}
    return {'pressure': pressure, **each(cavity, 'lid%g', (.1, .3, .5, 1)), **each(beam, 'beam%g', (.1, .5, 1)), 'square': square, **each(gradient, 'gradient%g', (.01, .1, .5)), **each(radiometer, 'radiometer%g', (.1, .5, 1)), **each(square_series, 'squares%g', (.02, .04, .06, .09))}
