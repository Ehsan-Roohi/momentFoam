"""Flows of the DSMC25 short course of E. Jun (KAIST, Santa Fe 2025), "Kinetic modeling", for run.py: argon across a cylinder of 0.3048 m at Kn 0.01 and Mach 2, 10 and 25 (slides 68, 74, 97, 98, 121 and 122).
The free stream and the wall are those of A. J. Lofthouse, I. D. Boyd and M. J. Wright, Phys. Fluids 19 (2007) 027105, whose cylinder E. Jun and others took over (Comput. Fluids 168 (2018) 1): 200 K, 2.818e-5 kg/m^3,
wall 500 K. The slides give drag, largest heat flux, shear stress and heat flux along the surface and the temperature on the stagnation line at Mach 10 (reference/jun_*.csv), and pictures of the
temperature at Mach 2, 10 and 25. SI units. A flat plate at Mach 5 (slide 61) and a cavity with a moving lid at Reynolds number 1000 (slide 105)."""
import csv, os
import numpy as np

run = None                                                                                                                                 # the module run.py, set by flows()
k_B, M = 1.380649e-23, 6.63e-26; R = k_B/M                                                                                                 # argon
D, T0, RHO = 0.3048, 200., 2.818e-5; P0 = RHO*R*T0; SOUND = np.sqrt(5/3*R*T0)


def vhs(d, omega, Tr):
    """viscosity of variable hard spheres of diameter d at the temperature Tr: entries of gas"""
    mu = 15*np.sqrt(np.pi*M*k_B*Tr)/(2*np.pi*d*d*(5 - 2*omega)*(7 - 2*omega))
    return 'gasConstant %.10g; viscosity %.10g; referenceTemperature %g; viscosityExponent %g;' % (R, mu, Tr, omega)
GAS = dict(lofthouse=vhs(3.595e-10, 0.734, 1000.), sparta=vhs(4.17e-10, 0.81, 273.15))                                                      # of Lofthouse and others; of the file ar.vhs of SPARTA


def bow(m, sections, c=.5, far=1.75):
    """block mesh of the upper half of the space between the cylinder of diameter 1 around the origin and a circle of radius far around (c 0), stream along x. m: cells around the half; sections: (length on the
    line in front of the cylinder, number of cells, growth of the cells over the section); behind the cylinder all lengths are longer in proportion. scale: the diameter"""
    a = np.linspace(0, np.pi, 5); L = sum(s[0] for s in sections); assert abs(L - (far - c - .5)) < 1e-9; n = sum(s[1] for s in sections)
    i = lambda t: (-.5*np.cos(t), .5*np.sin(t)); o = lambda t: (c - far*np.cos(t), far*np.sin(t)); z = .1; q = len(a)
    pt = lambda p, h: '(%.14g %.14g %g)' % (*p, h); v = [pt(f(t), h) for h in (0, z) for f in (i, o) for t in a]; I = lambda k, ring, top: k + q*ring + 2*q*top
    g = '(%s)' % ' '.join('(%.14g %d %.14g)' % (s[0]/L, s[1], s[2]) for s in sections); B, E = [], []
    for k in range(q - 1):
        B.append('hex (%s) (%d %d 1) simpleGrading (%s 1 1)' % (' '.join(str(j) for h in (0, 1) for j in (I(k + 1, 0, h), I(k + 1, 1, h), I(k, 1, h), I(k, 0, h))), n, m//(q - 1), g))
        for h in (0, 1):
            for ring, f in ((0, i), (1, o)): E.append('arc %d %d %s' % (I(k, ring, h), I(k + 1, ring, h), pt(f((a[k] + a[k+1])/2), h*z)))
    side = lambda ring: ' '.join('(%d %d %d %d)' % (I(k, ring, 0), I(k + 1, ring, 0), I(k + 1, ring, 1), I(k, ring, 1)) for k in range(q - 1))
    ends = ' '.join('(%d %d %d %d)' % (I(k, 0, 0), I(k, 1, 0), I(k, 1, 1), I(k, 0, 1)) for k in (0, q - 1))
    flat = ' '.join('(%d %d %d %d)' % (I(k, 0, h), I(k, 1, h), I(k + 1, 1, h), I(k + 1, 0, h)) for h in (0, 1) for k in range(q - 1))
    return ('scale %.10g;\nvertices ( %s );\nblocks ( %s );\nedges ( %s );\nboundary ( cylinder { type wall; faces ( %s ); } stream { type patch; faces ( %s ); } middle { type symmetryPlane; faces ( %s ); } frontAndBack { type empty; faces ( %s ); } );\n'
            % (D, ' '.join(v), '\n'.join(B), '\n'.join(E), side(0), side(1), ends, flat))


# Mach number -> wall temperature, cells around the half, sections of the mesh, circle of the outer boundary (middle, radius). On the pictures of slide 68 the gas next to the wall is near 300 K at Mach 2;
# at Mach 10 and 25 the wall of Lofthouse
CASES = {2: (300., 160, [(.1, 40, 12.), (1.2, 110, 1.), (.7, 20, 3.)], (1., 3.5)), 10: (500., 160, [(.1, 50, 15.), (.3, 60, 1.), (.35, 30, 3.)], (.5, 1.75)), 25: (1500., 160, [(.1, 60, 30.), (.3, 60, 1.), (.35, 30, 3.)], (.5, 1.75))}


def table(name, **k):
    """columns of the rows of reference/<name>.csv with these entries"""
    d = [r for r in csv.DictReader(l for l in open(os.path.join(run.REF, name + '.csv')) if l[0] != '#') if all(r[a] == b for a, b in k.items())]
    f = lambda v: float(v) if v.replace('.', '').replace('-', '').replace('e', '').isdigit() else v
    return {c: np.array([f(r[c]) for r in d]) for c in d[0]} if d else {}


def unfold(r, m, sections):
    """fields with the first index around the cylinder from the front and the second outwards; distances of the middles of the cells from the surface in front of the cylinder, in diameters"""
    n = sum(s[1] for s in sections); o = {k: np.broadcast_to(v[''], (m*n, v[''].shape[1])).reshape(4, m//4, n, -1)[:, ::-1].reshape(m, n, -1) for k, v in r['f'].items()}; e = [0.]
    for L, k, g in sections: d = g**(np.arange(k)/(k - 1)); e += list(e[-1] + L*np.cumsum(d)/d.sum())
    return o, (np.array(e[1:]) + np.array(e[:-1]))/2


def surface(r):
    """angle from the front in degrees, shear stress, heat flux and pressure on the cylinder"""
    d = os.path.join(r['case'], 'postProcessing', 'momentFoamKinetic'); d = os.path.join(d, max(os.listdir(d), key=float), 'surface.csv'); z = [q for q in csv.DictReader(open(d)) if q['patch'] == 'cylinder']
    x, y, tx, ty, q, p = (np.array([float(a[c]) for a in z]) for c in ('x', 'y', 'tx', 'ty', 'q', 'p')); a = np.arctan2(y, -x); i = np.argsort(a); return np.degrees(a)[i], (tx*np.sin(a) + ty*np.cos(a))[i], q[i], p[i]


def crossing(x, T, level, front):
    """where T passes the level between the shock and the body: in the shock (front) or next to the wall"""
    top = int(np.argmax(T)); s = slice(top, None) if front else slice(0, top + 1); a, b = T[s], x[s]
    return np.interp(level, a[::-1] if front else a, b[::-1] if front else b) if a.min() < level < a.max() else np.nan


def coarse(model):
    """the cylinder at Mach 10 with cells of 4 mm along the radius, 2 mm wide at the cylinder, and the time step of 1e-6 s: the coarse grid of slide 98, at the wall 50 mean free paths and 5 collision times"""
    if model not in run.KINETIC: return
    m, n = 240, 57; r = run.solve('jun10coarse', model, bow(m, [(.75, n, 1.)], 0., 1.25), entries(10, CASES[10][0]), kinetic='particlesPerCell 30; timeStep 1e-6; startSteps 2000; steps %d; blocks 10;' % max(int(5000*run.OPT.effort), 100))
    if not r: return
    a, tau, q, p = surface(r); t = table('jun_loads', case='cylinder10', method={'DSMC': 'DSMC coarse', 'ESFP': 'ESFP first order coarse', 'ESFP-2': 'ESFP second order coarse'}.get(model, '')); o = []
    for k, c_, v, u in (('drag', 'drag', 2*r['patches']['cylinder']['Fx'], 'N/m'), ('heat flux in front', 'heat', front(a, q), 'kW/m^2')):
        w = t[c_][0] if t else np.nan; run.result('cylinder of the short course, Mach 10 Kn 0.01, coarse grid', model, m*n, r, k, v, w, u + ', the same method on slide 98'*bool(t)); o.append('%s %.4g' % (k, v) + (' (%.4g, %+.1f %%)' % (w, 100*(v/w - 1)) if t else ''))
    run.line('jun10coarse', model, m*n, r, ', '.join(o))


def entries(Ma, Tw):
    """momentProperties of the cylinder"""
    return 'gas { %s }\nreference { length %g; pressure %.10g; temperature %g; }\nboundary { cylinder { type wall; T %g; } stream { type freeStream; p %.10g; T %g; U (%.10g 0 0); } }\n' % (GAS['lofthouse'], D, P0, T0, Tw, P0, T0, Ma*SOUND)
front = lambda a, q: q[a < 10].mean()/np.cos(np.radians(5))**1.5/1000                                                                      # heat flux at the front, kW/m^2: it falls as cos^1.5 there


def cylinder(model, Ma):
    """cylinder at Kn 0.01, upper half. All models begin from the same coarse DSMC run, whose density sets the masses of the particles"""
    if model not in run.KINETIC: return
    Tw, m, S, (c, far) = CASES[Ma]; name, flow = 'jun%g' % Ma, 'cylinder of the short course, Mach %g Kn 0.01' % Ma; n = sum(s[1] for s in S); props = entries(Ma, Tw)
    s = run.solve(name + '_start', 'DSMC', bow(m, S, c, far), props, kinetic='particlesPerCell 6; relaxationShare 0.4; startSteps 30000; steps 4000; blocks 5;' + ' cellShare 1;'*(Ma == 2))                      # at Mach 2 a flight through the thin cells at the wall is short beside the time in which the flow settles
    if not s: return
    r = run.solve(name, model, bow(m, S, c, far), props, start=s, kinetic='particlesPerCell 30; weights mass; relaxationShare 0.3; startSteps 4000; steps %d; blocks 10;' % max(int(10000*run.OPT.effort), 100) + ' cellShare 0.6;'*(Ma == 2))
    if not r: return
    g = r['patches']['cylinder']; nan = np.nan; o = []; F, x = unfold(r, m, S); T = F['T'][:3, :, 0].mean(0); a, tau, q, p = surface(r)
    drag, peak = 2*g['Fx'], front(a, q)
    ref = table('jun_loads', case='cylinder%g' % Ma, method='DSMC fine')
    for k, v, w, u in (('drag', drag, ref['drag'][0] if ref else nan, 'N/m, DSMC of slide 98'), ('heat flux in front', peak, ref['heat'][0] if ref else nan, 'kW/m^2, DSMC of slide 98'), ('heat', 2*g['heat'], nan, 'W/m')):
        run.result(flow, model, m*n, r, k, v, w, u if w == w else u.split(',')[0]); o.append('%s %.4g' % (k, v) + (' (%.4g, %+.1f %%)' % (w, 100*(v/w - 1)) if w == w else ''))
    if Ma == 10:
        t = table('jun_surface'); k = t['angle'] > 0
        for c_, v in (('shear', tau), ('heat', q/1000)): e = 100*np.sqrt(np.mean((np.interp(t['angle'][k], a, v) - t[c_][k])**2))/t[c_].max(); run.result(flow, model, m*n, r, c_ + ' along the surface against DSMC of slide 98', e, unit='% of the largest'); o.append('%s %.1f %%' % (c_, e))
        t = table('jun_stagnation', curve='DSMC'); k = (t['x'] > -.135) & (t['x'] < -.094); y = -t['x'][k]/D
        for L in (1000, 2000, 3000, 4000, 5000): run.result(flow, model, m*n, r, 'shock, distance of %d K from the surface' % L, crossing(x, T, L, True)*D*1000, np.interp(L, t['T'][k], y)*D*1000, 'mm, DSMC of slide 122')
    for pic in sorted(set(table('jun_contours', Mach='%g' % Ma)['picture'])):                                                                 # four levels in the shock against the same model on the picture; DSMC on every one
        t = table('jun_contours', Mach='%g' % Ma, picture=pic, curve=model)
        if not t: continue
        k = t['x'] < -.2; q = np.argsort(t['T'][k])[[0, 1, 3, 6]]
        for L, y in zip(t['T'][k][q], t['x'][k][q]): run.result(flow, model, m*n, r, 'shock, distance of %.0f K from the surface, picture %s' % (L, pic), crossing(x, T, L, True), -y, 'D, the same model on the picture')
    run.line(name, model, m*n, r, ', '.join(o) + '; largest T %.0f K' % T.max())


def plane(model, N):
    """plane shock at Mach 10 in the gas of the cylinder, N particles in a cell of half a mean free path of the stream: how far ahead of 3000 K the gas has 440 K, in mm. With DSMC, ESFP and quadraticEFP the number of particles
    matters little. The warm gas of the BGK models and of cubicFP reaches the farther the more there are: a step of the BGK models keeps the energy of a cell by scaling its velocities, and a fast molecule among few others slows down
    too soon in this way (1.4 times too fast with 30 or 200 particles, right with 800)"""
    if model not in run.KINETIC: return
    Ma, a, b, n = 10, -40, 14, 108; r2, p2 = 4*Ma*Ma/(Ma*Ma + 3), (5*Ma*Ma - 1)/4; start, steps = {30: (6000, 20000), 200: (6000, 8000), 800: (5000, 3000)}[N]; omega = 0.734
    r = run.solve('jun10plane%d' % N, model, run.box(n, 1, 1, b - a, 0.5, 0.5, dict(inlet=('patch', 'x0'), outlet=('patch', 'x1'), sides=('symmetryPlane', 'y0'), top=('symmetryPlane', 'y1'), frontAndBack=('empty', 'z0 z1')), (a, 0, 0)),
                  'gas { viscosity %.12g; viscosityExponent %g; }\ninitial { shock { position (0 0 0); thickness 5; } }\nfixedMass on;\nboundary { inlet { type freeStream; p 1; T 1; U (%.12g 0 0); } outlet { type pressureOutlet; p %.12g; } }\n'
                  % (run.mu(1), omega, Ma*np.sqrt(5/3), p2), kinetic='particlesPerCell %d; startSteps %d; steps %d; blocks 10;' % (N, start, max(int(steps*run.OPT.effort), 100)))
    if not r: return
    g = {k: float(v) for k, v in (e.split() for e in GAS['lofthouse'].split(';') if e.strip())}; free = g['viscosity']*(T0/g['referenceTemperature'])**omega/P0*np.sqrt(np.pi*R*T0/2)*1000                   # mean free path of the stream, mm
    def reach(x, T): T = np.maximum.accumulate(T); return np.interp(3000, T, x) - np.interp(440, T, x)                                    # x in mm along the stream
    v = reach((a + (np.arange(n) + .5)*(b - a)/n)*free, T0*run.cells(r, 'T', n)); w = np.nan; t, u = table('jun_stagnation', curve=model), 1000.                       # slide 122, x in m
    if not t: t, u = table('jun_contours', Mach='10', picture=model, curve=model), D*1000                                                 # slide 68, x in diameters
    if t: k = t['x']*u < -60; o = np.argsort(t['x'][k]); w = reach(t['x'][k][o]*u, t['T'][k][o])
    run.result('plane shock, Mach 10, gas of the cylinder of the short course, %d particles in a cell' % N, model, n, r, 'distance from 440 K to 3000 K', v, w, 'mm' + ', in front of the cylinder on slides 68 and 122'*bool(t))
    run.line('jun10plane%d' % N, model, n, r, '440 K lies %.1f mm ahead of 3000 K' % v + (' (%.1f in front of the cylinder on the slides)' % w if t else ''))


def plate(model):
    """flat plate along a stream at Mach 5, Kn 0.01 with its length, upper half; the domain begins a tenth of the length in front of it and ends with it, as on the pictures of slide 61. Mean free path of hard spheres of
    4.17e-10 m, as in the cylinder. Drag and heat of both sides against the numbers on the slide, which names neither temperatures nor molecules: with 300 K for stream and plate and the argon of SPARTA's file ar.vhs DSMC
    has both numbers within 0.5 %; with the molecules of the cylinder it has 7 % less of both, and a warmer plate brings more drag and less heat"""
    if model not in run.KINETIC: return
    T = Tw = 300.; rho = M/(np.sqrt(2)*np.pi*4.17e-10**2)/.01; p = rho*R*T; U = 5*np.sqrt(5/3*R*T); name, flow = 'junplate', 'flat plate of the short course, Mach 5 Kn 0.01'; nx, nu, ny = 150, 20, 100
    mesh = ('scale 1; vertices ( %s );\nblocks ( hex (0 1 4 3 6 7 10 9) (%d %d 1) simpleGrading (0.25 10 1) hex (1 2 5 4 7 8 11 10) (%d %d 1) simpleGrading (4 10 1) );\nboundary ( plate { type wall; faces ((1 2 8 7)); } middle { type symmetryPlane; faces ((0 1 7 6)); }\n'
            ' stream { type patch; faces ((0 6 9 3) (3 9 10 4) (4 10 11 5) (2 5 11 8)); } frontAndBack { type empty; faces ((0 3 4 1) (1 4 5 2) (6 7 10 9) (7 8 11 10)); } );\n'
            % (' '.join('(%g %g %g)' % (x, y, z) for z in (0, .1) for y in (0, .42) for x in (-.1, 0, 1)), nu, ny, nx, ny))
    props = 'gas { %s }\nreference { length 1; pressure %.10g; temperature %g; }\nboundary { plate { type wall; T %g; } stream { type freeStream; p %.10g; T %g; U (%.10g 0 0); } }\n' % (GAS['sparta'], p, T, Tw, p, T, U)
    s = run.solve(name + '_start', 'DSMC', mesh, props, kinetic='particlesPerCell 8; startSteps 10000; steps 4000; blocks 5;')
    if not s: return
    r = run.solve(name, model, mesh, props, start=s, kinetic='particlesPerCell 30; weights mass; startSteps 3000; steps %d; blocks 10;' % max(int(10000*run.OPT.effort), 100))
    if not r: return
    g = r['patches']['plate']; t = table('jun_loads', case='plate', method=model); d = table('jun_loads', case='plate', method='DSMC'); o = []
    for k, c, v in (('drag', 'drag', 2*g['Fx']), ('heat', 'heat', 2*g['heat'])):
        w = d[c][0]; run.result(flow, model, (nx + nu)*ny, r, k, v, w, ('N/m' if k == 'drag' else 'W/m') + ', DSMC of slide 61'); o.append('%s %.4g (DSMC of the slide %.4g, %+.1f %%%s)' % (k, v, w, 100*(v/w - 1), '; the same model there %.4g' % t[c][0] if t else ''))
    run.line(name, model, (nx + nu)*ny, r, ', '.join(o))


def lid(model, perCell=400):
    """square cavity of slide 105, after J. Kim, S. Kim and E. Jun, Phys. Fluids 36 (2024) 127171: argon at Reynolds number 1000 and Kn 0.0004, here with walls of 273 K and a lid at 100 m/s, on 50 x 50 cells, each of them
    50 mean free paths wide. Velocity over that of the lid along the two centre lines: normalized L2 norm of the difference from the circles of the slide (DSMC on 2000 x 2000 cells), as in the table of the slide, whose
    number for the same method is the reference, and from the Navier-Stokes equations (reference/cavity_Re1000.csv). R13 and R26 solve the flow on the same cells, and the particles begin from the solution of R13. The slide
    names no time step, and on cells as large as these it matters: half a cell of flight at the speed sqrt(R T), 24 mu/p, for polynomials, a quarter of a cell for the gradients of the cells and for random points, which have twice the
    difference or more with the longer step. The thermal noise of few particles stirs the gas like a larger viscosity, hence 400 of them in a cell"""
    if model not in ('R13', 'R26') and model not in run.KINETIC: return
    more = '' if perCell == 400 else '%d' % perCell                                          # juncavity1600: four times as many particles, half of the scatter
    if more and 'order 2' not in run.KINETIC.get(model, ''): return
    N = 50; U = 100/np.sqrt(R*273); x = run.centres(N); flow = 'cavity of the short course, Re 1000' + ', %s particles in a cell'*bool(more) % ((more,)*bool(more)); props = 'gas { viscosity %.12g; viscosityExponent 0.81; }\nmeanDensity 1;\nboundary { lid { type wall; T 1; U (%.12g 0 0); } walls { type wall; T 1; } }\n' % (U/1000, U)
    mesh = run.box(N, N, 1, 1, 1, 0.1, dict(lid=('wall', 'y1'), walls=('wall', 'x0 x1 y0'), frontAndBack=('empty', 'z0 z1'))); r = None if run.OPT.finished and model != 'R13' else run.solve('juncavity', 'R13', mesh, props, solution='preconditioner lu;\n')
    if model != 'R13' and (r or run.OPT.finished):
        n, dt, t = (perCell, .005 if model in ('ESFP-2', 'ESFP-2-gradient') else .01, 60) if 'order 2' in run.KINETIC.get(model, '') else (50, .01, 30)                      # t: time until the means and in them, in L/sqrt(R T)
        r = run.solve('juncavity' + more, model, mesh, props, solution='preconditioner lu;\n', start=r, kinetic='particlesPerCell %d; timeStep %g; startSteps %d; steps %d; blocks 10; coefficientMean 200;' % (n, dt, round(t/dt), max(round(t/dt*run.OPT.effort), 100)))
    if not r: return
    G = {c: run.cells(r, c, (N, N))/U for c in ('ux', 'uy')}; m = slice(N//2 - 1, N//2 + 1); line = dict(ux=G['ux'][:, m].mean(1), uy=G['uy'][m].mean(0)); o = []
    ns = np.genfromtxt([l for l in open(os.path.join(run.REF, 'cavity_Re1000.csv')) if l[0] != '#'], delimiter=',', names=True); name = SLIDE105.get(model)
    for c, way, wall in (('ux', 'vertical', 1.), ('uy', 'horizontal', 0.)):
        t = table('jun_cavity', line=way, curve='DSMC 2000 x 2000 cells'); norm = lambda a, b: np.sqrt(np.sum((a - b)**2)/np.sum(b**2)); w = table('jun_cavity', line=way, curve=name, s='L2') if name else {}
        a = norm(np.interp(t['s'], np.r_[0, x, 1], np.r_[0, line[c], wall]), t['value']); b = norm(line[c], np.interp(x, ns['s'], ns[c.capitalize()]))
        run.result(flow, model, N*N, r, '%s along the %s centre line, L2 norm of the difference from the DSMC of slide 105' % (c, way), a, w['value'][0] if w else np.nan, 'of the norm' + ', the same method on the slide'*bool(w))
        run.result(flow, model, N*N, r, '%s along the %s centre line, L2 norm of the difference from Navier-Stokes' % (c, way), b, unit='of the norm'); o.append('%s %.3f' % (c, a) + (' (%.3f)' % w['value'][0] if w else '') + ', Navier-Stokes %.3f' % b)
        for q, v in (('least', line[c].min()), ('largest', line[c].max()))[:1 if c == 'ux' else 2]: run.result(flow, model, N*N, r, '%s %s on the %s centre line' % (q, c, way), v, getattr(ns[c.capitalize()], 'min' if q == 'least' else 'max')(), 'U of the lid, Navier-Stokes')
    run.line('juncavity' + more, model, N*N, r, 'L2 norms of the velocity on the centre lines (slide): ' + '; '.join(o))
SLIDE105 = {'DSMC': 'DSMC', 'ESFP-2-constant': 'FP constant', 'ESFP-2-polynomial1': 'FP polynomial 1', 'ESFP-2-polynomial2': 'FP polynomial 2', 'ESFP-2-polynomial4': 'FP polynomial 4'}


def flows(module):
    global run
    run = module; return {**{'jun%g' % Ma: (lambda model, Ma=Ma: cylinder(model, Ma)) for Ma in CASES}, 'jun10coarse': coarse, 'junplate': plate, 'juncavity': lid, 'juncavity1600': (lambda model: lid(model, 1600)), **{'jun10plane%d' % N: (lambda model, N=N: plane(model, N)) for N in (30, 200, 800)}}
