#!/usr/bin/env python3
"""Runs momentFoamR13, momentFoamR26 and momentFoamKinetic and compares them with DSMC (square cavity with a moving lid, cavity heated from below, lid-driven cube, square duct, backward step, grain),
with a discrete-velocity solution (channel) and with exact solutions of the linear equations (channel, Couette flow), and momentFoamR13 with the published R13 code fenicsR13. The flows of yang_flows.py
are compared with solutions of kinetic models by discrete velocities, those of jun_flows.py with the DSMC, Fokker-Planck and BGK results of a short course of E. Jun.

    . <OpenFOAM>/etc/bashrc
    python3 validation/run.py [flow ...] [--models R13 R26 R26g] [--cells n] [--threads 2] [--keep folder [--reuse]] [--csv file]
    python3 validation/run.py cavity0.1_Ma1 shock4 shock8 cylinder0.25 cylinder0.25_Ma5 heated duct --models DSMC BGK ESBGK SBGK linearFP ESFP cubicFP quadraticEFP quadraticEFP-G26 [--effort 1]

flows: cavity0.05 cavity0.1 cavity0.2 cavity0.4 cavity0.7 cavity1 cavity2 cavity5 cavity0.1_Ma1 cavity0.4_Ma1 cavity1_Ma1 cylinder0.25 cylinder0.4 cylinder0.5 cylinder1 cylinder0.25_Ma5 subsonic0.05 subsonic0.07 cylinderFree slow shock2 shock4 shock6 shock8 spheres8 heated cube duct step grain grain_slow grain_Ma2 yang0.01 yang0.1 channel channelForce couette heatedLinear stepLinear
       in jun_flows.py jun2 jun10 jun25 jun10plane30 jun10plane200 jun10plane800 jun10coarse junplate juncavity juncavity1600, for the models of momentFoamKinetic (juncavity: R13 and R26 too), in body_flows.py cylinder0.1_Ma0.8
       cylinder0.1_Ma1.2 cylinder0.1_Ma1.8 cylinder0.1_Ma2 cylinder0.1_Ma5 cylinder0.1_Ma10 sphere0.1_Ma2 ramp, for the same models, and in yang_flows.py pressure lid0.1 lid0.3 lid0.5 lid1 gradient0.01 gradient0.1 gradient0.5 beam0.1 beam0.5 beam1 radiometer0.1 radiometer0.5 radiometer1 square squares0.02 squares0.04 squares0.06 squares0.09  (all: about an hour and a half on two cores, 33 minutes of them for grain_Ma2 with R26)

Units of all results: length L, density rho0, temperature T0, velocity sqrt(R T0), pressure and stress p0, heat flux p0 sqrt(R T0).
Kn = lambda/L with lambda = mu sqrt(pi R T/2)/p, so that the entry `viscosity` is Kn sqrt(2/pi).
"Difference" is the root of the mean square over the reference points in per cent of the range of the reference profile or field.
The references and the decks they come from: reference/README.md, dsmc/. The figures: figure.py (README), figures.py (web page)."""
import argparse, csv, os, re, shutil, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); REF = os.path.join(HERE, 'reference'); mu = lambda Kn: Kn*np.sqrt(2/np.pi)
HEAD = 'FoamFile { version 2.0; format ascii; class dictionary; object %s; }\n'
SYSTEM = {'controlDict': 'application momentFoam; startFrom startTime; startTime 0; stopAt endTime; endTime 1000; deltaT 1; writeControl timeStep; writeInterval 1;\n'
                         'writeFormat ascii; writePrecision 14; timeFormat general; runTimeModifiable false;\n',
          'fvSchemes': 'ddtSchemes { default steadyState; } gradSchemes { default Gauss linear; } divSchemes { default none; }\n'
                       'laplacianSchemes { default Gauss linear corrected; } interpolationSchemes { default linear; } snGradSchemes { default corrected; }\n',
          'fvSolution': 'solvers {}\n'}
sys.path.insert(0, os.path.join(HERE, '..', 'results'))
from foamio import read, last


# ---- cases -------------------------------------------------------------------------------------------------------------------------------
def box(nx, ny, nz, lx, ly, lz, patches, o=0.0, grading='1 1 1'):
    """block mesh of a box with one corner at (o o o) or at o; patches: name -> (type and entries, sides), sides out of x0 x1 y0 y1 z0 z1"""
    F = dict(x0='(0 4 7 3)', x1='(2 6 5 1)', y0='(1 5 4 0)', y1='(3 7 6 2)', z0='(0 3 2 1)', z1='(4 5 6 7)')
    b = ' '.join('%s { type %s; faces ( %s ); }' % (n, t, ' '.join(F[s] for s in sides.split())) for n, (t, sides) in patches.items())
    o = o if isinstance(o, tuple) else (o, o, o); v = ' '.join('(%g %g %g)' % (o[0] + x*lx, o[1] + y*ly, o[2] + z*lz) for z in (0, 1) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1)))
    return ('scale 1; vertices ( %s );\n' % v
            + 'blocks ( hex (0 1 2 3 4 5 6 7) (%d %d %d) simpleGrading (%s) );\nboundary ( %s );\n' % (nx, ny, nz, grading, b))


def step_mesh(N):
    h, a, b, z = N//2, 3*N//2, 7*N//2, 0.1
    v = ' '.join('(%g %g %g)' % (x, y, k) for k in (0, z) for x, y in ((0, .5), (1.5, .5), (1.5, 1), (0, 1), (1.5, 0), (5, 0), (5, .5), (5, 1)))
    return f'''scale 1; vertices ( {v} );
blocks ( hex (0 1 2 3 8 9 10 11) ({a} {h} 1) simpleGrading (1 1 1) hex (4 5 6 1 12 13 14 9) ({b} {h} 1) simpleGrading (1 1 1) hex (1 6 7 2 9 14 15 10) ({b} {h} 1) simpleGrading (1 1 1) );
boundary ( inlet {{ type patch; faces ((0 8 11 3)); }} outlet {{ type patch; faces ((5 6 14 13) (6 7 15 14)); }}
 walls {{ type wall; faces ((2 3 11 10) (7 2 10 15) (0 1 9 8) (4 12 9 1) (4 5 13 12)); }}
 frontAndBack {{ type empty; faces ((0 3 2 1) (4 1 6 5) (1 2 7 6) (8 9 10 11) (12 13 14 9) (9 14 15 10)); }} );
'''


SNAPPY = """castellatedMesh true; snap true; addLayers false;
geometry { body.stl { type triSurfaceMesh; name body; } }
castellatedMeshControls { maxLocalCells 1000000; maxGlobalCells 2000000; minRefinementCells 0; maxLoadUnbalance 0.1; nCellsBetweenLevels 2; features (); resolveFeatureAngle 30;
 allowFreeStandingZoneFaces true; locationInMesh (%s); refinementSurfaces { body { level (1 1); patchInfo { type wall; } } } refinementRegions { } }
snapControls { nSmoothPatch 3; tolerance 2.0; nSolveIter 100; nRelaxIter 5; }
addLayersControls { relativeSizes true; layers { } expansionRatio 1.2; finalLayerThickness 0.6; minThickness 0.1; nGrow 0; featureAngle 60; nRelaxIter 3; nSmoothSurfaceNormals 1; nSmoothNormals 3;
 nSmoothThickness 10; maxFaceThicknessRatio 0.5; maxThicknessToMedialRatio 0.3; minMedianAxisAngle 90; nBufferCellsNoExtrude 0; nLayerIter 50; }
meshQualityControls { maxNonOrtho 65; maxBoundarySkewness 20; maxInternalSkewness 4; maxConcave 80; minVol 1e-13; minTetQuality 1e-15; minArea -1; minTwist 0.02; minDeterminant 0.001; minFaceWeight 0.05;
 minVolRatio 0.01; minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75; }
mergeTolerance 1e-6;
"""


# models of momentFoamKinetic: entries of the sub-dictionary kinetic; quadraticEFP also with the production terms of Grad's 13 and 26 moments for variable hard spheres, ESFP also with the step of second order
# and its interpolations
KINETIC = dict({m: 'model %s;' % m for m in ('DSMC', 'BGK', 'ESBGK', 'SBGK', 'linearFP', 'ESFP', 'cubicFP', 'quadraticEFP')}, **{'quadraticEFP-' + g: 'model quadraticEFP; production %s;' % g for g in ('G13', 'G26')}, **{'ESFP-2' + k: 'model ESFP; order 2;' + v for k, v in (('', ''), ('-constant', ' interpolation constant;'), ('-gradient', ' interpolation gradient;'), *(('-polynomial%d' % n, ' interpolation polynomial; degree %d;' % n) for n in (1, 2, 4)))})
def particles(perCell, start, steps):
    """numbers of particles per cell and of time steps before and during the means, the latter times --effort"""
    return 'particlesPerCell %d; startSteps %d; steps %d; blocks 10;' % (perCell, start, max(int(steps*OPT.effort), 100))


SOLVED = {}
ALLRUN = '#!/bin/sh\n# ./Allrun [threads]\ncd "${0%%/*}" || exit 1\n%smomentFoamKinetic -threads "${1:-${SLURM_CPUS_PER_TASK:-2}}" > log.momentFoamKinetic 2>&1\n'
def solve(name, model, mesh, properties, stl=None, inside=None, solution='', start=None, snappy=None, kinetic=None):
    """makes the case, the mesh, runs the program; returns the fields and the loads of the patches, None if it does not converge. stl: a body that snappyHexMesh cuts out of the
    block mesh, with cells of half the size at its surface (or as snappy says); inside: a point in the gas; solution: entries of system/momentSolution;
    start: a solution on the same mesh to begin with; kinetic: numbers of particles and steps for the models of momentFoamKinetic.
    With --write a case of momentFoamKinetic is only written, with a script Allrun; with --finished nothing is solved"""
    if model in KINETIC: properties += 'kinetic { %s %s }\n' % (KINETIC[model], kinetic or particles(100, 4000, 10000))
    exe = 'momentFoam' + ('Kinetic' if model in KINETIC else model.rstrip('g')); case = os.path.join(OPT.keep, name + '_' + model); done = r'%s converged: ([\d.eE+-]+) s, max\|r\| ([\d.eE+-]+)' % exe
    if case in SOLVED: return SOLVED[case]
    if OPT.reuse and os.path.exists(case + '/log.' + exe):
        m = re.search(done, open(case + '/log.' + exe).read())
        if m: return dict(read_case(case, exe), seconds=float(m.group(1)) + (start['seconds'] if start else 0), residual=float(m.group(2)))
    if OPT.finished: print('   %s: %s has not finished in %s' % (name, model, OPT.keep)); return None
    shutil.rmtree(case, ignore_errors=True)
    os.makedirs(case + '/system'); os.makedirs(case + '/constant')
    for f, t in SYSTEM.items(): open(case + '/system/' + f, 'w').write(HEAD % f + t)
    if not callable(mesh): open(case + '/system/blockMeshDict', 'w').write(HEAD % 'blockMeshDict' + mesh)
    open(case + '/constant/momentProperties', 'w').write(HEAD % 'momentProperties' + properties)
    if solution: open(case + '/system/momentSolution', 'w').write(HEAD % 'momentSolution' + solution)
    if stl: os.makedirs(case + '/constant/triSurface'); shutil.copy(stl, case + '/constant/triSurface/body.stl')
    if stl or snappy: open(case + '/system/snappyHexMeshDict', 'w').write(HEAD % 'snappyHexMeshDict' + ((snappy or SNAPPY) % inside if inside else snappy))
    if callable(mesh): mesh(case)
    make = ['blockMesh']*(not callable(mesh)) + ['snappyHexMesh -overwrite']*bool(stl or snappy)
    if OPT.write and model in KINETIC:
        if start: shutil.copytree(os.path.join(start['case'], last(start['case'])), case + '/0')
        open(case + '/Allrun', 'w').write(ALLRUN % ''.join('%s > log.%s 2>&1 || exit 1\n' % (c, c.split()[0]) for c in make)); os.chmod(case + '/Allrun', 0o755); return None
    for c in make + ['%s -threads %d' % (exe, OPT.threads)]:
        with open(case + '/log.' + c.split()[0], 'w') as f: subprocess.run(c.split(), cwd=case, stdout=f, stderr=subprocess.STDOUT)
        if start and not os.path.isdir(case + '/0'): shutil.copytree(os.path.join(start['case'], last(start['case'])), case + '/0')
    m = re.search(done, open(case + '/log.' + exe).read())
    if not m: print('   %s: %s did not converge, see %s' % (name, exe, case)); return None
    SOLVED[case] = dict(read_case(case, exe), seconds=float(m.group(1)) + (start['seconds'] if start else 0), residual=float(m.group(2))); return SOLVED[case]


def read_case(case, exe):
    """fields and loads of the patches of a finished case"""
    t = last(case); f = {k: read(os.path.join(case, t, k)) for k in ('rho', 'T', 'U', 'q', 'sigma') + (('rhoError', 'TError', 'UError', 'qError', 'sigmaError') if exe.endswith('Kinetic') else ())}
    d = os.path.join(case, 'postProcessing', exe); d = os.path.join(d, max(os.listdir(d), key=float), 'patches.csv')
    return dict(f=f, case=case, patches={r['patch']: {k: float(v) for k, v in r.items() if k != 'patch'} for r in csv.DictReader(open(d))})


COMP = dict(rho=('rho', 0), T=('T', 0), ux=('U', 0), uy=('U', 1), uz=('U', 2), qx=('q', 0), qy=('q', 1), qz=('q', 2), sxx=('sigma', 0), sxy=('sigma', 1), sxz=('sigma', 2), syy=('sigma', 3), syz=('sigma', 4), szz=('sigma', 5))
def cells(r, c, shape):
    f, i = COMP[c]; v = r['f'][f]['']; return np.broadcast_to(v[:, i], (int(np.prod(shape)),)).reshape(shape)
def wall(r, c, patch):
    f, i = COMP[c]; return r['f'][f][patch][:, i]


def linear(axes, G, points):
    """linear interpolation on a tensor grid (axes in the order of the indices of G), extrapolated over the last half cell"""
    out = 0.0; idx, w = [], []
    for a, p in zip(axes, points): i = np.clip(np.searchsorted(a, p) - 1, 0, len(a) - 2); idx.append(i); w.append((p - a[i])/(a[i+1] - a[i]))
    for k in range(2**len(axes)):
        b = [(k >> d) & 1 for d in range(len(axes))]; c = 1.0
        for d, s in enumerate(b): c = c*(w[d] if s else 1 - w[d])
        out = out + c*G[tuple(i + s for i, s in zip(idx, b))]
    return out
def difference(v, r): k = np.isfinite(v) & np.isfinite(r); return 100*np.sqrt(np.mean((v[k] - r[k])**2))/np.ptp(r[k])
centres = lambda N, L=1.0: (np.arange(N) + 0.5)*L/N
def graded(N, r):
    """centres of N cells on 0 to 1 that grow by the ratio r from both walls to the middle, and the entry of blockMesh"""
    d = r**(np.arange(N//2)/(N//2 - 1)); e = np.r_[0, np.cumsum(np.r_[d, d[::-1]])]; e = e/e[-1]; return (e[1:] + e[:-1])/2, '((0.5 0.5 %g) (0.5 0.5 %.12g))' % (r, 1/r)
ROWS = []
def result(flow, model, N, r, quantity, value, reference=np.nan, unit=''):
    ROWS.append(dict(flow=flow, model=model, cells=N, quantity=quantity, value='%.6g' % value, reference='' if np.isnan(reference) else '%.6g' % reference, unit=unit, seconds='%.1f' % r['seconds'], residual='%.1e' % r['residual']))
def line(flow, model, N, r, text): print('  %-11s %-4s %4d cells %6.1f s   %s' % (flow, model, N, r['seconds'], text), flush=True)


# ---- flows -------------------------------------------------------------------------------------------------------------------------------
SLAB = dict(top=('wall', 'y1'), bottom=('wall', 'y0'), left=('cyclic; neighbourPatch right', 'x0'), right=('cyclic; neighbourPatch left', 'x1'), frontAndBack=('empty', 'z0 z1'))
def channel(model):
    """body force along a plane channel. Exact linear solutions of the same equations by collocation (reference/README.md); DVM, R13 and R26 of Yang, Tang & Yang 2019, fig. 1"""
    N = OPT.cells or 128; exact = {('R26', 0.1): (0.8436, 3.3397), ('R26', 0.5): (1.0286, 1.7174), ('R26', 1.0): (1.1927, 1.5831), ('R13', 0.1): (0.9194, 3.2544), ('R13', 0.5): (1.1823, 1.7366), ('R13', 1.0): (1.4622, 1.7566)}
    for Kn in (0.1, 0.5, 1.0):
        r = solve('channel%g' % Kn, model, box(2, N, 1, 0.25, 1, 0.1, SLAB), 'gas { viscosity %.12g; }\nmeanDensity 1; acceleration (0.02 0 0);\nboundary { top { type wall; T 1; } bottom { type wall; T 1; } }\n' % mu(Kn))
        if not r: continue
        c = 100/np.sqrt(2); u = c*cells(r, 'ux', (N, 2))[:, 0]; w = c*wall(r, 'ux', 'top')[0]; mid = (9*(u[N//2-1] + u[N//2]) - u[N//2-2] - u[N//2+1])/16; e = exact[model, Kn]
        d = np.loadtxt(REF + '/channel_dvm_Kn%g.csv' % Kn, delimiter=',', comments='#'); v = np.interp(d[:, 0], np.r_[0, centres(N), 1], np.r_[w, u, w]); rms = 100*np.sqrt(np.mean((v - 100*d[:, 1])**2))/(100*d[:, 1].max())
        s, m = published('yang2019_channel', Kn=Kn, curve=model); own = 100*np.sqrt(np.mean((np.interp(s, np.r_[0, centres(N), 1], np.r_[w, u, w]) - 100*m)**2))/(100*m.max())
        line('channel', model, N, r, 'Kn %-4g velocity at the wall %.4f (exact linear %.4f), in the middle %.4f (%.4f), 1e-2 sqrt(2RT); %% of the middle velocity: %.2f from the published %s, %.1f from DVM' % (Kn, w, e[0], mid, e[1], own, model, rms))
        result('channel Kn %g' % Kn, model, N, r, 'u against the published ' + model, own, unit='% of the middle velocity')
        for q, a, b in (('u wall', w, e[0]), ('u middle', mid, e[1])): result('channel Kn %g' % Kn, model, N, r, q, a, b, '1e-2 sqrt(2RT), exact linear')
        result('channel Kn %g' % Kn, model, N, r, 'u against DVM', rms, unit='% of the middle velocity')


def couette_particles(model):
    """plates at -+0.209825 sqrt(RT), 40 cells between them: the heat fluxes across and along the plates against the DSMC of Gu & Emerson 2009, fig. 3. Their unit, W/m^2, is not known in ours: the factor is the one
    that fits the heat flux across, and the flux along the plates is compared with the same factor"""
    N = OPT.cells or 40; y = centres(N)
    for Kn in (0.1, 0.25, 0.5, 0.75, 1.0):
        r = solve('couetteDSMC%g' % Kn, model, box(2, N, 1, 2/N, 1, 0.1, SLAB), 'gas { viscosity %.12g; }\nmeanDensity 1;\nboundary { top { type wall; T 1; U (0.209825 0 0); } bottom { type wall; T 1; U (-0.209825 0 0); } }\n' % mu(Kn), kinetic=particles(2500, 4000, 100000))
        if not r: continue
        X, Y = (np.loadtxt(REF + '/couette_dsmc_Kn%g_q%s.csv' % (Kn, c), delimiter=',', comments='#') for c in 'xy'); at = lambda c, p: np.interp(p + .5, y, cells(r, c, (N, 2)).mean(1)); flow = 'couette Kn %g' % Kn
        a = at('qy', Y[:, 0]); f = (a*Y[:, 1]).sum()/(Y[:, 1]**2).sum(); sign = -1 if (at('qx', X[:, 0])*X[:, 1]).sum() < 0 else 1; b = sign*at('qx', X[:, 0]); k = (b*X[:, 1]).sum()/(X[:, 1]**2).sum(); o = []
        e = {c: np.sqrt(np.mean(r['f']['qError'][''][:, i]**2)/2) for c, i in (('qx', 0), ('qy', 1))}                                      # standard error of the mean of two cells
        for q, v, w, c in (('q_y', a, Y[:, 1], 'qy'), ('q_x', b, X[:, 1], 'qx')):
            d, n = difference(v, f*w), 100*e[c]/np.ptp(f*w); o.append('%s %.1f (%.1f)' % (q, d, n)); result(flow, model, N, r, q + ' across the gap', d, unit='% of range, DSMC, one factor for both'); result(flow, model, N, r, q + ' across the gap, standard error of the particles', n, unit='% of range')
        result(flow, model, N, r, 'q_x over that of DSMC, with the factor of q_y', k/f, 1, 'DSMC'); line('couette', model, N, r, 'Kn %-4g heat flux along the plates %.3f times that of DSMC; profiles, %%: %s; in brackets the standard error of the particles' % (Kn, k/f, ' '.join(o)))


def couette(model):
    """plates at -+0.209825 sqrt(RT). Exact linear R26; tangential heat flux against the DSMC of Gu & Emerson 2009, fig. 3"""
    if model in KINETIC: return couette_particles(model)
    N = OPT.cells or 128; exact = {0.1: (0.12346, 0.8550), 0.25: (0.10860, 0.7144), 0.5: (0.07157, 0.5714), 0.75: (0.04786, 0.4801), 1.0: (0.03389, 0.4151)}
    for Kn, e in exact.items():
        P = lambda U: 'gas { viscosity %.12g; }\nmeanDensity 1;\nboundary { top { type wall; T 1; U (%g 0 0); } bottom { type wall; T 1; U (%g 0 0); } }\n' % (mu(Kn), U, -U); M = box(2, N, 1, 0.25, 1, 0.1, SLAB)
        r = solve('couette%g' % Kn, model, M, P(1e-4)); f = solve('couetteDSMC%g' % Kn, model, M, P(0.209825))
        if not r or not f: continue
        a = abs(wall(r, 'qx', 'top')[0]/wall(r, 'sxy', 'top')[0]); u = wall(r, 'ux', 'top')[0]/1e-4
        x, y = (np.loadtxt(REF + '/couette_dsmc_Kn%g_q%s.csv' % (Kn, c), delimiter=',', comments='#') for c in 'xy'); at = lambda c, p: np.interp(p, centres(N), cells(f, c, (N, 2))[:, 0])
        ratio = abs(at('qx', x[-1, 0] + 0.5)/at('qy', y[-1, 0] + 0.5)); ref = abs(x[-1, 1]/y[-1, 1])
        line('couette', model, N, r, 'Kn %-4g |q_x/sigma_xy| at the wall %.5f%s, gas/wall velocity %.4f%s; |q_x/q_y| next to the wall %.2f (DSMC %.2f)' % (Kn, a, ' (exact linear %.5f)' % e[0] if model == 'R26' else '', u, ' (%.4f)' % e[1] if model == 'R26' else '', ratio, ref))
        nan = np.nan; result('couette Kn %g' % Kn, model, N, r, '|q_x/sigma_xy| wall', a, e[0] if model == 'R26' else nan, 'sqrt(RT), exact linear'); result('couette Kn %g' % Kn, model, N, r, 'u gas/u wall', u, e[1] if model == 'R26' else nan, 'exact linear')
        result('couette Kn %g' % Kn, model, N, r, '|q_x/q_y| next to the wall', ratio, ref, 'DSMC')


def cavity(model, Kn, Ma=None):
    """square cavity, lid at 0.40019 sqrt(RT) (argon, 300 K, 100 m/s: Mach 0.31) or at the Mach number Ma. On both center lines: DSMC of E. Roohi at Kn 0.05 and 0.2 with the slow lid, else DSMC made
    for this validation; the latter also in the whole cavity, with the force on the lid and the heat into it and into the other walls.
    R26g is R26 with the gradients alone in its last closures (closureProducts 0). With their products of moments and gradients no solution is found here beyond Kn 0.5 or with a fast lid.
    The fast lid is reached in steps, each from the solution before it"""
    if model == 'R26' and (Kn > 0.5 or Ma): return
    own = model in KINETIC; N = OPT.cells or (40 if own else 64); tag = '_Ma%g' % Ma if Ma else ''; name, flow = 'cavity%g' % Kn + tag, 'cavity Kn %g' % Kn + (' Mach %g' % Ma if Ma else ''); x = centres(N)
    names = ('ux', 'uy', 'T', 'rho', 'sxy', 'sxx', 'syy', 'qx', 'qy'); P = cavity_lines(Kn, tag); o = []
    r = None; done = own or OPT.reuse and os.path.exists(os.path.join(OPT.keep, name + '_' + model, 'log.momentFoam' + model.rstrip('g')))
    for M in (() if done else STEPS) + (Ma,) if Ma else (None,):                                                       # lu: several times faster than the incomplete factorization from Kn 0.2 on
        r = solve(name if M == Ma else 'cavity%g_Ma%g' % (Kn, M), model, box(N, N, 1, 1, 1, 0.1, dict(lid=('wall', 'y1'), walls=('wall', 'x0 x1 y0'), frontAndBack=('empty', 'z0 z1'))),
                  'gas { viscosity %.12g; }\nmeanDensity 1; %s\nboundary { lid { type wall; T 1; U (%.12g 0 0); } walls { type wall; T 1; } }\n' % (mu(Kn), 'closureProducts 0;' if model == 'R26g' else '', M*np.sqrt(5/3) if M else 0.40019264),
                  solution='preconditioner lu;\n', start=r, kinetic=particles(100, 4000, 10000) if Ma else particles(400, 4000, 40000))
        if not r: return
    for c in names if P else ():
        s, v, h = P[c]; o.append((c, difference(linear((x, x), cells(r, c, (N, N)), (np.where(h, 0.5, s), np.where(h, s, 0.5))), v))); result(flow, model, N, r, c + ', center lines', o[-1][1], unit='% of range, DSMC')
    ref = 'cavity_Kn%g' % Kn + tag; R = reference(ref) if os.path.exists(REF + '/%s.npz' % ref) else {}; g = r['patches']; l = []
    for q, v, k in (('force on the lid', g['lid']['Fx'], 'force'), ('heat into the lid', g['lid']['heat'], 'heatLid'), ('heat into the other walls', g['walls']['heat'], 'heatRest')):
        d = float(R.get(k, np.nan)); result(flow, model, N, r, q, v, d, 'p L, DSMC' if k == 'force' else 'p sqrt(RT) L, DSMC'); l.append('%s %.5f' % (q, v) + (' (DSMC %.5f, %+.1f %%)' % (d, 100*(v/d - 1)) if R else ''))
    t = '; center lines, %: ' + ' '.join('%s %.2f' % a for a in o) if o else ''
    if R: X, Y = np.meshgrid(R['x'], R['y']); t += '; fields, %: ' + fields(flow, model, N, r, (x, x), lambda c: cells(r, c, (N, N)), R, (Y, X), names)
    line(name, model, N, r, ', '.join(l) + t)


CAVITY = (0.05, 0.1, 0.2, 0.4, 0.7, 1, 2, 5); FAST = [(Kn, 1) for Kn in (0.1, 0.4, 1)]; STEPS = (0.6, 0.8)          # Knudsen numbers of the square cavity; the same with Mach numbers of the lid and the steps to them


def cavity_lines(Kn, tag=''):
    """component -> positions, values, and whether the line is the horizontal one"""
    if tag or Kn not in (0.05, 0.2):
        if not os.path.exists(REF + '/cavity_Kn%g%s.npz' % (Kn, tag)): return {}
        R = reference('cavity_Kn%g%s' % (Kn, tag)); n = len(R['x']); m = slice(n//2 - 1, n//2 + 1); s = np.concatenate([R['x'], R['y']]); h = np.arange(2*n) < n
        return {c: (s, np.concatenate([R[c][m].mean(0), R[c][:, m].mean(1)]), h) for c in ('ux', 'uy', 'T', 'rho', 'sxy', 'sxx', 'syy', 'qx', 'qy')}
    D = [d for d in csv.DictReader(l for l in open(REF + '/cavity_lines.csv') if l[0] != '#') if float(d['Kn']) == Kn]; o = {}
    for c in {d['component'] for d in D}: e = [d for d in D if d['component'] == c]; o[c] = tuple(np.array([f(d) for d in e]) for f in (lambda d: float(d['s']), lambda d: float(d['value']), lambda d: d['line'] == 'horizontal'))
    return o


def published(name, **k):
    """positions and values of one curve of a file reference/<name>.csv"""
    d = [x for x in csv.DictReader(l for l in open(REF + '/%s.csv' % name) if l[0] != '#') if all(float(x[a]) == b if a == 'Kn' else x[a] == b for a, b in k.items())]
    return np.array([float(x['s']) for x in d]), np.array([float(x['value']) for x in d])


def yang(model, Kn):
    """square cavity of Yang, Tang & Yang (2019), Kn 0.01 and 0.1: argon at 273 K, lid 10 m/s, viscosity ~ T^0.81. Their DVM (BGK model), R26 and R13 on the center lines, and at Kn 0.1 the DSMC of
    E. Roohi (Maxwell molecules). Differences in % of the range of the reference; for the heat flux also without the tenth next to each wall"""
    N = OPT.cells or 64; x, g = graded(N, 10 if Kn < 0.05 else 4); flow = 'cavity of Yang et al., Kn %g' % Kn; o = []
    r = solve('yang%g' % Kn, model, box(N, N, 1, 1, 1, 0.1, dict(lid=('wall', 'y1'), walls=('wall', 'x0 x1 y0'), frontAndBack=('empty', 'z0 z1')), grading=g + ' ' + g + ' 1'),
              'gas { viscosity %.12g; viscosityExponent 0.81; }\nmeanDensity 1;\nboundary { lid { type wall; T 1; U (%.12g 0 0); } walls { type wall; T 1; } }\n' % (mu(Kn), 10/np.sqrt(208.13*273)))
    if not r: return
    for c in ('ux', 'uy', 'qx', 'qy'):
        G = cells(r, c, (N, N))
        for ref in ('DVM', model, 'DSMC'):
            s, v = published('yang2019_cavity', Kn=Kn, component=c, curve=ref)
            if not len(s): continue
            d = linear((x, x), G, (s, np.full_like(s, 0.5)) if c in ('ux', 'qx') else (np.full_like(s, 0.5), s)) - v; name = ref if ref in ('DVM', 'DSMC') else 'published ' + ref; k = abs(s - 0.5) < 0.4
            a, b = (100*np.sqrt(np.mean(e**2))/np.ptp(v) for e in (d, d[k])); result(flow, model, N, r, '%s against %s' % (c, name), a, unit='% of range'); result(flow, model, N, r, '%s against %s, 0.1 < s < 0.9' % (c, name), b, unit='% of range'); o.append('%s %s %.2f (%.2f)' % (c, name, a, b))
    line('yang%g' % Kn, model, N, r, 'center lines, % of range, in brackets without the tenth next to each wall: ' + ', '.join(o))


def ring(n, m, R, grading):
    """block mesh around a cylinder of diameter 1: four blocks of n x m cells out to the radius R, cells that grow by the ratio grading from the wall on"""
    P = [(r*np.cos(a), r*np.sin(a)) for r in (.5, R) for a in np.arange(4)*np.pi/2]; A = [(r*np.cos(a), r*np.sin(a)) for r in (.5, R) for a in np.arange(4)*np.pi/2 + np.pi/4]; q = range(4); w = lambda i: (i + 1) % 4
    v = ' '.join('(%.12g %.12g %g)' % (*p, z) for z in (0, .1) for p in P); b = ' '.join('hex (%d %d %d %d %d %d %d %d) (%d %d 1) simpleGrading (%g 1 1)' % (*(k + 8*l for l in (0, 1) for k in (i, i + 4, w(i) + 4, w(i))), n, m, grading) for i in q)
    e = ' '.join('arc %d %d (%.12g %.12g %g)' % (i + 4*j + 8*l, w(i) + 4*j + 8*l, *A[i + 4*j], .1*l) for l in (0, 1) for j in (0, 1) for i in q)
    side = lambda j: ' '.join('(%d %d %d %d)' % ((i + 4*j, i + 4*j + 8, w(i) + 4*j + 8, w(i) + 4*j)) for i in q); c = ' '.join('(%d %d %d %d)' % tuple(k + 8*l for k in (i, i + 4, w(i) + 4, w(i))) for l in (0, 1) for i in q)
    return 'scale 1; vertices ( %s );\nblocks ( %s );\nedges ( %s );\nboundary ( cylinder { type wall; faces ( %s ); } stream { type patch; faces ( %s ); } frontAndBack { type empty; faces ( %s ); } );\n' % (v, b, e, side(0), side(1), c)


FIELDS = dict(p=('Scalar', '1 -1 -2 0 0 0 0'), T=('Scalar', '0 0 0 1 0 0 0'), rho=('Scalar', '1 -3 0 0 0 0 0'), Delta=('Scalar', '1 1 -4 0 0 0 0'), U=('Vector', '0 1 -1 0 0 0 0'), q=('Vector', '1 0 -3 0 0 0 0'),
              sigma=('SymmTensor', '1 -1 -2 0 0 0 0'), R=('SymmTensor', '1 1 -4 0 0 0 0'), mx=('SymmTensor', '1 0 -3 0 0 0 0'), my=('SymmTensor', '1 0 -3 0 0 0 0'), mz=('SymmTensor', '1 0 -3 0 0 0 0'))
def on_ring(case, old, new, Ma, folder):
    """the fields of a solution on the mesh ring(*old) as start fields for ring(*new), written into the folder: cubic splines around and along the radius, for ln p and ln T; beyond the old boundary they go over to the stream"""
    from scipy.interpolate import CubicSpline
    def nodes(n, m, R, G): g = G**(1/(n - 1)); e = .5 + (R - .5)*(g**np.arange(n + 1) - 1)/(g**n - 1); return (np.arange(4*m) + .5)*np.pi/(2*m), np.r_[e[0], (e[1:] + e[:-1])/2, e[-1]]
    (a, r), (b, x) = nodes(*old), nodes(*new); t = last(case); o = {}; far = x > r[-1]*(1 + 1e-9); os.makedirs(folder)
    for k in FIELDS:
        if k == 'rho': continue
        v = read('%s/%s/%s' % (case, t, k)); w, c, s = (np.broadcast_to(v[j], (4*old[1]*(old[0] if j == '' else 1), v[j].shape[1])) for j in ('cylinder', '', 'stream')); y = np.concatenate([w[:, None], c.reshape(4*old[1], old[0], -1), s[:, None]], 1)
        y = np.log(y) if k in ('p', 'T') else y; y = CubicSpline(np.r_[a, a[0] + 2*np.pi], np.concatenate([y, y[:1]]), bc_type='periodic')(b); y = CubicSpline(r, y, axis=1)(np.minimum(x, r[-1]))
        y[:, far] = np.exp(-(x[far] - r[-1])/2)[:, None]*y[:, far] + (1 - np.exp(-(x[far] - r[-1])/2))[:, None]*(np.array([Ma*np.sqrt(5/3), 0, 0]) if k == 'U' else 0.); o[k] = np.exp(y) if k in ('p', 'T') else y
    o['rho'] = o['p']/o['T']
    for k, y in o.items():
        kind = FIELDS[k][0]; w = lambda a: 'nonuniform List<%s>\n%d\n(\n%s\n)\n;\n' % (kind[0].lower() + kind[1:], len(a), '\n'.join('%.14g' % z[0] if len(z) == 1 else '(' + ' '.join('%.14g' % q for q in z) + ')' for z in a))
        open('%s/%s' % (folder, k), 'w').write('FoamFile { version 2.0; format ascii; class vol%sField; object %s; }\ndimensions [%s];\ninternalField %sboundaryField\n{\n' % (kind, k, FIELDS[k][1], w(y[:, 1:-1].reshape(-1, y.shape[2])))
                                               + ''.join('    %s\n    {\n        type            calculated;\n        value           %s    }\n' % (p, w(z)) for p, z in (('cylinder', y[:, 0]), ('stream', y[:, -1]))) + '    frontAndBack\n    {\n        type            empty;\n    }\n}\n')


CYLINDER = [(0.25, 2), (0.4, 2), (0.5, 2), (1, 2), (0.25, 5)]                                                                    # Knudsen number and Mach number of the stream
def cylinder(model, Kn, Ma):
    """cylinder across a fast stream, diffuse wall at the temperature of the stream, Kn with the diameter; outer boundary at five diameters, at Kn 1, where R13 does not converge with that, and at Mach 5 at ten.
    First cell 0.9 to 1.1 % of the diameter, at Kn 0.4 with R26 half of that. Drag and heat against the DSMC made for this validation.
    R26 at Mach 2 is reached at Kn 0.4 in steps from Kn 0.25, on 96 cells along the radius and with the boundary at ten diameters: with 48 the solution ends at Kn 0.355, and what is found beyond belongs to a branch that finer meshes
    do not have. At Kn 0.45 no solution without first-order dissipation was found; at Kn 0.5 and 1 15 % of it is kept, with the boundary at ten diameters. At Mach 5 and Kn 0.25 there was none with 15 or 30 %"""
    if model == 'R26' and Ma > 2: return
    n = OPT.cells or 48; r = None; rest = model == 'R26' and Kn > 0.4; far = (10, 80); way = [((n, n//3, *(far if (Kn == 1 or Ma > 2 or rest) and model not in KINETIC else (5, 40))), Kn)]
    if model == 'R26' and Kn == 0.4 and not OPT.cells:
        way = [((48, 16, 5, 40), .25)] + [((48, 16, *far), k) for k in (.25, .3, .33, .35)] + [((i, max(16, round(i/3)), *far), .35) for i in (51, 54, 57, 60, 66, 72, 78, 84, 96)] + [((96, 32, *far), k) for k in (.36, .37, .38, .4)]; n = 96
    for i, (M, k) in enumerate(way):
        name = 'cylinder%g%s' % (k, '' if Ma == 2 else '_Ma%g' % Ma) + ('' if i in (0, len(way) - 1) else '_%d_%g' % (M[0], M[2])); s = r
        if r and M != way[i-1][0]: s = dict(case=tempfile.mkdtemp(), seconds=r['seconds']); on_ring(r['case'], way[i-1][0], M, Ma, s['case'] + '/1')
        r = solve(name, model, ring(*M), 'gas { viscosity %.12g; }\nboundary { cylinder { type wall; T 1; } stream { type freeStream; p 1; T 1; U (%.12g 0 0); } }\n' % (mu(k), Ma*np.sqrt(5/3)),
                  solution='tolerance 1e-7; preconditioner lu;%s\n' % (' dissipationStages (8 4 1 0.3 0.15);' if rest else ' startMach 100; dissipationStages (0);' if r else ''), start=s, kinetic=particles(100, 5000, 5000))
        if not r: return
    g = r['patches']['cylinder']; k = np.pi/g['area']; flow = 'cylinder Mach %g Kn %g' % (Ma, Kn); D = [d for d in csv.DictReader(l for l in open(REF + '/cylinder.csv') if l[0] != '#') if (float(d['Kn']), float(d['Mach'])) == (Kn, Ma)][0]; o = []
    for q, v, e in (('drag', g['Fx']*k, 'p D, DSMC'), ('heat', g['heat']*k, 'p sqrt(RT) D, DSMC')): d = float(D[q]); result(flow, model, 4*n*(n//3), r, q, v, d, e + (', with 15 % of the first-order dissipation' if rest else '')); o.append('%s %.4f (DSMC %.4f, %+.1f %%)' % (q, v, d, 100*(v/d - 1)))
    line('cylinder%g' % Kn + ('' if Ma == 2 else '_Ma%g' % Ma), model, 4*n*(n//3), r, ', '.join(o))


def half_ring(n, m, R, ratio):
    """block mesh around the upper half of a cylinder of diameter 1, plane of symmetry at y = 0: two blocks of m x n/2 cells, from the rear to the top and on to the front, out to the radius R"""
    s = np.sqrt(.5); P = [(r, 0) for r in (.5, R)] + [(0, r) for r in (.5, R)] + [(-r, 0) for r in (.5, R)]; f = lambda j: ' '.join('(%d %d %d %d)' % (a + j, a + 6 + j, a + 8 + j, a + 2 + j) for a in (0, 2))
    v = ' '.join('(%.12g %.12g %g)' % (*p, z) for z in (0, .1) for p in P); b = ' '.join('hex (%d %d %d %d %d %d %d %d) (%d %d 1) simpleGrading (%.12g 1 1)' % (a, a+1, a+3, a+2, a+6, a+7, a+9, a+8, m, n//2, ratio) for a in (0, 2))
    e = ' '.join('arc %d %d (%.12g %.12g %g)' % (a + j + 6*l, a + 2 + j + 6*l, q*r*s, r*s, .1*l) for l in (0, 1) for a, q in ((0, 1), (2, -1)) for j, r in ((0, .5), (1, R))); c = ' '.join('(%d %d %d %d)' % tuple(k + 6*l for k in (a, a+1, a+3, a+2)) for l in (0, 1) for a in (0, 2))
    return 'scale 1; vertices ( %s );\nblocks ( %s );\nedges ( %s );\nboundary ( cylinder { type wall; faces ( %s ); } stream { type patch; faces ( %s ); } axis { type symmetryPlane; faces ( (0 1 7 6) (4 10 11 5) ); } frontAndBack { type empty; faces ( %s ); } );\n' % (v, b, e, f(0), f(1), c)


NUMBER = re.compile(r'-?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?')
def on_the_line(a, b, s):
    """start fields a + s (b - a) from two solutions on the same mesh, number by number; a if the files do not match"""
    to = os.path.join(OPT.keep, 'start'); shutil.rmtree(to, ignore_errors=True); os.makedirs(to + '/1'); A, B = (os.path.join(r['case'], last(r['case'])) for r in (a, b))
    for f in os.listdir(A):
        x, y = open(os.path.join(A, f)).read(), open(os.path.join(B, f)).read(); u, v = NUMBER.findall(x), NUMBER.findall(y)
        if len(u) != len(v): return dict(a, seconds=0)
        it = iter([p if p == q else '%.13g' % (float(p) + s*(float(q) - float(p))) for p, q in zip(u, v)]); open(to + '/1/' + f, 'w').write(NUMBER.sub(lambda _: next(it), x))
    return dict(case=to, seconds=0)


SUBSONIC = {0.05: (20, 22, 24, 23, 26, 27, 28, 28.5, 18, 16, 14, 12, 10), 0.07: (14, 16, 17, 18, 19, 19.5, 12, 10)}                     # Kn: Reynolds numbers, in the order of the runs
SLOW = 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1
def rings(n, R=240.):
    """growth and edges of the layers of cells around the cylinder, n cells over half of it: 7 % and 0.012 diameters at the wall for n = 64, finer with n"""
    g, d = 1.07**(64/n), 0.012*64/n; m = int(np.ceil(np.log(1 + (g - 1)*(R - .5)/d)/np.log(g))); e = np.r_[0, np.cumsum(g**np.arange(m))]; return g, .5 + (R - .5)*e/e[-1]
def wake(r, n):
    """length of the wake in diameters and angle of separation in degrees from the rear: where the velocity on the axis and along the wall changes its sign"""
    e = rings(n)[1]; m = len(e) - 1; th = (np.arange(n) + .5)*np.pi/n; zero = lambda x, y: next((x[k] - y[k]*(x[k+1] - x[k])/(y[k+1] - y[k]) for k in np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))), 0)
    u = cells(r, 'ux', (n, m)); u = (9*u[0] - u[1])/8; w = np.sin(th)*wall(r, 'ux', 'cylinder') - np.cos(th)*wall(r, 'uy', 'cylinder'); return max(zero((e[1:] + e[:-1])/2, u) - .5, 0), np.degrees(zero(th, w))
def subsonic(model, Kn):
    """cylinder in a subsonic stream, wall at its temperature: wake length and angle of separation against DSMC, R13 and R26 of Gu, Barber, John & Emerson 2019, fig. 9.
    Half of the flow, 80 cells over the half circle, outer boundary at 240 diameters from the axis: near Mach 0.9 the wake feels it at 60. Viscosity ~ T^0.83, close to Sutherland's law for argon at 300 K"""
    n = OPT.cells or 80; g, e = rings(n); m = len(e) - 1; S = {}; D = {(l['method'], float(l['Re'])): l for l in csv.DictReader(l for l in open(REF + '/gu2019_cylinder.csv') if l[0] != '#') if float(l['Kn']) == Kn}
    for Re in SUBSONIC[Kn]:
        U = Re*mu(Kn); name = lambda K, Re: 'subsonic_Kn%g_Re%g' % (K, Re); a, b = (sorted(S, key=lambda x: abs(x - Re)) + [None, None])[:2]; other = os.path.join(OPT.keep, name(Kn, Re) + '_R13')
        start = on_the_line(S[a], S[b], (Re - a)/(b - a)) if b else dict(case=other, seconds=0) if model == 'R26' and other in SOLVED else dict(S[a], seconds=0) if a else None
        if not start and Kn != 0.05: start = SOLVED.get(os.path.join(OPT.keep, name(0.05, Re) + '_' + model))
        r = solve(name(Kn, Re), model, half_ring(n, m, e[-1], g**(m - 1)), 'gas { viscosity %.12g; viscosityExponent 0.83; }\nboundary { cylinder { type wall; T 1; } stream { type freeStream; p 1; T 1; U (%.12g 0 0); } }\n' % (mu(Kn), U), start=start, solution='preconditioner lu;')
        if not r: continue
        S[Re] = r; q = r['patches']['cylinder']; v = zip(('wake length', 'separation angle', 'drag coefficient'), (*wake(r, n), 2*q['Fx']*np.pi/2/q['area']/(U*U/2)), ('wakeLength', 'separationAngle', None), ('D, DSMC', 'degrees, DSMC', '')); o = []
        for k, x, c, unit in v:
            ref = {M: float(D[M, Re][c]) for M in ('DSMC', model) if c and (M, Re) in D}; result('subsonic cylinder Kn %g Re %g' % (Kn, Re), model, n*m, r, k, x, ref.get('DSMC', np.nan), unit)
            o.append('%s %.3f' % (k, x) + ''.join(' (DSMC %.3f)' % y if M == 'DSMC' else ' (their %s %.3f)' % (M, y) for M, y in ref.items()))
        line('subsonic', model, n*m, r, 'Kn %g Re %g Mach %.2f: %s' % (Kn, Re, U/np.sqrt(5/3), ', '.join(o)))


def slow(model):
    """the same cylinder at Reynolds number 0.5: drag against DSMC, R13 and R26 of the same paper, fig. 4b. Outer boundary at 400 diameters: at 30 it makes the drag 9 % higher"""
    n = OPT.cells or 48; g, e = rings(n, 400.); m = len(e) - 1; D = {(l['method'], float(l['Kn'])): float(l['CD']) for l in csv.DictReader(l for l in open(REF + '/gu2019_cylinder.csv') if l[0] != '#') if l['CD']}
    for Kn in SLOW:
        U = 0.5*mu(Kn); r = solve('slow_Kn%g' % Kn, model, half_ring(n, m, e[-1], g**(m - 1)), 'gas { viscosity %.12g; viscosityExponent 0.83; }\nboundary { cylinder { type wall; T 1; } stream { type freeStream; p 1; T 1; U (%.12g 0 0); } }\n' % (mu(Kn), U), solution='preconditioner lu;')
        if not r: continue
        q = r['patches']['cylinder']; c = 2*q['Fx']*np.pi/2/q['area']/(U*U/2); ref = {M: D[M, Kn] for M in ('DSMC', model) if (M, Kn) in D}; result('cylinder Re 0.5 Kn %g' % Kn, model, n*m, r, 'drag coefficient', c, ref.get('DSMC', np.nan), 'DSMC')
        line('slow', model, n*m, r, 'Kn %g Re 0.5: drag coefficient %.2f%s' % (Kn, c, ''.join(' (%s %.2f)' % ('DSMC' if M == 'DSMC' else 'their ' + M, y) for M, y in ref.items())))


def noise(r, c, ref):
    """standard error of the means over the particles, root of the mean square over the cells, in the units of difference()"""
    f, i = COMP[c]; return 100*np.sqrt(np.mean(r['f'][f + 'Error'][''][:, i]**2))/np.ptp(ref[np.isfinite(ref)])
def fields(flow, model, N, r, axes, G, R, points, names):
    o = []
    for c in names:
        o.append('%s %.2f' % (c, difference(linear(axes, G(c), points), R[c]))); result(flow, model, N, r, c, float(o[-1].split()[1]), unit='% of range, DSMC')
        if model in KINETIC: e = noise(r, c, R[c]); o[-1] += ' (%.2f)' % e; result(flow, model, N, r, c + ', standard error of the particles', e, unit='% of range, DSMC')
    return ' '.join(o) + ('; in brackets the standard error of the particles' if model in KINETIC else '')
def reference(name): z = np.load(REF + '/%s.npz' % name); return {k: z[k].astype(float) for k in z.files}


def channel_particles(model):
    """body force 0.1 RT/L along a plane channel, only for BGK and SBGK: flow rate and heat along the channel per unit of the force against the linearised kinetic equation of the same model
    (results/kinetic; BGK: Cercignani and Pagani 1966, reduced flow rate 1.5389 at delta = 1, that is at the viscosity 0.70711)"""
    if model not in ('BGK', 'SBGK'): return
    N = OPT.cells or 40; S = np.genfromtxt(os.path.join(HERE, '..', 'results', 'kinetic', 'channel_shakhov.csv'), delimiter=',', names=True)
    for v, G, Q in ((np.sqrt(.5), 1.5389*np.sqrt(.5), np.nan),) if model == 'BGK' else [(k, *(float(np.interp(k, S['Kn'], S[c])) for c in ('flow_rate', 'heat_flow'))) for k in (0.1, 0.4)]:
        r = solve('channelForce%g' % v, model, box(2, N, 1, 2/N, 1, 0.1, SLAB), 'gas { viscosity %.12g; }\nmeanDensity 1; acceleration (0.1 0 0);\nboundary { top { type wall; T 1; } bottom { type wall; T 1; } }\n' % v, kinetic=particles(400, 4000, 40000))
        if not r: continue
        g, h = 10*(cells(r, 'rho', (N, 2))*cells(r, 'ux', (N, 2))).mean(), 10*cells(r, 'qx', (N, 2)).mean(); flow = 'channel, viscosity %.4g' % v
        result(flow, model, N, r, 'flow rate', g, G, 'per unit of the force, kinetic equation'); result(flow, model, N, r, 'heat along the channel', h, Q, 'per unit of the force, kinetic equation')
        line('channel', model, N, r, 'viscosity %.4g: flow rate per unit of the force %.4f (kinetic equation %.4f, %+.1f %%)' % (v, g, G, 100*(g/G - 1)) + (', heat %.4f (%.4f, %+.1f %%)' % (h, Q, 100*(h/Q - 1)) if np.isfinite(Q) else ''))


def shock_spheres(model, M=8):
    """normal shock at Mach 8 in hard spheres (viscosity in proportion to the root of the temperature), where the production terms G13 and G26 are not those of Maxwell molecules. Reference: the model DSMC
    of the same program on the same mesh, so that only the collisions differ"""
    if model not in KINETIC: return
    n = 320; r2, p2 = 4*M*M/(M*M + 3), (5*M*M - 1)/4; T2 = p2/r2; q2 = p2*np.sqrt(T2); x = -25 + (np.arange(n) + .5)*40/n; smooth = lambda y: np.convolve(np.pad(y, 2, 'edge'), np.ones(5)/5, 'valid'); o = []
    get = lambda m: solve('shockSpheres%g' % M, m, box(n, 1, 1, 40, 0.125, 0.125, dict(inlet=('patch', 'x0'), outlet=('patch', 'x1'), sides=('symmetryPlane', 'y0'), top=('symmetryPlane', 'y1'), frontAndBack=('empty', 'z0 z1')), (-25, 0, 0)),
              'gas { viscosity %.12g; viscosityExponent 0.5; }\ninitial { shock { position (0 0 0); thickness 4; } }\nfixedMass on;\nboundary { inlet { type freeStream; p 1; T 1; U (%.12g 0 0); } outlet { type pressureOutlet; p %.12g; } }\n' % (mu(1), M*np.sqrt(5/3), p2), kinetic=particles(300, 5000, 10000))
    r, d = get(model), get('DSMC')
    if not r or not d: return
    def shape(r):
        P = {c: cells(r, c, n) for c in ('rho', 'ux', 'T', 'sxx', 'qx')}; y = (smooth(P['rho']) - 1)/(r2 - 1); i = int(np.argmax(y > .5)); P['x'] = x - np.interp(.5, y[i-1:i+1], x[i-1:i+1]); return P
    P, R = shape(r), shape(d); k = (R['x'] > -20) & (R['x'] < 8)
    for q, f, e in (('thickness', lambda p: (r2 - 1)/np.gradient(smooth(p['rho']), p['x']).max(), 'lambda of the stream'), ('largest stress', lambda p: smooth(p['sxx']).max()/p2, 'p2'), ('largest heat flux', lambda p: -smooth(p['qx']).min()/q2, 'p2 sqrt(R T2)')):
        result('normal shock Mach %g, hard spheres' % M, model, n, r, q, f(P), f(R), e + ', DSMC of momentFoamKinetic'); o.append('%s %.4f (DSMC %.4f, %+.1f %%)' % (q, f(P), f(R), 100*(f(P)/f(R) - 1)))
    f = []
    for c in ('rho', 'ux', 'T', 'sxx', 'qx'): f.append('%s %.2f (%.2f)' % (c, difference(np.interp(R['x'][k], P['x'], P[c]), R[c][k]), noise(r, c, R[c]))); result('normal shock Mach %g, hard spheres' % M, model, n, r, c, float(f[-1].split()[1]), unit='% of range, DSMC of momentFoamKinetic')
    line('spheres%g' % M, model, n, r, ', '.join(o) + '; profiles, %: ' + ' '.join(f) + '; in brackets the standard error of the particles')


def free_cylinder(model):
    """the cylinder at Mach 2 without collisions, only DSMC (with a viscosity of 1e6 every model is the same): drag and heat against the closed formulas of free-molecular flow, integrated around the polygon of the mesh"""
    if model != 'DSMC': return
    from math import erf
    n, U = OPT.cells or 48, 2*np.sqrt(5/3); r = solve('cylinderFree', model, ring(n, n//3, 5, 40), 'gas { viscosity 1e6; }\nboundary { cylinder { type wall; T 1; } stream { type freeStream; p 1; T 1; U (%.12g 0 0); } }\n' % U, kinetic=particles(100, 3000, 6000))
    if not r: return
    g = r['patches']['cylinder']; a = (np.arange(4*n) + .5)*2*np.pi/(4*n); A = g['area']/(4*n); s = -U*np.cos(a)/np.sqrt(2); E = np.array([erf(z) for z in s])      # normal (cos a, sin a) out of the cylinder; s: speed towards the wall
    J = (np.exp(-s*s) + np.sqrt(np.pi)*s*(1 + E))/np.sqrt(2*np.pi); P = s*np.exp(-s*s)/np.sqrt(np.pi) + (s*s + .5)*(1 + E) + J*np.sqrt(np.pi/2); drag = A*(-P*np.cos(a) + J*U*np.sin(a)**2).sum()
    heat = A*(J*(U*U/2 + 2.5) - np.exp(-s*s)/(2*np.sqrt(2*np.pi)) - 2*J).sum(); o = []
    for q, v, d in (('drag', g['Fx'], drag), ('heat', g['heat'], heat)): result('cylinder Mach 2 without collisions', model, 4*n*(n//3), r, q, v, d, 'exact'); o.append('%s %.4f (exact %.4f, %+.2f %%)' % (q, v, d, 100*(v/d - 1)))
    line('free', model, 4*n*(n//3), r, ', '.join(o))


def shock(model, M):
    """normal shock at Mach M in Maxwell molecules, domain of the DSMC, four cells per mean free path of the stream, only for the models of momentFoamKinetic (R13 and R26: README): thickness from the largest slope of the
    density (means over five cells), largest stress and heat flux, profiles against the DSMC of results/dsmc. The profiles are laid upon each other at half of the density jump"""
    if model not in KINETIC: return
    a, b = (-20, 15) if M == 2 else (-40, 25); n = 4*(b - a); r2, p2 = 4*M*M/(M*M + 3), (5*M*M - 1)/4; x = a + (np.arange(n) + .5)*(b - a)/n
    r = solve('shock%g' % M, model, box(n, 1, 1, b - a, 0.25, 0.25, dict(inlet=('patch', 'x0'), outlet=('patch', 'x1'), sides=('symmetryPlane', 'y0'), top=('symmetryPlane', 'y1'), frontAndBack=('empty', 'z0 z1')), (a, 0, 0)),
              'gas { viscosity %.12g; }\ninitial { shock { position (0 0 0); thickness %g; } }\nfixedMass on;\nboundary { inlet { type freeStream; p 1; T 1; U (%.12g 0 0); } outlet { type pressureOutlet; p %.12g; } }\n' % (mu(1), 5 + M/2, M*np.sqrt(5/3), p2),
              kinetic=particles(300, 5000, 10000))
    if not r: return
    D = np.genfromtxt(os.path.join(HERE, '..', 'results', 'dsmc', 'shock_M%g.csv' % M), delimiter=',', names=True); T2 = p2/r2; smooth = lambda y: np.convolve(np.pad(y, 2, 'edge'), np.ones(5)/5, 'valid'); q2 = p2*np.sqrt(T2)
    def at(x, y): y = (smooth(y) - 1)/(r2 - 1); i = int(np.argmax(y > .5)); return x - np.interp(.5, y[i-1:i+1], x[i-1:i+1])
    P = dict(rho=cells(r, 'rho', n), ux=cells(r, 'ux', n), T=cells(r, 'T', n), sxx=cells(r, 'sxx', n), qx=cells(r, 'qx', n)); R = dict(zip(P, (D[k] for k in ('rho', 'u', 'T', 'sigma_xx', 'q_x')))); x, X = at(x, P['rho']), at(D['xlambda'], R['rho'])
    three = lambda x, p: ((r2 - 1)/np.gradient(smooth(p['rho']), x).max(), smooth(p['sxx']).max()/p2, -smooth(p['qx']).min()/q2); o = []; k = (X > -4*M - 5) & (X < 12)
    for q, v, d, e in zip(('thickness', 'largest stress', 'largest heat flux'), three(x, P), three(X, R), ('lambda of the stream', 'p2', 'p2 sqrt(R T2)')): result('normal shock Mach %g' % M, model, n, r, q, v, d, e + ', DSMC'); o.append('%s %.4f (DSMC %.4f, %+.1f %%)' % (q, v, d, 100*(v/d - 1)))
    f = []
    for c in P: f.append('%s %.2f (%.2f)' % (c, difference(np.interp(X[k], x, P[c]), R[c][k]), noise(r, c, R[c]))); result('normal shock Mach %g' % M, model, n, r, c, float(f[-1].split()[1]), unit='% of range, DSMC')
    line('shock%g' % M, model, n, r, ', '.join(o) + '; profiles, %: ' + ' '.join(f) + '; in brackets the standard error of the particles')
    if M != 8 or model not in ('BGK', 'SBGK'): return
    Z = reference('shock_kinetic'); t = last(r['case']); more = lambda c: read(os.path.join(r['case'], t, c))[''][:, 0]; P = dict(rho=P['rho'], u=P['ux'], T=P['T'], sigma=P['sxx'], q=P['qx'], m=more('mx'), R=more('R'), Delta=more('Delta'))
    X = Z['x'] - Z['x'][0]; X = X - np.interp(.5*(1 + r2), Z[model + '_rho'], X); R = {c: np.interp(x, X, Z[model + '_' + c]) for c in P}; k = (x > -37) & (x < 12); o = []
    for q, c, s in (('thickness', 'rho', 0), ('largest stress', 'sigma', 1), ('largest heat flux', 'q', -1)):
        v, d = ((r2 - 1)/np.gradient(smooth(y[c]), x).max() if not s else (s*smooth(y[c])).max() for y in (P, R)); result('normal shock Mach 8, the same model', model, n, r, q, v, d, 'discrete velocities'); o.append('%s %+.1f %%' % (q, 100*(v/d - 1)))
    f = []
    for c in P: f.append('%s %.2f' % (c, difference(P[c][k], R[c][k]))); result('normal shock Mach 8, the same model', model, n, r, c, float(f[-1].split()[1]), unit='% of range, discrete velocities')
    line('shock8', model, n, r, 'against the same model solved with discrete velocities: ' + ', '.join(o) + '; profiles, %: ' + ' '.join(f))


def heated(model):
    """square cavity, Kn 0.1, bottom at 4/3 of the temperature of the other walls"""
    N = OPT.cells or (40 if model in KINETIC else 64); r = solve('heated', model, box(N, N, 1, 1, 1, 0.1, dict(hot=('wall', 'y0'), cold=('wall', 'x0 x1 y1'), frontAndBack=('empty', 'z0 z1'))),
                                   'gas { viscosity %.12g; }\nmeanDensity 1;\nboundary { hot { type wall; T 1.3333333333333333; } cold { type wall; T 1; } }\n' % mu(0.1), kinetic=particles(150, 4000, 12000))
    if not r: return
    R = reference('heated'); x = centres(N); X, Y = np.meshgrid(R['x'], R['y']); q = -r['patches']['hot']['heat']
    t = fields('heated cavity', model, N, r, (x, x), lambda c: cells(r, c, (N, N)), R, (Y, X), ('rho', 'T', 'qx', 'qy', 'sxx', 'sxy', 'syy', 'ux', 'uy'))
    result('heated cavity', model, N, r, 'heat from the hot wall', q, float(R['heat']), 'p sqrt(RT) L, DSMC'); line('heated', model, N, r, 'heat from the hot wall %.5f (DSMC %.5f, %+.1f %%); fields, %%: %s' % (q, R['heat'], 100*(q/R['heat'] - 1), t))


def duct(model):
    """square duct, Kn 0.1, body force 0.3 RT/L along the axis; three-dimensional equations, cyclic ends"""
    N = OPT.cells or 32; r = solve('duct', model, box(N, N, 2, 1, 1, 2.0/N, dict(walls=('wall', 'x0 x1 y0 y1'), back=('cyclic; neighbourPatch front', 'z0'), front=('cyclic; neighbourPatch back', 'z1'))),
                                   'gas { viscosity %.12g; }\nmeanDensity 1; acceleration (0 0 0.3);\nboundary { walls { type wall; T 1; } }\n' % mu(0.1), kinetic=particles(100, 6000, 10000))
    if not r: return
    R = reference('duct'); x = centres(N); X, Y = np.meshgrid(R['x'], R['y']); G = lambda c: cells(r, c, (2, N, N))[0]; m = (G('rho')*G('uz')).mean(); ref = (R['rho']*R['uz']).mean()
    t = fields('square duct', model, N, r, (x, x), G, R, (Y, X), ('uz', 'rho', 'T', 'qx', 'qz', 'sxz', 'szz'))
    result('square duct', model, N, r, 'mass flow', m, ref, 'rho sqrt(RT) L^2, DSMC'); line('duct', model, N, r, 'mass flow %.5f (DSMC %.5f, %+.1f %%); fields, %%: %s' % (m, ref, 100*(m/ref - 1), t))


def step(model):
    """backward step of the tutorial, Kn 0.05 at the inlet. A pressure port of DSMC and one of the moment equations are not the same thing within a mean free path or
    two: the pressures of the ports are corrected once, on 32 cells, so that the mean pressures at x = 0.3 and 4.7 are those of DSMC.
    Means over 0.1 L along the channel, against the scatter of DSMC"""
    N = OPT.cells or 64; R = reference('step'); X, Y = np.meshgrid(R['x'], R['y']); solid = (X < 1.5) & (Y < 0.5); pin, pout = float(R['p_in']), float(R['p_out']); pD = np.nanmean(R['rho']*R['T'], 0)
    if model in KINETIC: pin, pout = pin + .0125, pout + .0026                                  # the same correction, found once with the model DSMC on 32 cells, for all models of particles
    for n in (N,) if model in KINETIC else (32, N):
        r = solve('step' if n == N else 'step32', model, step_mesh(n), 'gas { viscosity %.12g; }\ninitial { p 0.75; }\nboundary { inlet { type pressureInlet; p %.8g; T %.8g; } outlet { type pressureOutlet; p %.8g; } walls { type wall; T 1; } }\n' % (mu(0.05), pin, R['T_in'], pout),
                  kinetic=particles(100, 10000, 24000))
        if not r: return
        h, a, b = n//2, 3*n//2, 7*n//2

        def G(c):
            f, i = COMP[c]; v = r['f'][f][''][:, i]; g = np.full((n, a + b), np.nan); g[h:, :a] = v[:a*h].reshape(h, a); g[:h, a:] = v[a*h:a*h + b*h].reshape(h, b); g[h:, a:] = v[a*h + b*h:].reshape(h, b); return g
        x = centres(5*n, 5.0); pM = np.nanmean(G('rho')*G('T'), 0)
        if n == 32 and model not in KINETIC: pin += np.interp(0.3, R['x'], pD) - np.interp(0.3, x, pM); pout += np.interp(4.7, R['x'], pD) - np.interp(4.7, x, pM)

    def ext(c):                                                                      # inside the step: the values of the gas above it, or in front of its face, for the interpolation next to them
        g = G(c).copy(); g[:h, :a] = g[h, :a][None]; g[:h, a-1] = g[:h, a]; return g
    ok = ~solid & (X > 0.3) & (X < 4.7); block = lambda A: np.where(ok, A, np.nan).reshape(len(R['y']), -1, 5).mean(2); o = []                 # means over 0.1 L along x (five cells of DSMC)
    for c in ('p', 'ux', 'uy', 'T', 'sxy', 'qx', 'qy'):
        g, d = (ext('rho')*ext('T'), R['rho']*R['T']) if c == 'p' else (ext(c), R[c])
        o.append((c, difference(block(linear((centres(N), x), g, (Y, X))), block(d)))); result('backward step', model, N, r, c, o[-1][1], unit='% of range, DSMC')
    flow = lambda rho, u, dy: np.nansum(rho*u, 0)*dy; m = np.median(flow(G('rho'), G('ux'), 1/N)); mr = np.median(flow(np.where(solid, np.nan, R['rho']), R['ux'], 1/len(R['y']))[20:-20])
    result('backward step', model, N, r, 'mass flow', m, mr, 'rho sqrt(RT) L, DSMC')
    line('step', model, N, r, 'mass flow %.5f (DSMC %.5f, %+.1f %%); fields, %%: %s' % (m, mr, 100*(m/mr - 1), ' '.join('%s %.2f' % a for a in o)))


def cube(model):
    """lid-driven cube, Kn 0.1, lid at 0.40019 sqrt(RT); half of it with a plane of symmetry. Means over blocks of 1/20 (2 x 2 x 2 cells of DSMC), which halves its scatter and more"""
    N = OPT.cells or 32; r = solve('cube', model, box(N, N, N//2, 1, 1, 0.5, dict(lid=('wall', 'y1'), walls=('wall', 'x0 x1 y0 z0'), middle=('symmetryPlane', 'z1'))),
                                   'gas { viscosity %.12g; }\nmeanDensity 1;\nboundary { lid { type wall; T 1; U (0.40019264 0 0); } walls { type wall; T 1; } }\n' % mu(0.1), kinetic=particles(100, 4000, 40000))
    if not r: return
    R = reference('cube'); Z, Y, X = np.meshgrid(centres(20, 0.5), centres(40), centres(40), indexing='ij'); o = []
    for c in ('rho', 'ux', 'uy', 'T', 'sxx', 'sxy', 'syy', 'qx', 'qy'):
        v = linear((centres(N//2, 0.5), centres(N), centres(N)), cells(r, c, (N//2, N, N)), (Z, Y, X)).reshape(10, 2, 20, 2, 20, 2).mean((1, 3, 5)); o.append((c, difference(v, R[c]))); result('cube', model, N, r, c, o[-1][1], unit='% of range, DSMC')
    line('cube', model, N, r, 'against DSMC in the whole cube, %: ' + ' '.join('%s %.2f' % a for a in o))


def cell_centres(case):
    """centres of the cells of any mesh, from constant/polyMesh in ASCII: pyramids from the mean of the face centres to the faces, these in triangles"""
    def body(name): s = open(os.path.join(case, 'constant', 'polyMesh', name)).read(); s = s[s.index('}') + 1:]; m = re.search(r'\n\s*(\d+)\s*\n?\(', s); return s[m.end():s.rindex(')')]
    P = np.array(re.sub(r'[()]', ' ', body('points')).split(), float).reshape(-1, 3); own, nei = (np.array(body(n).split(), int) for n in ('owner', 'neighbour'))
    F = [np.array(f.split(), int) for f in re.findall(r'\d+\(([^)]*)\)', body('faces'))]; A, C = np.empty((len(F), 3)), np.empty((len(F), 3))
    for i, f in enumerate(F):
        q = P[f]; m = q.mean(0); r = np.roll(q, -1, 0); a = np.cross(q - m, r - m)/2; w = np.linalg.norm(a, axis=1); A[i] = a.sum(0); C[i] = ((q + r + m)/3*w[:, None]).sum(0)/w.sum()
    n = own.max() + 1; I = len(nei); cells = np.r_[own, nei]; f = np.r_[np.arange(len(F)), np.arange(I)]; sign = np.r_[np.ones(len(F)), -np.ones(I)]
    add = lambda v: np.stack([np.bincount(cells, x, n) for x in np.atleast_2d(v.T)], 1); c0 = add(C[f])/np.bincount(cells, minlength=n)[:, None]
    vol = sign*(A[f]*(C[f] - c0[cells])).sum(1)/3; return add(vol[:, None]*(0.75*C[f] + 0.25*c0[cells]))/add(vol[:, None])


def scattered(C, V, P, k=14):
    """values at the points P from the values V in cells with centres C: least-squares plane through the k nearest cells, weighted with the distance"""
    out = np.empty((len(P), V.shape[1])); A = np.ones((k, 4))
    for b in range(0, len(P), 400):
        Q = P[b:b+400]; d = (Q**2).sum(1)[:, None] - 2*Q@C.T + (C**2).sum(1)[None]; near = np.argpartition(d, k, axis=1)[:, :k]
        for i, n in enumerate(near):
            A[:, 1:] = C[n] - Q[i]; w = 1/(np.sqrt((A[:, 1:]**2).sum(1)) + 0.01); out[b+i] = np.linalg.lstsq(A*w[:, None], V[n]*w[:, None], rcond=None)[0][0]
    return out


def grain(model):
    """the grain of tutorials/particle, at 4/3 of the temperature of the walls, held in a square tube of width 2.4 whose walls slide along it at 0.40019 sqrt(RT); Kn 0.1 with the length
    of the grain, period 2.4 along the tube. Closed system: no ports, so that the force and the heat on the grain can be compared. Mesh of snappyHexMesh. Means over 2 x 2 x 2 cells of DSMC"""
    N = OPT.cells or (36 if model in KINETIC else 24); H = 1.2; body = os.path.join(HERE, '..', 'tutorials', 'particle', 'constant', 'triSurface', 'particle.stl')
    r = solve('grain', model, box(N, N, N, 2*H, 2*H, 2*H, dict(left=('cyclic; neighbourPatch right', 'x0'), right=('cyclic; neighbourPatch left', 'x1'), tube=('wall', 'y0 y1 z0 z1')), -H),
              'gas { viscosity %.12g; }\nmeanDensity 1;\nboundary { body { type wall; T 1.3333333333333333; } tube { type wall; T 1; U (0.40019264 0 0); } }\n' % mu(0.1), body, '1.13 1.07 1.03', kinetic=particles(60, 4000, 24000))
    if not r: return
    R = reference('grain'); g = r['patches']['body']; o, l = [], []
    for name, v, ref, e in (('drag', g['Fx'], R['force'][0], R['forceError'][0]), ('force y', g['Fy'], R['force'][1], R['forceError'][1]), ('force z', g['Fz'], R['force'][2], R['forceError'][2]), ('heat', -g['heat'], R['heat'], R['heatError'])):
        result('grain', model, N, r, name, v, float(ref), 'p L^2, DSMC' if name != 'heat' else 'p sqrt(RT) L^2, DSMC'); l.append('%s %.4f (%.4f +- %.4f)' % (name, v, ref, e))
    names = ('rho', 'ux', 'uy', 'uz', 'T', 'qx', 'qy', 'qz', 'sxy', 'sxz'); C = cell_centres(r['case']); V = np.stack([r['f'][COMP[c][0]][''][:, COMP[c][1]] for c in names], 1)
    s = np.array([2*H, 0, 0]); C, V = np.vstack([C, C - s, C + s]), np.vstack([V, V, V]); k = abs(C[:, 0]) < H + 0.3; Z, Y, X = np.meshgrid(*[R['x']]*3, indexing='ij'); gas = np.isfinite(R['rho'])
    v = scattered(C[k], V[k], np.stack([X[gas], Y[gas], Z[gas]], 1))
    for i, c in enumerate(names): o.append((c, difference(v[:, i], R[c][gas]))); result('grain', model, N, r, c, o[-1][1], unit='% of range, DSMC')
    line('grain', model, N, r, 'DSMC in brackets: %s; fields, %%: %s' % (', '.join(l), ' '.join('%s %.2f' % a for a in o)))


def around(text, spheres):
    """SNAPPY for a body in a stream: cells are halved once in every sphere (x of the centre, radius; from the smallest on), and at the body as often as in the smallest"""
    S = [('s%d' % k, x, r, len(spheres) - k) for k, (x, r) in enumerate(spheres)]
    for a, b in (('name body; }', 'name body; } ' + ' '.join('%s { type searchableSphere; centre (%g 0 0); radius %g; }' % s[:3] for s in S)), ('level (1 1)', 'level (%d %d)' % (2*(len(spheres),))),
                 ('refinementRegions { }', 'refinementRegions { ' + ' '.join('%s { mode inside; levels ((1e15 %d)); }' % (s[0], s[3]) for s in S) + ' }')):
        if text.count(a) != 1: sys.exit('no single "%s" in SNAPPY' % a)
        text = text.replace(a, b)
    return text
def stream(U): return 'gas { viscosity %.12g; }\nboundary { body { type wall; T 1; } stream { type freeStream; p 1; T 1; U (%.12g 0 0); } }\n' % (mu(0.1), U)
def in_a_stream(name, model, U, mesh, over=1, **o):
    """the grain of tutorials/particle in a stream of speed U, Kn 0.1 with its length, wall at the temperature of the stream: force, heat and the plane y = 0 against DSMC, there as means over squares of over x over cells"""
    R = reference(name); r = solve(name, model, mesh, stream(U), **o)
    if not r: return
    g = r['patches']['body']; l, o = [], []; C = cell_centres(r['case']); n = len(C)
    for q, v, ref, e in (('drag', g['Fx'], R['force'][0], R['forceError'][0]), ('heat', g['heat'], R['heat'], R['heatError'])):
        result(name, model, n, r, q, v, float(ref), 'p L^2, DSMC' if q == 'drag' else 'p sqrt(RT) L^2, DSMC'); l.append('%s %.4f (DSMC %.4f +- %.4f, %+.1f %%)' % (q, v, ref, e, 100*(v/ref - 1)))
    names = ('ux', 'uz', 'rho', 'T', 'p'); r['f']['p'] = {'': r['f']['rho']['']*r['f']['T']['']}; V = np.stack([r['f'][f][''][:, i] for f, i in (COMP.get(c, (c, 0)) for c in names)], 1); X, Z = np.meshgrid(R['x'], R['z'], indexing='ij'); s = R['compare'] > 0; k = (abs(C - [.5, 0, 0]) < (4, .8, 4)).all(1)
    v = np.full((*X.shape, len(names)), np.nan); v[s] = scattered(C[k], V[k], np.stack([X[s], 0*X[s], Z[s]], 1)); squares = lambda a: a.reshape(a.shape[0]//over, over, a.shape[1]//over, over).mean((1, 3))
    for i, c in enumerate(names):
        a, b = squares(v[..., i]), squares(np.where(s, R[c], np.nan)); q = np.isfinite(b); e = 100*R['%sError%d' % (c, over)]/np.ptp(b[q]); o.append((c, difference(a[q], b[q]), e)); result(name, model, n, r, c, o[-1][1], unit='% of range in the plane y = 0, DSMC (scatter {:.2g} %)'.format(e))
    line(name, model, n, r, '%s; fields in the plane, %% (scatter of DSMC): %s' % (', '.join(l), ' '.join('%s %.2f (%.2f)' % a for a in o)))
GRAIN = os.path.join(HERE, '..', 'tutorials', 'particle', 'constant', 'triSurface', 'particle.stl')
def grain_slow(model):
    """speed 0.4 sqrt(RT), Mach 0.31. The outer boundary is at 32 lengths; the box of the DSMC run ends at 2 to 3, and molecules come in through its sides with the density, velocity and temperature of the R26 solution there (dsmc/inflow.py)"""
    n = OPT.cells or 16; in_a_stream('grain_slow', model, 0.4, box(n, n, n, 64, 64, 64, dict(stream=('patch', 'x0 x1 y0 y1 z0 z1')), -32), stl=GRAIN, inside='9.63 9.13 9.17', over=4, snappy=around(SNAPPY, ((0, .85), (.1, 1.3), (.3, 2.1), (.6, 4), (1, 9), (2, 18))))
def grain_fast(model):
    """Mach 2, on a mesh whose cells follow the surface (grain_mesh.py). R26 did not converge here without first-order dissipation and keeps 7 % of it; on 11 400 cells (--cells 10) it does so with 5 %, which is as much per length"""
    import grain_mesh; n = OPT.cells or 14; e = .05*n/10
    if model != 'R26g': in_a_stream('grain_Ma2', model, 2*np.sqrt(5/3), lambda case: grain_mesh.mesh(case, n, .012*14/n, 1.16**(14/n)), solution='dissipationStages (2 1 0.3 0.1 %.3g); fill 2; krylovSteps 200;' % e if model == 'R26' else '', kinetic=particles(100, 6000, 8000))


def share(v, r, s): return 100*np.sqrt(np.mean((v - r)[s]**2)/np.mean(r[s]**2))
LINEAR = 'closure R13-linear; wallConditions Onsager;'; CHI = 'accommodation 1.11241847424669;'; EPS = 1e-4                     # chi~ = 1 of the papers on fenicsR13


def heated_linear(model):
    """R13 only: the heated cavity with a small difference of temperature against fenicsR13 (Theisen & Torrilhon), viscosity 0.1; differences in % of the rms of the field, one sixteenth at the walls left out"""
    if model != 'R13': return
    N = OPT.cells or 64; r = solve('heatedLinear', model, box(N, N, 1, 1, 1, 0.1, dict(hot=('wall', 'y0'), cold=('wall', 'x0 x1 y1'), frontAndBack=('empty', 'z0 z1'))),
                                   'gas { viscosity 0.1; }\nmeanDensity 1; %s\nboundary { hot { type wall; T %.12g; %s } cold { type wall; T 1; %s } }\n' % (LINEAR, 1 + EPS, CHI, CHI))
    if not r: return
    R = reference('fenicsR13_heated'); X, Y = np.meshgrid(R['x'], R['y']); s = (X > 1/16) & (X < 15/16) & (Y > 1/16) & (Y < 15/16); G = lambda c: linear((centres(N), centres(N)), cells(r, c, (N, N)), (Y, X)); o = []
    for c in ('T', 'p', 'ux', 'uy', 'qx', 'qy', 'sxx', 'sxy', 'syy'):
        v = (G('rho')*G('T') - 1 if c == 'p' else G(c) - (c == 'T'))/EPS; w = R[c]
        if c == 'p': v, w = v - v.mean(), w - w.mean()
        o.append((c, share(v, w, s))); result('heated cavity, linear', model, N, r, c, o[-1][1], unit='% of rms, fenicsR13')
    q = -r['patches']['hot']['heat']/EPS; result('heated cavity, linear', model, N, r, 'heat from the hot wall', q, float(R['heat']), 'fenicsR13')
    line('heated lin', model, N, r, 'against fenicsR13: heat from the hot wall %.5f (%.5f, %+.2f %%); fields, %%: %s' % (q, R['heat'], 100*(q/R['heat'] - 1), ' '.join('%s %.2f' % a for a in o)))


def step_linear(model):
    """R13 only: the backward step with a small difference of pressure against fenicsR13, viscosity 0.1. The two codes treat ports differently: fields divided by the mass flow, 0.75 < x < 3.5"""
    if model != 'R13': return
    N = OPT.cells or 64; r = solve('stepLinear', model, step_mesh(N), 'gas { viscosity 0.1; }\n%s\nboundary { inlet { type pressureInlet; p %.12g; T 1; } outlet { type pressureOutlet; p %.12g; } walls { type wall; T 1; %s } }\n' % (LINEAR, 1 + EPS, 1 - EPS, CHI))
    if not r: return
    R = reference('fenicsR13_step'); X, Y = np.meshgrid(R['x'], R['y']); h, a, b = N//2, 3*N//2, 7*N//2; s = (X > .75) & (X < 3.5) & (Y < 15/16) & np.where(X < 1.5 + 1/16, Y > .5 + 1/16, Y > 1/16)

    def G(c):
        f, i = COMP[c]; v = r['f'][f][''][:, i]; g = np.empty((N, a + b)); g[h:, :a] = v[:a*h].reshape(h, a); g[:h, a:] = v[a*h:a*h + b*h].reshape(h, b); g[h:, a:] = v[a*h + b*h:].reshape(h, b)
        g[:h, :a] = g[h, :a][None]; g[:h, a-1] = g[:h, a]; return linear((centres(N), centres(5*N, 5.0)), g, (Y, X))
    m = abs(r['patches']['outlet']['massFlow'])/EPS; o = []; j, i = np.argmin(abs(R['y'] - .75)), np.argmin(abs(R['x'] - 2.5))
    for c in ('p', 'ux', 'uy', 'qx', 'qy', 'sxx', 'sxy', 'syy'):
        v = (G('rho')*G('T') - 1 if c == 'p' else G(c))/EPS/m; w = np.nan_to_num(R[c])/R['flow']
        if c == 'p': v, w = v - v[j, i], w - w[j, i]
        o.append((c, share(v, w, s))); result('backward step, linear', model, N, r, c, o[-1][1], unit='% of rms, fenicsR13')
        if c == 'p': k = (R['x'] > .6) & (R['x'] < 1.1); l = (R['x'] > 3) & (R['x'] < 4); g = [np.polyfit(R['x'][q], z[j, q], 1)[0] for z in (v, w) for q in (k, l)]
    line('step lin', model, N, r, 'against fenicsR13: slope of the pressure over the flow, inlet channel %.4f (%.4f), outlet channel %.4f (%.4f); fields, %%: %s' % (g[0], g[2], g[1], g[3], ' '.join('%s %.2f' % a for a in o)))


FLOWS = {**{'cavity%g' % k: (lambda m, k=k: cavity(m, k)) for k in CAVITY}, **{'cavity%g_Ma%g' % k: (lambda m, k=k: cavity(m, *k)) for k in FAST}, **{'cylinder%g' % k + ('' if M == 2 else '_Ma%g' % M): (lambda m, k=k, M=M: cylinder(m, k, M)) for k, M in CYLINDER}, **{'subsonic%g' % k: (lambda m, k=k: subsonic(m, k)) for k in SUBSONIC}, 'slow': slow, **{'shock%d' % M: (lambda m, M=M: shock(m, M)) for M in (2, 4, 6, 8)}, 'spheres8': shock_spheres, 'cylinderFree': free_cylinder, 'heated': heated, 'cube': cube, 'duct': duct, 'step': step, 'grain': grain, 'grain_slow': grain_slow, 'grain_Ma2': grain_fast, 'yang0.01': lambda m: yang(m, 0.01), 'yang0.1': lambda m: yang(m, 0.1), 'channel': channel, 'channelForce': channel_particles, 'couette': couette, 'heatedLinear': heated_linear, 'stepLinear': step_linear}
import yang_flows
FLOWS.update(yang_flows.flows(sys.modules[__name__]))                                                                         # against the kinetic solutions of W. Yang and others
import body_flows
FLOWS.update(body_flows.flows(sys.modules[__name__]))                                                                         # bodies and the ramp of results/ and tutorials/, for the models of momentFoamKinetic
import jun_flows
FLOWS.update(jun_flows.flows(sys.modules[__name__]))                                                                          # against the results of the short course of E. Jun
# flows that the models of momentFoamKinetic do not run, with the reason
NO_PARTICLES = {r'subsonic.*|slow|grain_slow|square|squares.*': 'a slow stream whose outer boundary is 20 to 400 lengths away, with cells much wider than the mean free path there', r'yang.*|lid.*|pressure|radiometer.*|channel': 'too slow for means over particles',
                r'heatedLinear|stepLinear': 'linear equations'}
if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('flows', nargs='*')
    p.add_argument('--models', nargs='+', default=['R13', 'R26', 'R26g']); p.add_argument('--cells', type=int); p.add_argument('--threads', type=int, default=2); p.add_argument('--keep', help='folder for the cases; without it they go to a temporary one')
    p.add_argument('--effort', type=float, default=1, help='steps in the means of momentFoamKinetic over those given here for every flow')
    p.add_argument('--reuse', action='store_true', help='with --keep: do not solve again what has converged in that folder'); p.add_argument('--csv', default='validation.csv')
    p.add_argument('--write', action='store_true', help='with --keep: write the cases of momentFoamKinetic and do not run them (unity/)'); p.add_argument('--finished', action='store_true', help='with --keep: compare what has converged in that folder and run nothing')
    OPT = p.parse_args(); OPT.reuse = OPT.reuse or OPT.finished; unknown = [f for f in OPT.flows if f not in FLOWS]
    if unknown: sys.exit('no such flow: %s; there are %s' % (' '.join(unknown), ' '.join(FLOWS)))
    OPT.keep = os.path.abspath(OPT.keep or tempfile.mkdtemp(prefix='momentFoam_')); os.makedirs(OPT.keep, exist_ok=True); print('cases in', OPT.keep); t0 = time.time()
    for f in OPT.flows or FLOWS:
        for m in OPT.models:
            if m in KINETIC and any(re.fullmatch(x, f) for x in NO_PARTICLES): print('  %-11s %-4s not for particles: %s' % (f, m, next(NO_PARTICLES[x] for x in NO_PARTICLES if re.fullmatch(x, f)))); continue
            if m != 'R26g' or f.startswith('cavity'): FLOWS[f](m)
    with open(OPT.csv, 'w', newline='') as fh: w = csv.DictWriter(fh, list(ROWS[0]) if ROWS else ['flow']); w.writeheader(); w.writerows(ROWS)
    print('%.0f s; numbers in %s' % (time.time() - t0, OPT.csv))
