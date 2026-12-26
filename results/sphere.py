"""Drag of a sphere (diameter 1) in a slow stream against experiments: python3 sphere.py <case>
Allen & Raabe (Aerosol Sci. Technol. 4 (1985) 269) measured solid spheres in an improved Millikan apparatus; their fit: Stokes/drag = 1 + K (1.142 + 0.558 exp(-0.999/K)),
K = lambda/radius with lambda = mu/(0.491 rho c), c the mean speed of the molecules.
The outer boundary at a finite distance raises the drag a little; the factor for a sphere in the middle of a sphere takes that out."""
import csv, math, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import foamio
case = sys.argv[1]; t, m = foamio.last(case), foamio.model(case); s = re.sub(r'//.*', '', open(case + '/constant/momentProperties').read())
mu = float(re.search(r'viscosity ([-\d.eE+]+)', s).group(1)); U = float(re.search(r'U \(([-\d.eE+]+)', s).group(1))
P = {r['patch']: r for r in csv.DictReader(open('%s/postProcessing/momentFoam%s/%s/patches.csv' % (case, m, t)))}; F = float(P['sphere']['Fx'])*math.pi/float(P['sphere']['area'])       # of the whole sphere
S = list(csv.DictReader(open('%s/postProcessing/momentFoam%s/%s/surface.csv' % (case, m, t)))); R = max(math.sqrt(sum(float(r[k])**2 for k in 'xyz')) for r in S if r['patch'] == 'outer')
K = mu/(.491*math.sqrt(8/math.pi))/.5; C = 1 + K*(1.142 + .558*math.exp(-.999/K)); b = .5/R; far = 1/(1 - 9/4*b/C + 1.25*b**3); St = 3*math.pi*mu*U
print('%s, sphere at Kn (lambda/D) %.3f: drag %.4f of Stokes, measured %.4f, ratio %.3f' % (m, mu*math.sqrt(math.pi/2), F/St/far, 1/C, F/St/far*C))
