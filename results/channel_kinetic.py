"""Channel driven by a body force, gas of the relaxation model of Shakhov, against the linearised kinetic equation: python3 channel_kinetic.py <case>
results/kinetic: solved by integration along the molecular paths on 1201 points and 320 velocities; with the BGK model the same program gives
1.5387 for the reduced flow rate at delta = 1 (Cercignani & Pagani: 1.5389)."""
import csv, os, re, sys, numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); import foamio
case = sys.argv[1]; txt = re.sub(r'//.*', '', open(case + '/constant/momentProperties').read()); num = lambda k: float(re.search(r'\b%s\s+\(?\s*([-\d.eE+]+)' % k, txt).group(1))
kn, a = num('viscosity'), num('acceleration'); t = foamio.last(case); f = lambda k: foamio.read('%s/%s/%s' % (case, t, k))[''][:, 0].reshape(-1, 2).mean(1)/a
n = len(f('U')); r = 4**(1/(n/2 - 1)); h = np.r_[r**np.arange(n//2), r**np.arange(n//2)[::-1]]; h /= h.sum()          # the mesh of the tutorial: four times finer at the walls
R = np.genfromtxt(here + '/kinetic/channel_shakhov.csv', delimiter=',', names=True); g, q = np.interp(kn, R['Kn'], R['flow_rate']), np.interp(kn, R['Kn'], R['heat_flow']); G, Q = (f('U')*h).sum(), (f('q')*h).sum()
print('%s, channel at Kn %g: flow rate %.4f, kinetic %.4f (%+.1f %%); heat flow %.4f, kinetic %.4f (%+.0f %%), per unit of the force' % (foamio.model(case), kn, G, g, 100*(G/g - 1), Q, q, 100*(Q/q - 1)))
