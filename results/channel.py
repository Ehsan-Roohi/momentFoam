"""Channel driven by a body force, against fenicsR13 (Theisen & Torrilhon): python3 channel.py <case>"""
import os, re, sys, numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); import foamio
case = sys.argv[1]; txt = open(case + '/constant/momentProperties').read(); num = lambda k: float(re.search(r'\b%s\s+\(?\s*([-\d.eE+]+)' % k, re.sub(r'//.*', '', txt)).group(1))
kn, a = num('viscosity'), num('acceleration'); t = foamio.last(case); f = lambda k, c: foamio.read('%s/%s/%s' % (case, t, k))[''][:, c].reshape(-1, 2).mean(1)/a
u, q, s = f('U', 0), f('q', 0), f('sigma', 1); y = (np.arange(len(u)) + .5)/len(u)
print('Channel at Kn %g, %d cells across: flow rate %.4f, heat flow %.4f per unit of the force' % (kn, len(u), u.mean(), q.mean()))
R = np.genfromtxt(here + '/published/channel_flow_rates.csv', delimiter=',', names=True); i = np.argmin(abs(R['Kn'] - kn))
if abs(R['Kn'][i] - kn) < 1e-6: print('fenicsR13:                              %.4f            %.4f' % (R['flow_rate'][i], R['heat_flow'][i]))
p = here + '/published/channel_Kn%g.csv' % kn
if os.path.exists(p):
    E = np.genfromtxt(p, delimiter=',', names=True)
    for n, m in (('u', u), ('q_x', q), ('sigma_xy', s)): e = np.interp(y, E['y'], E[n]); print('    %-9s root of the mean square of the difference %.2f %% of that of the profile' % (n, 100*np.sqrt(((m - e)**2).sum()/(e**2).sum())))
