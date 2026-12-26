"""Normal shock against DSMC: python3 shock.py <case> [Mach]. The case is the tutorial normalShock (any Mach number, mesh and
closure); lengths in mean free paths lambda = mu sqrt(pi R T/2)/p of the stream. DSMC: SPARTA, VHS molecules with omega = 1."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import foamio
case, M = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 4.
t = foamio.last(case); F = {k: foamio.read('%s/%s/%s' % (case, t, k))[''][:, 0] for k in ('rho', 'U', 'T', 'sigma', 'q')}
b = open(case + '/system/blockMeshDict').read(); v = b[b.index('vertices'):]; a = [float(x) for x in v[v.index('(') + 1:].replace('(', ' ').replace(')', ' ').split()[:6]]
n = len(F['rho']); x = a[0] + (np.arange(n) + .5)*(a[3] - a[0])/n
r2, p2 = 4*M*M/(M*M + 3), (5*M*M - 1)/4
def centre(x, r): y = (r - 1)/(r2 - 1); i = int(np.argmax(y > .5)); return np.interp(.5, y[i-1:i+1], x[i-1:i+1])
x = x - centre(x, F['rho']); thick = lambda x, r: (r2 - 1)/np.gradient(r, x).max()
np.savetxt(case + '/profile.csv', np.c_[x, F['rho'], F['U'], F['T'], F['sigma'], F['q']], delimiter=',', header='x/lambda,rho,u,T,sigma_xx,q_x', comments='', fmt='%.8g')
print('%s, Mach %g: shock thickness %.3f mean free paths, largest stress %.4f p2, largest heat flux %.4f p2 sqrt(R T2)' % (foamio.model(case), M, thick(x, F['rho']), F['sigma'].max()/p2, -F['q'].min()/(p2*np.sqrt(p2/r2))))
f = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dsmc', 'shock_M%g.csv' % M)
if os.path.exists(f):
    D = np.genfromtxt(f, delimiter=',', names=True); w = np.ones(5)/5; rs = np.convolve(np.pad(D['rho'], 2, 'edge'), w, 'valid')
    d = [thick(D['xlambda'], rs), D['sigma_xx'].max()/p2, -D['q_x'].min()/(p2*np.sqrt(p2/r2))]; m = [thick(x, F['rho']), F['sigma'].max()/p2, -F['q'].min()/(p2*np.sqrt(p2/r2))]
    print('DSMC:    %.3f, %.4f, %.4f;  differences %+.1f %%, %+.1f %%, %+.1f %%' % (*d, *(100*(u/v - 1) for u, v in zip(m, d))))
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained'); s = slice(None, None, 3); T2 = p2/r2
        for y, c, l in ((lambda q: (q['rho'] - 1)/(r2 - 1), 'tab:blue', 'density'), (lambda q: (q['T'] - 1)/(T2 - 1), 'tab:red', 'temperature')): ax[0].plot(x, y(F), c, label=l); ax[0].plot(D['xlambda'][s], y(D)[s], 'o', c=c, ms=3, mfc='none')
        for k, kk, z, c, l in (('sigma', 'sigma_xx', p2, 'tab:green', r'stress $\sigma_{xx}/p_2$'), ('q', 'q_x', p2*np.sqrt(T2), 'tab:purple', r'heat flux $q_x/(p_2\\sqrt{RT_2})$'.replace('\\\\', '\\'))): ax[1].plot(x, F[k]/z, c, label=l); ax[1].plot(D['xlambda'][s], D[kk][s]/z, 'o', c=c, ms=3, mfc='none')
        for q in ax: q.set_xlim(-20 if M < 5 else -30, 12); q.set_xlabel(r'$x/\lambda_1$'); q.legend(frameon=False, title='lines %s, circles DSMC' % foamio.model(case))
        fig.suptitle('Normal shock at Mach %g' % M); fig.savefig(case + '/shock.png', dpi=150)
    except ImportError: pass
