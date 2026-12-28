"""drag and heat of the cylinder from the blocks of in.cylinder: python3 loads.py <name> ... (name: cylinder_Kn<Kn>_Ma<Mach>)"""
import re, sys, numpy as np
for name in sys.argv[1:]:
    Kn = float(re.search(r'Kn([\d.]+)', name).group(1)); kB = 1.380649e-23; p = 2.2097087e18/Kn*kB*300; c = np.sqrt(kB*300/6.6335e-26); R = []
    for b in open(name + '.surfout').read().split('ITEM: TIMESTEP')[1:]:
        D = np.array([[float(x) for x in l.split()] for l in b[b.rindex('ITEM: SURFS'):].split('\n')[1:] if l.strip()])
        if not D[:, 5].any(): continue
        ds = np.hypot(D[:, 3] - D[:, 1], D[:, 4] - D[:, 2]); R.append((2*((D[:, 6] + D[:, 8])*ds).sum()/p, 2*(D[:, 10]*ds).sum()/(p*c)))
    R = np.array(R); e = R.std(0, ddof=1)/len(R)**.5; print('%s: drag %.4f +- %.4f, heat %.4f +- %.4f (%d blocks)' % (name, R[:, 0].mean(), e[0], R[:, 1].mean(), e[1], len(R)), R.round(3).tolist())
