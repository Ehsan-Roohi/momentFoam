"""Couette flow of Gu & Emerson (2009), figure 3: |q_x|/|q_y| at the wall: python3 couette.py <case>
The numbers to compare with are those of table 11 of arXiv:2609.27892: DSMC and R26 read from the figure, and R26 as printed in the paper, solved there."""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import foamio
case = sys.argv[1]; s = re.sub(r'//.*', '', open(case + '/constant/momentProperties').read()); kn = float(re.search(r'viscosity ([-\d.eE+]+)', s).group(1))*1.2533141
q = foamio.read('%s/%s/q' % (case, foamio.last(case)))['bottom'][0]; T = {.1: (1.249, 1.070, .755), .25: (1.443, 1.277, .840), .5: (1.603, 1.461, .753), .75: (1.663, 1.551, .657), 1.: (1.698, 1.601, .590)}
print('%s, Couette flow at Kn %.3g: |q_x|/|q_y| at the wall %.3f' % (foamio.model(case), kn, abs(q[0]/q[1])))
for k in T:
    if abs(k - kn) < 1e-3: print('    R26 of arXiv:2609.27892 %.3f; R26 curve of Gu & Emerson %.3f; DSMC %.3f' % T[k][::-1])
