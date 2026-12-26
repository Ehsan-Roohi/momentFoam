"""compare.py <case> <reference.csv>: loads of the patches against those of the reference run"""
import csv, os, re, sys
case, ref = sys.argv[1:3]
name = os.path.basename(case.rstrip('/'))
tol = 0.03 if name in ('particle', 'sphereMach2') else 1e-5             # snappyHexMesh makes another mesh in every version of OpenFOAM
log = os.path.join(case, 'log.momentFoamR13')
text = open(log).read() if os.path.exists(log) else ''
m = re.search(r'momentFoamR13 converged: ([\d.eE+-]+) s', text)
if not m:
    print('%-20s FAILED: not converged, see %s' % (name, log)); sys.exit(1)
d = os.path.join(case, 'postProcessing', 'momentFoamR13'); t = max(os.listdir(d), key=float)
read = lambda p: {r['patch']: r for r in csv.DictReader(open(p))}
A, B = read(os.path.join(d, t, 'patches.csv')), read(ref)
worst, kinds = 0., (('Fx', 'Fy', 'Fz'), ('heat',), ('massFlow',))
largest = max(abs(float(r[c])) for r in B.values() for k in kinds for c in k)
for k in kinds:
    size = max(abs(float(r[c])) for r in B.values() for c in k)
    if size < 1e-9*largest: continue                                  # zero but for rounding
    worst = max([worst] + [abs(float(A[p][c]) - float(B[p][c]))/size for p in B for c in k])
ok = worst < tol
print('%-20s %s: %.1f s, largest difference of a load %.1e (allowed %.0e)' % (name, 'ok' if ok else 'FAILED', float(m.group(1)), worst, tol))
sys.exit(0 if ok else 1)
