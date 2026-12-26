"""compare.py <folder> <R13|R26> <case>: loads of the patches against those of the reference run"""
import csv, os, re, sys
folder, model, name = sys.argv[1:4]
ref = 'reference/%s%s.csv' % (name, '' if model == 'R13' else '_R26')
tol = 0.03 if name in ('particle', 'sphereMach2') else 1e-5             # snappyHexMesh makes another mesh in every version of OpenFOAM
log = os.path.join(folder, 'log.momentFoam' + model)
text = open(log).read() if os.path.exists(log) else ''
m = re.search(r'momentFoam%s converged: ([\d.eE+-]+) s' % model, text)
if not m:
    print('%s %-20s FAILED: not converged, see %s' % (model, name, log)); sys.exit(1)
d = os.path.join(folder, 'postProcessing', 'momentFoam' + model); t = max(os.listdir(d), key=float); new = os.path.join(d, t, 'patches.csv')
if not os.path.exists(ref):
    print('%s %-20s converged in %.1f s; no reference %s' % (model, name, float(m.group(1)), ref)); sys.exit(1)
read = lambda p: {r['patch']: r for r in csv.DictReader(open(p))}
A, B = read(new), read(ref)
worst, kinds = 0., (('Fx', 'Fy', 'Fz'), ('heat',), ('massFlow',))
largest = max(abs(float(r[c])) for r in B.values() for k in kinds for c in k)
for k in kinds:
    size = max(abs(float(r[c])) for r in B.values() for c in k)
    if size < 1e-9*largest: continue                                  # zero but for rounding
    worst = max([worst] + [abs(float(A[p][c]) - float(B[p][c]))/size for p in B for c in k])
ok = worst < tol
print('%s %-20s %s: %.1f s, largest difference of a load %.1e (allowed %.0e)' % (model, name, 'ok' if ok else 'FAILED', float(m.group(1)), worst, tol))
sys.exit(0 if ok else 1)
