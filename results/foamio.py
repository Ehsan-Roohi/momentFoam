"""reads OpenFOAM fields in ASCII: values of the cells and of the patches"""
import re, numpy as np
def read(path):
    s = open(path).read(); i = s.index('internalField')
    def val(t):
        m = re.match(r'\s*uniform\s+(\([^)]*\)|[-+0-9.eE]+)\s*;', t)
        if m: return np.array([[float(x) for x in m.group(1).strip('()').split()]])
        m = re.match(r'\s*nonuniform\s+List<\w+>\s*(\d+)\s*\((.*?)\)\s*;', t, re.S)
        n = int(m.group(1)); a = np.array([float(x) for x in re.sub(r'[()]', ' ', m.group(2)).split()]); return a.reshape(n, -1)
    out = {'': val(s[i + len('internalField'):])}
    b = s[s.index('boundaryField'):]
    for m in re.finditer(r'\n    (\w+)\n    \{(.*?)\n    \}', b, re.S):
        k = m.group(2).find('value')
        if k >= 0: out[m.group(1)] = val(m.group(2)[k + 5:])
    return out
def last(case):
    import os
    t = [x for x in os.listdir(case) if x.replace('.', '', 1).isdigit() and float(x) > 0]; return max(t, key=float)
def model(case):
    """R13 or R26: the program that ran last"""
    import os
    f = lambda m: '%s/postProcessing/momentFoam%s/%s/patches.csv' % (case, m, last(case))
    return max((m for m in ('R13', 'R26') if os.path.exists(f(m))), key=lambda m: os.path.getmtime(f(m)))
