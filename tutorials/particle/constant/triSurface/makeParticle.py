"""an uneven grain of about unit size as a closed triangulated surface: python3 makeParticle.py > particle.stl"""
import math
def r(a, b):                                             # polar angle, longitude
    s = math.sin(a)
    return .5*(1 + .16*s*s*math.cos(2*b) + .12*math.cos(3*a + .4)*s + .10*s**3*math.sin(3*b + .7) - .14*math.cos(a)**2 + .06*s**2*math.sin(b)*math.cos(5*a))
def p(i, j):
    a, b = math.pi*i/N, 2*math.pi*j/M; q = r(a, b) if 0 < i < N else sum(r(a, 2*math.pi*k/M) for k in range(M))/M
    return q*math.cos(a), q*math.sin(a)*math.cos(b), q*math.sin(a)*math.sin(b)
def tri(u, v, w):
    a, b = [v[k] - u[k] for k in range(3)], [w[k] - u[k] for k in range(3)]; n = [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]; l = math.sqrt(sum(x*x for x in n))
    if l > 1e-12: print(' facet normal %.6g %.6g %.6g\n  outer loop' % tuple(x/l for x in n)); [print('   vertex %.8g %.8g %.8g' % x) for x in (u, v, w)]; print('  endloop\n endfacet')
N, M = 48, 96; print('solid particle')
for i in range(N):
    for j in range(M): tri(p(i, j), p(i + 1, j), p(i + 1, j + 1)); tri(p(i, j), p(i + 1, j + 1), p(i, j + 1))
print('endsolid particle')
