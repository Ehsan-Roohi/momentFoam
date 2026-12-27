// the kernels of src/kernels26.H for Python (bulk_check.py, wall_check.py):
//   g++ -O2 -std=c++11 -shared -fPIC -I../../src kernels26.cpp -o libkernels26.so
#include "kernels26.H"
using namespace r13;
// plain layout of a state: rho u(3) theta q(3) s(6) m(10) R(6) Delta = 31 numbers; closure: phi(15) psi(10) Omega(3) = 28
static State26<double> st(const double* x) { State26<double> a; double* p = reinterpret_cast<double*>(&a); for (int i = 0; i < 31; ++i) p[i] = x[i]; return a; }
static Grad26<double> gr(const double* g)       // g[3][31]
{
    Grad26<double> o;
    for (int d = 0; d < 3; ++d)
    {
        const State26<double> a = st(g + 31*d);
        o.r[d] = a.r; o.th[d] = a.th; o.D[d] = a.D;
        for (int i = 0; i < 3; ++i) { o.u[d][i] = a.u[i]; o.q[d][i] = a.q[i]; }
        for (int i = 0; i < 6; ++i) { o.s[d][i] = a.s[i]; o.R[d][i] = a.R[i]; }
        for (int i = 0; i < 10; ++i) o.m[d][i] = a.m[i];
    }
    return o;
}
static Closure26<double> cl(const double* c) { Closure26<double> o; double* p = reinterpret_cast<double*>(&o); for (int i = 0; i < 28; ++i) p[i] = c[i]; return o; }
static Rates26 rates(const double* k) { Rates26 r; r.C1 = k[0]; r.C2 = k[1]; r.Y1 = k[2]; r.Y2 = k[3]; r.Y3 = k[4]; r.brackets = int(k[5]); return r; }
extern "C"
{
void closure_(const double* x, const double* g, double mu, const double* k, double* o)
{ const Closure26<double> c = closure26(st(x), gr(g), mu, rates(k)); const double* p = reinterpret_cast<const double*>(&c); for (int i = 0; i < 28; ++i) o[i] = p[i]; }
void parts_(const double* x, const double* g, double mu, const double* k, double* o)            // s q m R D phi psi Omega
{ Split26<double> f; gradientParts(st(x), gr(g), mu, rates(k), f); const double* p = reinterpret_cast<const double*>(&f); for (int i = 0; i < 54; ++i) o[i] = p[i]; }
void flux_(const double* x, const double* c, const double* n, double* o)
{ const State26<double> s = st(x); Split26<double> f; moments(s, f); f.c = cl(c); const State26<double> r = flux(s, f, dot(s.u, n), n); const double* p = reinterpret_cast<const double*>(&r); for (int i = 0; i < 31; ++i) o[i] = p[i]; }
void sources_(const double* x, const double* g, const double* c, double mu, const double* k, double* o)
{ const double z[3] = {0, 0, 0}; const State26<double> r = sources(st(x), gr(g), cl(c), mu, rates(k), z); const double* p = reinterpret_cast<const double*>(&r); for (int i = 0; i < 31; ++i) o[i] = p[i]; }
void mirror_(const double* x, const double* c, const double* n, double* o, double* d)
{
    const State26<double> r = mirror(st(x), n); const double* p = reinterpret_cast<const double*>(&r); for (int i = 0; i < 31; ++i) o[i] = p[i];
    Split26<double> f; moments(st(x), f); f.c = cl(c); f = mirror(f, n); p = reinterpret_cast<const double*>(&f.c); for (int i = 0; i < 28; ++i) d[i] = p[i];
}
int wall_(int dim, const double* x, const double* c, const double* n, const double* t0, const double* t1, double tw, double chi, const double* uw, int gu, double* o)
{
    const State26<double> s = st(x); const Closure26<double> q = cl(c); Frame26<double> f; double tg[2][3]; WallData w;
    for (int i = 0; i < 3; ++i) { tg[0][i] = t0[i]; tg[1][i] = t1[i]; w.uw[i] = uw[i]; }
    w.Tw = tw; w.chi = chi;
    if (dim == 3) { frame<3>(s, n, tg, f); frame<3>(q, n, tg, f); return wallRows26<3>(s, f, n, tg, w, false, o); }
    frame<2>(s, n, tg, f); frame<2>(q, n, tg, f); return wallRows26<2>(s, f, n, tg, w, gu != 0, o);
}
void pack_(int dim, const double* x, double* o)                                                  // there and back
{
    double y[26];
    if (dim == 3) { Vars<103>::put(st(x), y); const State26<double> r = Vars<103>::state(y); const double* p = reinterpret_cast<const double*>(&r); for (int i = 0; i < 31; ++i) o[i] = p[i]; }
    else { Vars<102>::put(st(x), y); const State26<double> r = Vars<102>::state(y); const double* p = reinterpret_cast<const double*>(&r); for (int i = 0; i < 31; ++i) o[i] = p[i]; }
}
}
