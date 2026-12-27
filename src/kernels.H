/*---------------------------------------------------------------------------*\
  momentFoamR13: the nonlinear R13 equations at one point, in three dimensions.

  Thirteen unknowns: rho, u_i, theta = R T, q_i, sigma_ij (trace-free). The closure fields follow from them and
  from their gradients (Rana, Torrilhon & Struchtrup, J. Comput. Phys. 236 (2013) 169, Maxwell molecules,
  solved for the closure fields):

    m_ijk = stf[ -2 (mu/p) (theta d_i sigma_jk - sigma_jk d_i p/rho) + 4/3 q_i sigma_jk/p ]
    R_ij  = stf[ -24/5 (mu/p) (theta d_i q_j - q_j d_i p/rho) + 64/25 q_i q_j/p + 20/7 sigma_ik sigma_kj/rho ]
    Delta = -12 (mu/p) (theta d_k q_k - q_k d_k p/rho) + 56/5 q_k q_k/p + 5 sigma_ij sigma_ij/rho

  Symmetric tensors are stored as xx xy xz yy yz zz, symmetric tensors of rank 3 as
  xxx xxy xxz xyy xyz xzz yyy yyz yzz zzz. Gradients: derivative first.
\*---------------------------------------------------------------------------*/
#ifndef R13_KERNELS_H
#define R13_KERNELS_H

#include <cmath>
#include <string>
#include "pack.H"

namespace r13
{

constexpr int SY[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
constexpr int S3I[10] = {0, 0, 0, 0, 0, 0, 1, 1, 1, 2};
constexpr int S3J[10] = {0, 0, 0, 1, 1, 2, 1, 1, 2, 2};
constexpr int S3K[10] = {0, 1, 2, 1, 2, 2, 1, 2, 2, 2};
constexpr int SY3[3][3][3] =
{
    {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}},
    {{1, 3, 4}, {3, 6, 7}, {4, 7, 8}},
    {{2, 4, 5}, {4, 7, 8}, {5, 8, 9}}
};

template<class T> struct State { T r, u[3], th, q[3], s[6]; };                      // sigma: six components, trace 0
template<class T> struct Grad { T r[3], u[3][3], th[3], q[3][3], s[3][6]; };        // d_i first
template<class T> struct Closure { T m[10], R[6], D; };
template<class T> struct Split;

// Packing of the unknowns. Three dimensions: rho u v w theta qx qy qz sxx sxy sxz syy syz. Planar flow (third
// direction empty): rho u v theta qx qy sxx sxy syy.
template<int K> struct Vars;                            // K = 2, 3: R13; 102, 103: R26 (kernels26.H)
template<> struct Vars<3>
{
    enum { DIM = 3, NV = 13, iU = 1, iT = 4, iQ = 5, iS = 8 };
    template<class T> using StateOf = State<T>;
    template<class T> using GradOf = Grad<T>;
    template<class T> using ClosureOf = Closure<T>;
    template<class T> using SplitOf = Split<T>;
    template<class T> static inline State<T> state(const T* x)
    {
        State<T> a;
        a.r = x[0]; a.u[0] = x[1]; a.u[1] = x[2]; a.u[2] = x[3]; a.th = x[4];
        a.q[0] = x[5]; a.q[1] = x[6]; a.q[2] = x[7];
        a.s[0] = x[8]; a.s[1] = x[9]; a.s[2] = x[10]; a.s[3] = x[11]; a.s[4] = x[12]; a.s[5] = -x[8] - x[11];
        return a;
    }
    template<class T> static inline void put(const State<T>& a, T* x)
    {
        x[0] = a.r; x[1] = a.u[0]; x[2] = a.u[1]; x[3] = a.u[2]; x[4] = a.th;
        x[5] = a.q[0]; x[6] = a.q[1]; x[7] = a.q[2];
        x[8] = a.s[0]; x[9] = a.s[1]; x[10] = a.s[2]; x[11] = a.s[3]; x[12] = a.s[4];
    }
};
template<> struct Vars<2>
{
    enum { DIM = 2, NV = 9, iU = 1, iT = 3, iQ = 4, iS = 6 };
    template<class T> using StateOf = State<T>;
    template<class T> using GradOf = Grad<T>;
    template<class T> using ClosureOf = Closure<T>;
    template<class T> using SplitOf = Split<T>;
    template<class T> static inline State<T> state(const T* x)
    {
        State<T> a;
        const T z(0);
        a.r = x[0]; a.u[0] = x[1]; a.u[1] = x[2]; a.u[2] = z; a.th = x[3];
        a.q[0] = x[4]; a.q[1] = x[5]; a.q[2] = z;
        a.s[0] = x[6]; a.s[1] = x[7]; a.s[2] = z; a.s[3] = x[8]; a.s[4] = z; a.s[5] = -x[6] - x[8];
        return a;
    }
    template<class T> static inline void put(const State<T>& a, T* x)
    {
        x[0] = a.r; x[1] = a.u[0]; x[2] = a.u[1]; x[3] = a.th; x[4] = a.q[0]; x[5] = a.q[1];
        x[6] = a.s[0]; x[7] = a.s[1]; x[8] = a.s[3];
    }
};

template<int DIM, class T> inline Grad<T> grad(const T* g)              // g[d*NV + v]
{
    enum { NV = Vars<DIM>::NV };
    Grad<T> o;
    for (int d = 0; d < 3; ++d)
    {
        if (d < DIM)
        {
            const State<T> a = Vars<DIM>::state(g + d*NV);
            o.r[d] = a.r; o.th[d] = a.th;
            for (int i = 0; i < 3; ++i) { o.u[d][i] = a.u[i]; o.q[d][i] = a.q[i]; }
            for (int i = 0; i < 6; ++i) o.s[d][i] = a.s[i];
        }
        else
        {
            o.r[d] = T(0); o.th[d] = T(0);
            for (int i = 0; i < 3; ++i) { o.u[d][i] = T(0); o.q[d][i] = T(0); }
            for (int i = 0; i < 6; ++i) o.s[d][i] = T(0);
        }
    }
    return o;
}

template<int K, class T> inline void gradient(const T* g, Grad<T>& o) { o = grad<K>(g); }

// symmetric trace-free part of the rank-2 tensor a[i][j]
template<class T> inline void stf2(const T a[3][3], T* o)
{
    const T tr = (a[0][0] + a[1][1] + a[2][2])*(1.0/3.0);
    o[0] = a[0][0] - tr; o[3] = a[1][1] - tr; o[5] = a[2][2] - tr;
    o[1] = 0.5*(a[0][1] + a[1][0]); o[2] = 0.5*(a[0][2] + a[2][0]); o[4] = 0.5*(a[1][2] + a[2][1]);
}

// symmetric trace-free part of A_ijk = a d_i s_jk + c_i s_jk, s trace-free in jk
template<class T> inline void stf3(const T& a, const T* c, const T gs[3][6], const T* s, T* o)
{
    T A[3][6];
    for (int i = 0; i < 3; ++i) for (int m = 0; m < 6; ++m) A[i][m] = a*gs[i][m] + c[i]*s[m];
    T t[3];                                                              // (1/5) S_iik, S_iik = 2/3 A_iik
    for (int k = 0; k < 3; ++k) t[k] = (A[0][SY[0][k]] + A[1][SY[1][k]] + A[2][SY[2][k]])*(2.0/15.0);
    for (int n = 0; n < 10; ++n)
    {
        const int i = S3I[n], j = S3J[n], k = S3K[n];
        o[n] = (A[i][SY[j][k]] + A[j][SY[i][k]] + A[k][SY[i][j]])*(1.0/3.0);
        if (i == j) o[n] -= t[k];
        if (i == k) o[n] -= t[j];
        if (j == k) o[n] -= t[i];
    }
}

// The variants of the closure compared by Timokhin, Struchtrup, Kokhanchik & Bondar, Phys. Fluids 29 (2017) 037105,
// with their equation numbers. sN = -2 mu stf(d_i u_j), qN = -15/4 mu d_i theta (Navier-Stokes and Fourier):
//   2003   (11)-(13)  m     = 8/15 stf(sigma qN)/p + 4/5 stf(q sN)/p - 2 mu theta stf d(sigma/p) [+ 2 mu/(p rho) stf(sigma div sigma)]
//                     R     = 24/7 stf(sigma sN)/rho + 64/25 stf(q qN)/p - 24/5 mu theta stf d(q/p)
//                             [+ 24/5 mu/(p rho) stf(q div sigma) + 4 mu/(p rho) sigma (div q + sigma:du)]
//                     Delta = 6 sigma:sN/rho + 56/5 q.qN/p - 12 mu theta div(q/p) [+ 12 mu/(p rho) q.div sigma]
//                     the terms in brackets are of fourth order in the Knudsen number; restricted: without them
//   2005   (14)-(16)  2003 restricted with - 4/7 stf(sigma sigma)/rho in R and - sigma:sigma/rho in Delta
//   2008   (17)-(19)  the products with 20/7 and 5 in the place of 24/7 and 6, derivatives of sigma and q alone;
//                     without NSF: sigma and q in the place of sN and qN
//   2013   (20)-(22)  2008 without NSF, with the derivatives of sigma/p and q/p (Rana et al. 2013)
//   linear (10)       the derivatives of sigma and q alone
struct Variant
{
    bool nsf = false, kn4 = false, pressure = true, products = true;
    double sR = 20.0/7.0, sD = 5.0, ssR = 0.0, ssD = 0.0;
    // relaxation rates of m, R and Delta over those of Maxwell molecules (3/2, 7/6, 2/3 times p/mu); the model of Shakhov
    // relaxes them all with p/mu
    double fm = 1.0, fR = 1.0, fD = 1.0;
    void shakhov() { fm = 1.5; fR = 7.0/6.0; fD = 2.0/3.0; }
    static bool find(const std::string& R13name, Variant& v)       // R13-2003, R13-2003restricted, R13-2005, ...
    {
        const std::string name = R13name.compare(0, 4, "R13-") ? R13name : R13name.substr(4);
        v = Variant();
        if (name == "2013") return true;
        if (name == "linear") { v.pressure = v.products = false; return true; }
        if (name == "2008") { v.pressure = false; return true; }
        if (name == "2008NSF") { v.pressure = false; v.nsf = true; return true; }
        v.nsf = true; v.sR = 24.0/7.0; v.sD = 6.0;
        if (name == "2005") { v.ssR = -4.0/7.0; v.ssD = -1.0; return true; }
        if (name == "2003restricted") return true;
        v.kn4 = true;
        return name == "2003";
    }
};

// symmetric trace-free part of a_i s_jk
template<class T> inline void stfOuter(const T* a, const T* s, T* o)
{
    T A[3][6], t[3];
    for (int i = 0; i < 3; ++i) for (int m = 0; m < 6; ++m) A[i][m] = a[i]*s[m];
    for (int k = 0; k < 3; ++k) t[k] = (A[0][SY[0][k]] + A[1][SY[1][k]] + A[2][SY[2][k]])*(2.0/15.0);
    for (int n = 0; n < 10; ++n)
    {
        const int i = S3I[n], j = S3J[n], k = S3K[n];
        o[n] = (A[i][SY[j][k]] + A[j][SY[i][k]] + A[k][SY[i][j]])*(1.0/3.0);
        if (i == j) o[n] -= t[k];
        if (i == k) o[n] -= t[j];
        if (j == k) o[n] -= t[i];
    }
}

template<class T> inline Closure<T> closureMaxwell(const State<T>& s, const Grad<T>& g, const T& mu, const Variant& var)
{
    Closure<T> o;
    const T ir = 1.0/s.r, ip = ir/s.th, k = mu*ip;                       // mu/p
    T gp[3], c[3], sN[6], qN[3], a[3][3];
    if (!var.products)
    {
        for (int i = 0; i < 3; ++i) c[i] = T(0);
        stf3(T(-2.0*k*s.th), c, g.s, s.s, o.m);
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) a[i][j] = -4.8*k*s.th*g.q[i][j];
        stf2(a, o.R);
        o.D = 2.5*(a[0][0] + a[1][1] + a[2][2]);
        return o;
    }
    for (int i = 0; i < 3; ++i) gp[i] = var.pressure ? T((s.th*g.r[i] + s.r*g.th[i])*ir) : T(0);      // d_i p/rho
    if (var.nsf)
    {
        for (int i = 0; i < 3; ++i) { qN[i] = -3.75*mu*g.th[i]; for (int j = 0; j < 3; ++j) a[i][j] = -2.0*mu*g.u[i][j]; }
        stf2(a, sN);
    }
    else { for (int i = 0; i < 3; ++i) qN[i] = s.q[i]; for (int i = 0; i < 6; ++i) sN[i] = s.s[i]; }
    // m: -2 mu/p (theta d_i sigma_jk - sigma_jk d_i p/rho) + sigma_jk (8/15 qN_i)/p + 4/5 q_i sN_jk/p
    for (int i = 0; i < 3; ++i) c[i] = 2.0*k*gp[i] + (8.0/15.0)*ip*qN[i];
    T ds[3];
    if (var.kn4)
        for (int i = 0; i < 3; ++i)
        {
            ds[i] = g.s[0][SY[i][0]] + g.s[1][SY[i][1]] + g.s[2][SY[i][2]];
            c[i] += 2.0*k*ir*ds[i];
        }
    stf3(T(-2.0*k*s.th), c, g.s, s.s, o.m);
    T h[3], w[10];
    for (int i = 0; i < 3; ++i) h[i] = 0.8*ip*s.q[i];
    stfOuter(h, sN, w);
    for (int i = 0; i < 10; ++i) o.m[i] += w[i];
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
    {
        const T sn = s.s[SY[i][0]]*sN[SY[0][j]] + s.s[SY[i][1]]*sN[SY[1][j]] + s.s[SY[i][2]]*sN[SY[2][j]];
        a[i][j] = -4.8*k*(s.th*g.q[i][j] - s.q[j]*gp[i]) + 2.56*ip*s.q[i]*qN[j] + var.sR*ir*sn;
        if (var.ssR != 0.0)
        {
            const T ss = s.s[SY[i][0]]*s.s[SY[0][j]] + s.s[SY[i][1]]*s.s[SY[1][j]] + s.s[SY[i][2]]*s.s[SY[2][j]];
            a[i][j] += var.ssR*ir*ss;
        }
        if (var.kn4) a[i][j] += 4.8*k*ir*s.q[i]*ds[j];
    }
    stf2(a, o.R);
    auto dd = [](const T* x, const T* y) { return T(x[0]*y[0] + x[3]*y[3] + x[5]*y[5] + 2.0*(x[1]*y[1] + x[2]*y[2] + x[4]*y[4])); };
    const T dq = g.q[0][0] + g.q[1][1] + g.q[2][2];
    o.D = -12.0*k*(s.th*dq - (s.q[0]*gp[0] + s.q[1]*gp[1] + s.q[2]*gp[2])) + 11.2*ip*(s.q[0]*qN[0] + s.q[1]*qN[1] + s.q[2]*qN[2])
        + var.sD*ir*dd(s.s, sN);
    if (var.ssD != 0.0) o.D += var.ssD*ir*dd(s.s, s.s);
    if (var.kn4)
    {
        T sdu(0);
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) sdu += s.s[SY[i][j]]*g.u[i][j];
        const T f = 4.0*k*ir*(dq + sdu);
        for (int i = 0; i < 6; ++i) o.R[i] += f*s.s[i];
        o.D += 12.0*k*ir*(s.q[0]*ds[0] + s.q[1]*ds[1] + s.q[2]*ds[2]);
    }
    return o;
}

template<class T> inline Closure<T> closure(const State<T>& s, const Grad<T>& g, const T& mu, const Variant& var)
{
    Closure<T> o = closureMaxwell(s, g, mu, var);
    if (var.fm != 1.0) for (int i = 0; i < 10; ++i) o.m[i] = var.fm*o.m[i];
    if (var.fR != 1.0) for (int i = 0; i < 6; ++i) o.R[i] = var.fR*o.R[i];
    if (var.fD != 1.0) o.D = var.fD*o.D;
    return o;
}

// Fluxes that a face gets in the split of Gu & Emerson: a part from the compact gradient on the face plus the
// average of what the cells have beyond that part.
template<class T> struct Split { T s[6], q[3]; Closure<T> c; };

template<class T> inline void gradientParts(const State<T>& s, const Grad<T>& g, const T& mu, Split<T>& o)
{
    const T ir = 1.0/s.r, k = mu*ir;
    T a[3][3], c[3];
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) a[i][j] = -2.0*mu*g.u[i][j];
    stf2(a, o.s);
    for (int i = 0; i < 3; ++i)
    {
        o.q[i] = -3.75*mu*g.th[i];
        c[i] = 2.0*k*g.r[i]*ir;
    }
    stf3(T(-2.0*k), c, g.s, s.s, o.c.m);
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) a[i][j] = -4.8*k*(g.q[i][j] - s.q[j]*g.r[i]*ir);
    stf2(a, o.c.R);
    o.c.D = 2.5*(a[0][0] + a[1][1] + a[2][2]);
}

// flux of the 13 balance laws through a face with the unit normal n; vn: the volume flux
template<class T> inline State<T> flux(const State<T>& s, const Split<T>& f, const T& vn, const double* n)
{
    State<T> o;
    const T mass = s.r*vn, p = s.r*s.th;
    T sn[3];
    for (int i = 0; i < 3; ++i) sn[i] = f.s[SY[i][0]]*n[0] + f.s[SY[i][1]]*n[1] + f.s[SY[i][2]]*n[2];
    o.r = mass;
    T e = mass*(2.5*s.th + 0.5*(s.u[0]*s.u[0] + s.u[1]*s.u[1] + s.u[2]*s.u[2]));
    for (int i = 0; i < 3; ++i)
    {
        o.u[i] = mass*s.u[i] + sn[i] + p*n[i];
        e += sn[i]*s.u[i] + f.q[i]*n[i];
        o.q[i] = vn*s.q[i] + 0.5*(f.c.R[SY[i][0]]*n[0] + f.c.R[SY[i][1]]*n[1] + f.c.R[SY[i][2]]*n[2]) + f.c.D*(n[i]/6.0);
    }
    o.th = e;
    for (int i = 0; i < 3; ++i) for (int j = i; j < 3; ++j)
        o.s[SY[i][j]] = vn*s.s[SY[i][j]] + f.c.m[SY3[i][j][0]]*n[0] + f.c.m[SY3[i][j][1]]*n[1] + f.c.m[SY3[i][j][2]]*n[2];
    return o;
}

// what the balances of stress and heat flux hold besides the fluxes (left-hand sides)
template<class T> inline void relaxation(const State<T>& s, const Grad<T>& g, const Closure<T>& c, const T& mu, T* rq, T* rs)
{
    const T p = s.r*s.th, pm = p/mu, ir = 1.0/s.r, dv = g.u[0][0] + g.u[1][1] + g.u[2][2];
    T gd[3], ds[3], a[3][3], e[6], w[6];
    for (int i = 0; i < 3; ++i)
    {
        ds[i] = g.s[0][SY[i][0]] + g.s[1][SY[i][1]] + g.s[2][SY[i][2]];
        gd[i] = (s.th*g.r[i] + s.r*g.th[i] + ds[i])*ir;
    }
    for (int i = 0; i < 3; ++i)
    {
        T x(0), y(0), st(0), sg(0), mg(0);
        for (int j = 0; j < 3; ++j)
        {
            T z(0);
            for (int k = 0; k < 3; ++k)
            {
                z += s.s[SY[k][i]]*g.u[k][j];
                mg += c.m[SY3[i][j][k]]*g.u[k][j];
            }
            a[i][j] = -0.8*g.q[i][j] - 2.0*z;
            x += s.q[j]*g.u[j][i];
            y += s.q[j]*g.u[i][j];
            st += s.s[SY[i][j]]*g.th[j];
            sg += s.s[SY[i][j]]*gd[j];
        }
        rq[i] = (2.0/3.0)*pm*s.q[i] + 2.5*p*g.th[i]
              - (-3.5*st - s.th*ds[i] + sg - 0.4*(3.5*x + y + s.q[i]*dv) - mg);
    }
    stf2(a, e);
    stf2(g.u, w);
    for (int m = 0; m < 6; ++m) rs[m] = pm*s.s[m] + 2.0*p*w[m] - e[m];
}

// the balances of stress and heat flux without the fluxes and the acceleration in those of momentum and energy
template<class T> inline State<T> sources(const State<T>& s, const Grad<T>& g, const Closure<T>& c, const T& mu, const double* force)
{
    T rq[3], rs[6];
    relaxation(s, g, c, mu, rq, rs);
    State<T> a;
    a.r = T(0); a.th = T(0);
    for (int i = 0; i < 3; ++i) { a.u[i] = -s.r*force[i]; a.th -= s.r*force[i]*s.u[i]; a.q[i] = rq[i]; }
    for (int i = 0; i < 6; ++i) a.s[i] = rs[i];
    return a;
}

// ---- sums over the parts of a split
template<class T> inline void remainder(const State<T>& s, const Closure<T>& c, const Split<T>& gp, Split<T>& r)
{
    for (int i = 0; i < 6; ++i) { r.s[i] = s.s[i] - gp.s[i]; r.c.R[i] = c.R[i] - gp.c.R[i]; }
    for (int i = 0; i < 3; ++i) r.q[i] = s.q[i] - gp.q[i];
    for (int i = 0; i < 10; ++i) r.c.m[i] = c.m[i] - gp.c.m[i];
    r.c.D = c.D - gp.c.D;
}
template<class T> inline void remainderClosure(const Split<T>& gp, Split<T>& r)
{
    for (int i = 0; i < 6; ++i) r.c.R[i] -= gp.c.R[i];
    for (int i = 0; i < 10; ++i) r.c.m[i] -= gp.c.m[i];
    r.c.D -= gp.c.D;
}
template<class T> inline void moments(const State<T>& s, Split<T>& r)
{
    for (int i = 0; i < 6; ++i) r.s[i] = s.s[i];
    for (int i = 0; i < 3; ++i) r.q[i] = s.q[i];
}
// f <- phi f + w a + w1 b for the moments, f + w a + w1 b for the closure
template<class T> inline void addMean(Split<T>& f, double phi, double w, const Split<T>& a, double w1, const Split<T>& b)
{
    for (int i = 0; i < 6; ++i)
    {
        if (phi == 1.0) f.s[i] += w*a.s[i] + w1*b.s[i]; else f.s[i] = phi*f.s[i] + w*a.s[i] + w1*b.s[i];
        f.c.R[i] += w*a.c.R[i] + w1*b.c.R[i];
    }
    for (int i = 0; i < 3; ++i) { if (phi == 1.0) f.q[i] += w*a.q[i] + w1*b.q[i]; else f.q[i] = phi*f.q[i] + w*a.q[i] + w1*b.q[i]; }
    for (int i = 0; i < 10; ++i) f.c.m[i] += w*a.c.m[i] + w1*b.c.m[i];
    f.c.D += w*a.c.D + w1*b.c.D;
}
template<class T> inline Closure<T> combine(double a, const Closure<T>& x, double b, const Closure<T>& y)
{
    Closure<T> o;
    for (int i = 0; i < 10; ++i) o.m[i] = a*x.m[i] + b*y.m[i];
    for (int i = 0; i < 6; ++i) o.R[i] = a*x.R[i] + b*y.R[i];
    o.D = a*x.D + b*y.D;
    return o;
}

// ---------------------------------------------------------------------------------------------------------------
// Walls. Frame: n from the wall into the gas, a, b two tangents; V = u_t - u_w; fac = sqrt(2/(pi theta)) chi/(2 - chi).
//   u_n = 0
//   sigma_na = -fac [ Pe V_a + q_a/5 + m_nna/2 ]
//   q_n      =  fac [ 2 Pe (theta_w - theta) - theta sigma_nn/2 - 5/28 R_nn - Delta/15 + Pe V^2/2 ]
//   R_na     =  fac [ Pe V_a (7 theta - 6 theta_w - V^2) - 11/5 theta q_a - theta m_nna/2 ]
//   m_nnn    =  fac [ 2/5 Pe (theta - theta_w) - 7/5 theta sigma_nn - R_nn/14 + Delta/75 - 3/5 Pe V^2 ]
//   m_nab    =  fac [ Pe V_a V_b - theta sigma_ab - R_ab/14
//                     + delta_ab (-Pe (theta - theta_w)/5 + theta sigma_nn/5 - Delta/150 - Pe V^2/5) ]
// The last one is the condition of the planar code written for two tangents; its trace is -m_nnn.
//   Pe = rho theta + sigma_nn/2 - R_nn/(28 theta) - Delta/(120 theta)
// is what Maxwell's boundary condition gives. The planar code (after Rana et al. 2013) has sigma_tt, R_tt in the place
// of sigma_nn, R_nn; tangentialPe selects that form, in planar flow only.
template<class T> inline T dot(const T* a, const double* n) { return a[0]*n[0] + a[1]*n[1] + a[2]*n[2]; }
template<class T> inline T proj2(const T* a, const double* x, const double* y)
{
    T r(0);
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) r += a[SY[i][j]]*(x[i]*y[j]);
    return r;
}
template<class T> inline T proj3(const T* a, const double* x, const double* y, const double* z)
{
    T r(0);
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) for (int k = 0; k < 3; ++k) r += a[SY3[i][j][k]]*(x[i]*y[j]*z[k]);
    return r;
}

//
// The higher moments in these conditions (m_nna, R_nn, Delta, R_ab) are of higher order in the Knudsen number. With their
// coefficients changed so that the wall produces entropy in every linear state (Onsager's relations: Rana & Struchtrup,
// Phys. Fluids 28 (2016) 027105; the values of Theisen & Torrilhon, ACM Trans. Math. Softw. 47 (2021) 17) the linear
// equations are stable with these walls:
struct WallCoefficients
{
    double mS = 0.5, mR = -0.5, Rq = 5.0/28.0, Dq = 1.0/15.0, Rm = -1.0/14.0, Dm = 1.0/75.0, Rt = 1.0/14.0;       // Maxwell
    static WallCoefficients onsager() { WallCoefficients c; c.mS = 1.0; c.mR = 1.0; c.Rq = 0.4; c.Dq = 2.0/15.0; c.Rm = 2.0/25.0; c.Dm = 2.0/75.0; c.Rt = 0.0; return c; }
};
struct WallData { double Tw = 1.0, chi = 1.0, uw[3] = {0, 0, 0}; bool tangentialPe = false; WallCoefficients k; };

// DIM 3: nine rows, DIM 2: six rows: u_n | slip (1 or 2) | jump | R_na (1 or 2) | m_nnn | m_naa (and m_nab)
template<int DIM, class T>
inline int wallRows(const State<T>& s, const Closure<T>& c, const double* n, const double tg[2][3], const WallData& w, T* res)
{
    using std::sqrt;
    const T& th = s.th;
    T ur[3];
    for (int i = 0; i < 3; ++i) ur[i] = s.u[i] - w.uw[i];
    T V[2] = {T(0), T(0)}, V2(0);
    for (int a = 0; a < DIM - 1; ++a) { V[a] = dot(ur, tg[a]); V2 += V[a]*V[a]; }
    const T qn = dot(s.q, n), snn = proj2(s.s, n, n), Rnn = proj2(c.R, n, n), &D = c.D;
    const T sp = w.tangentialPe ? proj2(s.s, tg[0], tg[0]) : snn, Rp = w.tangentialPe ? proj2(c.R, tg[0], tg[0]) : Rnn;
    const T Pe = s.r*th + 0.5*sp - Rp/(28.0*th) - D/(120.0*th);
    const T fac = sqrt(2.0/(3.14159265358979323846*th))*(w.chi/(2.0 - w.chi));
    int k = 0;
    res[k++] = dot(ur, n);
    T mnna[2], qa[2];
    for (int a = 0; a < DIM - 1; ++a)
    {
        qa[a] = dot(s.q, tg[a]);
        mnna[a] = proj3(c.m, n, n, tg[a]);
        res[k++] = proj2(s.s, n, tg[a]) + fac*(Pe*V[a] + qa[a]*0.2 + w.k.mS*mnna[a]);
    }
    res[k++] = qn - fac*(2.0*Pe*(w.Tw - th) - 0.5*th*snn - w.k.Rq*Rnn - w.k.Dq*D + 0.5*Pe*V2);
    for (int a = 0; a < DIM - 1; ++a)
        res[k++] = proj2(c.R, n, tg[a]) - fac*(Pe*V[a]*(7.0*th - 6.0*w.Tw - V2) - 2.2*th*qa[a] + w.k.mR*th*mnna[a]);
    res[k++] = proj3(c.m, n, n, n) - fac*(0.4*Pe*(th - w.Tw) - 1.4*th*snn + w.k.Rm*Rnn + w.k.Dm*D - 0.6*Pe*V2);
    const T x = -0.2*Pe*(th - w.Tw) + 0.2*th*snn - 0.5*(w.k.Rm + w.k.Rt)*Rnn - 0.5*w.k.Dm*D - 0.2*Pe*V2;
    res[k++] = proj3(c.m, n, tg[0], tg[0]) - fac*(Pe*V[0]*V[0] - th*proj2(s.s, tg[0], tg[0]) - w.k.Rt*proj2(c.R, tg[0], tg[0]) + x);
    if (DIM == 3)
        res[k++] = proj3(c.m, n, tg[0], tg[1]) - fac*(Pe*V[0]*V[1] - th*proj2(s.s, tg[0], tg[1]) - w.k.Rt*proj2(c.R, tg[0], tg[1]));
    return k;
}

// mirror image at a plane with the unit normal n
template<class T> inline void mirrorV(T* a, const double* n)
{
    const T k = 2.0*dot(a, n);
    for (int i = 0; i < 3; ++i) a[i] -= k*n[i];
}
template<class T> inline void mirrorS(T* a, const double* n)
{
    double H[3][3];
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) H[i][j] = (i == j ? 1.0 : 0.0) - 2.0*n[i]*n[j];
    T b[3][3], o[6];
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) b[i][j] = H[i][0]*a[SY[0][j]] + H[i][1]*a[SY[1][j]] + H[i][2]*a[SY[2][j]];
    for (int i = 0; i < 3; ++i) for (int j = i; j < 3; ++j) o[SY[i][j]] = b[i][0]*H[0][j] + b[i][1]*H[1][j] + b[i][2]*H[2][j];
    for (int m = 0; m < 6; ++m) a[m] = o[m];
}
template<class T> inline void mirrorM(T* a, const double* n)
{
    double H[3][3];
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) H[i][j] = (i == j ? 1.0 : 0.0) - 2.0*n[i]*n[j];
    T o[10];
    for (int m = 0; m < 10; ++m)
    {
        T r(0);
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) for (int k = 0; k < 3; ++k)
            r += a[SY3[i][j][k]]*(H[S3I[m]][i]*H[S3J[m]][j]*H[S3K[m]][k]);
        o[m] = r;
    }
    for (int m = 0; m < 10; ++m) a[m] = o[m];
}
template<class T> inline State<T> mirror(State<T> s, const double* n) { mirrorV(s.u, n); mirrorV(s.q, n); mirrorS(s.s, n); return s; }
template<class T> inline Split<T> mirror(Split<T> f, const double* n)
{
    mirrorS(f.s, n); mirrorV(f.q, n); mirrorM(f.c.m, n); mirrorS(f.c.R, n);
    return f;
}

template<class T> inline T viscosity(double mu0, double omega, const T& th)
{
    using std::pow;
    return omega == 1.0 ? T(mu0*th) : T(mu0*pow(th, omega));
}

} // namespace r13

#endif
