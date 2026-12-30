/*---------------------------------------------------------------------------*\
  momentFoam: the nonlinear R26 equations at one point, in three dimensions.

  Twenty-six unknowns: rho, u_i, theta = R T, q_i, sigma_ij, R_ij (trace-free), m_ijk (trace-free), Delta. The equations
  are those of Gu & Emerson, J. Fluid Mech. 636 (2009) 177, for Maxwell molecules, with their closure for the moments
  phi_ijkl, psi_ijk and Omega_i:

    phi   = stf[ -4 mu/C1 d_l(m_ijk/rho) - 12 mu/C1 (sigma_ij/rho + R_ij/(7 p)) d_l u_k + 4 mu/C1 m_ijk/(p rho) d_n sigma_ln
                 - C2/C1 sigma_ij sigma_kl/rho ]                                                             (their eq. 23)
    psi   = stf[ -27/7 mu/Y1 (d_k(R_ij/rho) + (R_ij + 7 theta sigma_ij) d_k theta/p - R_ij d_l sigma_kl/(p rho)) ... ]   (25)
    Omega = -7/3 mu d_i(Delta/rho) - 4 mu d_k(R_ik/rho) ...                                                   (26)

  Written out in closure(). Coefficients: C1 2.097, C2 0.291, Y1 1.698, Y2 1.203, Y3 0.854.

  Storage as in kernels.H; symmetric tensors of rank 4: the fifteen components with i <= j <= k <= l. Gradients: derivative
  first.
\*---------------------------------------------------------------------------*/
#ifndef R26_KERNELS_H
#define R26_KERNELS_H

#include "kernels.H"
#include "ports.H"

namespace r26
{

using r13::Pack; using r13::allPositive;
using r13::SY; using r13::SY3; using r13::S3I; using r13::S3J; using r13::S3K;
using r13::stf2; using r13::stf3; using r13::stfOuter; using r13::dot; using r13::proj2; using r13::proj3;
using r13::mirrorV; using r13::mirrorS; using r13::mirrorM; using r13::viscosity;

constexpr int S4[15][4] =
{
    {0,0,0,0}, {0,0,0,1}, {0,0,0,2}, {0,0,1,1}, {0,0,1,2}, {0,0,2,2}, {0,1,1,1}, {0,1,1,2}, {0,1,2,2}, {0,2,2,2},
    {1,1,1,1}, {1,1,1,2}, {1,1,2,2}, {1,2,2,2}, {2,2,2,2}
};
constexpr int SY4[3][3][3][3] =
{
    {{{0, 1, 2}, {1, 3, 4}, {2, 4, 5}}, {{1, 3, 4}, {3, 6, 7}, {4, 7, 8}}, {{2, 4, 5}, {4, 7, 8}, {5, 8, 9}}},
    {{{1, 3, 4}, {3, 6, 7}, {4, 7, 8}}, {{3, 6, 7}, {6, 10, 11}, {7, 11, 12}}, {{4, 7, 8}, {7, 11, 12}, {8, 12, 13}}},
    {{{2, 4, 5}, {4, 7, 8}, {5, 8, 9}}, {{4, 7, 8}, {7, 11, 12}, {8, 12, 13}}, {{5, 8, 9}, {8, 12, 13}, {9, 13, 14}}}
};

template<class T> struct State { T r, u[3], th, q[3], s[6], R[6], m[10], D; };
template<class T> struct Grad { T r[3], u[3][3], th[3], q[3][3], s[3][6], R[3][6], m[3][10], D[3]; };                // d_i first
template<class T> struct Closure { T f[15], y[10], o[3]; };                                                    // phi, psi, Omega

// Packing of the unknowns. Three dimensions: rho u(3) theta q(3) sigma(xx xy xz yy yz) R(xx xy xz yy yz)
// m(xxx xxy xxz xyy xyz yyy yyz) Delta. Planar flow: rho u(2) theta q(2) sigma(xx xy yy) R(xx xy yy) m(xxx xxy xyy yyy) Delta.
template<int DIM> struct Vars;
template<> struct Vars<3>
{
    enum { NV = 26, iU = 1, iT = 4, iQ = 5, iS = 8, iR = 13, iM = 18, iD = 25 };
    template<class T> static inline State<T> state(const T* x)
    {
        State<T> a;
        a.r = x[0]; a.th = x[4]; a.D = x[25];
        for (int i = 0; i < 3; ++i) { a.u[i] = x[1 + i]; a.q[i] = x[5 + i]; }
        for (int i = 0; i < 5; ++i) { a.s[i] = x[8 + i]; a.R[i] = x[13 + i]; }
        a.s[5] = -x[8] - x[11]; a.R[5] = -x[13] - x[16];
        a.m[0] = x[18]; a.m[1] = x[19]; a.m[2] = x[20]; a.m[3] = x[21]; a.m[4] = x[22]; a.m[6] = x[23]; a.m[7] = x[24];
        a.m[5] = -x[18] - x[21]; a.m[8] = -x[19] - x[23]; a.m[9] = -x[20] - x[24];
        return a;
    }
    template<class T> static inline void put(const State<T>& a, T* x)
    {
        x[0] = a.r; x[4] = a.th; x[25] = a.D;
        for (int i = 0; i < 3; ++i) { x[1 + i] = a.u[i]; x[5 + i] = a.q[i]; }
        for (int i = 0; i < 5; ++i) { x[8 + i] = a.s[i]; x[13 + i] = a.R[i]; }
        x[18] = a.m[0]; x[19] = a.m[1]; x[20] = a.m[2]; x[21] = a.m[3]; x[22] = a.m[4]; x[23] = a.m[6]; x[24] = a.m[7];
    }
};
template<> struct Vars<2>
{
    enum { NV = 17, iU = 1, iT = 3, iQ = 4, iS = 6, iR = 9, iM = 12, iD = 16 };
    template<class T> static inline State<T> state(const T* x)
    {
        State<T> a;
        const T z(0);
        a.r = x[0]; a.u[0] = x[1]; a.u[1] = x[2]; a.u[2] = z; a.th = x[3];
        a.q[0] = x[4]; a.q[1] = x[5]; a.q[2] = z;
        a.s[0] = x[6]; a.s[1] = x[7]; a.s[2] = z; a.s[3] = x[8]; a.s[4] = z; a.s[5] = -x[6] - x[8];
        a.R[0] = x[9]; a.R[1] = x[10]; a.R[2] = z; a.R[3] = x[11]; a.R[4] = z; a.R[5] = -x[9] - x[11];
        a.m[0] = x[12]; a.m[1] = x[13]; a.m[2] = z; a.m[3] = x[14]; a.m[4] = z; a.m[5] = -x[12] - x[14];
        a.m[6] = x[15]; a.m[7] = z; a.m[8] = -x[13] - x[15]; a.m[9] = z;
        a.D = x[16];
        return a;
    }
    template<class T> static inline void put(const State<T>& a, T* x)
    {
        x[0] = a.r; x[1] = a.u[0]; x[2] = a.u[1]; x[3] = a.th; x[4] = a.q[0]; x[5] = a.q[1];
        x[6] = a.s[0]; x[7] = a.s[1]; x[8] = a.s[3]; x[9] = a.R[0]; x[10] = a.R[1]; x[11] = a.R[3];
        x[12] = a.m[0]; x[13] = a.m[1]; x[14] = a.m[3]; x[15] = a.m[6]; x[16] = a.D;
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
            o.r[d] = a.r; o.th[d] = a.th; o.D[d] = a.D;
            for (int i = 0; i < 3; ++i) { o.u[d][i] = a.u[i]; o.q[d][i] = a.q[i]; }
            for (int i = 0; i < 6; ++i) { o.s[d][i] = a.s[i]; o.R[d][i] = a.R[i]; }
            for (int i = 0; i < 10; ++i) o.m[d][i] = a.m[i];
        }
        else
        {
            o.r[d] = T(0); o.th[d] = T(0); o.D[d] = T(0);
            for (int i = 0; i < 3; ++i) { o.u[d][i] = T(0); o.q[d][i] = T(0); }
            for (int i = 0; i < 6; ++i) { o.s[d][i] = T(0); o.R[d][i] = T(0); }
            for (int i = 0; i < 10; ++i) o.m[d][i] = T(0);
        }
    }
    return o;
}

// traces out of a symmetric tensor of rank 3 and 4
template<class T> inline void traceFree3(T* S)
{
    T t[3];
    for (int k = 0; k < 3; ++k) t[k] = (S[SY3[0][0][k]] + S[SY3[1][1][k]] + S[SY3[2][2][k]])*0.2;
    for (int n = 0; n < 10; ++n)
    {
        const int i = S3I[n], j = S3J[n], k = S3K[n];
        if (i == j) S[n] -= t[k];
        if (i == k) S[n] -= t[j];
        if (j == k) S[n] -= t[i];
    }
}
template<class T> inline void traceFree4(T* S)
{
    T t[6];
    constexpr int I[6] = {0, 0, 0, 1, 1, 2}, J[6] = {0, 1, 2, 1, 2, 2};
    for (int n = 0; n < 6; ++n) t[n] = S[SY4[0][0][I[n]][J[n]]] + S[SY4[1][1][I[n]][J[n]]] + S[SY4[2][2][I[n]][J[n]]];
    const T t4 = (t[0] + t[3] + t[5])*(1.0/35.0);
    for (int n = 0; n < 6; ++n) t[n] *= 1.0/7.0;
    for (int n = 0; n < 15; ++n)
    {
        const int i = S4[n][0], j = S4[n][1], k = S4[n][2], l = S4[n][3];
        if (i == j) S[n] -= t[SY[k][l]];
        if (i == k) S[n] -= t[SY[j][l]];
        if (i == l) S[n] -= t[SY[j][k]];
        if (j == k) S[n] -= t[SY[i][l]];
        if (j == l) S[n] -= t[SY[i][k]];
        if (k == l) S[n] -= t[SY[i][j]];
        const int c = (i == j && k == l) + (i == k && j == l) + (i == l && j == k);
        if (c) S[n] += double(c)*t4;
    }
}
// S += symmetric part of sum_f m_abf W[f][e]
template<class T> inline void addContracted(const T* m, const T W[3][3], T* S)
{
    T X[6][3];                                                          // X_ab,e = m_abf W_fe
    constexpr int I[6] = {0, 0, 0, 1, 1, 2}, J[6] = {0, 1, 2, 1, 2, 2};
    for (int n = 0; n < 6; ++n) for (int e = 0; e < 3; ++e)
        X[n][e] = m[SY3[I[n]][J[n]][0]]*W[0][e] + m[SY3[I[n]][J[n]][1]]*W[1][e] + m[SY3[I[n]][J[n]][2]]*W[2][e];
    for (int n = 0; n < 10; ++n)
    {
        const int i = S3I[n], j = S3J[n], k = S3K[n];
        S[n] += (X[SY[i][j]][k] + X[SY[i][k]][j] + X[SY[j][k]][i])*(1.0/3.0);
    }
}

// Collision term: closure coefficients, and the rates of the balances of m, R and Delta in units of p/mu with the products
// of the stress in the last two. Maxwell molecules (Gu & Emerson), or the relaxation model of Shakhov, in which every
// moment but the heat flux decays at the rate p/mu
struct Coefficients
{
    double C1 = 2.097, C2 = 0.291, Y1 = 1.698, Y2 = 1.203, Y3 = 0.854, O1 = 1.0, O2 = 2.0/15.0;
    double q = 2.0/3.0, m = 1.5, R = 7.0/6.0, Rs = 2.0/3.0, D = 2.0/3.0, Ds = 2.0/3.0;
    double divm = 2.0;                                  // of theta d_k m_ijk in the balance of R. -2, a wrong sign, gives the curves of
                                                        // Gu & Emerson for Couette and Poiseuille flow (Roohi, arXiv 2609.27892)
    void shakhov() { C1 = Y1 = O1 = m = R = D = 1.0; C2 = Y2 = Y3 = O2 = Rs = Ds = 0.0; }
    void bgk() { shakhov(); q = 1.0; }
};

template<class T> inline T double2(const T* a, const T* b) { return a[0]*b[0] + a[3]*b[3] + a[5]*b[5] + 2.0*(a[1]*b[1] + a[2]*b[2] + a[4]*b[4]); }

// nl: weight of the products in phi, psi and Omega; 0: only the gradients of m, R and Delta
template<class T> inline Closure<T> closure(const State<T>& s, const Grad<T>& g, const T& mu, const Coefficients& c, const T& nl = T(1.0))
{
    Closure<T> o;
    const T ir = 1.0/s.r, ip = ir/s.th, k = mu*ir, kp = mu*ip;
    T lr[3], ds[3], E[6];                                               // d_i ln rho, d_k sigma_ik, trace-free d_(i u_j)
    for (int i = 0; i < 3; ++i)
    {
        lr[i] = g.r[i]*ir;
        ds[i] = g.s[0][SY[i][0]] + g.s[1][SY[i][1]] + g.s[2][SY[i][2]];
    }
    stf2(g.u, E);
    const T dv = g.u[0][0] + g.u[1][1] + g.u[2][2], dq = g.q[0][0] + g.q[1][1] + g.q[2][2];
    const T heat = dq + double2(s.s, E);                                // d_k q_k + sigma_ij d_i u_j
    // phi, eq. (23)
    {
        const double a = 1.0/c.C1;
        T B[3][10], C[6];
        for (int d = 0; d < 3; ++d)
        {
            const T y = 4.0*a*k*(nl*ip*ds[d] + lr[d]);
            for (int n = 0; n < 10; ++n) B[d][n] = s.m[n]*y - 4.0*a*k*g.m[d][n];
        }
        for (int n = 0; n < 6; ++n) C[n] = (-12.0*a)*nl*(k*s.s[n] + (kp*(1.0/7.0))*s.R[n]);
        const T z = (-c.C2*a/3.0)*nl*ir;
        for (int n = 0; n < 15; ++n)
        {
            const int i = S4[n][0], j = S4[n][1], kk = S4[n][2], l = S4[n][3];
            const int ij = SY[i][j], kl = SY[kk][l], ik = SY[i][kk], jl = SY[j][l], il = SY[i][l], jk = SY[j][kk];
            o.f[n] = 0.25*(B[l][SY3[i][j][kk]] + B[kk][SY3[i][j][l]] + B[j][SY3[i][kk][l]] + B[i][SY3[j][kk][l]])
                   + (1.0/6.0)*(C[ij]*E[kl] + C[kl]*E[ij] + C[ik]*E[jl] + C[jl]*E[ik] + C[il]*E[jk] + C[jk]*E[il])
                   + z*(s.s[ij]*s.s[kl] + s.s[ik]*s.s[jl] + s.s[il]*s.s[jk]);
        }
        traceFree4(o.f);
    }
    // psi, eq. (25)
    {
        const double a = 1.0/c.Y1, b = 27.0/7.0*a;
        const T a1 = nl*a, b1 = nl*b;
        T h[3], w[10], W[3][3];
        for (int i = 0; i < 3; ++i) h[i] = b*(k*lr[i] - nl*kp*(g.th[i] - ir*ds[i]));
        stf3(T(-b*k), h, g.R, s.R, o.y);
        for (int i = 0; i < 3; ++i) h[i] = (-7.0*b1)*k*g.th[i] - (c.Y3*a1)*ir*s.q[i];
        stfOuter(h, s.s, w);
        for (int n = 0; n < 10; ++n) o.y[n] += w[n];
        for (int i = 0; i < 3; ++i) h[i] = (-108.0/5.0*a1)*k*s.q[i];
        stfOuter(h, E, w);
        const T z = a1*k*(4.0*dv + 6.0*ip*heat);
        for (int n = 0; n < 10; ++n) o.y[n] += w[n] + z*s.m[n];
        for (int f = 0; f < 3; ++f) for (int e = 0; e < 3; ++e) W[f][e] = (-6.0*a1)*k*(g.u[e][f] + g.u[f][e]) - (c.Y2*a1)*ir*s.s[SY[f][e]];
        for (int n = 0; n < 10; ++n) w[n] = T(0);
        addContracted(s.m, W, w);
        traceFree3(w);
        for (int n = 0; n < 10; ++n) o.y[n] += w[n];
    }
    // Omega, eq. (26)
    for (int a = 0; a < 3; ++a)
    {
        T l = (-7.0/3.0)*(g.D[a] - s.D*lr[a]), x = ((56.0/3.0)*ip*heat + (112.0/15.0)*dv)*s.q[a] + (7.0/3.0)*(s.D*ip)*(ds[a] - 2.0*s.r*g.th[a]), y(0);
        for (int b = 0; b < 3; ++b)
        {
            const int ab = SY[a][b];
            l -= 4.0*(g.R[b][ab] - s.R[ab]*lr[b]);
            x -= 11.2*s.q[b]*(g.u[b][a] + g.u[a][b]) + 14.0*(2.0*s.s[ab] + s.R[ab]*(ip*s.r))*g.th[b] - 4.0*ip*s.R[ab]*ds[b];
            y += 14.0*s.q[b]*s.s[ab];
            for (int e = 0; e < 3; ++e) { const T& m = s.m[SY3[a][b][e]]; x -= 8.0*m*g.u[e][b]; y += 5.0*m*s.s[SY[b][e]]; }
        }
        o.o[a] = (1.0/c.O1)*k*(l + nl*x) - (c.O2/c.O1)*nl*ir*y;
    }
    return o;
}

// What a face gets of stress, heat flux, m, R and Delta in the split of Gu & Emerson: a part from the compact gradient on the
// face plus the average of what the cells have beyond that part. phi, psi and Omega: the closure on the face itself.
template<class T> struct Split { T s[6], q[3], m[10], R[6], D; };

template<class T> inline void gradientParts(const State<T>& s, const Grad<T>& g, const T& mu, Split<T>& o)
{
    const T ir = 1.0/s.r, k = mu*ir;
    T a[3][3], c[3];
    stf2(g.u, o.s);
    for (int i = 0; i < 6; ++i) o.s[i] = -2.0*mu*o.s[i];
    for (int i = 0; i < 3; ++i) { o.q[i] = -3.75*mu*g.th[i]; c[i] = 2.0*k*g.r[i]*ir; }
    stf3(T(-2.0*k), c, g.s, s.s, o.m);
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) a[i][j] = -4.8*k*(g.q[i][j] - s.q[j]*g.r[i]*ir);
    stf2(a, o.R);
    o.D = 2.5*(a[0][0] + a[1][1] + a[2][2]);
}

// flux of the 26 balance laws through a face with the unit normal n; vn: the volume flux
template<class T> inline State<T> flux(const State<T>& s, const Split<T>& f, const Closure<T>& c, const T& vn, const double* n)
{
    State<T> o;
    const T mass = s.r*vn, p = s.r*s.th;
    T e = mass*(2.5*s.th + 0.5*(s.u[0]*s.u[0] + s.u[1]*s.u[1] + s.u[2]*s.u[2]));
    o.r = mass;
    for (int i = 0; i < 3; ++i)
    {
        const T sn = f.s[SY[i][0]]*n[0] + f.s[SY[i][1]]*n[1] + f.s[SY[i][2]]*n[2];
        o.u[i] = mass*s.u[i] + sn + p*n[i];
        e += sn*s.u[i] + f.q[i]*n[i];
        o.q[i] = vn*s.q[i] + 0.5*(f.R[SY[i][0]]*n[0] + f.R[SY[i][1]]*n[1] + f.R[SY[i][2]]*n[2]) + f.D*(n[i]/6.0);
    }
    o.th = e;
    const T on = c.o[0]*n[0] + c.o[1]*n[1] + c.o[2]*n[2];
    for (int i = 0; i < 3; ++i) for (int j = i; j < 3; ++j)
    {
        const int ij = SY[i][j];
        o.s[ij] = vn*s.s[ij] + f.m[SY3[i][j][0]]*n[0] + f.m[SY3[i][j][1]]*n[1] + f.m[SY3[i][j][2]]*n[2];
        // div psi + 2/5 stf(grad Omega)
        o.R[ij] = vn*s.R[ij] + c.y[SY3[i][j][0]]*n[0] + c.y[SY3[i][j][1]]*n[1] + c.y[SY3[i][j][2]]*n[2] + 0.2*(c.o[i]*n[j] + c.o[j]*n[i]);
        if (i == j) o.R[ij] -= (2.0/15.0)*on;
    }
    for (int a = 0; a < 10; ++a)
    {
        const int i = S3I[a], j = S3J[a], k = S3K[a];
        o.m[a] = vn*s.m[a] + c.f[SY4[i][j][k][0]]*n[0] + c.f[SY4[i][j][k][1]]*n[1] + c.f[SY4[i][j][k][2]]*n[2];
    }
    o.D = vn*s.D + on;
    return o;
}

// What the balances of heat flux, stress, m, R and Delta hold besides the fluxes above (left-hand sides); eqs. (7)-(10) and
// (16)-(21). f: phi in the cell. Written into q, s, m, R and D of o.
template<class T> inline void relaxation(const State<T>& s, const Grad<T>& g, const T* f, const T& mu, const Coefficients& K, State<T>& o)
{
    const T p = s.r*s.th, pm = p/mu, ir = 1.0/s.r, th = s.th;
    const T dv = g.u[0][0] + g.u[1][1] + g.u[2][2], dq = g.q[0][0] + g.q[1][1] + g.q[2][2];
    T lr[3], ds[3], gd[3], E[6], a[3][3], e[6];
    for (int i = 0; i < 3; ++i)
    {
        lr[i] = g.r[i]*ir;
        ds[i] = g.s[0][SY[i][0]] + g.s[1][SY[i][1]] + g.s[2][SY[i][2]];
        gd[i] = (s.th*g.r[i] + s.r*g.th[i] + ds[i])*ir;                 // (d_i p + d_k sigma_ik)/rho
    }
    stf2(g.u, E);
    const T ss = double2(s.s, s.s), heat = dq + double2(s.s, E);
    T sg[3][3], sl[3][3], Rg[3][3], Rl[3][3];                           // sigma_ki d_k u_j, sigma_ki d_j u_k, the same with R
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
    {
        T x(0), y(0), z(0), w(0);
        for (int k = 0; k < 3; ++k)
        {
            const T &S = s.s[SY[k][i]], &R = s.R[SY[k][i]];
            x += S*g.u[k][j]; y += S*g.u[j][k]; z += R*g.u[k][j]; w += R*g.u[j][k];
        }
        sg[i][j] = x; sl[i][j] = y; Rg[i][j] = z; Rl[i][j] = w;
    }
    // heat flux
    for (int i = 0; i < 3; ++i)
    {
        T x(0), y(0), st(0), sd(0), mg(0);
        for (int j = 0; j < 3; ++j)
        {
            x += s.q[j]*g.u[j][i]; y += s.q[j]*g.u[i][j];
            st += s.s[SY[i][j]]*g.th[j]; sd += s.s[SY[i][j]]*gd[j];
            for (int k = 0; k < 3; ++k) mg += s.m[SY3[i][j][k]]*g.u[k][j];
        }
        o.q[i] = K.q*pm*s.q[i] + 2.5*p*g.th[i] + 3.5*st + th*ds[i] - sd + 0.4*(3.5*x + y + s.q[i]*dv) + mg;
    }
    // stress
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) a[i][j] = 0.8*g.q[i][j] + 2.0*sg[i][j];
    stf2(a, e);
    for (int n = 0; n < 6; ++n) o.s[n] = pm*s.s[n] + 2.0*p*E[n] + e[n];
    // m: 3 p stf d_k(sigma_ij/rho) - 3 stf(sigma_ij d_l sigma_kl)/rho + 12/5 stf(q_i d_j u_k) + 3 stf(m_ijl d_l u_k) + 3/7 stf d_k R_ij
    {
        T c[3], w[10], W[3][3], z3[3];
        for (int i = 0; i < 3; ++i) { c[i] = -3.0*(th*g.r[i] + ds[i])*ir; z3[i] = T(0); }
        stf3(T(3.0*th), c, g.s, s.s, o.m);
        stf3(T(3.0/7.0), z3, g.R, s.R, w);
        for (int n = 0; n < 10; ++n) o.m[n] += w[n] + K.m*pm*s.m[n];
        for (int i = 0; i < 3; ++i) c[i] = 2.4*s.q[i];
        stfOuter(c, E, w);
        for (int l = 0; l < 3; ++l) for (int k = 0; k < 3; ++k) W[l][k] = 3.0*g.u[l][k];
        T S[10];
        for (int n = 0; n < 10; ++n) { o.m[n] += w[n]; S[n] = T(0); }
        addContracted(s.m, W, S);
        traceFree3(S);
        for (int n = 0; n < 10; ++n) o.m[n] += S[n];
    }
    // R
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
    {
        T s2(0);
        for (int k = 0; k < 3; ++k) s2 += s.s[SY[k][i]]*s.s[SY[j][k]];
        // 28/5 p d_j(q_i/rho) + 28/5 (q_i d_j theta - q_i d_k sigma_jk/rho) + ...
        a[i][j] = 5.6*(th*(g.q[j][i] - s.q[i]*lr[j]) + s.q[i]*(g.th[j] - ir*ds[j])) + K.Rs*(pm*ir)*s2 + 4.0*th*(sl[i][j] + sg[i][j])
                + 0.8*Rl[i][j] + 2.0*Rg[i][j] + (4.0/7.0)*Rg[i][j] - (8.0/35.0)*Rl[i][j];
    }
    stf2(a, e);
    const T k0 = -(14.0/3.0)*ir*heat - (8.0/3.0)*th*dv;
    for (int i = 0; i < 3; ++i) for (int j = i; j < 3; ++j)
    {
        const int ij = SY[i][j];
        T x(0);
        for (int k = 0; k < 3; ++k)
        {
            const T& m = s.m[SY3[i][j][k]];
            x += K.divm*th*g.m[k][SY3[i][j][k]] + m*(9.0*g.th[k] - 2.0*gd[k]);
            for (int l = 0; l < 3; ++l) x += 2.0*f[SY4[i][j][k][l]]*g.u[l][k];
        }
        o.R[ij] = (K.R*pm + (2.0/7.0)*dv)*s.R[ij] + e[ij] + k0*s.s[ij] + (14.0/15.0)*s.D*E[ij] + x;
    }
    // Delta
    {
        T x(0), y(0), z(0), w(0);
        for (int i = 0; i < 3; ++i)
        {
            x += s.q[i]*lr[i]; y += s.q[i]*ds[i]; z += s.q[i]*g.th[i];
            w += Rg[i][i];
        }
        const T sgu = sg[0][0] + sg[1][1] + sg[2][2];
        o.D = pm*(K.D*s.D + K.Ds*ir*ss) + 8.0*th*(dq - x) + 4.0*(2.0*th*sgu + w) - 8.0*ir*y + 20.0*z + (4.0/3.0)*s.D*dv;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Walls: Maxwell's boundary condition in three dimensions. Every moment that is odd in the normal velocity follows from
// the even ones, odd = chi/(2 - chi) sqrt(2/pi) [ what the molecules from the wall bring - what the even part of the gas has ],
// integrated with the distribution function that belongs to the 26 moments, phi, psi and Omega. In planar flow these are
// the conditions of Gu & Emerson, eqs. (32)-(34) and (C1)-(C8), solved for the odd moments, so that they hold for a
// specular wall (chi = 0) too. Frame: n from the wall into the gas, a, b two tangents. In units with rho theta = 1, theta = 1,
// V = u_t - u_w, t = theta_w:
//   Pe     = 1 + s_nn/2 - R_nn/28 - D/120 - f_nnnn/24                        (f = phi, y = psi, o = Omega)
//   s_na   = -Pe V_a - m_nna/2 - q_a/5 + y_nna/36 + o_a/280
//   q_n    = Pe (2 t + V^2/2) - 2 - 3/2 s_nn - 3/28 R_nn - D/20 + f_nnnn/6
//   m_nnn  = -Pe (2 t + 3 V^2)/5 + 2/5 - 6/5 s_nn - 3/35 R_nn + D/100 - 9/20 f_nnnn
//   m_naa  = Pe (t + 5 V_a^2 - V^2)/5 - 1/5 - s_aa + s_nn/10 - R_aa/14 + R_nn/140 - D/200 - f_nnaa/2 - f_nnnn/40
//   m_nab  = Pe V_a V_b - s_ab - R_ab/14 - f_nnab/2
//   R_na   = Pe V_a (7 - 6 t - V^2) - 11/5 q_a - m_nna/2 - 5/12 y_nna - 5/56 o_a
//   f_nnna = Pe V_a (4 t + 3 V^2)/7 - 9/7 m_nna + 12/35 q_a - y_nna/14 + 3/490 o_a
//   f_naaa = -Pe V_a (3 t + 7 V_a^2 - 3 V^2)/7 - m_aaa + 3/14 m_nna - 9/35 q_a - y_aaa/18 + y_nna/84 - 9/1960 o_a
//   f_naab = -Pe V_b (t + 7 V_a^2 - V^2)/7 - m_aab + m_nnb/14 - 3/35 q_b - y_aab/18 + y_nnb/252 - 3/1960 o_b
//   y_nnn  = -Pe (12 t^2 - 18 t + (26 t - 27) V^2 + 3 V^4)/5 - 6/5 + 6/5 s_nn - 9/7 R_nn + 21/100 D - 9/20 f_nnnn
//   y_naa  = Pe (6 t^2 - 9 t + (40 t - 45 + 5 V^2) V_a^2 - (7 t - 9 + V^2) V^2)/5 + 3/5 + s_aa - s_nn/10 - 15/14 R_aa
//            + 3/28 R_nn - 21/200 D - f_nnaa/2 - f_nnnn/40
//   y_nab  = Pe V_a V_b (8 t - 9 + V^2) + s_ab - 15/14 R_ab - f_nnab/2
//   o_n    = Pe (24 t^2 - 56 t + 35 + (12 t - 14) V^2 + V^4) - 3 + s_nn/2 - 25/28 R_nn - 157/120 D + f_nnnn/8
template<class T> inline void contract3(const T* a, const double* x, T* o)            // a_ijk x_k
{
    constexpr int I[6] = {0, 0, 0, 1, 1, 2}, J[6] = {0, 1, 2, 1, 2, 2};
    for (int n = 0; n < 6; ++n) o[n] = a[SY3[I[n]][J[n]][0]]*x[0] + a[SY3[I[n]][J[n]][1]]*x[1] + a[SY3[I[n]][J[n]][2]]*x[2];
}
template<class T> inline void contract4(const T* a, const double* x, T* o)            // a_ijkl x_l
{
    for (int n = 0; n < 10; ++n)
    {
        const int i = S3I[n], j = S3J[n], k = S3K[n];
        o[n] = a[SY4[i][j][k][0]]*x[0] + a[SY4[i][j][k][1]]*x[1] + a[SY4[i][j][k][2]]*x[2];
    }
}

// Gu & Emerson take c_n^5 and c_n c_t^4 for two of the conditions of planar flow (their R_nn and R_tt), where the rows above take
// c_n c^2 c_n^2 and c_n c^2 c_t^2, the fluxes of R_nn and R_tt. The two choices differ by what the moments beyond the 26 would
// bring; c_n c_t^4 has no counterpart in three dimensions that is free of a direction. published: their choice (planar flow):
//   y_nnn = -Pe (72 t^2 - 126 t + (162 t - 189) V^2 + 27/2 V^4)/35 - 54/35 + 72/35 s_nn - 54/49 R_nn + 117/700 D - 243/140 f_nnnn
//   y_ntt = Pe (99/70 t^2 - 9/5 t + (261/35 t - 36/5) V^2 + 48/35 V^4) + 27/70 - 9/140 s_nn - 9/7 R_tt + 45/392 R_nn - 369/2800 D
//           - 3/2 f_tttt - 9/560 f_nnnn
//
// The coefficients of phi, psi and Omega in these conditions, as named by Rana, Gupta, Sprittles & Torrilhon (J. Fluid Mech.
// 924 (2021) A16). Maxwell: what the distribution function above gives (their eqs. 39, 45, 50, 55; the same numbers).
// Onsager: their values (42, 47, 52, 57), with which the linear equations have an entropy that grows at the wall in every
// state and keep Onsager's reciprocity.
struct WallCoefficients
{
    double b2 = -1.0/12.0, b3 = -13.0/30.0, b4 = -0.5, b5 = 0.0, b6 = -1.0/36.0, b7 = -1.0/280.0, b8 = 5.0/12.0, b9 = 5.0/56.0, b10 = 1.0/14.0,
           b11 = -3.0/490.0, b12 = 0.5, b13 = -0.5, b14 = 1.0/18.0;
    static WallCoefficients onsager()
    {
        WallCoefficients c;
        c.b2 = -1.0/6.0; c.b3 = -13.0/15.0; c.b4 = 11.0/15.0; c.b5 = -2.0/3.0; c.b6 = -1.0/14.0; c.b7 = -1.0/70.0; c.b8 = 13.0/14.0; c.b9 = 13.0/70.0;
        c.b10 = -2.0/49.0; c.b11 = -2.0/245.0; c.b12 = 1.0; c.b13 = 1.0; c.b14 = 0.0;
        return c;
    }
};
// other: b is not Maxwell's. products: weight of what is of second and higher order in the slip and the temperature jump in the
// conditions for phi, psi and Omega; 0 beside a closure without products
struct WallData : r13::WallData { bool published = false, other = false; WallCoefficients b; double products = 1.0; };

// DIM 3: seventeen rows, DIM 2: eleven rows: u_n | s_na | q_n | m_nnn m_naa (m_nab) | R_na | f_nnna f_naaa (f_naab) |
// y_nnn y_naa (y_nab) | o_n
// thg: temperature of the gas in front of the wall, which makes the moments dimensionless. It is the limit of s.th on fine meshes. With s.th itself,
// an unknown of these rows, they have a second solution behind bodies in fast streams: a cold face beside warm gas, one face wide on every mesh.
template<int DIM, class T>
inline int wallRows(const State<T>& s, const Closure<T>& c, const double* n, const double tg[2][3], const WallData& w, const T& thg, T* res)
{
    using std::sqrt;
    enum { NT = DIM - 1 };
    const double X = 0.79788456080286536*w.chi/(2.0 - w.chi);
    const T i2 = 1.0/thg, i1 = sqrt(i2), i3 = i1*i2, p = s.r*s.th, t = w.Tw/s.th;
    T ur[3], V[2] = {T(0), T(0)}, V2(0);
    for (int i = 0; i < 3; ++i) ur[i] = s.u[i] - w.uw[i];
    for (int a = 0; a < NT; ++a) { V[a] = dot(ur, tg[a])*i1; V2 += V[a]*V[a]; }
    T Mn[6], Yn[6], Fn[10], Fnn[6], Ma[6], Ya[6], Fna[6];
    contract3(s.m, n, Mn); contract3(c.y, n, Yn); contract4(c.f, n, Fn); contract3(Fn, n, Fnn);
    contract3(s.m, tg[0], Ma); contract3(c.y, tg[0], Ya); contract3(Fn, tg[0], Fna);
    const T snn = proj2(s.s, n, n), saa = proj2(s.s, tg[0], tg[0]), Rnn = proj2(s.R, n, n)*i2, Raa = proj2(s.R, tg[0], tg[0])*i2, D = s.D*i2;
    const T f4 = proj2(Fnn, n, n)*i2, faa = proj2(Fnn, tg[0], tg[0])*i2;
    const T Pe = p + 0.5*snn - Rnn/28.0 - D/120.0 - f4/24.0;
    // wall parts of these conditions, as linear functions of slip and jump and what they have beyond
    const double wp = w.products;
    const T j = t - 1.0;
    const T Ft = 4.0 + wp*(4.0*j + 3.0*V2), F3 = 3.0 + wp*(3.0*j + 7.0*V[0]*V[0] - 3.0*V2), F1 = 1.0 + wp*(j + 7.0*V[0]*V[0] - V2);
    const T Yn_ = -6.0 + 6.0*j + wp*(12.0*j*j + (26.0*t - 27.0 + 3.0*V2)*V2), Yt_ = -3.0 + 3.0*j + wp*(6.0*j*j + (40.0*t - 45.0 + 5.0*V2)*V[0]*V[0] - (7.0*t - 9.0 + V2)*V2);
    const T On_ = 3.0 - 8.0*j + wp*(24.0*j*j + (12.0*t - 14.0 + V2)*V2);
    T q[2], mn[2], yn[2], o[2];                                         // q_a, m_nna, y_nna, o_a
    for (int a = 0; a < NT; ++a) { q[a] = dot(s.q, tg[a])*i1; mn[a] = proj2(Mn, n, tg[a])*i1; yn[a] = proj2(Yn, n, tg[a])*i3; o[a] = dot(c.o, tg[a])*i3; }
    // what other coefficients of phi, psi and Omega add to the odd moments
    T eS[2], eR[2], eF[2], eq(0), em(0), ey(0), eo(0), emt(0), eyt(0), emab(0), eyab(0), efa(0), efb(0);
    for (int a = 0; a < 2; ++a) eS[a] = eR[a] = eF[a] = T(0);
    if (w.other)
    {
        const WallCoefficients& b = w.b;
        const WallCoefficients m;
        for (int a = 0; a < NT; ++a)
        {
            eS[a] = (m.b6 - b.b6)*yn[a] + (m.b7 - b.b7)*o[a];
            eR[a] = (m.b8 - b.b8)*yn[a] + (m.b9 - b.b9)*o[a];
            eF[a] = (m.b10 - b.b10)*yn[a] + (m.b11 - b.b11)*o[a];
        }
        eq = (m.b2 - b.b2)*f4; em = (b.b3 - m.b3)*f4; ey = (b.b4 - m.b4)*f4; eo = (b.b5 - m.b5)*f4;
        const T ft = faa + 0.5*f4;                                      // parts along the wall, free of their traces
        emt = (m.b12 - b.b12)*ft - 0.5*em;
        eyt = (b.b13 - m.b13)*ft - 0.5*ey;
        efa = (m.b14 - b.b14)*(proj2(Ya, tg[0], tg[0])*i3 + 0.75*yn[0]) - 0.75*eF[0];
        if (DIM == 3)
        {
            const T fab = proj2(Fnn, tg[0], tg[1])*i2;
            emab = (m.b12 - b.b12)*fab;
            eyab = (b.b13 - m.b13)*fab;
            efb = (m.b14 - b.b14)*(proj2(Ya, tg[0], tg[1])*i3 + 0.25*yn[1]) - 0.25*eF[1];
        }
    }
    int k = 0;
    res[k++] = dot(ur, n);
    for (int a = 0; a < NT; ++a) res[k++] = proj2(s.s, n, tg[a]) + X*(Pe*V[a] + 0.5*mn[a] + 0.2*q[a] - yn[a]/36.0 - o[a]/280.0 - eS[a]);
    res[k++] = dot(s.q, n)*i1 - X*(Pe*(2.0*t + 0.5*V2) - 2.0*p - 1.5*snn - (3.0/28.0)*Rnn - 0.05*D + f4/6.0 + eq);
    res[k++] = proj2(Mn, n, n)*i1 - X*(-0.2*Pe*(2.0*t + 3.0*V2) + 0.4*p - 1.2*snn - (3.0/35.0)*Rnn + 0.01*D - 0.45*f4 + em);
    res[k++] = proj2(Mn, tg[0], tg[0])*i1 - X*(0.2*Pe*(t + 5.0*V[0]*V[0] - V2) - 0.2*p - saa + 0.1*snn - Raa/14.0 + Rnn/140.0 - 0.005*D - 0.5*faa - 0.025*f4 + emt);
    if (DIM == 3)
    {
        const T sab = proj2(s.s, tg[0], tg[1]), Rab = proj2(s.R, tg[0], tg[1])*i2, fab = proj2(Fnn, tg[0], tg[1])*i2, vv = Pe*V[0]*V[1];
        res[k++] = proj2(Mn, tg[0], tg[1])*i1 - X*(vv - sab - Rab/14.0 - 0.5*fab + emab);
        res[k++] = proj2(Yn, tg[0], tg[1])*i3 - X*(wp*vv*(8.0*t - 9.0 + V2) + sab - (15.0/14.0)*Rab - 0.5*fab + eyab);
        res[k++] = proj2(Fna, tg[0], tg[1])*i2 - X*(-(1.0/7.0)*Pe*V[1]*F1 - proj2(Ma, tg[0], tg[1])*i1 + mn[1]/14.0 - (3.0/35.0)*q[1]
                                                    - proj2(Ya, tg[0], tg[1])*i3/18.0 + yn[1]/252.0 - (3.0/1960.0)*o[1] + efb);
    }
    for (int a = 0; a < NT; ++a)
    {
        res[k++] = proj2(s.R, n, tg[a])*i2 - X*(Pe*V[a]*(7.0 - 6.0*t - V2) - 2.2*q[a] - 0.5*mn[a] - (5.0/12.0)*yn[a] - (5.0/56.0)*o[a] + eR[a]);
        res[k++] = proj2(Fnn, n, tg[a])*i2 - X*((1.0/7.0)*Pe*V[a]*Ft - (9.0/7.0)*mn[a] + (12.0/35.0)*q[a] - yn[a]/14.0 + (3.0/490.0)*o[a] + eF[a]);
    }
    res[k++] = proj2(Fna, tg[0], tg[0])*i2 - X*(-(1.0/7.0)*Pe*V[0]*F3 - proj2(Ma, tg[0], tg[0])*i1 + (3.0/14.0)*mn[0] - (9.0/35.0)*q[0]
                                                - proj2(Ya, tg[0], tg[0])*i3/18.0 + yn[0]/84.0 - (9.0/1960.0)*o[0] + efa);
    if (DIM == 2 && w.published)
    {
        T Fa[10], Faa[6];
        contract4(c.f, tg[0], Fa); contract3(Fa, tg[0], Faa);
        res[k++] = proj2(Yn, n, n)*i3 - X*(-(1.0/35.0)*Pe*(72.0*t*t - 126.0*t + (162.0*t - 189.0 + 13.5*V2)*V2) - (54.0/35.0)*p + (72.0/35.0)*snn
                                           - (54.0/49.0)*Rnn + (117.0/700.0)*D - (243.0/140.0)*f4);
        res[k++] = proj2(Yn, tg[0], tg[0])*i3 - X*(Pe*((99.0/70.0)*t*t - 1.8*t + ((261.0/35.0)*t - 7.2 + (48.0/35.0)*V2)*V2) + (27.0/70.0)*p - (9.0/140.0)*snn
                                                   - (9.0/7.0)*Raa + (45.0/392.0)*Rnn - (369.0/2800.0)*D - 1.5*proj2(Faa, tg[0], tg[0])*i2 - (9.0/560.0)*f4);
    }
    else
    {
    res[k++] = proj2(Yn, n, n)*i3 - X*(-0.2*Pe*Yn_ - 1.2*p + 1.2*snn - (9.0/7.0)*Rnn + 0.21*D - 0.45*f4 + ey);
    res[k++] = proj2(Yn, tg[0], tg[0])*i3 - X*(0.2*Pe*Yt_ + 0.6*p + saa - 0.1*snn
                                               - (15.0/14.0)*Raa + (3.0/28.0)*Rnn - 0.105*D - 0.5*faa - 0.025*f4 + eyt);
    }
    res[k++] = dot(c.o, n)*i3 - X*(Pe*On_ - 3.0*p + 0.5*snn - (25.0/28.0)*Rnn - (157.0/120.0)*D + 0.125*f4 + eo);
    return k;
}

// The half of a Maxwellian that leaves through a patch "vacuum" (ports.H) has moments beyond stress and heat flux. For the state g
// of the gas in front of the patch, n: outward normal; added to those of the gas: m, R and Delta to the state s on the patch,
// phi, psi and Omega to the closure c of the fluxes through it
template<class T> inline void addOutflow(const State<T>& g, const double* n, State<T>* s, Closure<T>* c)
{
    using std::sqrt;
    const T a = sqrt(g.th), p = g.r*g.th, p4 = p*g.th, p3 = p*a, p5 = p4*a;
    T h[6];
    r13::Outflow::higher(T(dot(g.u, n)/a), h);
    double n3[10], n4[15];                                              // trace-free parts of n n n (2/5 along n) and n n n n (8/35)
    for (int k = 0; k < 10; ++k) n3[k] = n[S3I[k]]*n[S3J[k]]*n[S3K[k]];
    for (int k = 0; k < 15; ++k) n4[k] = n[S4[k][0]]*n[S4[k][1]]*n[S4[k][2]]*n[S4[k][3]];
    traceFree3(n3); traceFree4(n4);
    if (s)
    {
        for (int k = 0; k < 10; ++k) s->m[k] += p3*h[0]*(2.5*n3[k]);
        for (int i = 0; i < 3; ++i) for (int j = i; j < 3; ++j) s->R[SY[i][j]] += p4*h[1]*(1.5*n[i]*n[j] - (i == j ? 0.5 : 0.0));
        s->D += p4*h[2];
    }
    if (c)
    {
        for (int k = 0; k < 15; ++k) c->f[k] += p4*h[3]*(4.375*n4[k]);
        for (int k = 0; k < 10; ++k) c->y[k] += p5*h[4]*(2.5*n3[k]);
        for (int i = 0; i < 3; ++i) c->o[i] += p5*h[5]*n[i];
    }
}

template<class T> inline void mirrorPhi(T* a, const double* n)
{
    double H[3][3];
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) H[i][j] = (i == j ? 1.0 : 0.0) - 2.0*n[i]*n[j];
    T o[15];
    for (int m = 0; m < 15; ++m)
    {
        T r(0);
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) for (int k = 0; k < 3; ++k) for (int l = 0; l < 3; ++l)
            r += a[SY4[i][j][k][l]]*(H[S4[m][0]][i]*H[S4[m][1]][j]*H[S4[m][2]][k]*H[S4[m][3]][l]);
        o[m] = r;
    }
    for (int m = 0; m < 15; ++m) a[m] = o[m];
}
template<class T> inline State<T> mirror(State<T> s, const double* n)
{
    mirrorV(s.u, n); mirrorV(s.q, n); mirrorS(s.s, n); mirrorS(s.R, n); mirrorM(s.m, n);
    return s;
}
template<class T> inline Split<T> mirror(Split<T> f, const double* n)
{
    mirrorS(f.s, n); mirrorV(f.q, n); mirrorM(f.m, n); mirrorS(f.R, n);
    return f;
}

} // namespace r26

#endif
