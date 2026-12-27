/*---------------------------------------------------------------------------*\
  momentFoamR26: the nonlinear R26 equations at one point, in three dimensions.

  Twenty-six unknowns: rho, u_i, theta = R T, q_i, sigma_ij and, no longer from algebraic expressions as in R13,

    m_ijk = rho <C_<i C_j C_k>>,  R_ij = rho <C^2 C_<i C_j>> - 7 theta sigma_ij,  Delta = rho <C^4> - 15 rho theta^2.

  Their balances (Gu & Emerson, J. Fluid Mech. 636 (2009) 177, equations 16-21; S_ij = stf d_i u_j, D_i = d_k sigma_ik):

    d_k (u_k m + phi)_ijk. + 3/2 p/mu m_ijk + stf[ 3 p d_k (sigma_ij/rho) + 3/7 d_k R_ij - 3 sigma_ij D_k/rho
                     + 12/5 q_k S_ij + 3 m_eij d_e u_k ] = 0
    d_k (u_k R_ij + psi_ijk + 2/5 stf Omega_i delta_jk) + 7/6 p/mu R_ij + 2/3 p/mu stf sigma_ik sigma_kj/rho
                     + stf[ 28/5 p d_j (q_i/rho) + 28/5 q_i (d_j theta - D_j/rho) + 4 theta sigma_ki (d_j u_k + d_k u_j)
                     + 4/7 R_ki d_j u_k + 18/7 R_ki d_k u_j ] + 2 theta d_k m_ijk + 9 m_ijk d_k theta - 2 m_ijk (d_k p + D_k)/rho
                     - 14/3 sigma_ij (d_k q_k + sigma:du)/rho + (2/7 R_ij - 8/3 theta sigma_ij) d_k u_k + 14/15 Delta S_ij
                     + 2 phi_ijkl d_k u_l = 0
    d_k (u_k Delta + Omega_k) + 2/3 p/mu (Delta + sigma:sigma/rho) + 8 p d_k (q_k/rho) + 4 (2 theta sigma + R):du
                     + 20 q_k d_k theta - 8 q_k D_k/rho + 4/3 Delta d_k u_k = 0

  and the closure for phi_ijkl, psi_ijk and Omega_i (closure26 below; equations 23, 25, 26 there). Every coefficient but the
  five numbers of Rates26 has been checked against the exact balances of a distribution with these moments
  (tests/r26/bulk_check.py). Where the paper puts three or four indices into one pair of angular brackets, 6/7 R_<ij d_k u_k>
  and 8 m_<ijk d_l u_l>, the bracket goes over all of them: that gives the 2/7, 4/7 and 18/7 above and 12 m_e<ij S_k>e in psi.

  Tensors of rank 4 are stored as xxxx xxxy xxxz xxyy xxyz xxzz xyyy xyyz xyzz xzzz yyyy yyyz yyzz yzzz zzzz.
\*---------------------------------------------------------------------------*/
#ifndef R26_KERNELS_H
#define R26_KERNELS_H

#include "kernels.H"

namespace r13
{

template<class T> struct State26 { T r, u[3], th, q[3], s[6], m[10], R[6], D; };
template<class T> struct Grad26 { T r[3], u[3][3], th[3], q[3][3], s[3][6], m[3][10], R[3][6], D[3]; };
template<class T> struct Closure26 { T ph[15], ps[10], Om[3]; };
template<class T> struct Split26 { T s[6], q[3], m[10], R[6], D; Closure26<T> c; };

// place of a component in the lists: the number of indices y and z decides
constexpr int nyz(int i) { return i == 0 ? 0 : 1; }
constexpr int nz(int i) { return i == 2 ? 1 : 0; }
constexpr int sx(int n, int z) { return n*(n + 1)/2 + z; }
constexpr int SY4(int i, int j, int k, int l) { return sx(nyz(i) + nyz(j) + nyz(k) + nyz(l), nz(i) + nz(j) + nz(k) + nz(l)); }
constexpr int S4I[15] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2};
constexpr int S4J[15] = {0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 1, 1, 1, 2, 2};
constexpr int S4K[15] = {0, 0, 0, 1, 1, 2, 1, 1, 2, 2, 1, 1, 2, 2, 2};
constexpr int S4L[15] = {0, 1, 2, 1, 2, 2, 1, 2, 2, 2, 1, 2, 2, 2, 2};

// Rates of relaxation in units of p/mu. The first five and those of Omega do not depend on the law of scattering for Maxwell
// molecules; C1, C2 (phi) and Y1, Y2, Y3 (psi: psi itself, sigma_e<i m_jk>e/rho, sigma_<ij q_k>/rho) do, through the one number
// r = int sin^4 chi dsigma / int sin^2 chi dsigma:  C1 = 7/3 - 35 r/48, C2 = 1 - 35 r/16, Y1 = 11/6 - 5 r/12, Y2 = 1 + 5 r/8,
// Y3 = 9/5 - 9 r/2. For a force ~ r^-5: r = 0.631134; for the VSS molecules of DSMC with omega = 1, alpha = 2.14: r = 0.795954.
struct Rates26
{
    double m = 1.5, R = 7.0/6.0, Rss = 2.0/3.0, D = 2.0/3.0, Dss = 2.0/3.0;
    double C1 = 2.097, C2 = 0.291, Y1 = 1.698, Y2 = 1.203, Y3 = 0.854;                  // as printed by Gu & Emerson
    double W1 = 1.0, Wq = 28.0/15.0, Wm = 2.0/3.0;
    void scattering(double r) { C1 = 7.0/3.0 - 35.0*r/48.0; C2 = 1.0 - 35.0*r/16.0; Y1 = 11.0/6.0 - 5.0*r/12.0; Y2 = 1.0 + 0.625*r; Y3 = 1.8 - 4.5*r; }
    void shakhov() { m = R = D = C1 = Y1 = W1 = 1.0; Rss = Dss = C2 = Y2 = Y3 = Wq = Wm = 0.0; }
    // 0: the equations above. 1 (tests only): the brackets over three and four indices read as products with d_k u_k alone,
    // as in an earlier program
    int brackets = 0;
};

// Packing. K = 102, 103: the planar and the three-dimensional R26 equations (R13: K = 2, 3).
// 3: rho u v w theta q(3) sxx sxy sxz syy syz | mxxx mxxy mxxz mxyy mxyz myyy myyz | Rxx Rxy Rxz Ryy Ryz | Delta
// 2: rho u v theta qx qy sxx sxy syy | mxxx mxxy mxyy myyy | Rxx Rxy Ryy | Delta
template<> struct Vars<103>
{
    enum { DIM = 3, NV = 26, iU = 1, iT = 4, iQ = 5, iS = 8, iM = 13, iR = 20, iD = 25 };
    template<class T> using StateOf = State26<T>;
    template<class T> using GradOf = Grad26<T>;
    template<class T> using ClosureOf = Closure26<T>;
    template<class T> using SplitOf = Split26<T>;
    template<class T> static inline State26<T> state(const T* x)
    {
        State26<T> a;
        a.r = x[0]; a.u[0] = x[1]; a.u[1] = x[2]; a.u[2] = x[3]; a.th = x[4];
        a.q[0] = x[5]; a.q[1] = x[6]; a.q[2] = x[7];
        a.s[0] = x[8]; a.s[1] = x[9]; a.s[2] = x[10]; a.s[3] = x[11]; a.s[4] = x[12]; a.s[5] = -x[8] - x[11];
        a.m[0] = x[13]; a.m[1] = x[14]; a.m[2] = x[15]; a.m[3] = x[16]; a.m[4] = x[17]; a.m[5] = -x[13] - x[16];
        a.m[6] = x[18]; a.m[7] = x[19]; a.m[8] = -x[14] - x[18]; a.m[9] = -x[15] - x[19];
        a.R[0] = x[20]; a.R[1] = x[21]; a.R[2] = x[22]; a.R[3] = x[23]; a.R[4] = x[24]; a.R[5] = -x[20] - x[23];
        a.D = x[25];
        return a;
    }
    template<class T> static inline void put(const State26<T>& a, T* x)
    {
        x[0] = a.r; x[1] = a.u[0]; x[2] = a.u[1]; x[3] = a.u[2]; x[4] = a.th; x[5] = a.q[0]; x[6] = a.q[1]; x[7] = a.q[2];
        x[8] = a.s[0]; x[9] = a.s[1]; x[10] = a.s[2]; x[11] = a.s[3]; x[12] = a.s[4];
        x[13] = a.m[0]; x[14] = a.m[1]; x[15] = a.m[2]; x[16] = a.m[3]; x[17] = a.m[4]; x[18] = a.m[6]; x[19] = a.m[7];
        x[20] = a.R[0]; x[21] = a.R[1]; x[22] = a.R[2]; x[23] = a.R[3]; x[24] = a.R[4]; x[25] = a.D;
    }
};
template<> struct Vars<102>
{
    enum { DIM = 2, NV = 17, iU = 1, iT = 3, iQ = 4, iS = 6, iM = 9, iR = 13, iD = 16 };
    template<class T> using StateOf = State26<T>;
    template<class T> using GradOf = Grad26<T>;
    template<class T> using ClosureOf = Closure26<T>;
    template<class T> using SplitOf = Split26<T>;
    template<class T> static inline State26<T> state(const T* x)
    {
        State26<T> a;
        const T z(0);
        a.r = x[0]; a.u[0] = x[1]; a.u[1] = x[2]; a.u[2] = z; a.th = x[3]; a.q[0] = x[4]; a.q[1] = x[5]; a.q[2] = z;
        a.s[0] = x[6]; a.s[1] = x[7]; a.s[2] = z; a.s[3] = x[8]; a.s[4] = z; a.s[5] = -x[6] - x[8];
        a.m[0] = x[9]; a.m[1] = x[10]; a.m[2] = z; a.m[3] = x[11]; a.m[4] = z; a.m[5] = -x[9] - x[11];
        a.m[6] = x[12]; a.m[7] = z; a.m[8] = -x[10] - x[12]; a.m[9] = z;
        a.R[0] = x[13]; a.R[1] = x[14]; a.R[2] = z; a.R[3] = x[15]; a.R[4] = z; a.R[5] = -x[13] - x[15];
        a.D = x[16];
        return a;
    }
    template<class T> static inline void put(const State26<T>& a, T* x)
    {
        x[0] = a.r; x[1] = a.u[0]; x[2] = a.u[1]; x[3] = a.th; x[4] = a.q[0]; x[5] = a.q[1]; x[6] = a.s[0]; x[7] = a.s[1]; x[8] = a.s[3];
        x[9] = a.m[0]; x[10] = a.m[1]; x[11] = a.m[3]; x[12] = a.m[6]; x[13] = a.R[0]; x[14] = a.R[1]; x[15] = a.R[3]; x[16] = a.D;
    }
};

template<int K, class T> inline void gradient(const T* g, Grad26<T>& o)              // g[d*NV + v]
{
    enum { NV = Vars<K>::NV, DIM = Vars<K>::DIM };
    for (int d = 0; d < 3; ++d)
    {
        if (d < DIM)
        {
            const State26<T> a = Vars<K>::state(g + d*NV);
            o.r[d] = a.r; o.th[d] = a.th; o.D[d] = a.D;
            for (int i = 0; i < 3; ++i) { o.u[d][i] = a.u[i]; o.q[d][i] = a.q[i]; }
            for (int i = 0; i < 6; ++i) { o.s[d][i] = a.s[i]; o.R[d][i] = a.R[i]; }
            for (int i = 0; i < 10; ++i) o.m[d][i] = a.m[i];
        }
        else
        {
            o.r[d] = o.th[d] = o.D[d] = T(0);
            for (int i = 0; i < 3; ++i) o.u[d][i] = o.q[d][i] = T(0);
            for (int i = 0; i < 6; ++i) o.s[d][i] = o.R[d][i] = T(0);
            for (int i = 0; i < 10; ++i) o.m[d][i] = T(0);
        }
    }
}

// symmetric trace-free part of A_kij, symmetric and trace-free in ij: A[k][ij]
template<class T> inline void stf3of(const T A[3][6], T* o)
{
    T t[3];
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

// symmetric trace-free part of the full symmetric tensor S of rank 4, in place
template<class T> inline void traceFree4(T* S)
{
    T t2[6];
    for (int k = 0; k < 3; ++k) for (int l = k; l < 3; ++l) t2[SY[k][l]] = S[SY4(0, 0, k, l)] + S[SY4(1, 1, k, l)] + S[SY4(2, 2, k, l)];
    const T t4 = (t2[0] + t2[3] + t2[5])*(1.0/35.0);
    for (int m = 0; m < 6; ++m) t2[m] = t2[m]*(1.0/7.0);
    for (int n = 0; n < 15; ++n)
    {
        const int i = S4I[n], j = S4J[n], k = S4K[n], l = S4L[n];
        if (i == j) { S[n] -= t2[SY[k][l]]; if (k == l) S[n] += t4; }
        if (i == k) { S[n] -= t2[SY[j][l]]; if (j == l) S[n] += t4; }
        if (i == l) { S[n] -= t2[SY[j][k]]; if (j == k) S[n] += t4; }
        if (j == k) S[n] -= t2[SY[i][l]];
        if (j == l) S[n] -= t2[SY[i][k]];
        if (k == l) S[n] -= t2[SY[i][j]];
    }
}
// S += symmetric part of A_lijk, A[l][ijk] symmetric in ijk
template<class T> inline void addSym4(const T A[3][10], T* S)
{
    for (int n = 0; n < 15; ++n)
    {
        const int i = S4I[n], j = S4J[n], k = S4K[n], l = S4L[n];
        S[n] += 0.25*(A[l][SY3[i][j][k]] + A[k][SY3[i][j][l]] + A[j][SY3[i][k][l]] + A[i][SY3[j][k][l]]);
    }
}
// S += symmetric part of a_ij b_kl
template<class T> inline void addSym22(const T* a, const T* b, T* S)
{
    for (int n = 0; n < 15; ++n)
    {
        const int i = S4I[n], j = S4J[n], k = S4K[n], l = S4L[n];
        S[n] += (a[SY[i][j]]*b[SY[k][l]] + a[SY[k][l]]*b[SY[i][j]] + a[SY[i][k]]*b[SY[j][l]] + a[SY[j][l]]*b[SY[i][k]]
               + a[SY[i][l]]*b[SY[j][k]] + a[SY[j][k]]*b[SY[i][l]])*(1.0/6.0);
    }
}

// phi, psi and Omega. The parts with gradients of m, R and Delta alone: gradientParts below.
template<class T> inline Closure26<T> closure26(const State26<T>& s, const Grad26<T>& g, const T& mu, const Rates26& c)
{
    Closure26<T> o;
    const T ir = 1.0/s.r, ip = ir/s.th, mr = mu*ir, mp = mu*ip;
    T D[3], S[6], W[3][3], A[3][6], B[3][10], U[6], V[6];
    T dv = g.u[0][0] + g.u[1][1] + g.u[2][2], e = g.q[0][0] + g.q[1][1] + g.q[2][2];
    stf2(g.u, S);
    for (int i = 0; i < 3; ++i)
    {
        D[i] = g.s[0][SY[i][0]] + g.s[1][SY[i][1]] + g.s[2][SY[i][2]];
        for (int j = 0; j < 3; ++j) e += s.s[SY[i][j]]*g.u[i][j];
    }
    // phi = stf[ -4 mu/C1 (d_l (m_ijk/rho) - m_ijk D_l/(p rho)) - 12 mu/C1 (sigma_ij/rho + R_ij/(7 p)) S_kl - C2/C1 sigma_ij sigma_kl/rho ]
    const T a4 = (-4.0/c.C1)*mr;
    for (int l = 0; l < 3; ++l)
    {
        const T v = -a4*(g.r[l]*ir + D[l]*ip);
        for (int n = 0; n < 10; ++n) B[l][n] = a4*g.m[l][n] + v*s.m[n];
    }
    const T b1 = (-12.0/c.C1)*mr, b2 = (-12.0/(7.0*c.C1))*mp, b3 = (-c.C2/c.C1)*ir;
    for (int n = 0; n < 6; ++n) { U[n] = b1*s.s[n] + b2*s.R[n]; V[n] = b3*s.s[n]; }
    for (int n = 0; n < 15; ++n) o.ph[n] = T(0);
    addSym4(B, o.ph);
    addSym22(U, S, o.ph);
    addSym22(V, s.s, o.ph);
    traceFree4(o.ph);
    // psi = stf[ -27/7 mu/Y1 (d_k (R_ij/rho) + (R_ij + 7 theta sigma_ij) d_k theta/p - R_ij D_k/(p rho)) - 108/5 mu/(Y1 rho) q_k S_ij
    //       - 12 mu/(Y1 rho) m_eij S_ek - Y2/Y1 m_eij sigma_ek/rho - Y3/Y1 q_k sigma_ij/rho ] + 6 mu/(Y1 p rho) (d_e q_e + sigma:du) m_ijk
    const T a3 = (-27.0/(7.0*c.Y1))*mr, w1 = (-12.0/c.Y1)*mr, w2 = (-c.Y2/c.Y1)*ir;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
    {
        W[i][j] = w1*S[SY[i][j]] + w2*s.s[SY[i][j]];
        if (c.brackets == 1) W[i][j] = (-54.0/(7.0*c.Y1))*mr*g.u[j][i] + w2*s.s[SY[i][j]];
    }
    for (int k = 0; k < 3; ++k)
    {
        const T x = -a3*(g.r[k]*ir + D[k]*ip) + (-27.0/(7.0*c.Y1))*mp*g.th[k], y = (-27.0/c.Y1)*mr*g.th[k] - (c.Y3/c.Y1)*ir*s.q[k], z = (-108.0/(5.0*c.Y1))*mr*s.q[k];
        for (int n = 0; n < 6; ++n)
        {
            const int i = n < 3 ? 0 : n < 5 ? 1 : 2, j = n < 3 ? n : n < 5 ? n - 2 : 2;
            A[k][n] = a3*g.R[k][n] + x*s.R[n] + y*s.s[n] + z*S[n]
                    + s.m[SY3[0][i][j]]*W[0][k] + s.m[SY3[1][i][j]]*W[1][k] + s.m[SY3[2][i][j]]*W[2][k];
        }
    }
    stf3of(A, o.ps);
    T cm = (6.0/c.Y1)*mp*ir*e;
    if (c.brackets == 1) cm -= (2.0/c.Y1)*mr*dv;
    for (int n = 0; n < 10; ++n) o.ps[n] += cm*s.m[n];
    // Omega = -7/3 mu (d_i (Delta/rho) - Delta (D_i/rho - 2 d_i theta)/p) - 4 mu (d_k (R_ik/rho) - R_ik D_k/(p rho)) - 112/5 mu/rho q_k S_ik
    //         - 8 mu/rho m_ikl S_kl - 14 mu/p (2 theta sigma_ik + R_ik) d_k theta + 56/3 mu/(p rho) q_i (d_e q_e + sigma:du)
    //         - (28/15 q_k sigma_ik + 2/3 m_ikl sigma_kl)/rho
    for (int i = 0; i < 3; ++i)
    {
        T x = (-7.0/3.0)*mr*(g.D[i] - s.D*g.r[i]*ir) + (7.0/3.0)*mp*s.D*(D[i]*ir - 2.0*g.th[i]) + (56.0/3.0)*mp*ir*e*s.q[i], y(0);
        for (int k = 0; k < 3; ++k)
        {
            const int n = SY[i][k];
            x += -4.0*mr*(g.R[k][n] - s.R[n]*g.r[k]*ir) + 4.0*mp*ir*s.R[n]*D[k] - 22.4*mr*s.q[k]*S[n] - 14.0*mp*(2.0*s.th*s.s[n] + s.R[n])*g.th[k];
            y += c.Wq*s.q[k]*s.s[n];
            for (int l = 0; l < 3; ++l)
            {
                const int h = SY3[i][k][l];
                x -= 8.0*mr*s.m[h]*S[SY[k][l]];
                y += c.Wm*s.m[h]*s.s[SY[k][l]];
            }
        }
        if (c.brackets == 1) x -= (112.0/15.0)*mr*s.q[i]*dv;
        o.Om[i] = (x - y*ir)*(1.0/c.W1);
    }
    return o;
}

// Fluxes that a face gets in the split of Gu & Emerson: what follows from the compact gradient, for every moment its leading term
template<class T> inline void gradientParts(const State26<T>& s, const Grad26<T>& g, const T& mu, const Rates26& k_, Split26<T>& o)
{
    const T ir = 1.0/s.r, k = mu*ir;
    T a[3][3], c[3], x[3], A[3][6], B[3][10];
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) a[i][j] = -2.0*mu*g.u[i][j];
    stf2(a, o.s);
    const double fm = 1.5/k_.m, fR = (7.0/6.0)/k_.R, fD = (2.0/3.0)/k_.D;
    for (int i = 0; i < 3; ++i) { o.q[i] = -3.75*mu*g.th[i]; x[i] = g.r[i]*ir; c[i] = (2.0*fm)*k*x[i]; }
    stf3(T((-2.0*fm)*k), c, g.s, s.s, o.m);
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) a[i][j] = -4.8*k*(g.q[i][j] - s.q[j]*x[i]);
    stf2(a, o.R);
    o.D = (2.5*fD)*(a[0][0] + a[1][1] + a[2][2]);
    if (fR != 1.0) for (int i = 0; i < 6; ++i) o.R[i] = fR*o.R[i];
    const T a4 = (-4.0/k_.C1)*k, a3 = (-27.0/(7.0*k_.Y1))*k, a2 = (-7.0/(3.0*k_.W1))*k, b2 = (-4.0/k_.W1)*k;
    for (int l = 0; l < 3; ++l)
    {
        for (int n = 0; n < 10; ++n) B[l][n] = a4*(g.m[l][n] - s.m[n]*x[l]);
        for (int n = 0; n < 6; ++n) A[l][n] = g.R[l][n] - s.R[n]*x[l];
    }
    for (int n = 0; n < 15; ++n) o.c.ph[n] = T(0);
    addSym4(B, o.c.ph);
    traceFree4(o.c.ph);
    stf3of(A, o.c.ps);
    for (int n = 0; n < 10; ++n) o.c.ps[n] = a3*o.c.ps[n];
    for (int i = 0; i < 3; ++i) o.c.Om[i] = a2*(g.D[i] - s.D*x[i]) + b2*(A[0][SY[i][0]] + A[1][SY[i][1]] + A[2][SY[i][2]]);
}

// flux of the 26 balance laws through a face with the unit normal n; vn: the volume flux
template<class T> inline State26<T> flux(const State26<T>& s, const Split26<T>& f, const T& vn, const double* n)
{
    State26<T> o;
    const T mass = s.r*vn, p = s.r*s.th;
    T sn[3], a[3][3];
    for (int i = 0; i < 3; ++i) sn[i] = f.s[SY[i][0]]*n[0] + f.s[SY[i][1]]*n[1] + f.s[SY[i][2]]*n[2];
    o.r = mass;
    T e = mass*(2.5*s.th + 0.5*(s.u[0]*s.u[0] + s.u[1]*s.u[1] + s.u[2]*s.u[2]));
    for (int i = 0; i < 3; ++i)
    {
        o.u[i] = mass*s.u[i] + sn[i] + p*n[i];
        e += sn[i]*s.u[i] + f.q[i]*n[i];
        o.q[i] = vn*s.q[i] + 0.5*(f.R[SY[i][0]]*n[0] + f.R[SY[i][1]]*n[1] + f.R[SY[i][2]]*n[2]) + f.D*(n[i]/6.0);
        for (int j = 0; j < 3; ++j) a[i][j] = f.c.Om[i]*(0.4*n[j]);
    }
    o.th = e;
    stf2(a, o.R);
    for (int i = 0; i < 3; ++i) for (int j = i; j < 3; ++j)
    {
        const int k = SY[i][j];
        o.s[k] = vn*s.s[k] + f.m[SY3[i][j][0]]*n[0] + f.m[SY3[i][j][1]]*n[1] + f.m[SY3[i][j][2]]*n[2];
        o.R[k] += vn*s.R[k] + f.c.ps[SY3[i][j][0]]*n[0] + f.c.ps[SY3[i][j][1]]*n[1] + f.c.ps[SY3[i][j][2]]*n[2];
    }
    for (int k = 0; k < 10; ++k)
    {
        const int i = S3I[k], j = S3J[k], l = S3K[k];
        o.m[k] = vn*s.m[k] + f.c.ph[SY4(i, j, l, 0)]*n[0] + f.c.ph[SY4(i, j, l, 1)]*n[1] + f.c.ph[SY4(i, j, l, 2)]*n[2];
    }
    o.D = vn*s.D + f.c.Om[0]*n[0] + f.c.Om[1]*n[1] + f.c.Om[2]*n[2];
    return o;
}

// what the balances hold besides the fluxes (left-hand sides); force: acceleration
template<class T> inline State26<T> sources(const State26<T>& s, const Grad26<T>& g, const Closure26<T>& c, const T& mu, const Rates26& k, const double* force)
{
    State26<T> o;
    const T p = s.r*s.th, pm = p/mu, ir = 1.0/s.r, dv = g.u[0][0] + g.u[1][1] + g.u[2][2], dq = g.q[0][0] + g.q[1][1] + g.q[2][2];
    T D[3], S[6], gd[3], x[3], a[3][3], b[3][3], e2[6], A[3][6], ss(0), sdu(0), rdu(0), qx(0), qt(0), qD(0);
    stf2(g.u, S);
    o.r = T(0); o.th = T(0);
    for (int i = 0; i < 3; ++i)
    {
        o.u[i] = -s.r*force[i]; o.th -= s.r*force[i]*s.u[i];
        D[i] = g.s[0][SY[i][0]] + g.s[1][SY[i][1]] + g.s[2][SY[i][2]];
        gd[i] = (s.th*g.r[i] + s.r*g.th[i] + D[i])*ir;                 // -(Du_i/Dt - force)
        x[i] = g.r[i]*ir;
        qx += s.q[i]*x[i]; qt += s.q[i]*g.th[i]; qD += s.q[i]*D[i];
    }
    for (int i = 0; i < 3; ++i)
    {
        T y1(0), y2(0), st(0), sg(0), mg(0);
        for (int j = 0; j < 3; ++j)
        {
            const T sij = s.s[SY[i][j]], Rij = s.R[SY[i][j]];
            T z(0), w(0), s2(0), r1(0), r2(0);
            for (int l = 0; l < 3; ++l)
            {
                const T si = s.s[SY[l][i]], Ri = s.R[SY[l][i]];
                z += si*g.u[l][j]; w += si*g.u[j][l];
                r1 += Ri*g.u[j][l]; r2 += Ri*g.u[l][j];
                s2 += si*s.s[SY[l][j]];
                mg += s.m[SY3[i][j][l]]*g.u[l][j];
            }
            a[i][j] = -0.8*g.q[i][j] - 2.0*z;                         // stress: 4/5 stf dq + 2 stf sigma_ki d_k u_j on the left
            b[i][j] = 5.6*(s.th*(g.q[i][j] - s.q[j]*x[i]) + s.q[i]*(g.th[j] - D[j]*ir)) + 4.0*s.th*(z + w) + k.Rss*pm*ir*s2;
            if (k.brackets == 1) b[i][j] += 0.8*r1 + 2.0*r2; else b[i][j] += (4.0/7.0)*r1 + (18.0/7.0)*r2;
            y1 += s.q[j]*g.u[j][i]; y2 += s.q[j]*g.u[i][j];
            st += sij*g.th[j]; sg += sij*gd[j];
            ss += sij*sij; sdu += sij*g.u[i][j]; rdu += Rij*g.u[i][j];
        }
        o.q[i] = (2.0/3.0)*pm*s.q[i] + 2.5*p*g.th[i]
               - (-3.5*st - s.th*D[i] + sg - 0.4*(3.5*y1 + y2 + s.q[i]*dv) - mg);
    }
    stf2(a, e2);
    for (int n = 0; n < 6; ++n) o.s[n] = pm*s.s[n] + 2.0*p*S[n] - e2[n];
    // m
    for (int l = 0; l < 3; ++l) for (int n = 0; n < 6; ++n)
    {
        const int i = n < 3 ? 0 : n < 5 ? 1 : 2, j = n < 3 ? n : n < 5 ? n - 2 : 2;
        A[l][n] = 3.0*s.th*(g.s[l][n] - s.s[n]*x[l]) - 3.0*ir*s.s[n]*D[l] + (3.0/7.0)*g.R[l][n] + 2.4*s.q[l]*S[n]
                + 3.0*(s.m[SY3[0][i][j]]*g.u[0][l] + s.m[SY3[1][i][j]]*g.u[1][l] + s.m[SY3[2][i][j]]*g.u[2][l]);
    }
    stf3of(A, o.m);
    for (int n = 0; n < 10; ++n) o.m[n] += k.m*pm*s.m[n];
    // R
    stf2(b, o.R);
    const T f1 = -(14.0/3.0)*ir*(dq + sdu) - (8.0/3.0)*s.th*dv, f2 = k.R*pm + (k.brackets == 1 ? 6.0/7.0 : 2.0/7.0)*dv;
    for (int i = 0; i < 3; ++i) for (int j = i; j < 3; ++j)
    {
        const int n = SY[i][j];
        T y = f2*s.R[n] + f1*s.s[n] + (14.0/15.0)*s.D*S[n];
        for (int l = 0; l < 3; ++l)
        {
            const int h = SY3[i][j][l];
            y += 2.0*s.th*g.m[l][h] + s.m[h]*(9.0*g.th[l] - 2.0*gd[l]);
            for (int q = 0; q < 3; ++q) y += 2.0*c.ph[SY4(i, j, l, q)]*g.u[l][q];
        }
        o.R[n] += y;
    }
    o.D = k.D*pm*s.D + k.Dss*pm*ir*ss + 8.0*s.th*(dq - qx) + 8.0*s.th*sdu + 4.0*rdu + 20.0*qt - 8.0*ir*qD + (4.0/3.0)*s.D*dv;
    return o;
}

// ---- sums over the parts of a split
template<class T> inline void remainder(const State26<T>& s, const Closure26<T>& c, const Split26<T>& gp, Split26<T>& r)
{
    for (int i = 0; i < 6; ++i) { r.s[i] = s.s[i] - gp.s[i]; r.R[i] = s.R[i] - gp.R[i]; }
    for (int i = 0; i < 3; ++i) { r.q[i] = s.q[i] - gp.q[i]; r.c.Om[i] = c.Om[i] - gp.c.Om[i]; }
    for (int i = 0; i < 10; ++i) { r.m[i] = s.m[i] - gp.m[i]; r.c.ps[i] = c.ps[i] - gp.c.ps[i]; }
    for (int i = 0; i < 15; ++i) r.c.ph[i] = c.ph[i] - gp.c.ph[i];
    r.D = s.D - gp.D;
}
template<class T> inline void remainderClosure(const Split26<T>& gp, Split26<T>& r)
{
    for (int i = 0; i < 15; ++i) r.c.ph[i] -= gp.c.ph[i];
    for (int i = 0; i < 10; ++i) r.c.ps[i] -= gp.c.ps[i];
    for (int i = 0; i < 3; ++i) r.c.Om[i] -= gp.c.Om[i];
}
template<class T> inline void moments(const State26<T>& s, Split26<T>& r)
{
    for (int i = 0; i < 6; ++i) { r.s[i] = s.s[i]; r.R[i] = s.R[i]; }
    for (int i = 0; i < 3; ++i) r.q[i] = s.q[i];
    for (int i = 0; i < 10; ++i) r.m[i] = s.m[i];
    r.D = s.D;
}
// f <- phi f + w a + w1 b for the moments, f + w a + w1 b for the closure
template<class T> inline void addMean(Split26<T>& f, double phi, double w, const Split26<T>& a, double w1, const Split26<T>& b)
{
    for (int i = 0; i < 6; ++i) { f.s[i] = phi*f.s[i] + w*a.s[i] + w1*b.s[i]; f.R[i] = phi*f.R[i] + w*a.R[i] + w1*b.R[i]; }
    for (int i = 0; i < 3; ++i) { f.q[i] = phi*f.q[i] + w*a.q[i] + w1*b.q[i]; f.c.Om[i] += w*a.c.Om[i] + w1*b.c.Om[i]; }
    for (int i = 0; i < 10; ++i) { f.m[i] = phi*f.m[i] + w*a.m[i] + w1*b.m[i]; f.c.ps[i] += w*a.c.ps[i] + w1*b.c.ps[i]; }
    for (int i = 0; i < 15; ++i) f.c.ph[i] += w*a.c.ph[i] + w1*b.c.ph[i];
    f.D = phi*f.D + w*a.D + w1*b.D;
}
template<class T> inline Closure26<T> combine(double a, const Closure26<T>& x, double b, const Closure26<T>& y)
{
    Closure26<T> o;
    for (int i = 0; i < 15; ++i) o.ph[i] = a*x.ph[i] + b*y.ph[i];
    for (int i = 0; i < 10; ++i) o.ps[i] = a*x.ps[i] + b*y.ps[i];
    for (int i = 0; i < 3; ++i) o.Om[i] = a*x.Om[i] + b*y.Om[i];
    return o;
}

// mirror images at a plane with the unit normal n
template<class T> inline void mirror4(T* a, const double* n)
{
    double H[3][3];
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) H[i][j] = (i == j ? 1.0 : 0.0) - 2.0*n[i]*n[j];
    T b[3][3][3][3], c[3][3][3][3];
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) for (int k = 0; k < 3; ++k) for (int l = 0; l < 3; ++l) b[i][j][k][l] = a[SY4(i, j, k, l)];
    for (int pass = 0; pass < 4; ++pass)                                // one index after the other: the last goes to the front
    {
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) for (int k = 0; k < 3; ++k) for (int l = 0; l < 3; ++l)
            c[l][i][j][k] = b[i][j][k][0]*H[0][l] + b[i][j][k][1]*H[1][l] + b[i][j][k][2]*H[2][l];
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) for (int k = 0; k < 3; ++k) for (int l = 0; l < 3; ++l) b[i][j][k][l] = c[i][j][k][l];
    }
    for (int m = 0; m < 15; ++m) a[m] = b[S4I[m]][S4J[m]][S4K[m]][S4L[m]];
}
template<class T> inline State26<T> mirror(State26<T> s, const double* n)
{
    mirrorV(s.u, n); mirrorV(s.q, n); mirrorS(s.s, n); mirrorM(s.m, n); mirrorS(s.R, n);
    return s;
}
template<class T> inline Split26<T> mirror(Split26<T> f, const double* n)
{
    mirrorS(f.s, n); mirrorV(f.q, n); mirrorM(f.m, n); mirrorS(f.R, n); mirror4(f.c.ph, n); mirrorM(f.c.ps, n); mirrorV(f.c.Om, n);
    return f;
}

// ---------------------------------------------------------------------------------------------------------------
// Walls. Frame: n from the wall into the gas, a, b, c tangents; V = u_t - u_w; fac = sqrt(2/(pi theta)) chi/(2 - chi).
// Maxwell's model of accommodation with the distribution that has the 26 moments and phi, psi, Omega gives for every moment that is
// odd in the normal velocity its value from the even ones (half-range integrals: tests/r26/wall_check.py), with
//   Pe = rho theta + sigma_nn/2 - R_nn/(28 theta) - Delta/(120 theta) - phi_nnnn/(24 theta)
// in the place of rho theta:
//   sigma_na =  fac [ -Pe V_a - q_a/5 - m_nna/2 + psi_nna/(36 theta) + Omega_a/(280 theta) ]
//   q_n      =  fac [ 2 Pe (theta_w - theta) + Pe V^2/2 - theta sigma_nn/2 - 5/28 R_nn - Delta/15 + phi_nnnn/12 ]
//   R_na     =  fac [ Pe V_a (7 theta - 6 theta_w - V^2) - 11/5 theta q_a - theta m_nna/2 - 5/12 psi_nna - 5/56 Omega_a ]
//   m_nnn    =  fac [ 2/5 Pe (theta - theta_w) - 3/5 Pe V^2 - 7/5 theta sigma_nn - R_nn/14 + Delta/75 - 13/30 phi_nnnn ]
//   m_nab    =  fac [ Pe V_a V_b - theta sigma_ab - R_ab/14 - phi_nnab/2 + delta_ab X ],  X from the trace: m_naa = -m_nnn
//   phi_nnna =  fac [ Pe V_a (4 theta_w + 3 V^2)/7 + 12/35 theta q_a - 9/7 theta m_nna - psi_nna/14 + 3/490 Omega_a ]
//   phi_nabc =  fac [ -Pe V_a V_b V_c - theta m_abc - psi_abc/18 + 3 sym(delta_ab Z_c) ],
//        Z_c = Pe (V^2 - theta_w) V_c/7 + theta m_nnc/14 + psi_nnc/252 - 3/35 theta q_c - 3/1960 Omega_c
//   psi_nnn  =  fac [ Pe (-12/5 tw^2 + 18/5 tw theta - 6/5 theta^2 - 26/5 tw V^2 + 27/5 theta V^2 - 3/5 V^4)
//                     + 9/5 theta^2 sigma_nn - 93/70 theta R_nn + theta Delta/5 - theta phi_nnnn/2 ]
//   psi_nab  =  fac [ Pe (8 tw + V^2 - 9 theta) V_a V_b + theta^2 sigma_ab - 15/14 theta R_ab - theta phi_nnab/2 + delta_ab Y ],
//        Y from the trace: psi_naa = -psi_nnn
//   Omega_n  =  fac [ Pe (24 tw^2 - 56 tw theta + 32 theta^2 + 12 tw V^2 - 14 theta V^2 + V^4) + 2 theta^2 sigma_nn - theta R_nn - 4/3 theta Delta ]
// The first five are the conditions of R13 with the terms of phi, psi and Omega. In planar flow the conditions (32), (33) and C1-C5, C8
// of Gu & Emerson are combinations of these. Their C6 and C7 (R_tt, R_nn) come from the half-range moments of C_n C_t^4 and C_n^5, which
// hold a moment of rank five, and are not the same as the rows for psi_nnn and psi_ntt here: planar flow has both (guEmersonWalls).
template<class T> struct Frame26
{
    T snn, sna[2], sab[3], qn, qa[2], mnnn, mnna[2], mnab[3], mabc[4], Rnn, Rna[2], Rab[3], D;               // ab: aa ab bb, abc: aaa aab abb bbb
    T fnnnn, fnnna[2], fnnab[3], fnabc[4], faaaa, pnnn, pnna[2], pnab[3], pabc[4], On, Oa[2];
};
template<class T> inline T proj4(const T* a, const double* x, const double* y, const double* z, const double* w)
{
    T r(0);
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) for (int k = 0; k < 3; ++k)
    {
        const double c = x[i]*y[j]*z[k];
        if (c == 0.0) continue;
        r += c*(a[SY4(i, j, k, 0)]*w[0] + a[SY4(i, j, k, 1)]*w[1] + a[SY4(i, j, k, 2)]*w[2]);
    }
    return r;
}
template<int DIM, class T> inline void frame(const State26<T>& s, const double* n, const double tg[2][3], Frame26<T>& f)
{
    f.snn = proj2(s.s, n, n); f.qn = dot(s.q, n); f.mnnn = proj3(s.m, n, n, n); f.Rnn = proj2(s.R, n, n); f.D = s.D;
    for (int a = 0; a < DIM - 1; ++a) { f.sna[a] = proj2(s.s, n, tg[a]); f.qa[a] = dot(s.q, tg[a]); f.mnna[a] = proj3(s.m, n, n, tg[a]); f.Rna[a] = proj2(s.R, n, tg[a]); }
    f.sab[0] = proj2(s.s, tg[0], tg[0]); f.Rab[0] = proj2(s.R, tg[0], tg[0]); f.mnab[0] = proj3(s.m, n, tg[0], tg[0]); f.mabc[0] = proj3(s.m, tg[0], tg[0], tg[0]);
    if (DIM == 3)
    {
        f.sab[1] = proj2(s.s, tg[0], tg[1]); f.Rab[1] = proj2(s.R, tg[0], tg[1]); f.mnab[1] = proj3(s.m, n, tg[0], tg[1]);
        f.mabc[1] = proj3(s.m, tg[0], tg[0], tg[1]);
    }
}
template<int DIM, class T> inline void frame(const Closure26<T>& c, const double* n, const double tg[2][3], Frame26<T>& f)
{
    f.fnnnn = proj4(c.ph, n, n, n, n); f.pnnn = proj3(c.ps, n, n, n); f.On = dot(c.Om, n);
    for (int a = 0; a < DIM - 1; ++a) { f.fnnna[a] = proj4(c.ph, n, n, n, tg[a]); f.pnna[a] = proj3(c.ps, n, n, tg[a]); f.Oa[a] = dot(c.Om, tg[a]); }
    f.fnnab[0] = proj4(c.ph, n, n, tg[0], tg[0]); f.fnabc[0] = proj4(c.ph, n, tg[0], tg[0], tg[0]); f.faaaa = proj4(c.ph, tg[0], tg[0], tg[0], tg[0]);
    f.pnab[0] = proj3(c.ps, n, tg[0], tg[0]); f.pabc[0] = proj3(c.ps, tg[0], tg[0], tg[0]);
    if (DIM == 3)
    {
        f.fnnab[1] = proj4(c.ph, n, n, tg[0], tg[1]); f.fnabc[1] = proj4(c.ph, n, tg[0], tg[0], tg[1]);
        f.pnab[1] = proj3(c.ps, n, tg[0], tg[1]); f.pabc[1] = proj3(c.ps, tg[0], tg[0], tg[1]);
    }
}

// DIM 3: seventeen rows, DIM 2: eleven rows, in the order u_n | sigma_na | q_n | R_na | m_nnn | m_naa (m_nab) | phi_nnna | phi_naaa (phi_naab) |
// psi_nnn | psi_naa (psi_nab) | Omega_n
template<int DIM, class T>
inline int wallRows26(const State26<T>& s, const Frame26<T>& f, const double* n, const double tg[2][3], const WallData& w, bool guEmerson, T* res)
{
    using std::sqrt;
    const T &th = s.th, ith = 1.0/s.th;
    const double tw = w.Tw;
    T ur[3], V[2] = {T(0), T(0)}, V2(0);
    for (int i = 0; i < 3; ++i) ur[i] = s.u[i] - w.uw[i];
    for (int a = 0; a < DIM - 1; ++a) { V[a] = dot(ur, tg[a]); V2 += V[a]*V[a]; }
    const T Pe = s.r*th + 0.5*f.snn - ith*(f.Rnn*(1.0/28.0) + f.D*(1.0/120.0) + f.fnnnn*(1.0/24.0));
    const T fac = sqrt(2.0/(3.14159265358979323846*th))*(w.chi/(2.0 - w.chi));
    int k = 0;
    res[k++] = dot(ur, n);
    for (int a = 0; a < DIM - 1; ++a) res[k++] = f.sna[a] + fac*(Pe*V[a] + 0.2*f.qa[a] + 0.5*f.mnna[a] - ith*(f.pnna[a]*(1.0/36.0) + f.Oa[a]*(1.0/280.0)));
    res[k++] = f.qn - fac*(2.0*Pe*(tw - th) + 0.5*Pe*V2 - 0.5*th*f.snn - (5.0/28.0)*f.Rnn - f.D*(1.0/15.0) + f.fnnnn*(1.0/12.0));
    for (int a = 0; a < DIM - 1; ++a)
        res[k++] = f.Rna[a] - fac*(Pe*V[a]*(7.0*th - 6.0*tw - V2) - 2.2*th*f.qa[a] - 0.5*th*f.mnna[a] - (5.0/12.0)*f.pnna[a] - (5.0/56.0)*f.Oa[a]);
    res[k++] = f.mnnn - fac*(0.4*Pe*(th - tw) - 0.6*Pe*V2 - 1.4*th*f.snn - f.Rnn*(1.0/14.0) + f.D*(1.0/75.0) - (13.0/30.0)*f.fnnnn);
    const T X = 0.2*Pe*(tw - th - V2) + 0.2*th*f.snn - f.D*(1.0/150.0) - f.fnnnn*(1.0/30.0);
    res[k++] = f.mnab[0] - fac*(Pe*V[0]*V[0] - th*f.sab[0] - f.Rab[0]*(1.0/14.0) - 0.5*f.fnnab[0] + X);
    if (DIM == 3) res[k++] = f.mnab[1] - fac*(Pe*V[0]*V[1] - th*f.sab[1] - f.Rab[1]*(1.0/14.0) - 0.5*f.fnnab[1]);
    T Z[2];
    for (int a = 0; a < DIM - 1; ++a)
    {
        res[k++] = f.fnnna[a] - fac*(Pe*V[a]*(4.0*tw + 3.0*V2)*(1.0/7.0) + (12.0/35.0)*th*f.qa[a] - (9.0/7.0)*th*f.mnna[a] - f.pnna[a]*(1.0/14.0) + (3.0/490.0)*f.Oa[a]);
        Z[a] = Pe*(V2 - tw)*V[a]*(1.0/7.0) + th*f.mnna[a]*(1.0/14.0) + f.pnna[a]*(1.0/252.0) - (3.0/35.0)*th*f.qa[a] - (3.0/1960.0)*f.Oa[a];
    }
    res[k++] = f.fnabc[0] - fac*(-Pe*V[0]*V[0]*V[0] - th*f.mabc[0] - f.pabc[0]*(1.0/18.0) + 3.0*Z[0]);
    if (DIM == 3) res[k++] = f.fnabc[1] - fac*(-Pe*V[0]*V[0]*V[1] - th*f.mabc[1] - f.pabc[1]*(1.0/18.0) + Z[1]);
    const T V4 = V2*V2, th2 = th*th, rO = f.On - fac*(Pe*(24.0*tw*tw - 56.0*tw*th + 32.0*th2 + (12.0*tw - 14.0*th)*V2 + V4) + 2.0*th2*f.snn - th*f.Rnn - (4.0/3.0)*th*f.D);
    if (guEmerson && DIM == 2)
    {
        res[k++] = 2.625*f.qn + 2.1875*f.mnnn + ith*((35.0/144.0)*f.pnnn + 0.09375*f.On)
                 - fac*(1.75*Pe*(tw*tw*ith - th) - 3.5*th*f.snn - (7.0/30.0)*f.D - (7.0/6.0)*f.fnnnn - f.Rnn);
        res[k++] = (28.0/15.0)*f.qn + (14.0/3.0)*f.mnab[0] + ith*(f.On*(1.0/15.0) + (14.0/27.0)*f.pnab[0])
                 - fac*((7.0/9.0)*Pe*((V4 + 6.0*tw*V2 + 3.0*tw*tw)*ith - 3.0*th) - (14.0/3.0)*th*f.sab[0] - f.Rnn*(1.0/3.0) - (14.0/45.0)*f.D
                        - (7.0/9.0)*(f.faaaa + 3.0*f.fnnab[0]) - f.Rab[0]);
        res[k++] = rO;
        return k;
    }
    res[k++] = f.pnnn - fac*(Pe*(-2.4*tw*tw + 3.6*tw*th - 1.2*th2 + (5.4*th - 5.2*tw)*V2 - 0.6*V4) + 1.8*th2*f.snn - (93.0/70.0)*th*f.Rnn + 0.2*th*f.D - 0.5*th*f.fnnnn);
    const T Y = Pe*(1.2*tw*tw - 1.8*tw*th + 0.6*th2 + (1.8*th - 1.4*tw)*V2 - 0.2*V4) - 0.4*th2*f.snn + (9.0/70.0)*th*f.Rnn - 0.1*th*f.D, H = Pe*(8.0*tw + V2 - 9.0*th);
    res[k++] = f.pnab[0] - fac*(H*V[0]*V[0] + th2*f.sab[0] - (15.0/14.0)*th*f.Rab[0] - 0.5*th*f.fnnab[0] + Y);
    if (DIM == 3) res[k++] = f.pnab[1] - fac*(H*V[0]*V[1] + th2*f.sab[1] - (15.0/14.0)*th*f.Rab[1] - 0.5*th*f.fnnab[1]);
    res[k++] = rO;
    return k;
}

} // namespace r13

#endif
