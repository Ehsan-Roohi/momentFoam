/*---------------------------------------------------------------------------*\
  momentFoam: discrete steady R26 equations on a polyhedral mesh.

  Unknowns: NV = 26 (three dimensions) or 17 (planar) per cell and per boundary face. phi, psi and Omega (kernels26.H) are
  put in, not solved for. The discretisation is that of the R13 equations (residual.H) with these differences:

  * the split of Gu & Emerson for stress, heat flux, m, R and Delta, which are now unknowns: on a face the part that
    follows the gradient of u, theta, sigma and q comes from the compact gradient on the face, the rest is the mean of the
    two cells; phi, psi and Omega come from the state and the compact gradient on the face;
  * walls: seventeen (planar: eleven) conditions, and extrapolated from the cells what runs to the wall: p,
    sigma_na - rho sqrt(theta) u_a, q_n - sqrt(15/4) rho sqrt(theta) theta, m_nnn - sqrt(9 theta/5) sigma_nn, the same for
    the parts of m_nab and sigma_ab along the wall with sqrt(theta), and R_na/2 - sqrt(7 theta/5) q_a (wallExtrapolation
    waves), or p and the odd moments themselves (moments); next to concave edges p, u_a, theta, sigma_nn, sigma_ab and q_a;
  * free stream: where the stream enters slower than sound, all moments that are even in the normal velocity are those of
    the stream, p and the odd ones are extrapolated.
\*---------------------------------------------------------------------------*/
#ifndef R26_RESIDUAL_H
#define R26_RESIDUAL_H

#include "kernels26.H"
#include "residual.H"

namespace r26
{

using r13::Mesh; using r13::PatchData; using r13::Vec;
using r13::WALL; using r13::PRESSURE_INLET; using r13::PRESSURE_OUTLET; using r13::FREE_STREAM; using r13::KINETIC_INLET; using r13::VACUUM;

struct Problem : r13::Problem
{
    Coefficients coef;
    bool published = false;                             // planar walls: the weights of Gu & Emerson for psi_nnn and psi_ntt
    // Weight of the products in phi, psi and Omega in the gas, and at walls together with the terms of second order in the
    // conditions for these moments there. They pass into each other over wallRange local mean free paths (wallDistance)
    double products = 1.0, wallProducts = 1.0;
    bool onsager = false;                               // walls: the coefficients of Rana et al. (2021) for phi, psi and Omega
    Problem() {}
    Problem(const r13::Problem& p) : r13::Problem(p) {}
};

template<int DIM, class T> class Residual
{
public:
    enum { NV = Vars<DIM>::NV };
    typedef Vars<DIM> Var;
    const Mesh& m;
    Problem P;
    int threads = 1;

    std::vector<T> G, Gb, Ub, fl;                       // gradients; owner and second-cell values at walls; face fluxes
    std::vector<Split<T>> rem;
    std::vector<Closure<T>> cc;                         // phi, psi and Omega of the cells
    std::vector<T> muc;
    std::vector<T> bMass;                               // mass flux out through every boundary face

    Residual(const Mesh& mesh, const Problem& p) : m(mesh), P(p) {}

    static void extrapolation(double s1, double s2, double& L1, double& L2, double& Z1, double& Z2)
    {
        L1 = s2/(s2 - s1); L2 = -s1/(s2 - s1);
        const double cz = s1*s1/(s2*s2 - s1*s1);
        Z1 = 1.0 + cz; Z2 = -cz;
    }

    // where gas is let out or in by pressure alone, phi, psi and Omega come from the cells like the other fields
    static bool extrapolatesClosure(const PatchData& pd, const Vec& n)
    {
        return pd.type == PRESSURE_INLET || pd.type == PRESSURE_OUTLET || pd.type == VACUUM || (pd.type == FREE_STREAM && !r13::FarField(pd, n, false).enters());
    }

    void precursor(const double*) const {}

    // The cells behind the boundary faces: where this is set nothing but the rows of those faces is made, from these cells.
    const std::vector<int>* behind = nullptr;

    // false: a density or temperature is not positive, in a cell, on a boundary face, or where the cells are extended to a face
    bool operator()(const T* X, T* Rout)
    {
        const int N = m.N, NF = m.NF, NS = m.NS, NB = m.NB;
        const T* F = X + size_t(N)*NV;
        const int NC = behind ? int(behind->size()) : N;
        for (int e = 0; e < N + NB; ++e)
            if (!allPositive(X[size_t(e)*NV]) || !allPositive(X[size_t(e)*NV + Var::iT])) return false;
        G.resize(size_t(N)*DIM*NV); Gb.resize(size_t(NB)*DIM*NV); Ub.resize(size_t(NB)*2*NV);
        fl.resize(size_t(NF + NS + NB)*NV); rem.resize(N); cc.resize(N); muc.resize(N); bMass.resize(NB);
        int bad = 0;                                    // faces to which the cells give such a state

#pragma omp parallel num_threads(threads) if(threads > 1)
        {
#pragma omp for schedule(static)
        for (int j = 0; j < NC; ++j)
        {
            const int c = behind ? (*behind)[j] : j;
            const T* U = X + size_t(c)*NV;
            T* g = &G[size_t(c)*DIM*NV];
            for (int v = 0; v < DIM*NV; ++v) g[v] = T(0);
            for (int k = m.cStart[c]; k < m.cStart[c + 1]; ++k)
            {
                T img[NV];
                const T* Y;
                const int f = m.cFace[k];
                if (m.cKind[k] == 2) { Var::put(mirror(Var::state(U), m.sn[f].data()), img); Y = img; }
                else Y = m.cKind[k] == 3 ? F + size_t(f)*NV : X + size_t(m.other(c, k))*NV;
                for (int v = 0; v < NV; ++v)
                {
                    const T du = Y[v] - U[v];
                    for (int i = 0; i < DIM; ++i) g[i*NV + v] += m.cG[k][i]*du;
                }
            }
        }
#pragma omp for schedule(static)
        for (int j = 0; j < NC; ++j)
        {
            const int c = behind ? (*behind)[j] : j;
            const State<T> s = Var::state(X + size_t(c)*NV);
            const Grad<T> g = r26::grad<DIM>(&G[size_t(c)*DIM*NV]);
            muc[c] = P.viscosity(s.th);
            cc[c] = closure(s, g, muc[c], P.coef, products(P.wallDistance.empty() ? 0.0 : P.wallDistance[c], s, muc[c]));
            remainder(s, g, muc[c], rem[c]);
            // the rest of the row waits for the fluxes
            State<T> a;
            a.r = T(0); a.th = T(0);
            for (int i = 0; i < 3; ++i) { a.u[i] = -s.r*P.force[i]; a.th -= s.r*P.force[i]*s.u[i]; }
            relaxation(s, g, cc[c].f, muc[c], P.coef, a);
            Var::put(a, Rout + size_t(c)*NV);
        }
#pragma omp for schedule(static) reduction(+:bad)
        for (int f = 0; f < (behind ? 0 : NF); ++f)
        {
            const int o = m.own[f], nb = m.nei[f];
            bad += !faceFlux(X + size_t(o)*NV, X + size_t(nb)*NV, &G[size_t(o)*DIM*NV], &G[size_t(nb)*DIM*NV], rem[o], rem[nb], muc[o], muc[nb],
                     m.hc2[o], m.hc2[nb], m.w[f], m.delta[f], m.n[f], m.d[f], m.off[f], distance(o, nb, m.w[f]), &fl[size_t(f)*NV]);
        }
#pragma omp for schedule(static) reduction(+:bad)
        for (int f = 0; f < (behind ? 0 : NS); ++f)
        {
            const int o = m.sown[f];
            const Vec& n = m.sn[f];
            T Y[NV], g[DIM*NV];
            Var::put(mirror(Var::state(X + size_t(o)*NV), n.data()), Y);
            mirrorGrad(&G[size_t(o)*DIM*NV], n, g);
            bad += !faceFlux(X + size_t(o)*NV, Y, &G[size_t(o)*DIM*NV], g, rem[o], mirror(rem[o], n.data()), muc[o], muc[o],
                     m.hc2[o], m.hc2[o], 0.5, 2.0*m.ss1[f], n, 2.0*m.ss1[f]*n, m.soff[f], distance(o, o, 0.5), &fl[size_t(NF + f)*NV]);
        }
#pragma omp for schedule(static) reduction(+:bad)
        for (int b = 0; b < NB; ++b)
        {
            const int o = m.bown[b], k2 = m.bback[b];
            const double s1 = m.bs1[b], s2 = m.bs2[b];
            const double a0 = -(1.0/s1 + 1.0/s2), a1 = s2/(s1*(s2 - s1)), a2 = -s1/(s2*(s2 - s1));
            const T* Fb = F + size_t(b)*NV;
            const T *U1 = X + size_t(o)*NV, *U2 = X + size_t(k2)*NV;
            const T *G1 = &G[size_t(o)*DIM*NV], *G2 = &G[size_t(k2)*DIM*NV];
            const Vec &e1 = m.be1[b], &e2 = m.be2[b], &n = m.bn[b];
            const bool f1 = e1[0] != 0 || e1[1] != 0 || e1[2] != 0, f2 = e2[0] != 0 || e2[1] != 0 || e2[2] != 0;
            T *V1 = &Ub[size_t(b)*2*NV], *V2 = V1 + NV, *g = &Gb[size_t(b)*DIM*NV];
            for (int v = 0; v < NV; ++v)
            {
                T u1 = U1[v], u2 = U2[v];
                if (f1) for (int i = 0; i < DIM; ++i) u1 -= e1[i]*G1[i*NV + v];
                if (f2) for (int i = 0; i < DIM; ++i) u2 -= e2[i]*G2[i*NV + v];
                V1[v] = u1; V2[v] = u2;
                const T dout = -(a0*Fb[v] + a1*u1 + a2*u2);
                for (int i = 0; i < DIM; ++i) g[i*NV + v] = dout*n[i];
            }
            for (int k = m.tStart[b]; k < m.tStart[b + 1]; ++k)
            {
                const T* Y = F + size_t(m.tIdx[k])*NV;
                T img[NV];
                if (m.tN[k][0] != 0 || m.tN[k][1] != 0 || m.tN[k][2] != 0) { Var::put(mirror(Var::state(Y), m.tN[k].data()), img); Y = img; }
                for (int i = 0; i < DIM; ++i) for (int v = 0; v < NV; ++v) g[i*NV + v] += m.tW[k][i]*Y[v];
            }
            const State<T> s = Var::state(Fb);
            Closure<T> cl;
            if (extrapolatesClosure(P.patch[m.bpatch[b]], n))
            {
                double L1, L2, Z1, Z2;
                extrapolation(s1, s2, L1, L2, Z1, Z2);
                const Closure<T> &c1 = cc[o], &c2 = cc[k2];
                for (int i = 0; i < 15; ++i) cl.f[i] = Z1*c1.f[i] + Z2*c2.f[i];
                for (int i = 0; i < 10; ++i) cl.y[i] = Z1*c1.y[i] + Z2*c2.y[i];
                for (int i = 0; i < 3; ++i) cl.o[i] = Z1*c1.o[i] + Z2*c2.o[i];
                if (P.patch[m.bpatch[b]].type == VACUUM) addOutflow<T>(gasAt(V1, V2, Z1, Z2), n.data(), nullptr, &cl);
            }
            else cl = closure(s, r26::grad<DIM>(g), P.viscosity(s.th), P.coef, T(P.patch[m.bpatch[b]].type == WALL ? P.wallProducts : P.products));
            const T vn = dot(s.u, n.data());
            Var::put(flux(s, whole(s), cl, vn, n.data()), &fl[size_t(NF + NS + b)*NV]);
            bMass[b] = s.r*vn*m.bA[b];
            bad += !boundaryRows(b, s, cl, Fb, V1, V2, s1, s2, Rout + size_t(N + b)*NV);
        }
#pragma omp for schedule(static)
        for (int c = 0; c < (behind ? 0 : N); ++c)
        {
            T* R = Rout + size_t(c)*NV;
            const double iv = 1.0/m.V[c];
            for (int k = m.cStart[c]; k < m.cStart[c + 1]; ++k)
            {
                const int f = m.cFace[k], kd = m.cKind[k];
                const double a = iv*(kd == 0 ? m.A[f] : kd == 1 ? -m.A[f] : kd == 2 ? m.sA[f] : m.bA[f]);
                const T* y = &fl[size_t(kd < 2 ? f : kd == 2 ? NF + f : NF + NS + f)*NV];
                for (int v = 0; v < NV; ++v) R[v] += a*y[v];
            }
        }
        }
        if (P.pinCell >= 0 && !behind)
        {
            T& R = Rout[size_t(P.pinCell)*NV];
            if (P.pinLocal) R = X[size_t(P.pinCell)*NV] - P.meanRho;
            else
            {
                T a(0);
                double v = 0;
                for (int c = 0; c < N; ++c) { a += m.V[c]*X[size_t(c)*NV]; v += m.V[c]; }
                R = a/v - P.meanRho;
            }
        }
        return bad == 0;
    }

    // The operator behind the incomplete factorisation: the same equations with nothing but the two cells at a face. The
    // means of cell gradients in the fluxes (what the split of Gu & Emerson adds to stress and heat flux, and the mean
    // pressure gradient of Rhie & Chow) are left out and the compact parts that they balance weighed with phi, so that
    // the matrix is that of a dissipative system and has only first neighbours; at walls no derivatives along the wall.
    bool lowOrder(const T* X, T* Rout, double phi, double phiRC)
    {
        const int N = m.N, NF = m.NF, NS = m.NS, NB = m.NB;
        const T* F = X + size_t(N)*NV;
        for (int e = 0; e < N + NB; ++e)
            if (!allPositive(X[size_t(e)*NV]) || !allPositive(X[size_t(e)*NV + Var::iT])) return false;
        fl.resize(size_t(NF + NS + NB)*NV); rem.resize(N); muc.resize(N);
        if (m.thin) G.resize(size_t(N)*DIM*NV);         // derivatives across a mesh of one cell between two planes: from the cell alone
        T g[DIM*NV];
        Grad<T> none;
        for (int v = 0; v < DIM*NV; ++v) g[v] = T(0);
        none = r26::grad<DIM>(g);
        for (int c = 0; c < (behind ? 0 : N); ++c)
        {
            const T* U = X + size_t(c)*NV;
            for (int v = 0; v < DIM*NV; ++v) g[v] = T(0);
            T* h = m.thin ? &G[size_t(c)*DIM*NV] : nullptr;
            if (h) for (int v = 0; v < DIM*NV; ++v) h[v] = T(0);
            for (int k = m.cStart[c]; k < m.cStart[c + 1]; ++k)
            {
                T img[NV];
                const T* Y;
                const int f = m.cFace[k];
                const bool across = h && m.cKind[k] == 2 && m.sThin[f];
                if (m.cKind[k] == 2) { Var::put(mirror(Var::state(U), m.sn[f].data()), img); Y = img; }
                else Y = m.cKind[k] == 3 ? F + size_t(f)*NV : X + size_t(m.other(c, k))*NV;
                for (int v = 0; v < NV; ++v)
                {
                    const T du = Y[v] - U[v];
                    for (int i = 0; i < DIM; ++i) { g[i*NV + v] += m.cG[k][i]*du; if (across) h[i*NV + v] += m.cG[k][i]*du; }
                }
            }
            const State<T> s = Var::state(U);
            const Grad<T> gr = r26::grad<DIM>(g);
            muc[c] = P.viscosity(s.th);
            rem[c] = whole(s);
            const Closure<T> cl = closure(s, h ? r26::grad<DIM>(h) : none, muc[c], P.coef, products(P.wallDistance.empty() ? 0.0 : P.wallDistance[c], s, muc[c]));
            State<T> a;
            a.r = T(0); a.th = T(0);
            for (int i = 0; i < 3; ++i) { a.u[i] = -s.r*P.force[i]; a.th -= s.r*P.force[i]*s.u[i]; }
            relaxation(s, gr, cl.f, muc[c], P.coef, a);
            Var::put(a, Rout + size_t(c)*NV);
        }
        for (int f = 0; f < (behind ? 0 : NF); ++f)
        {
            const int o = m.own[f], nb = m.nei[f];
            twoCellFlux(X + size_t(o)*NV, X + size_t(nb)*NV, m.thin ? &G[size_t(o)*DIM*NV] : nullptr, m.thin ? &G[size_t(nb)*DIM*NV] : nullptr, m.d[f], rem[o], rem[nb], muc[o], muc[nb], m.hc2[o], m.hc2[nb], m.w[f], m.delta[f], m.n[f], phi, phiRC, distance(o, nb, m.w[f]), &fl[size_t(f)*NV]);
        }
        for (int f = 0; f < (behind ? 0 : NS); ++f)
        {
            const int o = m.sown[f];
            T Y[NV];
            Var::put(mirror(Var::state(X + size_t(o)*NV), m.sn[f].data()), Y);
            if (m.thin) mirrorGrad(&G[size_t(o)*DIM*NV], m.sn[f], g);
            twoCellFlux(X + size_t(o)*NV, Y, m.thin ? &G[size_t(o)*DIM*NV] : nullptr, m.thin ? g : nullptr, 2.0*m.ss1[f]*m.sn[f], rem[o], mirror(rem[o], m.sn[f].data()), muc[o], muc[o], m.hc2[o], m.hc2[o], 0.5, 2.0*m.ss1[f], m.sn[f],
                        m.sThin[f] ? 0.0 : phi, phiRC, distance(o, o, 0.5), &fl[size_t(NF + f)*NV]);     // across one cell the mean gradient is the compact one
        }
        bool ok = true;
        for (int b = 0; b < NB && ok; ++b)
        {
            const double s1 = m.bs1[b], s2 = m.bs2[b];
            const double a0 = -(1.0/s1 + 1.0/s2), a1 = s2/(s1*(s2 - s1)), a2 = -s1/(s2*(s2 - s1));
            const T *Fb = F + size_t(b)*NV, *U1 = X + size_t(m.bown[b])*NV, *U2 = X + size_t(m.bback[b])*NV;
            const Vec& n = m.bn[b];
            for (int v = 0; v < NV; ++v) { const T d = -(a0*Fb[v] + a1*U1[v] + a2*U2[v]); for (int i = 0; i < DIM; ++i) g[i*NV + v] = d*n[i]; }
            for (int k = m.tStart[b]; k < m.tStart[b + 1]; ++k)          // its own images, on one cell between two planes
            {
                const Vec& p = m.tN[k];
                if (m.tIdx[k] != b || (p[0] == 0 && p[1] == 0 && p[2] == 0)) continue;
                T img[NV];
                Var::put(mirror(Var::state(Fb), p.data()), img);
                for (int i = 0; i < DIM; ++i) for (int v = 0; v < NV; ++v) g[i*NV + v] += m.tW[k][i]*(img[v] - Fb[v]);
            }
            const State<T> s = Var::state(Fb);
            Closure<T> cl = closure(s, r26::grad<DIM>(g), P.viscosity(s.th), P.coef, T(P.patch[m.bpatch[b]].type == WALL ? P.wallProducts : P.products));
            if (P.patch[m.bpatch[b]].type == VACUUM)
            {
                double L1, L2, Z1, Z2;
                extrapolation(s1, s2, L1, L2, Z1, Z2);
                addOutflow<T>(gasAt(U1, U2, Z1, Z2), n.data(), nullptr, &cl);
            }
            Var::put(flux(s, whole(s), cl, dot(s.u, n.data()), n.data()), &fl[size_t(NF + NS + b)*NV]);
            ok = boundaryRows(b, s, cl, Fb, U1, U2, s1, s2, Rout + size_t(N + b)*NV);
        }
        if (!ok) return false;
        for (int c = 0; c < (behind ? 0 : N); ++c)
        {
            T* R = Rout + size_t(c)*NV;
            const double iv = 1.0/m.V[c];
            for (int k = m.cStart[c]; k < m.cStart[c + 1]; ++k)
            {
                const int f = m.cFace[k], kd = m.cKind[k];
                const double a = iv*(kd == 0 ? m.A[f] : kd == 1 ? -m.A[f] : kd == 2 ? m.sA[f] : m.bA[f]);
                const T* y = &fl[size_t(kd < 2 ? f : kd == 2 ? NF + f : NF + NS + f)*NV];
                for (int v = 0; v < NV; ++v) R[v] += a*y[v];
            }
        }
        if (P.pinCell >= 0 && !behind) Rout[size_t(P.pinCell)*NV] = X[size_t(P.pinCell)*NV] - P.meanRho;
        return true;
    }

private:
    // d: distance from the walls; y = d/(range lambda), lambda = mu sqrt(pi theta/2)/p; the value at walls has the weight exp(-y^2)
    T products(double d, const State<T>& s, const T& mu) const
    {
        if (P.products == P.wallProducts || P.wallDistance.empty()) return T(P.products);
        using std::sqrt; using std::exp;
        const T y = d*s.r*s.th/(P.wallRange*1.2533141373155*mu*sqrt(s.th));
        return P.products + (P.wallProducts - P.products)*exp(-(y*y));
    }
    double distance(int a, int b, double w) const { return P.wallDistance.empty() ? 0.0 : w*P.wallDistance[a] + (1.0 - w)*P.wallDistance[b]; }

    // the gas in front of a boundary face, even in the distance from it
    static State<T> gasAt(const T* U1, const T* U2, double Z1, double Z2)
    {
        T Y[NV];
        for (int v = 0; v < NV; ++v) Y[v] = Z1*U1[v] + Z2*U2[v];
        return Var::state(Y);
    }
    static Split<T> whole(const State<T>& s)
    {
        Split<T> o;
        for (int i = 0; i < 6; ++i) { o.s[i] = s.s[i]; o.R[i] = s.R[i]; }
        for (int i = 0; i < 3; ++i) o.q[i] = s.q[i];
        for (int i = 0; i < 10; ++i) o.m[i] = s.m[i];
        o.D = s.D;
        return o;
    }
    static void add(double f, const Split<T>& a, Split<T>& o)
    {
        for (int i = 0; i < 6; ++i) { o.s[i] += f*a.s[i]; o.R[i] += f*a.R[i]; }
        for (int i = 0; i < 3; ++i) o.q[i] += f*a.q[i];
        for (int i = 0; i < 10; ++i) o.m[i] += f*a.m[i];
        o.D += f*a.D;
    }
    static void remainder(const State<T>& s, const Grad<T>& g, const T& mu, Split<T>& r)
    {
        Split<T> gp;
        gradientParts(s, g, mu, gp);
        r = whole(s);
        add(-1.0, gp, r);
    }

    static void mirrorGrad(const T* g, const Vec& n, T* o)
    {
        // every column is mirrored as a tensor, then the direction of the derivative
        T h[DIM*NV];
        for (int d = 0; d < DIM; ++d) Var::put(mirror(Var::state(g + d*NV), n.data()), h + d*NV);
        for (int v = 0; v < NV; ++v)
        {
            T k(0);
            for (int d = 0; d < DIM; ++d) k += h[d*NV + v]*n[d];
            for (int d = 0; d < DIM; ++d) o[d*NV + v] = h[d*NV + v] - 2.0*n[d]*k;
        }
    }

    // false, and no flux: the values reconstructed at the face are not a state of a gas
    bool faceFlux(const T* Uo, const T* Un, const T* Go, const T* Gn, const Split<T>& ro, const Split<T>& rn, const T& muo, const T& mun,
                  double ho, double hn, double w, double delta, const Vec& n, const Vec& d, const Vec& off, double wall, T* out) const
    {
        const double w1 = 1.0 - w;
        const bool skew = off[0] != 0 || off[1] != 0 || off[2] != 0;
        const bool diss = P.eps2 != 0.0 || P.eps4 != 0.0 || P.epsS != 0.0;
        T u[NV], g[DIM*NV], jump[NV];
        for (int v = 0; v < NV; ++v)
        {
            T a[DIM], ad(0);
            u[v] = w*Uo[v] + w1*Un[v];
            for (int i = 0; i < DIM; ++i)
            {
                a[i] = w*Go[i*NV + v] + w1*Gn[i*NV + v];
                ad += a[i]*d[i];
                if (skew) u[v] += a[i]*off[i];
            }
            const T cn = (Un[v] - Uo[v] - ad)/delta;
            jump[v] = delta*cn;
            for (int i = 0; i < DIM; ++i) g[i*NV + v] = a[i] + cn*n[i];
        }
        const State<T> s = Var::state(u);
        if (skew && !(allPositive(s.r) && allPositive(s.th))) { for (int v = 0; v < NV; ++v) out[v] = T(0); return false; }
        const Grad<T> gf = r26::grad<DIM>(g);
        const T muf = P.viscosity(s.th);
        Split<T> sp;
        gradientParts(s, gf, muf, sp);
        add(w, ro, sp);
        add(w1, rn, sp);
        // Rhie and Chow: mean pressure gradient minus the compact one, along the normal
        const int iT = Var::iT;
        const T po = Uo[0]*Uo[iT], pn = Un[0]*Un[iT];
        T mean(0), along(0);
        for (int i = 0; i < DIM; ++i)
        {
            const T gp = 0.5*(Go[i*NV]*Uo[iT] + Uo[0]*Go[i*NV + iT] + Gn[i*NV]*Un[iT] + Un[0]*Gn[i*NV + iT]);
            mean += gp*n[i];
            along += gp*d[i];
        }
        const T corr = mean - (pn - po + delta*mean - along)/delta;
        const T dd = 0.5*(P.rcV*(ho/muo + hn/mun) + P.rcK*(muo/(Uo[0]*Uo[0]*Uo[iT]) + mun/(Un[0]*Un[0]*Un[iT])));
        const T vn = dot(s.u, n.data()) + dd*corr;
        Var::put(flux(s, sp, closure(s, gf, muf, P.coef, products(wall, s, muf)), vn, n.data()), out);
        if (diss)
        {
            using std::sqrt;
            T e2(P.eps2);
            if (P.epsS != 0.0)
            {
                const T a = (pn - po - along)/(pn + po), b = jump[iT]/(Uo[iT] + Un[iT]);
                const T y = P.epsS*(a*a + b*b);
                e2 += y/sqrt(a*a + b*b + 1e-6);
                e2 = e2/sqrt(1.0 + e2*e2);
            }
            for (int v = 0; v < NV; ++v) jump[v] = e2*(Un[v] - Uo[v]) + P.eps4*jump[v];
            dissipate(s, dot(s.u, n.data()), jump, out);
        }
        return true;
    }

    // -1/2 (|u_n| + c) dW, W: the densities of the balance laws, c = 2.757 sqrt(theta) the fastest signal of Grad's 26 equations
    static void dissipate(const State<T>& s, const T& un, const T* jump, T* out)
    {
        using std::sqrt;
        const T c = 0.5*(sqrt(un*un + 0.01*s.th) + 2.757*sqrt(s.th));
        const State<T> d = Var::state(jump);
        State<T> w = d;
        T k(0), e(0);
        for (int i = 0; i < 3; ++i) { k += 0.5*s.u[i]*s.u[i]; e += s.u[i]*d.u[i]; w.u[i] = s.u[i]*d.r + s.r*d.u[i]; }
        w.th = (1.5*s.th + k)*d.r + s.r*e + 1.5*s.r*d.th;
        T o[NV];
        Var::put(w, o);
        for (int v = 0; v < NV; ++v) out[v] -= c*o[v];
    }

    void twoCellFlux(const T* Uo, const T* Un, const T* Ho, const T* Hn, const Vec& d, const Split<T>& ro, const Split<T>& rn, const T& muo, const T& mun, double ho, double hn,
                     double w, double delta, const Vec& n, double phi, double phiRC, double wall, T* out) const
    {
        const double w1 = 1.0 - w;
        T u[NV], g[DIM*NV];
        for (int v = 0; v < NV; ++v)
        {
            u[v] = w*Uo[v] + w1*Un[v];
            const T cn = (Un[v] - Uo[v])/delta;
            for (int i = 0; i < DIM; ++i) g[i*NV + v] = cn*n[i];
        }
        const State<T> s = Var::state(u);
        const T muf = P.viscosity(s.th);
        Split<T> sp;
        gradientParts(s, r26::grad<DIM>(g), muf, sp);
        for (int i = 0; i < 6; ++i) { sp.s[i] *= phi; sp.R[i] *= phi; }
        for (int i = 0; i < 3; ++i) sp.q[i] *= phi;
        for (int i = 0; i < 10; ++i) sp.m[i] *= phi;
        sp.D *= phi;
        if (Ho)                                         // derivatives across the one cell between two planes: the mean of the two cells
        {
            for (int v = 0; v < NV; ++v)
            {
                T a[DIM], ad(0);
                for (int i = 0; i < DIM; ++i) { a[i] = w*Ho[i*NV + v] + w1*Hn[i*NV + v]; ad += a[i]*d[i]; }
                const T cn = (Un[v] - Uo[v] - ad)/delta;
                for (int i = 0; i < DIM; ++i) g[i*NV + v] = a[i] + cn*n[i];
            }
        }
        const Closure<T> cl = closure(s, r26::grad<DIM>(g), muf, P.coef, products(wall, s, muf));
        add(w, ro, sp);
        add(w1, rn, sp);
        const int iT = Var::iT;
        const T dd = 0.5*(P.rcV*(ho/muo + hn/mun) + P.rcK*(muo/(Uo[0]*Uo[0]*Uo[iT]) + mun/(Un[0]*Un[0]*Un[iT])));
        const T vn = dot(s.u, n.data()) - phiRC*dd*(Un[0]*Un[iT] - Uo[0]*Uo[iT])/delta;
        Var::put(flux(s, sp, cl, vn, n.data()), out);
        if (P.eps2 != 0.0 || P.eps4 != 0.0)
        {
            T jump[NV];
            for (int v = 0; v < NV; ++v) jump[v] = (P.eps2 + phi*P.eps4)*(Un[v] - Uo[v]);
            dissipate(s, dot(s.u, n.data()), jump, out);
        }
    }

    // false: the gas extended to the face has no positive temperature or density
    bool boundaryRows(int b, const State<T>& s, const Closure<T>& c, const T* Fb, const T* U1, const T* U2, double s1, double s2, T* R) const
    {
        double L1, L2, Z1, Z2;
        extrapolation(s1, s2, L1, L2, Z1, Z2);
        const Vec &no = m.bn[b];
        const double n[3] = {-no[0], -no[1], -no[2]};                    // into the gas
        double tg[2][3] = {{-no[1], no[0], 0.0}, {0.0, 0.0, 1.0}};
        if (DIM == 3)
        {
            int a = 0;
            for (int i = 1; i < 3; ++i) if (std::fabs(n[i]) < std::fabs(n[a])) a = i;
            double e[3] = {0, 0, 0};
            e[a] = 1.0;
            const double l = std::sqrt(1.0 - n[a]*n[a]);
            for (int i = 0; i < 3; ++i) tg[0][i] = (e[i] - n[a]*n[i])/l;
            tg[1][0] = n[1]*tg[0][2] - n[2]*tg[0][1];
            tg[1][1] = n[2]*tg[0][0] - n[0]*tg[0][2];
            tg[1][2] = n[0]*tg[0][1] - n[1]*tg[0][0];
        }
        const PatchData& pd = P.patch[m.bpatch[b]];
        const State<T> a1 = Var::state(U1), a2 = Var::state(U2);
        const int iT = Var::iT;
        auto lin = [&](const T& x, const T& y1, const T& y2) { return T(x - (L1*y1 + L2*y2)); };
        auto even = [&](const T& x, const T& y1, const T& y2) { return T(x - (Z1*y1 + Z2*y2)); };
        const T pb = s.r*s.th, p1 = a1.r*a1.th, p2 = a2.r*a2.th;
        // values that both sides of a row take: a component of the face, the owner and the second cell
        auto linV = [&](const T* x, const T* y1, const T* y2, const double* e) { return lin(dot(x, e), dot(y1, e), dot(y2, e)); };
        auto linS = [&](const T* x, const T* y1, const T* y2, const double* e, const double* h) { return lin(proj2(x, e, h), proj2(y1, e, h), proj2(y2, e, h)); };
        T M[6], M1[6], M2[6];                                           // m_ijk n_k
        contract3(s.m, n, M); contract3(a1.m, n, M1); contract3(a2.m, n, M2);
        // the odd moments, linear from the gas
        auto oddMoments = [&](int k)
        {
            R[k++] = lin(pb, p1, p2);
            // kineticInlet: uniform gas behind it; freeStream: see FarField, residual.H
            R[k++] = pd.type == KINETIC_INLET ? dot(s.q, n) : pd.type == FREE_STREAM ? T(dot(s.q, n) - r13::FarField::heatIn(pb, s.th, dot(s.u, n), T(L1*dot(a1.q, n) + L2*dot(a2.q, n)))) : linV(s.q, a1.q, a2.q, n);
            R[k++] = linS(M, M1, M2, n, n);
            R[k++] = linS(M, M1, M2, tg[0], tg[0]);
            if (DIM == 3) R[k++] = linS(M, M1, M2, tg[0], tg[1]);
            for (int a = 0; a < DIM - 1; ++a) { R[k++] = linS(s.s, a1.s, a2.s, n, tg[a]); R[k++] = linS(s.R, a1.R, a2.R, n, tg[a]); }
        };
        if (pd.type == WALL)
        {
            WallData w;
            w.Tw = pd.wallT(m.bx[b]); w.chi = pd.chi; w.published = P.published; w.other = P.onsager; w.products = P.wallProducts;
            if (w.other) w.b = WallCoefficients::onsager();
            const Vec& x = m.bx[b];
            const double r[3] = {x[0] - pd.origin[0], x[1] - pd.origin[1], x[2] - pd.origin[2]};
            w.uw[0] = pd.U[0] + pd.omega[1]*r[2] - pd.omega[2]*r[1];
            w.uw[1] = pd.U[1] + pd.omega[2]*r[0] - pd.omega[0]*r[2];
            w.uw[2] = pd.U[2] + pd.omega[0]*r[1] - pd.omega[1]*r[0];
            if (!allPositive(a1.th) || !allPositive(a2.th)) return false;
            using std::pow;
            const T thg = a1.th*pow(T(a1.th/a2.th), s1/(s2 - s1));           // of the gas in front of the wall, linear in its logarithm
            const int k = wallRows<DIM>(s, c, n, tg, w, thg, R);
            const bool edge = size_t(b) < P.jumpFree.size() && P.jumpFree[b];
            if (!P.outgoing && pd.chi > 0.0 && !edge) { oddMoments(k); return true; }
            // The waves of the linear equations that run to the wall: with f = 1 the odd moment minus the speed of the wave times
            // the even one; next to edges the even moment alone
            using std::sqrt;
            const double f = edge || !P.outgoing ? 0.0 : 1.0;
            const T c1 = sqrt(a1.th), z = a1.r*c1;
            int j = k;
            R[j++] = lin(pb, p1, p2);
            R[j++] = f*linV(s.q, a1.q, a2.q, n) - 1.9364916731037*z*lin(s.th, a1.th, a2.th);
            const T snn = linS(s.s, a1.s, a2.s, n, n), mnn = linS(M, M1, M2, n, n);
            R[j++] = f*mnn - 1.3416407864999*c1*snn;
            R[j++] = f*(linS(M, M1, M2, tg[0], tg[0]) + 0.5*mnn) - c1*(linS(s.s, a1.s, a2.s, tg[0], tg[0]) + 0.5*snn);
            if (DIM == 3) R[j++] = f*linS(M, M1, M2, tg[0], tg[1]) - c1*linS(s.s, a1.s, a2.s, tg[0], tg[1]);
            for (int a = 0; a < DIM - 1; ++a)
            {
                R[j++] = f*linS(s.s, a1.s, a2.s, n, tg[a]) - z*linV(s.u, a1.u, a2.u, tg[a]);
                R[j++] = 0.5*f*linS(s.R, a1.R, a2.R, n, tg[a]) - 1.1832159566199*c1*linV(s.q, a1.q, a2.q, tg[a]);
            }
            return true;
        }
        // the odd moments along the patch and the anisotropy of gas that comes in
        auto entering = [&]()
        {
            int k = DIM + 1;
            R[k++] = s.D;
            R[k++] = proj2(s.s, n, n);
            R[k++] = proj2(s.R, n, n);
            T Ma[6];
            contract3(s.m, tg[0], Ma);
            for (int i = 0; i < DIM - 1; ++i) { R[k++] = dot(s.q, tg[i]); R[k++] = proj2(M, n, tg[i]); R[k++] = proj2(Ma, tg[0], tg[i]); }
            if (DIM == 2) { R[k++] = proj2(s.s, tg[0], tg[0]); R[k++] = proj2(s.R, tg[0], tg[0]); }
            else
            {
                R[k++] = proj2(s.s, tg[0], tg[0]) - proj2(s.s, tg[1], tg[1]); R[k++] = proj2(s.s, tg[0], tg[1]);
                R[k++] = proj2(s.R, tg[0], tg[0]) - proj2(s.R, tg[1], tg[1]); R[k++] = proj2(s.R, tg[0], tg[1]);
            }
            oddMoments(k);
        };
        if (pd.type == KINETIC_INLET)
        {
            r13::KineticInlet(pd, no).template rows<DIM>(pd, pb, s.u, s.th, no, tg, R);
            entering();
            return true;
        }
        if (pd.type == VACUUM)
        {
            const State<T> g = gasAt(U1, U2, Z1, Z2);
            if (!allPositive(g.r) || !allPositive(g.th)) return false;
            State<T> o = r13::Outflow::state<T>(g, no.data());
            addOutflow<T>(g, no.data(), &o, nullptr);
            T Y[NV];
            Var::put(o, Y);
            for (int v = 0; v < NV; ++v) R[v] = Fb[v] - Y[v];
            return true;
        }
        if (pd.type == FREE_STREAM)
        {
            const r13::FarField far(pd, no, P.farWaves);
            if (far.enters())
            {
                if (!far.subsonic())
                {
                    State<T> r = s;
                    r.r = s.r - pd.p/pd.T; r.th = s.th - pd.T;
                    for (int i = 0; i < 3; ++i) r.u[i] = s.u[i] - pd.U[i];
                    Var::put(r, R);
                    return true;
                }
                if (!far.template inflow<DIM>(pd, pb, s.u, s.th, no, tg, R)) return false;
                entering();
                return true;
            }
            for (int v = 0; v < NV; ++v) R[v] = even(Fb[v], U1[v], U2[v]);
            // pressure without a gradient where the stream leaves faster than sound: the core of a wake may still be slower there
            for (int i = 0; i < DIM; ++i) R[1 + i] = lin(Fb[1 + i], U1[1 + i], U2[1 + i]);
            R[0] = far.subsonic() ? far.outflow(pd, pb, s.u) : even(pb, p1, p2);
            return true;
        }
        // pressure inlet and outlet
        for (int v = 0; v < NV; ++v) R[v] = even(Fb[v], U1[v], U2[v]);
        R[0] = pb - pd.p;
        const bool rel = pd.type == PRESSURE_OUTLET && pd.relaxed;
        R[1] = rel ? even(dot(s.u, n), dot(a1.u, n), dot(a2.u, n)) : lin(dot(s.u, n), dot(a1.u, n), dot(a2.u, n));
        for (int a = 0; a < DIM - 1; ++a) R[2 + a] = rel ? even(dot(s.u, tg[a]), dot(a1.u, tg[a]), dot(a2.u, tg[a])) : dot(s.u, tg[a]);
        if (pd.type == PRESSURE_INLET) R[iT] = s.th - pd.T;
        return true;
    }
};

// what the solver (solver.H) asks of a set of equations
struct Model
{
    typedef r26::Problem Problem;
    template<int DIM> using Vars = r26::Vars<DIM>;
    template<int DIM, class T> using Residual = r26::Residual<DIM, T>;
    static constexpr double signal = 2.757;
    static const char* name() { return "R26"; }
    template<int DIM> static const char* row(int v)
    {
        typedef r26::Vars<DIM> V;
        return v == 0 ? "mass" : v < V::iT ? "momentum" : v == V::iT ? "energy" : v < V::iS ? "heat flux" : v < V::iR ? "stress" : v < V::iM ? "R" : v < V::iD ? "m" : "Delta";
    }
};

} // namespace r26

#endif
