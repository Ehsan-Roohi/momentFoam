/*---------------------------------------------------------------------------*\
  momentFoamR13: discrete steady R13 equations on a polyhedral mesh.

  Unknowns: NV = 13 (three dimensions) or 9 (planar) per cell and per boundary face. The closure fields R, m and Delta
  (kernels.H) are put in, not solved for:

  * least-squares cell gradients over the face neighbours and the boundary-face values (on uniform squares and cubes
    the Green-Gauss gradient);
  * face values linear in the distance to the face, corrected for skewness; face gradients with the compact difference
    along the line of the centres;
  * the split of Gu & Emerson for stress, heat flux, m, R and Delta;
  * streams slower than sound: Rhie-Chow volume flux with d = rcV hc2/mu + rcK mu/(rho^2 theta), hc2 = V/sum(A/delta);
  * streams faster than sound: a dissipation of third order in all balances (eps4) in place of the second part of d, and
    one of first order (eps2) in the stages on the way to the solution;
  * planes of symmetry: the face between a cell and its mirror image;
  * boundary faces: one-sided normal derivative of second order from the face, the owner and a second cell behind it,
    derivative along the wall from the neighbouring faces;
  * walls: nine (planar: six) R13 conditions, and extrapolated from the cells: p and the waves that run to the wall,
    sigma_na - rho sqrt(theta) u_a and q_n - sqrt(15/4) rho sqrt(theta) theta (outgoing), or p, sigma_na and q_n; next to
    concave edges p, u_a and theta (cornerFaces);
  * free stream: where the stream enters, u, theta, sigma_nn, sigma_ab and q_a are those of the stream and p, sigma_na
    and q_n are extrapolated (stream normal to the face faster than sound: all given); where it leaves, p is given and
    the rest is extrapolated (faster than sound: all extrapolated);
  * pressure inlet and outlet: p, at the inlet also theta; no velocity along the patch (from the gas at an outlet with
    relaxed velocity); the rest is extrapolated.

  lowOrder(): a simpler operator that couples a cell to its neighbours only; its Jacobian is the preconditioner in three
  dimensions (solver.H), the solution does not depend on it.
\*---------------------------------------------------------------------------*/
#ifndef R13_RESIDUAL_H
#define R13_RESIDUAL_H

#include <type_traits>
#include "kernels.H"
#include "kernels26.H"
#include "mesh.H"
#include "precursor.H"

namespace r13
{

struct Problem
{
    double mu0 = 0.05, omega = 1.0;                     // mu = mu0 theta^omega
    std::vector<PatchData> patch;
    std::vector<char> jumpFree;                         // per boundary face: 1 = extrapolate p, u_a, theta
    Variant variant, wallVariant;                       // of the closure: in the gas, and at walls
    std::vector<double> wallDistance;                   // of the cells; empty: variant everywhere
    double wallRange = 3.0;                             // the variants pass into each other over this many local mean free paths
    // Rusanov dissipation: eps2 on the differences of the cell values (stages on the way to the solution), eps4 on the
    // differences of the values that both cells give at the face by linear reconstruction, epsS times the relative
    // difference of these face values (pressure and temperature) again on the cell values: large only where the mesh does
    // not resolve the flow
    double eps2 = 0.0, eps4 = 0.0, epsS = 0.0;
    double rcV = 1.0, rcK = 16.0/15.0;                  // of Rhie & Chow: the parts hc2/mu and mu/(rho^2 theta)
    bool tangentialPe = false;
    WallCoefficients wall;
    Rates26 rates;                                      // R26: relaxation of the moments (kernels26.H)
    bool guEmersonWalls = false;                        // R26, planar: conditions C6 and C7 of Gu & Emerson
    bool outgoing = true;                               // walls: extrapolate the waves that run to the wall
    double force[3] = {0, 0, 0};                        // acceleration
    int pinCell = -1;                                   // closed domain: its mass balance is replaced by a condition on
    double meanRho = 1.0;                               //   the mean density (pinLocal: on the density of this cell)
    bool pinLocal = false;
    std::shared_ptr<Precursor> kp;                      // normal shock: molecules that come back through it (precursor.H)
    int stream = -1;                                    // the patch of the stream
};

// K: the model and the dimension (Vars<K>); 2, 3: R13; 102, 103: R26
template<int K, class T> class Residual
{
public:
    typedef Vars<K> Var;
    enum { NV = Var::NV, DIM = Var::DIM };
    typedef typename Var::template StateOf<T> St;
    typedef typename Var::template GradOf<T> Gr;
    typedef typename Var::template ClosureOf<T> Cl;
    typedef typename Var::template SplitOf<T> Sp;
    const Mesh& m;
    Problem P;
    int threads = 1;

    std::vector<T> G, Gb, Ub, fl;                       // gradients; owner and second-cell values at walls; face fluxes
    std::vector<Sp> rem;
    std::vector<Cl> cc;                         // closure fields of the cells
    std::vector<T> muc;
    std::vector<T> bMass;                               // mass flux out through every boundary face

    Residual(const Mesh& mesh, const Problem& p) : m(mesh), P(p) {}

    static void extrapolation(double s1, double s2, double& L1, double& L2, double& Z1, double& Z2)
    {
        L1 = s2/(s2 - s1); L2 = -s1/(s2 - s1);
        const double cz = s1*s1/(s2*s2 - s1*s1);
        Z1 = 1.0 + cz; Z2 = -cz;
    }

    // where gas is let out or in by pressure alone, R, m and Delta come from the cells like the other fields
    static bool extrapolatesClosure(const PatchData& pd, const Vec& n)
    {
        return pd.type == PRESSURE_INLET || pd.type == PRESSURE_OUTLET || (pd.type == FREE_STREAM && pd.U[0]*n[0] + pd.U[1]*n[1] + pd.U[2]*n[2] > 0);
    }

    // the returning molecules of a normal shock; the Jacobian (Pack) takes them as they were
    void precursor(const double* X) const { precursor(X, std::integral_constant<bool, (K < 100)>()); }
    void precursor(const double* X, std::true_type) const
    {
        const PatchData& p = P.patch[P.stream];
        P.kp->template update<K>(X, p.p/p.T, std::sqrt(p.U[0]*p.U[0] + p.U[1]*p.U[1] + p.U[2]*p.U[2]), p.T, P.mu0, P.omega);
    }
    void precursor(const double*, std::false_type) const {}
    void precursor(const Pack*) const {}

    // false: a density or temperature is not positive
    bool operator()(const T* X, T* Rout)
    {
        const int N = m.N, NF = m.NF, NS = m.NS, NB = m.NB;
        const T* F = X + size_t(N)*NV;
        for (int e = 0; e < N + NB; ++e)
            if (!allPositive(X[size_t(e)*NV]) || !allPositive(X[size_t(e)*NV + Var::iT])) return false;
        if (P.kp) precursor(X);
        G.resize(size_t(N)*DIM*NV); Gb.resize(size_t(NB)*DIM*NV); Ub.resize(size_t(NB)*2*NV);
        fl.resize(size_t(NF + NS + NB)*NV); rem.resize(N); cc.resize(N); muc.resize(N); bMass.resize(NB);

#pragma omp parallel num_threads(threads) if(threads > 1)
        {
#pragma omp for schedule(static)
        for (int c = 0; c < N; ++c)
        {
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
        for (int c = 0; c < N; ++c)
        {
            const St s = Var::state(X + size_t(c)*NV);
            const Gr g = gradOf(&G[size_t(c)*DIM*NV]);
            muc[c] = viscosity(P.mu0, P.omega, s.th);
            const Cl cl = cc[c] = cellClosure(c, s, g, muc[c]);
            Sp gp;
            parts(s, g, muc[c], gp);
            remainder(s, cl, gp, rem[c]);
            Var::put(cellSources(s, g, cl, muc[c]), Rout + size_t(c)*NV);           // the rest of the row waits for the fluxes
        }
#pragma omp for schedule(static)
        for (int f = 0; f < NF; ++f)
        {
            const int o = m.own[f], nb = m.nei[f];
            faceFlux(X + size_t(o)*NV, X + size_t(nb)*NV, &G[size_t(o)*DIM*NV], &G[size_t(nb)*DIM*NV], rem[o], rem[nb], muc[o], muc[nb],
                     m.hc2[o], m.hc2[nb], m.w[f], m.delta[f], m.n[f], m.d[f], m.off[f], &fl[size_t(f)*NV]);
        }
#pragma omp for schedule(static)
        for (int f = 0; f < NS; ++f)
        {
            const int o = m.sown[f];
            const Vec& n = m.sn[f];
            T Y[NV], g[DIM*NV];
            Var::put(mirror(Var::state(X + size_t(o)*NV), n.data()), Y);
            mirrorGrad(&G[size_t(o)*DIM*NV], n, g);
            faceFlux(X + size_t(o)*NV, Y, &G[size_t(o)*DIM*NV], g, rem[o], mirror(rem[o], n.data()), muc[o], muc[o],
                     m.hc2[o], m.hc2[o], 0.5, 2.0*m.ss1[f], n, 2.0*m.ss1[f]*n, m.soff[f], &fl[size_t(NF + f)*NV]);
        }
#pragma omp for schedule(static)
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
            const St s = Var::state(Fb);
            Sp sp;
            const PatchData& pd = P.patch[m.bpatch[b]];
            if (extrapolatesClosure(pd, n))
            {
                double L1, L2, Z1, Z2;
                extrapolation(s1, s2, L1, L2, Z1, Z2);
                sp.c = combine(Z1, cc[o], Z2, cc[k2]);
            }
            else sp.c = faceClosure(s, gradOf(g), viscosity(P.mu0, P.omega, s.th), pd.type == WALL);
            moments(s, sp);
            const T vn = dot(s.u, n.data());
            Var::put(flux(s, sp, vn, n.data()), &fl[size_t(NF + NS + b)*NV]);
            bMass[b] = s.r*vn*m.bA[b];
            boundaryRows(b, s, sp.c, Fb, V1, V2, s1, s2, Rout + size_t(N + b)*NV);
        }
#pragma omp for schedule(static)
        for (int c = 0; c < N; ++c)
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
        if (P.pinCell >= 0)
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
        return true;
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
        for (int v = 0; v < DIM*NV; ++v) g[v] = T(0);
        const Gr none = gradOf(g);
        for (int c = 0; c < N; ++c)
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
            const St s = Var::state(U);
            muc[c] = viscosity(P.mu0, P.omega, s.th);
            Sp& r = rem[c];
            moments(s, r);
            r.c = cellClosure(c, s, h ? gradOf(h) : none, muc[c]);
            Var::put(cellSources(s, gradOf(g), r.c, muc[c]), Rout + size_t(c)*NV);
            if (h)
            {
                Sp gp;
                parts(s, gradOf(h), muc[c], gp);
                remainderClosure(gp, r);
            }
        }
        for (int f = 0; f < NF; ++f)
        {
            const int o = m.own[f], nb = m.nei[f];
            twoCellFlux(X + size_t(o)*NV, X + size_t(nb)*NV, m.thin ? &G[size_t(o)*DIM*NV] : nullptr, m.thin ? &G[size_t(nb)*DIM*NV] : nullptr, m.d[f], rem[o], rem[nb], muc[o], muc[nb], m.hc2[o], m.hc2[nb], m.w[f], m.delta[f], m.n[f], phi, phiRC, &fl[size_t(f)*NV]);
        }
        for (int f = 0; f < NS; ++f)
        {
            const int o = m.sown[f];
            T Y[NV];
            Var::put(mirror(Var::state(X + size_t(o)*NV), m.sn[f].data()), Y);
            if (m.thin) mirrorGrad(&G[size_t(o)*DIM*NV], m.sn[f], g);
            twoCellFlux(X + size_t(o)*NV, Y, m.thin ? &G[size_t(o)*DIM*NV] : nullptr, m.thin ? g : nullptr, 2.0*m.ss1[f]*m.sn[f], rem[o], mirror(rem[o], m.sn[f].data()), muc[o], muc[o], m.hc2[o], m.hc2[o], 0.5, 2.0*m.ss1[f], m.sn[f],
                        m.sThin[f] ? 0.0 : phi, phiRC, &fl[size_t(NF + f)*NV]);     // across one cell the mean gradient is the compact one
        }
        for (int b = 0; b < NB; ++b)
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
            const St s = Var::state(Fb);
            Sp sp;
            sp.c = faceClosure(s, gradOf(g), viscosity(P.mu0, P.omega, s.th), P.patch[m.bpatch[b]].type == WALL);
            moments(s, sp);
            Var::put(flux(s, sp, dot(s.u, n.data()), n.data()), &fl[size_t(NF + NS + b)*NV]);
            boundaryRows(b, s, sp.c, Fb, U1, U2, s1, s2, Rout + size_t(N + b)*NV);
        }
        for (int c = 0; c < N; ++c)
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
        if (P.pinCell >= 0) Rout[size_t(P.pinCell)*NV] = X[size_t(P.pinCell)*NV] - P.meanRho;
        return true;
    }

private:
    static Gr gradOf(const T* g) { Gr o; gradient<K>(g, o); return o; }

    // ---- what differs between the two models
    void parts(const State<T>& s, const Grad<T>& g, const T& mu, Split<T>& o) const { gradientParts(s, g, mu, o); }
    void parts(const State26<T>& s, const Grad26<T>& g, const T& mu, Split26<T>& o) const { gradientParts(s, g, mu, P.rates, o); }
    State<T> cellSources(const State<T>& s, const Grad<T>& g, const Closure<T>& c, const T& mu) const { return sources(s, g, c, mu, P.force); }
    State26<T> cellSources(const State26<T>& s, const Grad26<T>& g, const Closure26<T>& c, const T& mu) const { return sources(s, g, c, mu, P.rates, P.force); }
    Closure<T> faceClosure(const State<T>& s, const Grad<T>& g, const T& mu, bool wall) const { return closure(s, g, mu, wall ? P.wallVariant : P.variant); }
    Closure26<T> faceClosure(const State26<T>& s, const Grad26<T>& g, const T& mu, bool) const { return closure26(s, g, mu, P.rates); }
    Closure26<T> cellClosure(int, const State26<T>& s, const Grad26<T>& g, const T& mu) const { return closure26(s, g, mu, P.rates); }
    Closure<T> cellClosure(int c, const State<T>& s, const Grad<T>& g, const T& mu) const
    {
        if (P.kp) { Closure<T> o = closure(s, g, mu, P.variant); P.kp->blend(c, o); return o; }
        if (P.wallDistance.empty()) return closure(s, g, mu, P.variant);
        using std::sqrt; using std::exp;
        // y = d/(range lambda), lambda = mu sqrt(pi theta/2)/p; weight 1 - exp(-y^2)
        const T y = P.wallDistance[c]*s.r*s.th/(P.wallRange*1.2533141373155*mu*sqrt(s.th)), y2 = y*y;
        if (allPositive(T(y2 - 40.0))) return closure(s, g, mu, P.variant);
        const T w0 = exp(-y2), w1 = 1.0 - w0;
        const Closure<T> a = closure(s, g, mu, P.variant), b = closure(s, g, mu, P.wallVariant);
        Closure<T> o;
        for (int i = 0; i < 10; ++i) o.m[i] = w1*a.m[i] + w0*b.m[i];
        for (int i = 0; i < 6; ++i) o.R[i] = w1*a.R[i] + w0*b.R[i];
        o.D = w1*a.D + w0*b.D;
        return o;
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

    void faceFlux(const T* Uo, const T* Un, const T* Go, const T* Gn, const Sp& ro, const Sp& rn, const T& muo, const T& mun,
                  double ho, double hn, double w, double delta, const Vec& n, const Vec& d, const Vec& off, T* out) const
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
        const St s = Var::state(u);
        Sp sp;
        parts(s, gradOf(g), viscosity(P.mu0, P.omega, s.th), sp);
        addMean(sp, 1.0, w, ro, w1, rn);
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
        Var::put(flux(s, sp, vn, n.data()), out);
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
    }

    // -1/2 (|u_n| + c) dW, W: the densities of the balance laws, c = 2.13 sqrt(theta) the fastest signal of Grad's equations
    static void dissipate(const St& s, const T& un, const T* jump, T* out)
    {
        using std::sqrt;
        const T c = 0.5*(sqrt(un*un + 0.01*s.th) + 2.13*sqrt(s.th));
        const St d = Var::state(jump);
        St w = d;
        T k(0), e(0);
        for (int i = 0; i < 3; ++i) { k += 0.5*s.u[i]*s.u[i]; e += s.u[i]*d.u[i]; w.u[i] = s.u[i]*d.r + s.r*d.u[i]; }
        w.th = (1.5*s.th + k)*d.r + s.r*e + 1.5*s.r*d.th;
        T o[NV];
        Var::put(w, o);
        for (int v = 0; v < NV; ++v) out[v] -= c*o[v];
    }

    void twoCellFlux(const T* Uo, const T* Un, const T* Ho, const T* Hn, const Vec& d, const Sp& ro, const Sp& rn, const T& muo, const T& mun, double ho, double hn,
                     double w, double delta, const Vec& n, double phi, double phiRC, T* out) const
    {
        const double w1 = 1.0 - w;
        T u[NV], g[DIM*NV];
        for (int v = 0; v < NV; ++v)
        {
            u[v] = w*Uo[v] + w1*Un[v];
            const T cn = (Un[v] - Uo[v])/delta;
            for (int i = 0; i < DIM; ++i) g[i*NV + v] = cn*n[i];
        }
        const St s = Var::state(u);
        const T muf = viscosity(P.mu0, P.omega, s.th);
        Sp sp;
        parts(s, gradOf(g), muf, sp);
        if (Ho)
        {
            Sp st;
            for (int v = 0; v < NV; ++v)
            {
                T a[DIM], ad(0);
                for (int i = 0; i < DIM; ++i) { a[i] = w*Ho[i*NV + v] + w1*Hn[i*NV + v]; ad += a[i]*d[i]; }
                const T cn = (Un[v] - Uo[v] - ad)/delta;
                for (int i = 0; i < DIM; ++i) g[i*NV + v] = a[i] + cn*n[i];
            }
            parts(s, gradOf(g), muf, st);
            sp.c = st.c;
        }
        addMean(sp, phi, w, ro, w1, rn);
        const int iT = Var::iT;
        const T dd = 0.5*(P.rcV*(ho/muo + hn/mun) + P.rcK*(muo/(Uo[0]*Uo[0]*Uo[iT]) + mun/(Un[0]*Un[0]*Un[iT])));
        const T vn = dot(s.u, n.data()) - phiRC*dd*(Un[0]*Un[iT] - Uo[0]*Uo[iT])/delta;
        Var::put(flux(s, sp, vn, n.data()), out);
        if (P.eps2 != 0.0 || P.eps4 != 0.0)
        {
            T jump[NV];
            for (int v = 0; v < NV; ++v) jump[v] = (P.eps2 + phi*P.eps4)*(Un[v] - Uo[v]);
            dissipate(s, dot(s.u, n.data()), jump, out);
        }
    }

    // two tangents to a face with the outward normal no = -n
    static void tangents(const Vec& no, const double* n, double tg[2][3])
    {
        tg[0][0] = -no[1]; tg[0][1] = no[0]; tg[0][2] = 0.0; tg[1][0] = tg[1][1] = 0.0; tg[1][2] = 1.0;
        if (DIM == 2) return;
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

    void boundaryRows(int b, const State<T>& s, const Closure<T>& c, const T* Fb, const T* U1, const T* U2, double s1, double s2, T* R) const
    {
        double L1, L2, Z1, Z2;
        extrapolation(s1, s2, L1, L2, Z1, Z2);
        const Vec &no = m.bn[b];
        const double n[3] = {-no[0], -no[1], -no[2]};                    // into the gas
        double tg[2][3];
        tangents(no, n, tg);
        const PatchData& pd = P.patch[m.bpatch[b]];
        const State<T> a1 = Var::state(U1), a2 = Var::state(U2);
        const int iT = Var::iT;
        auto lin = [&](const T& x, const T& y1, const T& y2) { return T(x - (L1*y1 + L2*y2)); };
        auto even = [&](const T& x, const T& y1, const T& y2) { return T(x - (Z1*y1 + Z2*y2)); };
        const T pb = s.r*s.th, p1 = a1.r*a1.th, p2 = a2.r*a2.th;
        // p, sigma_na, q_n linear from the gas
        auto stressFree = [&](int k)
        {
            R[k++] = lin(pb, p1, p2);
            for (int a = 0; a < DIM - 1; ++a) R[k++] = lin(proj2(s.s, n, tg[a]), proj2(a1.s, n, tg[a]), proj2(a2.s, n, tg[a]));
            R[k] = lin(dot(s.q, n), dot(a1.q, n), dot(a2.q, n));
        };
        if (pd.type == WALL)
        {
            WallData w;
            w.Tw = pd.T; w.chi = pd.chi; w.tangentialPe = P.tangentialPe && DIM == 2; w.k = P.wall;
            const Vec& x = m.bx[b];
            const double r[3] = {x[0] - pd.origin[0], x[1] - pd.origin[1], x[2] - pd.origin[2]};
            w.uw[0] = pd.U[0] + pd.omega[1]*r[2] - pd.omega[2]*r[1];
            w.uw[1] = pd.U[1] + pd.omega[2]*r[0] - pd.omega[0]*r[2];
            w.uw[2] = pd.U[2] + pd.omega[0]*r[1] - pd.omega[1]*r[0];
            const int k = wallRows<DIM>(s, c, n, tg, w, R);
            const bool edge = size_t(b) < P.jumpFree.size() && P.jumpFree[b];
            if (P.outgoing && !edge)
            {
                // the waves that run to the wall: sigma_na - rho sqrt(theta) u_a and q_n - sqrt(15/4) rho theta^(1/2) theta
                using std::sqrt;
                const T z = a1.r*sqrt(a1.th);
                R[k] = lin(pb, p1, p2);
                for (int a = 0; a < DIM - 1; ++a)
                    R[k + 1 + a] = lin(proj2(s.s, n, tg[a]), proj2(a1.s, n, tg[a]), proj2(a2.s, n, tg[a])) - z*lin(dot(s.u, tg[a]), dot(a1.u, tg[a]), dot(a2.u, tg[a]));
                R[k + DIM] = lin(dot(s.q, n), dot(a1.q, n), dot(a2.q, n)) - 1.9364916731037*z*lin(s.th, a1.th, a2.th);
            }
            else if (pd.chi > 0.0 && !edge) stressFree(k);
            else
            {
                R[k] = lin(pb, p1, p2);
                for (int a = 0; a < DIM - 1; ++a) R[k + 1 + a] = lin(dot(s.u, tg[a]), dot(a1.u, tg[a]), dot(a2.u, tg[a]));
                R[k + DIM] = lin(s.th, a1.th, a2.th);
            }
            return;
        }
        if (pd.type == FREE_STREAM)
        {
            const double un = pd.U[0]*no[0] + pd.U[1]*no[1] + pd.U[2]*no[2], a = std::sqrt(5.0/3.0*pd.T);
            if (un <= 0.0)
            {
                if (-un >= a)
                {
                    State<T> r = s;
                    r.r = s.r - pd.p/pd.T; r.th = s.th - pd.T;
                    for (int i = 0; i < 3; ++i) r.u[i] = s.u[i] - pd.U[i];
                    Var::put(r, R);
                    return;
                }
                int k = 0;
                for (int i = 0; i < DIM; ++i) R[k++] = s.u[i] - pd.U[i];
                R[k++] = s.th - pd.T;
                R[k++] = proj2(s.s, n, n);
                for (int i = 0; i < DIM - 1; ++i) R[k++] = dot(s.q, tg[i]);
                if (DIM == 2) R[k++] = proj2(s.s, tg[0], tg[0]);
                else { R[k++] = proj2(s.s, tg[0], tg[0]) - proj2(s.s, tg[1], tg[1]); R[k++] = proj2(s.s, tg[0], tg[1]); }
                stressFree(k);
                return;
            }
            for (int v = 0; v < NV; ++v) R[v] = even(Fb[v], U1[v], U2[v]);
            for (int i = 0; i < DIM; ++i) R[1 + i] = lin(Fb[1 + i], U1[1 + i], U2[1 + i]);
            R[0] = un < a ? T(pb - pd.p) : lin(pb, p1, p2);
            return;
        }
        // pressure inlet and outlet
        for (int v = 0; v < NV; ++v) R[v] = even(Fb[v], U1[v], U2[v]);
        R[0] = pb - pd.p;
        const bool rel = pd.type == PRESSURE_OUTLET && pd.relaxed;
        R[1] = rel ? even(dot(s.u, n), dot(a1.u, n), dot(a2.u, n)) : lin(dot(s.u, n), dot(a1.u, n), dot(a2.u, n));
        for (int a = 0; a < DIM - 1; ++a) R[2 + a] = rel ? even(dot(s.u, tg[a]), dot(a1.u, tg[a]), dot(a2.u, tg[a])) : dot(s.u, tg[a]);
        if (pd.type == PRESSURE_INLET) R[iT] = s.th - pd.T;
    }

    // the same for R26: 17 (planar 11) conditions of the wall, and nine (six) moments that are odd in the normal velocity from the gas
    void boundaryRows(int b, const State26<T>& s, const Closure26<T>& c, const T* Fb, const T* U1, const T* U2, double s1, double s2, T* R) const
    {
        using std::sqrt;
        double L1, L2, Z1, Z2;
        extrapolation(s1, s2, L1, L2, Z1, Z2);
        const Vec &no = m.bn[b];
        const double n[3] = {-no[0], -no[1], -no[2]};                    // into the gas
        double tg[2][3];
        tangents(no, n, tg);
        const PatchData& pd = P.patch[m.bpatch[b]];
        const State26<T> a1 = Var::state(U1), a2 = Var::state(U2);
        const int iT = Var::iT;
        auto lin = [&](const T& x, const T& y1, const T& y2) { return T(x - (L1*y1 + L2*y2)); };
        auto even = [&](const T& x, const T& y1, const T& y2) { return T(x - (Z1*y1 + Z2*y2)); };
        const T pb = s.r*s.th, p1 = a1.r*a1.th, p2 = a2.r*a2.th;
        Frame26<T> f, f1, f2;
        if (pd.type == WALL || pd.type == FREE_STREAM) { frame<DIM>(s, n, tg, f); frame<DIM>(a1, n, tg, f1); frame<DIM>(a2, n, tg, f2); }
        // p, sigma_na, q_n, m_nnn, m_nab, R_na linear from the gas; waves: less the speed times the moment that each of them carries
        auto odd = [&](int k, bool waves)
        {
            const T a = sqrt(a1.th), z = waves ? T(a1.r*a) : T(0), y = waves ? a : T(0);
            R[k++] = lin(pb, p1, p2);
            for (int i = 0; i < DIM - 1; ++i) R[k++] = lin(f.sna[i], f1.sna[i], f2.sna[i]) - z*lin(dot(s.u, tg[i]), dot(a1.u, tg[i]), dot(a2.u, tg[i]));
            R[k++] = lin(f.qn, f1.qn, f2.qn) - 1.9364916731037*z*lin(s.th, a1.th, a2.th);
            R[k++] = lin(f.mnnn, f1.mnnn, f2.mnnn) - 1.3416407864999*y*lin(f.snn, f1.snn, f2.snn);
            for (int i = 0; i < DIM - 1; ++i) R[k++] = lin(f.mnab[i], f1.mnab[i], f2.mnab[i]) - y*lin(f.sab[i], f1.sab[i], f2.sab[i]);
            for (int i = 0; i < DIM - 1; ++i) R[k++] = lin(f.Rna[i], f1.Rna[i], f2.Rna[i]) - 2.3664319132398*y*lin(f.qa[i], f1.qa[i], f2.qa[i]);
        };
        if (pd.type == WALL)
        {
            WallData w;
            w.Tw = pd.T; w.chi = pd.chi;
            const Vec& x = m.bx[b];
            const double r[3] = {x[0] - pd.origin[0], x[1] - pd.origin[1], x[2] - pd.origin[2]};
            w.uw[0] = pd.U[0] + pd.omega[1]*r[2] - pd.omega[2]*r[1];
            w.uw[1] = pd.U[1] + pd.omega[2]*r[0] - pd.omega[0]*r[2];
            w.uw[2] = pd.U[2] + pd.omega[0]*r[1] - pd.omega[1]*r[0];
            frame<DIM>(c, n, tg, f);
            int k = wallRows26<DIM>(s, f, n, tg, w, P.guEmersonWalls, R);
            const bool edge = size_t(b) < P.jumpFree.size() && P.jumpFree[b];
            if (!edge && pd.chi > 0.0) { odd(k, P.outgoing); return; }
            // next to concave edges: p, u_a, theta, sigma_nn, sigma_ab and q_a
            R[k++] = lin(pb, p1, p2);
            for (int i = 0; i < DIM - 1; ++i) R[k++] = lin(dot(s.u, tg[i]), dot(a1.u, tg[i]), dot(a2.u, tg[i]));
            R[k++] = lin(s.th, a1.th, a2.th);
            R[k++] = lin(f.snn, f1.snn, f2.snn);
            for (int i = 0; i < DIM - 1; ++i) R[k++] = lin(f.sab[i], f1.sab[i], f2.sab[i]);
            for (int i = 0; i < DIM - 1; ++i) R[k++] = lin(f.qa[i], f1.qa[i], f2.qa[i]);
            return;
        }
        if (pd.type == FREE_STREAM)
        {
            const double un = pd.U[0]*no[0] + pd.U[1]*no[1] + pd.U[2]*no[2], a = std::sqrt(5.0/3.0*pd.T);
            if (un <= 0.0)
            {
                if (-un >= a)
                {
                    State26<T> r = s;
                    r.r = s.r - pd.p/pd.T; r.th = s.th - pd.T;
                    for (int i = 0; i < 3; ++i) r.u[i] = s.u[i] - pd.U[i];
                    Var::put(r, R);
                    return;
                }
                int k = 0;
                for (int i = 0; i < DIM; ++i) R[k++] = s.u[i] - pd.U[i];
                R[k++] = s.th - pd.T;
                R[k++] = f.snn; R[k++] = f.Rnn; R[k++] = f.D;
                for (int i = 0; i < DIM - 1; ++i) { R[k++] = f.qa[i]; R[k++] = f.mnna[i]; R[k++] = f.mabc[i]; }
                if (DIM == 2) { R[k++] = f.sab[0]; R[k++] = f.Rab[0]; }
                else
                {
                    R[k++] = f.sab[0] + 0.5*f.snn; R[k++] = f.sab[1];
                    R[k++] = f.Rab[0] + 0.5*f.Rnn; R[k++] = f.Rab[1];
                }
                odd(k, false);
                return;
            }
            for (int v = 0; v < NV; ++v) R[v] = even(Fb[v], U1[v], U2[v]);
            for (int i = 0; i < DIM; ++i) R[1 + i] = lin(Fb[1 + i], U1[1 + i], U2[1 + i]);
            R[0] = un < a ? T(pb - pd.p) : lin(pb, p1, p2);
            return;
        }
        // pressure inlet and outlet
        for (int v = 0; v < NV; ++v) R[v] = even(Fb[v], U1[v], U2[v]);
        R[0] = pb - pd.p;
        const bool rel = pd.type == PRESSURE_OUTLET && pd.relaxed;
        R[1] = rel ? even(dot(s.u, n), dot(a1.u, n), dot(a2.u, n)) : lin(dot(s.u, n), dot(a1.u, n), dot(a2.u, n));
        for (int a = 0; a < DIM - 1; ++a) R[2 + a] = rel ? even(dot(s.u, tg[a]), dot(a1.u, tg[a]), dot(a2.u, tg[a])) : dot(s.u, tg[a]);
        if (pd.type == PRESSURE_INLET) R[iT] = s.th - pd.T;
    }
};

} // namespace r13

#endif
