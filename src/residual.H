/*---------------------------------------------------------------------------*\
  momentFoam: discrete steady R13 equations on a polyhedral mesh.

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
    relaxed velocity); the rest is extrapolated;
  * kinetic inlet (ports.H, layer.H): p and theta that belong to the velocity of the gas, the velocity of the stream along
    the patch, sigma_nn, sigma_ab and the heat flux zero; p and sigma_na are extrapolated;
  * vacuum (ports.H): all is extrapolated, and of the molecules those that run outwards are left.

  lowOrder(): a simpler operator that couples a cell to its neighbours only; its Jacobian is the preconditioner in three
  dimensions (solver.H), the solution does not depend on it.
\*---------------------------------------------------------------------------*/
#ifndef R13_RESIDUAL_H
#define R13_RESIDUAL_H

#include "kernels.H"
#include "mesh.H"
#include "ports.H"
#include "precursor.H"

namespace r13
{

struct Problem
{
    double mu0 = 0.05, omega = 1.0;                     // mu = mu0 theta^omega, or by Sutherland's law with this constant:
    double suth = 0;
    template<class T> T viscosity(const T& th) const { return suth > 0 ? r13::sutherland(mu0, suth, th) : r13::viscosity(mu0, omega, th); }
    std::vector<PatchData> patch;
    std::vector<char> jumpFree;                         // per boundary face: 1 = extrapolate p, u_a, theta
    Variant variant, wallVariant;                       // of the closure: in the gas, and at walls
    std::vector<double> wallDistance;                   // of the cells; empty: variant everywhere
    bool wallClosure = true;                            // the closure at walls is another one than in the gas
    double wallRange = 3.0;                             // the variants pass into each other over this many local mean free paths
    // Rusanov dissipation: eps2 on the differences of the cell values (stages on the way to the solution), eps4 on the
    // differences of the values that both cells give at the face by linear reconstruction, epsS times the relative
    // difference of these face values (pressure and temperature) again on the cell values: large only where the mesh does
    // not resolve the flow
    double eps2 = 0.0, eps4 = 0.0, epsS = 0.0;
    double rcV = 1.0, rcK = 16.0/15.0;                  // of Rhie & Chow: the parts hc2/mu and mu/(rho^2 theta)
    bool tangentialPe = false;
    WallCoefficients wall;
    bool outgoing = true;                               // walls: extrapolate the waves that run to the wall
    double force[3] = {0, 0, 0};                        // acceleration
    int pinCell = -1;                                   // closed domain: its mass balance is replaced by a condition on
    double meanRho = 1.0;                               //   the mean density (pinLocal: on the density of this cell)
    bool pinLocal = false;
    std::shared_ptr<Precursor> kp;                      // normal shock: molecules that come back through it (precursor.H)
    int stream = -1;                                    // the patch of the stream
    bool farWaves = true;                               // free stream: conditions that let sound waves out (FarField)
};

// The stream far away, at a boundary face with the outward normal n where its velocity un along n is below the speed of
// sound a: no wave comes in. Deviations from the stream are marked ', P = p'/(rho a^2), M is the Mach number, e the direction
// of the stream, s the direction across it in the plane of n and e.
//   Stream slower than sound: a sound wave that runs out along n has u' = a P n. Where the stream leaves, a wake may leave as
//     well, slower along the stream at the pressure of the stream; without it u'.e = -a P/M, and only the velocity across the
//     stream counts: u.s = a P (1 + n.e/M)/(n.s).
//   Stream faster than sound: behind an oblique shock, and to second order in an expansion, u'.e = -a P/M and
//     u.s = a (P/M) ((A - P)/(3/4 + P))^(1/2) with A = 3/4 (M^2 - 1); beyond 0.6 of the pressure at the largest deflection on
//     along the tangent. Between Mach 1.1 and 1.4 a mean of both.
// Where the stream enters it brings its total enthalpy too.
// waves = false: velocity and temperature of the stream where it enters, its pressure where it leaves. The boundary then has to
// be very far away at Mach numbers around one, and a stream slower than sound may choke at it.
struct FarField
{
    double un, a, ra, M, w = 0.0;                       // ra: rho a; w: weight of the shock
    double e[3] = {0, 0, 0}, s[3] = {0, 0, 0}, cs = 0.0, sn = 0.0;      // n = cs e + sn s
    double A = 0.0, Pc = 0.0, fc = 0.0, gc = 0.0, g0 = 1.0;
    bool waves;

    FarField(const PatchData& pd, const Vec& n, bool wv) : waves(wv)
    {
        un = pd.U[0]*n[0] + pd.U[1]*n[1] + pd.U[2]*n[2];
        a = std::sqrt(5.0/3.0*pd.T);
        ra = pd.p/pd.T*a;
        const double U = std::sqrt(pd.U[0]*pd.U[0] + pd.U[1]*pd.U[1] + pd.U[2]*pd.U[2]);
        M = U/a;
        if (!waves || !subsonic() || !(M > 0.0)) return;
        cs = un/U; sn = std::sqrt(std::max(0.0, 1.0 - cs*cs));
        for (int i = 0; i < 3; ++i) { e[i] = pd.U[i]/U; s[i] = sn > 1e-8 ? (n[i] - cs*e[i])/sn : 0.0; }
        w = std::min(1.0, std::max(0.0, (M - 1.1)/0.3));
        if (w > 0.0)
        {
            A = 0.75*(M*M - 1.0);
            Pc = 0.15*(A - 2.25 + std::sqrt((A - 2.25)*(A - 2.25) + 12.0*A));
            fc = Pc/M*std::sqrt((A - Pc)/(0.75 + Pc));
            gc = fc/Pc*(1.0 - 0.5*Pc*(0.75 + A)/((A - Pc)*(0.75 + Pc)));
        }
        g0 = (1.0 - w)*(1.0 + cs/M) + w*sn*std::sqrt(std::max(0.0, M*M - 1.0))/M;
    }
    bool enters() const { return un <= 1e-9*a; }        // on a boundary along the stream too, whatever the rounding of n
    bool subsonic() const { return std::fabs(un) < a; }

    // u.s/a behind an oblique shock
    double shock(double P) const { return P > Pc ? fc + gc*(P - Pc) : P/M*std::sqrt((A - P)/(0.75 + std::max(P, -0.7))); }
    Pack shock(const Pack& P) const { Pack r; for (int i = 0; i < Pack::W; ++i) r.set(i, shock(P[i])); return r; }

    static double least(double x, double y) { return std::min(x, y); }
    static Pack least(const Pack& x, const Pack& y) { Pack r; for (int i = 0; i < Pack::W; ++i) r.set(i, std::min(x[i], y[i])); return r; }

    // The heat flux normal to the boundary where the stream enters slower than sound: that of the gas in front of it, qe, as long as this is small. It stays
    // below 5 % of p theta^(1/2), and goes to zero where the gas on the boundary enters with the speed of sound. Were it free, energy could leave there
    // against the stream, and the equations have solutions that do so, with a jump of the pressure just behind the boundary
    template<class T> static T heatIn(const T& p, const T& th, const T& un, const T& qe)
    {
        using std::sqrt;
        const T d = -least(T(-least(T(1.0 + un/sqrt(5.0/3.0*th)), T(0.0790569415042095))), T(0.0));        // 1 - Mach number along the normal, 0 to 0.079
        const T h = 16.0*p*d*d;                                                                             // twice the limit, over theta^(1/2)
        return h*h*th*qe/(h*h*th + qe*qe + 1e-60);
    }

    // the row for p where the stream leaves
    template<class T> T outflow(const PatchData& pd, const T& p, const T* u) const
    {
        const T dp = p - pd.p;
        if (!waves) return dp;
        T g = (1.0 - w)*(1.0 + cs/M)*dp - sn*ra*dot(u, s);
        if (w > 0.0) g += w*sn*ra*a*shock(T(dp/(ra*a)));
        return T(g/g0);
    }

    // the rows for velocity and temperature where the stream enters; tg: unit vectors along the boundary
    template<int DIM, class T> bool inflow(const PatchData& pd, const T& p, const T* u, const T& th, const Vec& n, const double (*tg)[3], T* R) const
    {
        T du[3];
        for (int i = 0; i < 3; ++i) du[i] = u[i] - pd.U[i];
        R[DIM] = th - pd.T;
        if (waves)
        {
            const T v = (p - pd.p)/ra;
            for (int i = 0; i < 3; ++i) du[i] -= (1.0 - w)*n[i]*v;
            if (w > 0.0)
            {
                const T f = a*shock(T(v/a));
                for (int i = 0; i < 3; ++i) du[i] -= w*(s[i]*f - e[i]/M*v);
            }
            R[DIM] += 0.2*(u[0]*u[0] + u[1]*u[1] + u[2]*u[2] - M*M*a*a);
        }
        R[0] = dot(du, n.data());
        if (waves)
        {
            // A wave that runs out against the stream can speed it up to the speed of sound, not beyond: there it would stand still. Without this limit the
            // equations have solutions with gas that enters cold and faster than sound at a low pressure, and a shock just behind the boundary
            using std::sqrt;
            if (!allPositive(th)) return false;
            R[0] = least(R[0], T(dot(u, n.data()) + sqrt(5.0/3.0*th)));
        }
        for (int i = 0; i < DIM - 1; ++i) R[1 + i] = dot(du, tg[i]);
        return true;
    }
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
    std::vector<Closure<T>> cc, cb;                     // closure fields of the cells and boundary faces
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
        return pd.type == PRESSURE_INLET || pd.type == PRESSURE_OUTLET || pd.type == VACUUM || (pd.type == FREE_STREAM && !FarField(pd, n, false).enters());
    }

    // the returning molecules of a normal shock; the Jacobian (Pack) takes them as they were
    void precursor(const double* X) const
    {
        const PatchData& p = P.patch[P.stream];
        P.kp->template update<DIM>(X, p.p/p.T, std::sqrt(p.U[0]*p.U[0] + p.U[1]*p.U[1] + p.U[2]*p.U[2]), p.T, P.mu0, P.omega);
    }
    void precursor(const Pack*) const {}

    // cells behind the boundary faces: R26 can make the rows of these faces alone (residual26.H), here all rows are made
    const std::vector<int>* behind = nullptr;

    // false: a density or temperature is not positive, in a cell, on a boundary face, or where the cells are extended to a face
    bool operator()(const T* X, T* Rout)
    {
        const int N = m.N, NF = m.NF, NS = m.NS, NB = m.NB;
        const T* F = X + size_t(N)*NV;
        for (int e = 0; e < N + NB; ++e)
            if (!allPositive(X[size_t(e)*NV]) || !allPositive(X[size_t(e)*NV + Var::iT])) return false;
        if (P.kp) precursor(X);
        G.resize(size_t(N)*DIM*NV); Gb.resize(size_t(NB)*DIM*NV); Ub.resize(size_t(NB)*2*NV);
        fl.resize(size_t(NF + NS + NB)*NV); rem.resize(N); cc.resize(N); cb.resize(NB); muc.resize(N); bMass.resize(NB);
        int bad = 0;                                    // faces to which the cells give such a state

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
            const State<T> s = Var::state(X + size_t(c)*NV);
            const Grad<T> g = grad<DIM>(&G[size_t(c)*DIM*NV]);
            muc[c] = P.viscosity(s.th);
            const Closure<T> cl = cc[c] = cellClosure(c, s, g, muc[c]);
            Split<T> gp;
            gradientParts(s, g, muc[c], gp);
            Split<T>& r = rem[c];
            for (int i = 0; i < 6; ++i) { r.s[i] = s.s[i] - gp.s[i]; r.c.R[i] = cl.R[i] - gp.c.R[i]; }
            for (int i = 0; i < 3; ++i) r.q[i] = s.q[i] - gp.q[i];
            for (int i = 0; i < 10; ++i) r.c.m[i] = cl.m[i] - gp.c.m[i];
            r.c.D = cl.D - gp.c.D;
            // the rest of the row waits for the fluxes
            T rq[3], rs[6];
            relaxation(s, g, cl, muc[c], P.variant.fq, rq, rs);
            State<T> a;
            a.r = T(0); a.th = T(0);
            for (int i = 0; i < 3; ++i) { a.u[i] = -s.r*P.force[i]; a.th -= s.r*P.force[i]*s.u[i]; a.q[i] = rq[i]; }
            for (int i = 0; i < 6; ++i) a.s[i] = rs[i];
            Var::put(a, Rout + size_t(c)*NV);
        }
#pragma omp for schedule(static) reduction(+:bad)
        for (int f = 0; f < NF; ++f)
        {
            const int o = m.own[f], nb = m.nei[f];
            bad += !faceFlux(X + size_t(o)*NV, X + size_t(nb)*NV, &G[size_t(o)*DIM*NV], &G[size_t(nb)*DIM*NV], rem[o], rem[nb], muc[o], muc[nb],
                     m.hc2[o], m.hc2[nb], m.w[f], m.delta[f], m.n[f], m.d[f], m.off[f], &fl[size_t(f)*NV]);
        }
#pragma omp for schedule(static) reduction(+:bad)
        for (int f = 0; f < NS; ++f)
        {
            const int o = m.sown[f];
            const Vec& n = m.sn[f];
            T Y[NV], g[DIM*NV];
            Var::put(mirror(Var::state(X + size_t(o)*NV), n.data()), Y);
            mirrorGrad(&G[size_t(o)*DIM*NV], n, g);
            bad += !faceFlux(X + size_t(o)*NV, Y, &G[size_t(o)*DIM*NV], g, rem[o], mirror(rem[o], n.data()), muc[o], muc[o],
                     m.hc2[o], m.hc2[o], 0.5, 2.0*m.ss1[f], n, 2.0*m.ss1[f]*n, m.soff[f], &fl[size_t(NF + f)*NV]);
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
            Split<T> sp;
            const PatchData& pd = P.patch[m.bpatch[b]];
            if (extrapolatesClosure(pd, n))
            {
                double L1, L2, Z1, Z2;
                extrapolation(s1, s2, L1, L2, Z1, Z2);
                for (int i = 0; i < 10; ++i) sp.c.m[i] = Z1*cc[o].m[i] + Z2*cc[k2].m[i];
                for (int i = 0; i < 6; ++i) sp.c.R[i] = Z1*cc[o].R[i] + Z2*cc[k2].R[i];
                sp.c.D = Z1*cc[o].D + Z2*cc[k2].D;
            }
            else sp.c = closure(s, grad<DIM>(g), P.viscosity(s.th), P.patch[m.bpatch[b]].type == WALL ? P.wallVariant : P.variant);
            cb[b] = sp.c;
            for (int i = 0; i < 6; ++i) sp.s[i] = s.s[i];
            for (int i = 0; i < 3; ++i) sp.q[i] = s.q[i];
            const T vn = dot(s.u, n.data());
            Var::put(flux(s, sp, vn, n.data()), &fl[size_t(NF + NS + b)*NV]);
            bMass[b] = s.r*vn*m.bA[b];
            bad += !boundaryRows(b, s, sp.c, Fb, V1, V2, s1, s2, Rout + size_t(N + b)*NV);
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
        none = grad<DIM>(g);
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
            const State<T> s = Var::state(U);
            const Grad<T> gr = grad<DIM>(g);
            muc[c] = P.viscosity(s.th);
            Split<T>& r = rem[c];
            for (int i = 0; i < 6; ++i) r.s[i] = s.s[i];
            for (int i = 0; i < 3; ++i) r.q[i] = s.q[i];
            r.c = cellClosure(c, s, h ? grad<DIM>(h) : none, muc[c]);
            T rq[3], rs[6];
            relaxation(s, gr, r.c, muc[c], P.variant.fq, rq, rs);
            if (h)
            {
                Split<T> gp;
                gradientParts(s, grad<DIM>(h), muc[c], gp);
                for (int i = 0; i < 6; ++i) r.c.R[i] -= gp.c.R[i];
                for (int i = 0; i < 10; ++i) r.c.m[i] -= gp.c.m[i];
                r.c.D -= gp.c.D;
            }
            State<T> a;
            a.r = T(0); a.th = T(0);
            for (int i = 0; i < 3; ++i) { a.u[i] = -s.r*P.force[i]; a.th -= s.r*P.force[i]*s.u[i]; a.q[i] = rq[i]; }
            for (int i = 0; i < 6; ++i) a.s[i] = rs[i];
            Var::put(a, Rout + size_t(c)*NV);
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
            Split<T> sp;
            sp.c = closure(s, grad<DIM>(g), P.viscosity(s.th), P.patch[m.bpatch[b]].type == WALL ? P.wallVariant : P.variant);
            for (int i = 0; i < 6; ++i) sp.s[i] = s.s[i];
            for (int i = 0; i < 3; ++i) sp.q[i] = s.q[i];
            Var::put(flux(s, sp, dot(s.u, n.data()), n.data()), &fl[size_t(NF + NS + b)*NV]);
            ok = boundaryRows(b, s, sp.c, Fb, U1, U2, s1, s2, Rout + size_t(N + b)*NV);
        }
        if (!ok) return false;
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

    // false, and no flux: the values reconstructed at the face are not a state of a gas
    bool faceFlux(const T* Uo, const T* Un, const T* Go, const T* Gn, const Split<T>& ro, const Split<T>& rn, const T& muo, const T& mun,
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
        const State<T> s = Var::state(u);
        if (skew && !(allPositive(s.r) && allPositive(s.th))) { for (int v = 0; v < NV; ++v) out[v] = T(0); return false; }
        Split<T> sp;
        gradientParts(s, grad<DIM>(g), P.viscosity(s.th), sp);
        for (int i = 0; i < 6; ++i) { sp.s[i] += w*ro.s[i] + w1*rn.s[i]; sp.c.R[i] += w*ro.c.R[i] + w1*rn.c.R[i]; }
        for (int i = 0; i < 3; ++i) sp.q[i] += w*ro.q[i] + w1*rn.q[i];
        for (int i = 0; i < 10; ++i) sp.c.m[i] += w*ro.c.m[i] + w1*rn.c.m[i];
        sp.c.D += w*ro.c.D + w1*rn.c.D;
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
        return true;
    }

    // -1/2 (|u_n| + c) dW, W: the densities of the balance laws, c = 2.13 sqrt(theta) the fastest signal of Grad's equations
    static void dissipate(const State<T>& s, const T& un, const T* jump, T* out)
    {
        using std::sqrt;
        const T c = 0.5*(sqrt(un*un + 0.01*s.th) + 2.13*sqrt(s.th));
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
        const State<T> s = Var::state(u);
        const T muf = P.viscosity(s.th);
        Split<T> sp;
        gradientParts(s, grad<DIM>(g), muf, sp);
        if (Ho)
        {
            Split<T> st;
            for (int v = 0; v < NV; ++v)
            {
                T a[DIM], ad(0);
                for (int i = 0; i < DIM; ++i) { a[i] = w*Ho[i*NV + v] + w1*Hn[i*NV + v]; ad += a[i]*d[i]; }
                const T cn = (Un[v] - Uo[v] - ad)/delta;
                for (int i = 0; i < DIM; ++i) g[i*NV + v] = a[i] + cn*n[i];
            }
            gradientParts(s, grad<DIM>(g), muf, st);
            sp.c = st.c;
        }
        for (int i = 0; i < 6; ++i) { sp.s[i] = phi*sp.s[i] + w*ro.s[i] + w1*rn.s[i]; sp.c.R[i] += w*ro.c.R[i] + w1*rn.c.R[i]; }
        for (int i = 0; i < 3; ++i) sp.q[i] = phi*sp.q[i] + w*ro.q[i] + w1*rn.q[i];
        for (int i = 0; i < 10; ++i) sp.c.m[i] += w*ro.c.m[i] + w1*rn.c.m[i];
        sp.c.D += w*ro.c.D + w1*rn.c.D;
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
            w.Tw = pd.wallT(m.bx[b]); w.chi = pd.chi; w.tangentialPe = P.tangentialPe && DIM == 2; w.k = P.wall;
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
                if (!allPositive(a1.th)) return false;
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
            return true;
        }
        // the odd moments along the patch and the anisotropy of gas that comes in
        auto entering = [&]()
        {
            int k = DIM + 1;
            R[k++] = proj2(s.s, n, n);
            for (int i = 0; i < DIM - 1; ++i) R[k++] = dot(s.q, tg[i]);
            if (DIM == 2) R[k++] = proj2(s.s, tg[0], tg[0]);
            else { R[k++] = proj2(s.s, tg[0], tg[0]) - proj2(s.s, tg[1], tg[1]); R[k++] = proj2(s.s, tg[0], tg[1]); }
            stressFree(k);
        };
        if (pd.type == KINETIC_INLET)
        {
            // The gas behind the layer is uniform: neither stress nor heat flux normal to the patch. The heat flux of the layer is in the relations.
            // Were q_n extrapolated, energy could leave through the patch that they do not count, and there are solutions that do so
            KineticInlet(pd, no).template rows<DIM>(pd, pb, s.u, s.th, no, tg, R);
            entering();
            R[NV - 1] = dot(s.q, n);
            return true;
        }
        if (pd.type == VACUUM)
        {
            T Y[NV];
            for (int v = 0; v < NV; ++v) Y[v] = Z1*U1[v] + Z2*U2[v];
            const State<T> g = Var::state(Y);
            if (!allPositive(g.r) || !allPositive(g.th)) return false;
            Var::put(Outflow::state<T>(g, no.data()), Y);
            for (int v = 0; v < NV; ++v) R[v] = Fb[v] - Y[v];
            return true;
        }
        if (pd.type == FREE_STREAM)
        {
            const FarField far(pd, no, P.farWaves);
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
                R[NV - 1] = dot(s.q, n) - FarField::heatIn(pb, s.th, dot(s.u, n), T(L1*dot(a1.q, n) + L2*dot(a2.q, n)));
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
    typedef r13::Problem Problem;
    template<int DIM> using Vars = r13::Vars<DIM>;
    template<int DIM, class T> using Residual = r13::Residual<DIM, T>;
    static constexpr double signal = 2.13;              // fastest wave of Grad's 13 equations over sqrt(theta)
    static const char* name() { return "R13"; }
    template<int DIM> static const char* row(int v)
    {
        typedef r13::Vars<DIM> V;
        return v == 0 ? "mass" : v < V::iT ? "momentum" : v == V::iT ? "energy" : v < V::iS ? "heat flux" : "stress";
    }
};

} // namespace r13

#endif
