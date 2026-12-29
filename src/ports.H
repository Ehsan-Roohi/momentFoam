/*
  Boundaries that let single molecules through: a patch from which the molecules of a stream come in while those of the gas
  leave (kineticInlet), and one that they leave without return (vacuum). These are the openings of DSMC and of boltzmannFoam.

  kineticInlet. Where a channel or a body chokes a stream faster than sound the shock can run up to the inlet and stay
  there. The gas behind the inlet is then slower than sound, some of its molecules leave against the stream, and the
  amount that enters is not that of the stream. Between the inlet and the gas lies a layer of some mean free paths, in
  which the entering molecules collide. The moment equations do not see it: the condition stands at its inner edge.
  The layer keeps the fluxes of mass, momentum and energy. At the inlet the molecules that run inwards are those of the
  stream, and those that run outwards have the distribution of the gas at the inner edge times a factor b (the ansatz of
  Ytrehus for evaporation and condensation):

      J  - b J'  = rho u_n,    P + b P' = rho (u_n^2 + theta),    E - b E' = rho u_n (u_n^2/2 + 5 theta/2),    u_t = U_t

  J, P, E: fluxes of the half of the stream that enters; J', P', E': of the half of the gas that leaves. With
  m = u_n/theta^(1/2) this gives b, p and theta as functions of m alone. b = 0 is the state behind a normal shock as long
  as no molecule of the stream runs against it: p is 0.12 % lower at Mach 2, 2.2 % at 1.5 and 11 % at 1.3, and at Mach 1.2
  and below b is positive up to the speed of sound.
  The balances hold for uniform gas behind the layer, without stress and heat flux normal to the inlet. Both are therefore
  zero on the patch: a heat flux that is extrapolated from the gas takes energy through the patch that is not in the
  balance, and the equations then have other solutions, with a wrong temperature.
  The molecules that leave have been through the layer, and their distribution is not quite that of the gas behind it. The
  kinetic equation of the layer (layer.H) gives factors to p and theta. A stream at Mach 3.228 in front of gas at Mach 0.359:

                                                  rho       theta     p         over those of the stream
      closed relations                            3.610     4.507     16.27
      with the kinetic equation of the layer      3.698     4.412     16.32
      Boltzmann equation, channel with a ramp     3.682     4.445     16.37     (tutorials/rampMach3.2)

  b < 0, more molecules in the gas than the stream brings, means that no shock stays at the inlet: it runs into the domain
  with the stream behind it. There is no solution of this kind then, and the program says so.

  vacuum. No molecule comes back: the fluxes through the patch are those of the half of a Maxwellian of the gas that runs
  outwards, and the state on the patch is that of this half, with stress and heat flux of the gas added. In gas that
  leaves much faster than sound nothing is cut off, and the state is that of the gas. R26: the half has m, R, Delta, phi, psi
  and Omega too, all along the normal n. With mu_k = <(c_n - <c_n>)^k> over the half in units of theta of the whole
  Maxwellian, F its share of the density and t = (mu_2 + 2)/3 its temperature:

      m_nnn = 2/5 F mu_3        R_nn = F [2/3 (mu_4 + mu_2 - 4) - 7 t (mu_2 - t)]        Delta = F [mu_4 + 4 mu_2 + 8 - 15 t^2]
      phi_nnnn = 8/35 F [mu_4 - 6 mu_2 + 3]     psi_nnn = 2/5 F [mu_5 - (1 + 9 t) mu_3]     Omega_n = F [mu_5 + (4 - 14 t) mu_3]

  tests/equations compares them with the integrals over the velocity.
*/

#ifndef momentFoam_ports_H
#define momentFoam_ports_H

#include "kernels.H"
#include "layer.H"
#include "mesh.H"
#include "pack.H"

namespace r13
{

// one-sided fluxes of a Maxwellian of density 1 and theta 1 with the velocity m along x, over c > 0
struct HalfFlux
{
    double F, J, P, H, K, L;                            // int (1, c, c^2, c^3, c^4, c^5) over c > 0
    explicit HalfFlux(double m)
    {
        const double g = std::exp(-0.5*m*m)/std::sqrt(2.0*M_PI);
        F = 0.5*std::erfc(-m/std::sqrt(2.0));
        J = m*F + g;
        P = (m*m + 1.0)*F + m*g;
        H = (m*m + 3.0)*m*F + (m*m + 2.0)*g;
        K = m*H + 3.0*P;                                // I_(k+1) = m I_k + k I_(k-1)
        L = m*K + 4.0*H;
    }
    double E() const { return 0.5*H + J; }              // of energy
};

struct KineticInlet
{
    double J, P, E, top;                                // fluxes that enter; largest m, the speed of sound
    double speed;                                       // of the stream normal to the inlet, over its theta^(1/2)
    const InletLayer* layer;

    // n: outward normal
    KineticInlet(const PatchData& pd, const Vec& n)
    {
        const double un = -(pd.U[0]*n[0] + pd.U[1]*n[1] + pd.U[2]*n[2]), a = std::sqrt(pd.T), r = pd.p/pd.T;
        const HalfFlux h(un/a);
        J = r*a*h.J; P = pd.p*h.P; E = pd.p*a*h.E();
        top = std::sqrt(5.0/3.0);
        speed = un/a; layer = pd.layer.get();
    }

    // closed relations: p and theta of the gas for its velocity m = u_n/theta^(1/2) into the domain; b: share of its molecules that leave
    void gas(double m, double& p, double& th, double& b) const
    {
        const HalfFlux h(-m);
        const double k = m*m + 1.0, e = 0.5*m*(m*m + 5.0), JE = J*E, PP = P*P, Q = h.E();
        const double A = JE*h.P*h.P - PP*h.J*Q, B = -2.0*JE*k*h.P - PP*(m*Q + h.J*e), C = JE*k*k - PP*m*e;
        const double D = std::sqrt(std::max(B*B - 4.0*A*C, 0.0));
        b = 2.0*C/(D - B);
        p = P/(k - b*h.P);
        const double ra = J/(m + b*h.J);                // rho theta^(1/2)
        th = (p/ra)*(p/ra);
    }
    void behind(double m, double& p, double& th) const
    {
        double b, lp, lt;
        gas(m, p, th, b);
        if (!layer) return;
        layer->factors(speed, m, lp, lt);
        p *= std::exp(lp); th *= std::exp(lt);
    }
    void gas(const double& m, double& p, double& th) const
    {
        const double x = std::min(std::max(m, -0.5), top);
        behind(x, p, th);
        if (x == m) return;
        // Gas faster than sound, or that runs out: no solution, but states on the way to it. ln p and ln theta go on along the tangent, for a
        // condition that held p and theta alone would leave the velocity free, and the equations would be singular
        const double h = m > x ? 1e-3 : -1e-3;
        double p1, t1;
        behind(x - h, p1, t1);
        const double y = std::min(std::max((m - x)/h, -2e4), 2e4);
        p *= std::exp(y*std::log(p/p1)); th *= std::exp(y*std::log(th/t1));
    }
    void gas(const Pack& m, Pack& p, Pack& th) const
    {
        for (int i = 0; i < Pack::W; ++i) { double pi, ti; gas(m[i], pi, ti); p.set(i, pi); th.set(i, ti); }
    }

    // rows for the state at the patch: normal velocity (by the pressure that belongs to it), tangential velocity, theta
    template<int DIM, class T> void rows(const PatchData& pd, const T& p, const T* u, const T& th, const Vec& n, const double (*tg)[3], T* R) const
    {
        using std::sqrt;
        const T a = sqrt(th);
        T pg, tg_;
        gas(T(-dot(u, n.data())/a), pg, tg_);
        R[0] = (p - pg)*a/p;
        for (int i = 0; i < DIM - 1; ++i)
        {
            R[1 + i] = dot(u, tg[i]);
            for (int j = 0; j < 3; ++j) R[1 + i] -= pd.U[j]*tg[i][j];
        }
        R[DIM] = th - tg_;
    }
};

// what is left of a Maxwellian when only the molecules that run outwards are there: factor of the density, normal velocity over
// theta^(1/2), theta over theta, sigma_nn over rho theta (all of the whole Maxwellian), q_n over rho theta^(3/2)
struct Outflow
{
    static void half(double m, double& r, double& u, double& t, double& s, double& q)
    {
        const HalfFlux h(std::max(m, -1.0));
        const double c1 = h.J/h.F, c2 = h.P/h.F, c3 = h.H/h.F, tn = c2 - c1*c1;
        r = h.F; u = c1; t = (tn + 2.0)/3.0;
        s = h.F*(tn - t);
        q = 0.5*h.F*(c3 - 3.0*c2*c1 + 2.0*c1*c1*c1);
    }
    static void half(const Pack& m, Pack& r, Pack& u, Pack& t, Pack& s, Pack& q)
    {
        for (int i = 0; i < Pack::W; ++i)
        {
            double a, b, c, d, e;
            half(m[i], a, b, c, d, e);
            r.set(i, a); u.set(i, b); t.set(i, c); s.set(i, d); q.set(i, e);
        }
    }

    // the moments beyond these: m_nnn over rho theta^(3/2), R_nn, Delta and phi_nnnn over rho theta^2, psi_nnn and Omega_n over
    // rho theta^(5/2), theta that of the whole Maxwellian
    static void higher(double m, double* o)
    {
        const HalfFlux h(std::max(m, -1.0));
        const double c1 = h.J/h.F, c2 = h.P/h.F, c3 = h.H/h.F, c4 = h.K/h.F, c5 = h.L/h.F, d = c1*c1;
        const double m2 = c2 - d, m3 = c3 - 3.0*c2*c1 + 2.0*c1*d, m4 = c4 - 4.0*c3*c1 + 6.0*c2*d - 3.0*d*d;
        const double m5 = c5 - 5.0*c4*c1 + 10.0*c3*d - 10.0*c2*c1*d + 4.0*c1*d*d, t = (m2 + 2.0)/3.0;
        o[0] = 0.4*h.F*m3;
        o[1] = h.F*(2.0/3.0*(m4 + m2 - 4.0) - 7.0*t*(m2 - t));
        o[2] = h.F*(m4 + 4.0*m2 + 8.0 - 15.0*t*t);
        o[3] = 8.0/35.0*h.F*(m4 - 6.0*m2 + 3.0);
        o[4] = 0.4*h.F*(m5 - (1.0 + 9.0*t)*m3);
        o[5] = h.F*(m5 + (4.0 - 14.0*t)*m3);
    }
    static void higher(const Pack& m, Pack* o)
    {
        for (int i = 0; i < Pack::W; ++i) { double a[6]; higher(m[i], a); for (int k = 0; k < 6; ++k) o[k].set(i, a[k]); }
    }

    // the state on the patch for the state g of the gas in front of it; n: outward normal. S: a State of either set of equations
    template<class T, class S> static S state(S g, const double* n)
    {
        using std::sqrt;
        const T a = sqrt(g.th), m = dot(g.u, n)/a, pg = g.r*g.th, qg = pg*a;
        T r, u, t, s, q;
        half(m, r, u, t, s, q);
        for (int i = 0; i < 3; ++i) { g.u[i] += (u - m)*a*n[i]; g.q[i] += q*qg*n[i]; }
        for (int i = 0; i < 3; ++i) for (int j = i; j < 3; ++j) g.s[SY[i][j]] += 0.5*s*pg*((3.0*n[i]*n[j]) - (i == j ? 1.0 : 0.0));
        g.r = g.r*r;
        g.th = g.th*t;
        return g;
    }
};

} // namespace r13

#endif
