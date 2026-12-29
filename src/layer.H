/*---------------------------------------------------------------------------*\
  momentFoam: the layer of gas behind an inlet for single molecules (kineticInlet in ports.H), from the kinetic equation.

  Molecules of a stream enter at s = 0, those of the gas that get there leave, and far behind the gas is uniform. The model
  of Shakhov (Prandtl number 2/3) along the optical depth s, ds = p/mu dx,

      v df/ds = S[f] - f,    S = M (1 + (1 - Pr) q c (c^2/theta - 5)/(5 p theta)),

  holds neither the viscosity nor its law: pressure and temperature of the gas far behind depend on its velocity
  m = u_n/theta^(1/2) and on the velocity of the stream normal to the inlet alone. They are computed once, before the
  solution, for a row of values m, and kept as factors to the closed relations of KineticInlet (after Ytrehus), which they
  change by some per cent.

  f is integrated over the velocities across the layer (f0 = <f>, f1 = <(c_y^2 + c_z^2) f>). Along the molecules the equation
  is integrated exactly between the nodes, with S linear in s. The unknowns are rho, u, theta and q at the nodes; Newton's
  method. Units of the stream: rho = theta = 1.
\*---------------------------------------------------------------------------*/
#ifndef momentFoam_layer_H
#define momentFoam_layer_H

#include <algorithm>
#include <cmath>
#include <functional>
#include <vector>
#include "precursor.H"

namespace r13
{

class InletLayer
{
public:
    // fit of ln(p/p_closed) and ln(theta/theta_closed) by polynomials in m between low and high
    enum { TERMS = 5 };
    struct Fit
    {
        double un = 0, low = 0, high = 0, p[TERMS] = {0, 0, 0, 0, 0}, t[TERMS] = {0, 0, 0, 0, 0};
        static double value(const double* c, double m) { double y = 0; for (int k = TERMS - 1; k >= 0; --k) y = y*m + c[k]; return y; }
    };
    std::vector<Fit> fits;                              // for increasing velocities un of the stream normal to the inlet, over its theta^(1/2)

    // logarithms of the factors for p and theta
    void factors(double un, double m, double& lp, double& lt) const
    {
        lp = lt = 0;
        if (fits.empty()) return;
        size_t k = 0;
        while (k + 2 < fits.size() && un > fits[k + 1].un) ++k;
        const size_t l = std::min(k + 1, fits.size() - 1);
        const double w = l == k ? 0.0 : std::min(1.0, std::max(0.0, (un - fits[k].un)/(fits[l].un - fits[k].un)));
        for (int i = 0; i < 2; ++i)
        {
            const Fit& f = fits[i == 0 ? k : l];
            const double x = std::min(std::max(m, f.low), f.high), a = i == 0 ? 1.0 - w : w;
            lp += a*Fit::value(f.p, x); lt += a*Fit::value(f.t, x);
        }
    }

    // closed(m, p, theta): the relations of KineticInlet for this stream. false: no solution of the kinetic equation was found
    bool add(double un, const std::function<void(double, double&, double&)>& closed)
    {
        Slab gas(un);
        std::vector<double> m, lp, lt;
        // the first: a solution that is known nearly, the state behind a normal shock, or the stream itself. From there to slower gas, and
        // to faster gas if the stream is slower than sound: gas faster than behind the shock would not hold the shock at the inlet
        const double M2 = un*un*0.6;
        const double m0 = M2 > 1 ? std::sqrt((M2 + 3)/(5*M2 - 1)/0.6) : std::max(un, 0.05);
        std::vector<double> first;
        for (int side = 0; side < 2; ++side)
        {
            std::vector<double> U(first);
            double shift = lp.empty() ? 0.0 : lp[0];
            for (double at = side == 0 ? m0 : m0 - 0.1; side == 0 ? at < 1.1 : at > 0.0; at += side == 0 ? 0.1 : -0.1)
            {
                double pc, tc;
                closed(at, pc, tc);
                if (!gas.solve(pc*std::exp(shift), tc, at, U)) break;
                const double *e = &U[U.size() - 4], me = e[1]/std::sqrt(e[2]);
                closed(me, pc, tc);
                if (first.empty()) first = U;
                m.push_back(me); lp.push_back(std::log(e[0]*e[2]/pc)); lt.push_back(std::log(e[2]/tc));
                shift = lp.back();
                if (side == 0 && M2 > 1) break;
            }
            if (first.empty()) return false;
        }
        if (m.size() < TERMS + 2) return false;
        Fit f;
        f.un = un;
        f.low = *std::min_element(m.begin(), m.end()); f.high = *std::max_element(m.begin(), m.end());
        polynomial(m, lp, f.p); polynomial(m, lt, f.t);
        fits.push_back(f);
        return true;
    }

    // Gaussian elimination with partial pivoting: a x = b, x in the place of b
    static bool eliminate(std::vector<double>& a, std::vector<double>& b)
    {
        const int n = int(b.size());
        for (int k = 0; k < n; ++k)
        {
            int q = k;
            for (int i = k + 1; i < n; ++i) if (std::fabs(a[size_t(i)*n + k]) > std::fabs(a[size_t(q)*n + k])) q = i;
            if (!(std::fabs(a[size_t(q)*n + k]) > 1e-300)) return false;
            if (q != k) { std::swap_ranges(&a[size_t(q)*n], &a[size_t(q)*n] + n, &a[size_t(k)*n]); std::swap(b[q], b[k]); }
            const double d = 1.0/a[size_t(k)*n + k];
            for (int i = k + 1; i < n; ++i)
            {
                const double f = d*a[size_t(i)*n + k];
                if (f == 0.0) continue;
                for (int j = k + 1; j < n; ++j) a[size_t(i)*n + j] -= f*a[size_t(k)*n + j];
                b[i] -= f*b[k];
            }
        }
        for (int k = n - 1; k >= 0; --k)
        {
            for (int j = k + 1; j < n; ++j) b[k] -= a[size_t(k)*n + j]*b[j];
            b[k] /= a[size_t(k)*n + k];
        }
        return true;
    }

private:
    static void polynomial(const std::vector<double>& x, const std::vector<double>& y, double* c)
    {
        std::vector<double> a(TERMS*TERMS, 0.0), b(TERMS, 0.0);
        for (size_t i = 0; i < x.size(); ++i) for (int j = 0; j < TERMS; ++j)
        {
            for (int k = 0; k < TERMS; ++k) a[j*TERMS + k] += std::pow(x[i], j + k);
            b[j] += std::pow(x[i], j)*y[i];
        }
        eliminate(a, b);
        std::copy(b.begin(), b.end(), c);
    }

    // the gas between s = 0 and s = depth
    struct Slab
    {
        enum { N = 64 };                                // nodes, closer at the inlet
        double u1;
        std::vector<double> v, w;                       // velocities and weights
        std::vector<double> E, a, b;                    // f_i = E f_before + a S_before + b S_i, for every velocity and interval

        explicit Slab(double un) : u1(un)
        {
            const double M2 = un*un*0.6, hot = std::sqrt(M2 > 1 ? (5*M2 - 1)*(M2 + 3)/(16*M2) : 1.0);
            const double c1 = std::max(un - 5.0, 0.5), c2 = std::max(un, 0.0) + 5.0, top = std::max(c2 + 1.0, 8.0*hot);
            panel(24, -7.5*hot, 0.0); panel(12, 0.0, c1); panel(20, c1, c2); panel(8, c2, top);
            const double depth = 28.0, first = 0.02;
            double r = 1.2;
            for (int k = 0; k < 60; ++k) r = std::pow(1.0 + depth/first*(r - 1.0), 1.0/(N - 1));
            for (const double c : v) for (int i = 0; i + 1 < N; ++i)
            {
                const double d = first*std::pow(r, i)/std::fabs(c), one = -std::expm1(-d), k = d < 1e-4 ? d/2 - d*d/6 : 1.0 - one/d;
                E.push_back(std::exp(-d)); a.push_back(one - k); b.push_back(k);
            }
        }
        void panel(int n, double x0, double x1)
        {
            std::vector<double> x, y;
            Precursor::gauss(n, x0, x1, x, y);
            v.insert(v.end(), x.begin(), x.end()); w.insert(w.end(), y.begin(), y.end());
        }
        static void maxwell(double r, double u, double th, double c, double* f)
        {
            f[0] = r/std::sqrt(2.0*M_PI*th)*std::exp(-0.5*(c - u)*(c - u)/th);
            f[1] = 2.0*th*f[0];
        }
        static void target(const double* U, double c, double* S)
        {
            const double th = U[2], d = c - U[1], h = d*U[3]/(15.0*U[0]*th*th*th);       // 1 - Pr = 1/3
            maxwell(U[0], U[1], th, c, S);
            S[0] *= 1.0 + h*(d*d - 3.0*th); S[1] *= 1.0 + h*(d*d - th);
        }

        // Residual: mass, momentum, energy and flux of energy of f minus those that rho, u, theta and q stand for. At the end molecules
        // come from a uniform gas of the pressure p with the velocity and temperature found there. J: Jacobian, or none
        double residual(const std::vector<double>& U, double p, std::vector<double>& R, std::vector<double>* J) const
        {
            const int V = int(v.size());
            std::vector<double> xx(N, 0.0), Jx;
            R.assign(4*N, 0.0);
            if (J) { J->assign(size_t(16)*N*N, 0.0); Jx.assign(size_t(4)*N*N, 0.0); }
            std::vector<double> S(2*N), D(8*N), T(8*N);
            for (int j = 0; j < V; ++j)
            {
                const double c = v[j];
                const bool in = c > 0;
                for (int i = 0; i < N; ++i)
                {
                    target(&U[4*i], c, &S[2*i]);
                    if (J) for (int k = 0; k < 4; ++k)
                    {
                        double X[4] = {U[4*i], U[4*i + 1], U[4*i + 2], U[4*i + 3]}, Y[2];
                        const double h = 1e-6;
                        X[k] += h;
                        target(X, c, Y);
                        D[8*i + 2*k] = (Y[0] - S[2*i])/h; D[8*i + 2*k + 1] = (Y[1] - S[2*i + 1])/h;
                    }
                }
                double f[2], g[4] = {0, 0, 0, 0};       // f, and at the end its derivatives by u and theta there
                const double* e = &U[4*(N - 1)];
                if (in) maxwell(1.0, u1, 1.0, c, f);
                else
                {
                    maxwell(p/e[2], e[1], e[2], c, f);
                    double y[2];
                    maxwell(p/e[2], e[1] + 1e-6, e[2], c, y);
                    for (int k = 0; k < 2; ++k) g[k] = (y[k] - f[k])*1e6;
                    maxwell(p/(e[2] + 1e-6), e[1], e[2] + 1e-6, c, y);
                    for (int k = 0; k < 2; ++k) g[2 + k] = (y[k] - f[k])*1e6;
                }
                std::fill(T.begin(), T.end(), 0.0);     // derivatives of f at the node by the unknowns of all nodes passed
                const double *Ej = &E[size_t(j)*(N - 1)], *aj = &a[size_t(j)*(N - 1)], *bj = &b[size_t(j)*(N - 1)];
                for (int q = 0; q < N; ++q)
                {
                    const int i = in ? q : N - 1 - q;
                    if (q > 0)
                    {
                        const int o = in ? i - 1 : i + 1, k = std::min(i, o);
                        for (int n = 0; n < 2; ++n) f[n] = Ej[k]*f[n] + aj[k]*S[2*o + n] + bj[k]*S[2*i + n];
                        if (J)
                        {
                            for (double& x : g) x *= Ej[k];
                            const int l0 = in ? 0 : i + 1, l1 = in ? i : N;
                            for (int l = 8*l0; l < 8*l1; ++l) T[l] *= Ej[k];
                            for (int l = 0; l < 8; ++l) { T[8*o + l] += aj[k]*D[8*o + l]; T[8*i + l] += bj[k]*D[8*i + l]; }
                        }
                    }
                    const double wj = w[j];
                    R[4*i] += wj*f[0]; R[4*i + 1] += wj*c*f[0]; R[4*i + 2] += wj*(c*c*f[0] + f[1]); R[4*i + 3] += wj*c*(c*c*f[0] + f[1]);
                    xx[i] += wj*c*c*f[0];
                    if (!J) continue;
                    auto put = [&](int col, double d0, double d1)
                    {
                        double* o = &(*J)[size_t(16)*N*i + col];
                        const double y = c*c*d0 + d1;
                        o[0] += wj*d0; o[4*N] += wj*c*d0; o[8*N] += wj*y; o[12*N] += wj*c*y;
                        Jx[size_t(4)*N*i + col] += wj*c*c*d0;
                    };
                    const int l0 = in ? 0 : i, l1 = in ? i + 1 : N;
                    for (int l = l0; l < l1; ++l) for (int k = 0; k < 4; ++k) put(4*l + k, T[8*l + 2*k], T[8*l + 2*k + 1]);
                    if (!in) { put(4*(N - 1) + 1, g[0], g[1]); put(4*(N - 1) + 2, g[2], g[3]); }
                }
            }
            double top = 0;
            for (int i = 0; i < N; ++i)
            {
                const double r = U[4*i], u = U[4*i + 1], th = U[4*i + 2], q = U[4*i + 3];
                R[4*i] -= r; R[4*i + 1] -= r*u; R[4*i + 2] -= 3*r*th + r*u*u; R[4*i + 3] -= 2*q + 2*u*xx[i] + 3*r*th*u - r*u*u*u;
                for (int k = 0; k < 4; ++k) top = std::isfinite(R[4*i + k]) ? std::max(top, std::fabs(R[4*i + k])) : HUGE_VAL;
                if (top == HUGE_VAL) return top;
                if (!J) continue;
                double* o = &(*J)[size_t(16)*N*i];
                for (int l = 0; l < 4*N; ++l) o[12*N + l] -= 2*u*Jx[size_t(4)*N*i + l];
                o += 4*i;
                o[0] -= 1; o[4*N] -= u; o[4*N + 1] -= r; o[8*N] -= 3*th + u*u; o[8*N + 1] -= 2*r*u; o[8*N + 2] -= 3*r;
                o[12*N] -= 3*th*u - u*u*u; o[12*N + 1] -= 2*xx[i] + 3*r*th - 3*r*u*u; o[12*N + 2] -= 3*r*u; o[12*N + 3] -= 2;
            }
            return top;
        }

        // U: start, and solution; empty: uniform gas of the pressure p, the temperature th and the velocity m
        bool solve(double p, double th, double m, std::vector<double>& U) const
        {
            if (U.empty()) for (int i = 0; i < N; ++i) { U.push_back(p/th); U.push_back(m*std::sqrt(th)); U.push_back(th); U.push_back(0.0); }
            std::vector<double> R, J, Y, Q;
            double size = residual(U, p, R, &J);
            for (int it = 0; it < 30; ++it)
            {
                if (size < 1e-8) return true;
                if (!eliminate(J, R)) return false;
                double f = 1.0, now = 0;
                bool ok = false;
                for (int k = 0; k < 8 && !ok; ++k, f *= 0.5)
                {
                    Y = U;
                    ok = true;
                    for (int i = 0; i < 4*N; ++i) { Y[i] -= f*R[i]; if (i % 2 == 0 && !(Y[i] > 0)) ok = false; }        // density, temperature
                    if (ok) { now = residual(Y, p, Q, nullptr); ok = std::isfinite(now) && now < 2.0*size + 1e-9; }
                }
                if (!ok) return false;
                U.swap(Y);
                size = residual(U, p, R, &J);
            }
            return false;
        }
    };
};

} // namespace r13

#endif
