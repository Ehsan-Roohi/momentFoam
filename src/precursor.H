/*---------------------------------------------------------------------------*\
  momentFoamR13: molecules that come back through a normal shock.

  In front of a strong shock the few molecules that run upstream carry most of the stress, the heat flux and the higher
  moments, and no expression in local gradients gives them. The kinetic-precursor closure of E. Roohi, Regularised moment
  equations in strong shock waves: a kinetic-precursor closure and the origin of kinks, arXiv:2612.01790 (2026), section 5
  and appendix B, computes them and closes m, R and Delta with them, only where the density has risen by less than about
  a fifth of the jump:

  (i)   the relaxation model of Shakhov is integrated along the velocities v < 0 from the gas behind the shock to the stream;
        the part of the local Maxwellian at these velocities is taken off again;
  (ii)  what is left of density, momentum, energy, stress and heat flux belongs to the other molecules: a distribution of
        Grad with 13 moments about its own velocity and temperature;
  (iii) A = A_G + chi beta (A_KP - A_G) for A = m, R, Delta; A_G is the closure by gradients, chi falls from one to zero
        around 0.17 of the density rise, beta switches off where (ii) makes no sense.

  For flow along one row of cells. All in the units of the solver (R = 1).
\*---------------------------------------------------------------------------*/
#ifndef R13_PRECURSOR_H
#define R13_PRECURSOR_H

#include "kernels.H"
#include "mesh.H"
#include <cmath>
#include <memory>
#include <vector>

namespace r13
{

struct Precursor
{
    int nv = 16;                                        // velocities
    double Pr = 2.0/3.0;
    double low = 0.1, high = 0.3, width = 0.5;          // chi = (1 - tanh(ln(n/sqrt(low high))/width))/2
    double axis[3] = {1, 0, 0};                         // direction of the stream
    std::vector<int> row;                               // the cells from the stream to the gas behind the shock
    std::vector<double> x;                              // their positions
    std::vector<double> weight, m, R, D;                // of every cell: chi beta; m_xxx, R_xx and Delta with the returning molecules
    std::vector<double> share;                          // density of the returning molecules over that of the gas

    // cells in one row along the stream; false: they are not
    bool find(const Mesh& me, const double* U)
    {
        const double a = std::sqrt(U[0]*U[0] + U[1]*U[1] + U[2]*U[2]);
        if (!(a > 0)) return false;
        for (int i = 0; i < 3; ++i) axis[i] = U[i]/a;
        const int N = me.N;
        std::vector<std::pair<double, int>> s(N);
        for (int c = 0; c < N; ++c) s[c] = std::make_pair(me.C[c][0]*axis[0] + me.C[c][1]*axis[1] + me.C[c][2]*axis[2], c);
        std::sort(s.begin(), s.end());
        row.resize(N); x.resize(N);
        for (int i = 0; i < N; ++i) { x[i] = s[i].first; row[i] = s[i].second; }
        std::vector<int> at(N);
        for (int i = 0; i < N; ++i) at[row[i]] = i;
        if (me.NF != N - 1) return false;
        for (int f = 0; f < me.NF; ++f) if (std::abs(at[me.own[f]] - at[me.nei[f]]) != 1) return false;
        weight.assign(N, 0); m.assign(N, 0); R.assign(N, 0); D.assign(N, 0); share.assign(N, 0);
        return true;
    }

    static double step(double t) { return t <= 0 ? 0 : t >= 1 ? 1 : t*t*(3 - 2*t); }

    // Gauss-Legendre points and weights on [a, b]
    static void gauss(int n, double a, double b, std::vector<double>& p, std::vector<double>& w)
    {
        p.resize(n); w.resize(n);
        for (int i = 0; i < n; ++i)
        {
            double z = std::cos(3.14159265358979323846*(i + 0.75)/(n + 0.5)), d = 1;
            for (int k = 0; k < 100; ++k)
            {
                double p0 = 1, p1 = z;
                for (int j = 2; j <= n; ++j) { const double q = ((2*j - 1)*z*p1 - (j - 1)*p0)/j; p0 = p1; p1 = q; }
                d = n*(z*p1 - p0)/(z*z - 1);
                const double e = p1/d;
                z -= e;
                if (std::fabs(e) < 1e-15) break;
            }
            p[i] = 0.5*(a + b) - 0.5*(b - a)*z;
            w[i] = (b - a)/((1 - z*z)*d*d);
        }
    }

    // X: the fields; the stream (rho1, u1, theta1); mu = mu0 theta^omega
    template<int DIM> void update(const double* X, double r1, double u1, double t1, double mu0, double omega)
    {
        enum { NV = Vars<DIM>::NV };
        const int N = int(row.size());
        const double M2 = u1*u1/(5.0/3.0*t1);
        if (!(M2 > 1)) { std::fill(weight.begin(), weight.end(), 0.0); return; }
        const double r2 = r1*4*M2/(M2 + 3), t2 = t1*(5*M2 - 1)*(M2 + 3)/(16*M2), u2 = u1*r1/r2;
        const double vc = std::min(0.0, u1 - 4*std::sqrt(t1)), a0 = u2 - 8.5*std::sqrt(t2);
        std::vector<double> v, w;
        gauss(nv, a0, vc, v, w);
        std::vector<double> f(3*size_t(nv)), tOld(3*size_t(nv)), tNew(3*size_t(nv));
        auto target = [&](double rho, double u, double th, double q, std::vector<double>& t)
        {
            const double a = (1 - Pr)*q/(5*rho*th*th*th), b = rho/std::sqrt(2*3.14159265358979323846*th);
            for (int j = 0; j < nv; ++j)
            {
                const double c = v[j] - u, g = b*std::exp(-0.5*c*c/th), h = a*c;
                t[3*j] = g*(1 + h*(c*c - 3*th));
                t[3*j + 1] = 2*th*g*(1 + h*(c*c - th));
                t[3*j + 2] = 8*th*th*g*(1 + h*(c*c + th));
            }
        };
        target(r2, u2, t2, 0, f);                       // the gas behind the shock
        double nuOld = 0;
        for (int i = N - 1; i >= 0; --i)
        {
            const State<double> s = Vars<DIM>::state(X + size_t(row[i])*NV);
            const double rho = s.r, th = s.th, u = dot(s.u, axis), q = dot(s.q, axis), sig = proj2(s.s, axis, axis);
            const double nu = rho*th/viscosity(mu0, omega, th);
            target(rho, u, th, q, tNew);
            if (i < N - 1)
            {
                const double ds = 0.5*(x[i + 1] - x[i])*(nu + nuOld);
                for (int j = 0; j < nv; ++j)
                {
                    const double a = ds/std::fabs(v[j]), E = std::exp(-a), one = -std::expm1(-a), k = a < 1e-4 ? a/2 - a*a/6 : 1 - one/a;
                    for (int n = 3*j; n < 3*j + 3; ++n) f[n] = f[n]*E + tOld[n]*one + (tNew[n] - tOld[n])*k;
                }
            }
            tOld.swap(tNew);
            nuOld = nu;
            const int c = row[i];
            weight[c] = 0;
            const double rise = std::max((rho - r1)/(r2 - r1), 1e-30);
            const double chi = 0.5*(1 - std::tanh((std::log(rise) - 0.5*std::log(low*high))/width));
            if (chi < 1e-9) continue;
            // moments of the returning molecules about u: G[n] = <c^n>, K[n] = <c^n r^2>, L = <r^4>
            double G[5] = {0, 0, 0, 0, 0}, K[3] = {0, 0, 0}, L = 0;
            for (int j = 0; j < nv; ++j)
            {
                const double cj = v[j] - u;
                double g = w[j]*f[3*j], k = w[j]*f[3*j + 1];
                for (int n = 0; n < 5; ++n) { G[n] += g; g *= cj; }
                for (int n = 0; n < 3; ++n) { K[n] += k; k *= cj; }
                L += w[j]*f[3*j + 2];
            }
            // without the local Maxwellian below vc
            const double rt = std::sqrt(th), z = (vc - u)/rt, ph = std::exp(-0.5*z*z)/std::sqrt(2*3.14159265358979323846);
            double I[5];
            I[0] = 0.5*std::erfc(-z/std::sqrt(2.0)); I[1] = -ph; I[2] = I[0] - z*ph; I[3] = 2*I[1] - z*z*ph; I[4] = 3*I[2] - z*z*z*ph;
            double t = rho;
            for (int n = 0; n < 5; ++n) { G[n] -= t*I[n]; if (n < 3) K[n] -= 2*th*t*I[n]; t *= rt; }
            L -= 8*th*th*rho*I[0];
            // the other molecules: density, velocity d (from u), pressure tensor and heat flux of their own
            const double p = rho*th, ro = rho - G[0];
            share[c] = G[0]/rho;
            if (!(ro > 0)) continue;
            const double d = -G[1]/ro, pxx = p + sig - G[2] - ro*d*d, prr = 2*p - sig - K[0];
            const double to = (pxx + prr)/(3*ro);
            const double beta = step((to/th - 0.1)/0.2)*step((ro/rho - 0.5)/0.2);
            if (!(beta > 0)) continue;
            const double po = ro*to, so = pxx - po;
            const double qo = q - 0.5*(G[3] + K[1]) - d*pxx - 1.5*po*d - 0.5*ro*d*d*d;    // 1/2 <C^2 c> of the rest = qo + d pxx + 3/2 po d + ro d^3/2
            // third and fourth moments about u of both groups together
            const double c3 = G[3] + 1.2*qo + 3*d*pxx + ro*d*d*d;
            const double C4 = G[4] + 2*K[2] + L + 15*po*to + 4*d*d*pxx + ro*d*d*d*d + 8*d*qo + 6*d*d*po;
            const double C2c2 = G[4] + K[2] + 7*to*so + 5*po*to + 6.4*d*qo + 3*d*d*po + 5*d*d*pxx + ro*d*d*d*d;
            m[c] = c3 - 1.2*q;
            D[c] = C4 - 15*p*th;
            R[c] = C2c2 - C4/3 - 7*th*sig;
            weight[c] = chi*beta;
        }
    }

    // o: closure by gradients in the cell c -> with the returning molecules
    template<class T> void blend(int c, Closure<T>& o) const
    {
        const double w = weight[c], w1 = 1 - w;
        if (w == 0) return;
        for (int n = 0; n < 10; ++n)
        {
            const int i = S3I[n], j = S3J[n], k = S3K[n];
            const double e = axis[i]*axis[j]*axis[k] - 0.2*((j == k ? axis[i] : 0) + (i == k ? axis[j] : 0) + (i == j ? axis[k] : 0));
            o.m[n] = w1*o.m[n] + w*2.5*m[c]*e;
        }
        for (int i = 0; i < 3; ++i) for (int j = i; j < 3; ++j)
            o.R[SY[i][j]] = w1*o.R[SY[i][j]] + w*1.5*R[c]*(axis[i]*axis[j] - (i == j ? 1.0/3.0 : 0.0));
        o.D = w1*o.D + w*D[c];
    }
};

} // namespace r13

#endif
