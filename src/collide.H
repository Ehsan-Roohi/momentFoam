/*---------------------------------------------------------------------------*\
  momentFoamKinetic: what the collisions of a time step do to the particles of one cell.

  DSMC            pairs of variable hard spheres (no-time-counter method): the control
  BGK             particles drawn anew from a Maxwellian (Prandtl number 1)
  ESBGK           from a Gaussian stretched along the stress
  SBGK            from Shakhov's distribution
  linearFP        friction and noise, equal in all directions (Prandtl number 3/2)
  ESFP            friction, noise along the stress (Mathiaud and Mieussens); with order 2 for cells and time steps longer than the mean
                  free path and the collision time (Kim, Park and Jun)
  cubicFP         friction with quadratic and cubic terms (Gorji, Torrilhon and Jenny)
  quadraticEFP    quadratic friction, diffusion from the entropy law (Gorji and Torrilhon), with the production of stress and
                  heat flux of Maxwell molecules, or of a gas of variable hard spheres with 13 or 26 moments (Kim and Jun)

  Units: R = 1, theta = R T. In a homogeneous gas close to equilibrium every model but BGK and linearFP decays stress and heat
  flux by exp(-x) and exp(-2x/3), x = p dt/mu, for a time step of any length (cubicFP: x up to 0.2). Momentum and energy of the
  cell are kept to rounding. No part of this file knows OpenFOAM.

  Few particles. In a gas at rest N velocities with given momentum and energy lie anywhere on a sphere in 3 N - 3 dimensions with
  equal probability. DSMC keeps that; a step that does not gives a gas between walls of the temperature 1 another temperature, by
  2 % with 25 particles in a cell. linearFP keeps it (a rotation, noise equal in all directions, scaling back to the sphere). For
  BGK the particles that are not drawn anew take part as described at redraw(). The other models depart from these two by terms with
  the stress and the heat flux; these come from means over time, which are zero in a gas at rest. The rates at which stress and heat
  flux decay are right up to terms with 1/N^2 for DSMC, linearFP and the BGK models, and to 1.5 % with 25 particles for the others.
\*---------------------------------------------------------------------------*/
#ifndef KIN_COLLIDE_H
#define KIN_COLLIDE_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace kin
{

// ---- random numbers: xoshiro256+, started from three numbers (seed, step, cell), so that results do not depend on the threads
class Rng
{
    uint64_t s[4];
    static uint64_t mix(uint64_t& x) { uint64_t z = (x += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30))*0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27))*0x94D049BB133111EBull; return z ^ (z >> 31); }
    static uint64_t rot(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
public:
    Rng(uint64_t seed, uint64_t a, uint64_t b)
    {
        uint64_t x = seed; x = mix(x) ^ a; x = mix(x) ^ b;
        for (auto& e : s) e = mix(x);
    }
    uint64_t next() { const uint64_t r = s[0] + s[3], t = s[1] << 17; s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rot(s[3], 45); return r; }
    double u() { return double((next() >> 11) + 0.5)*0x1p-53; }                    // between 0 and 1, never 0 or 1
    double n()                                                                     // normal, mean 0 and variance 1 (ziggurat)
    {
        const uint64_t r = next();
        const int i = r & 127;
        const double v = 2*(double(r >> 11)*0x1p-53) - 1;
        if (__builtin_expect(std::fabs(v) < zig.r[i], 1)) return v*zig.x[i];
        return edge(i, v);
    }
private:
    struct Zig
    {
        static constexpr double R = 3.442619855899;
        double x[129], r[128];
        Zig()
        {
            const double V = 9.91256303526217e-3;
            double f = std::exp(-0.5*R*R);
            x[0] = V/f; x[1] = R; x[128] = 0;
            for (int i = 2; i < 128; ++i) { x[i] = std::sqrt(-2*std::log(V/x[i - 1] + f)); f = std::exp(-0.5*x[i]*x[i]); }
            for (int i = 0; i < 128; ++i) r[i] = x[i + 1]/x[i];
        }
    };
    static inline const Zig zig;
    __attribute__((noinline)) double edge(int i, double v)                           // one in eighty
    {
        for (;;)
        {
            if (i == 0)
            {
                double x, y;
                do { x = std::log(u())/Zig::R; y = std::log(u()); } while (-2*y < x*x);
                return v < 0 ? x - Zig::R : Zig::R - x;
            }
            const double x = v*zig.x[i], f0 = std::exp(-0.5*(zig.x[i]*zig.x[i] - x*x)), f1 = std::exp(-0.5*(zig.x[i + 1]*zig.x[i + 1] - x*x));
            if (f1 + u()*(f0 - f1) < 1) return x;
            const uint64_t r = next();
            i = r & 127; v = 2*(double(r >> 11)*0x1p-53) - 1;
            if (std::fabs(v) < zig.r[i]) return v*zig.x[i];
        }
    }
};

struct Particle { double x[3], v[3]; int cell; };

enum class Model { DSMC, BGK, ESBGK, SBGK, linearFP, ESFP, cubicFP, quadraticEFP };
enum class Production { Maxwell, G13, G26 };

inline Model modelOf(const std::string& n)
{
    static const char* names[] = {"DSMC", "BGK", "ESBGK", "SBGK", "linearFP", "ESFP", "cubicFP", "quadraticEFP"};
    for (int i = 0; i < 8; ++i) if (n == names[i]) return Model(i);
    throw std::runtime_error("model " + n + ": DSMC, BGK, ESBGK, SBGK, linearFP, ESFP, cubicFP or quadraticEFP");
}
inline Production productionOf(const std::string& n)
{
    if (n == "Maxwell") return Production::Maxwell;
    if (n == "G13") return Production::G13;
    if (n == "G26") return Production::G26;
    throw std::runtime_error("production " + n + ": Maxwell, G13 or G26");
}

// symmetric tensors: xx xy xz yy yz zz and xxx xxy xxz xyy xyz xzz yyy yyz yzz zzz
static const int S2[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
static const int S3[3][3][3] = {{{0, 1, 2}, {1, 3, 4}, {2, 4, 5}}, {{1, 3, 4}, {3, 6, 7}, {4, 7, 8}}, {{2, 4, 5}, {4, 7, 8}, {5, 8, 9}}};
static const int I2[6] = {0, 0, 0, 1, 1, 2}, J2[6] = {0, 1, 2, 1, 2, 2};

// ---- moments of the particles of a cell about their mean velocity, per particle
struct Moments
{
    double S[6], Q[3], T[10], F[6], G[3];               // <C C>, <C^2 C>, <C C C>, <C^2 C C>, <C^4 C>
    double n;                                           // particles, for a mean over time
};

/*  Nonlinear part of the production of stress and heat flux in a gas of variable hard spheres with viscosity ~ theta^omega and the
    distribution of Grad's 26 moments (13: m, R and Delta zero), per density. With p/mu = 1:
        production of sigma_ij = -(s_ij + a_ij),   production of q_i = -(2/3) (q_i + b_i)
    s, q, m, R, D: sigma, q, m, R, Delta over the density. Slide 72 of the DSMC25 course (its equations 54 and 55, times 1/2 for q),
    with K1 = 9/2 - omega, K2 = K1 (11/2 - omega), K3 = K2 (13/2 - omega). For omega = 1 all of it is zero.  */
inline void nonlinearProduction(double omega, double th, const double s[6], const double q[3], const double m[10], const double R[6], double D, double a[6], double b[3])
{
    const double K1 = 4.5 - omega, K2 = K1*(5.5 - omega), K3 = K2*(6.5 - omega), t1 = 1/th, t2 = t1*t1, t3 = t2*t1;
    auto product = [](const double* x, const double* y, double* o)      // trace-free symmetric part of x.y
    {
        for (int k = 0; k < 6; ++k) { o[k] = 0; for (int l = 0; l < 3; ++l) o[k] += 0.5*(x[S2[l][I2[k]]]*y[S2[l][J2[k]]] + x[S2[l][J2[k]]]*y[S2[l][I2[k]]]); }
        const double t = (o[0] + o[3] + o[5])/3;
        o[0] -= t; o[3] -= t; o[5] -= t;
    };
    double ss[6], sR[6], RR[6], qq[6], mq[6], mm[6];
    product(s, s, ss); product(s, R, sR); product(R, R, RR);
    const double q2 = (q[0]*q[0] + q[1]*q[1] + q[2]*q[2])/3;
    for (int k = 0; k < 6; ++k)
    {
        qq[k] = q[I2[k]]*q[J2[k]] - (I2[k] == J2[k] ? q2 : 0);
        mq[k] = mm[k] = 0;
        for (int l = 0; l < 3; ++l)
        {
            mq[k] += m[S3[I2[k]][J2[k]][l]]*q[l];
            for (int n = 0; n < 3; ++n) mm[k] += m[S3[l][n][I2[k]]]*m[S3[l][n][J2[k]]];
        }
    }
    const double tm = (mm[0] + mm[3] + mm[5])/3;
    mm[0] -= tm; mm[3] -= tm; mm[5] -= tm;
    const double sD = 21.0/160 - 3*K1/40 + K2/120;
    for (int k = 0; k < 6; ++k)
        a[k] = -(0.5 - K1/7)*ss[k]*t1 - (0.63 - 0.36*K1 + K2/25)*qq[k]*t2 - (0.25 - K1/14)*R[k]*t1 + sD*s[k]*D*t2 + (9.0/28 - 9*K1/49 + K2/49)*sR[k]*t2
             - (0.45 - 9*K1/35 + K2/35)*mq[k]*t2 - (0.125 - K1/14 + K2/126)*mm[k]*t2 - (33.0/640 - 99*K1/2240 + 11*K2/1120 - K3/1680)*R[k]*D*t3
             - (99.0/1568 - 297*K1/5488 + 33*K2/2744 - K3/1372)*RR[k]*t3;
    for (int i = 0; i < 3; ++i)
    {
        double sq = 0, sm = 0, qR = 0, mR = 0;
        for (int j = 0; j < 3; ++j)
        {
            sq += s[S2[i][j]]*q[j]; qR += q[j]*R[S2[i][j]];
            for (int k = 0; k < 3; ++k) { sm += s[S2[j][k]]*m[S3[i][j][k]]; mR += m[S3[i][j][k]]*R[S2[j][k]]; }
        }
        b[i] = -(1.05 - 0.3*K1)*sq*t1 + (0.25 - K1/14)*sm*t1 - sD*q[i]*D*t2 + (9.0/80 - 9*K1/140 + K2/140)*qR*t2 - (9.0/56 - 9*K1/98 + K2/98)*mR*t2;
    }
}

// ---- small linear algebra
inline bool solve9(double* A, double* b, int nb)        // A 9 x 9 row major, b 9 x nb
{
    for (int c = 0; c < 9; ++c)
    {
        int p = c;
        for (int r = c + 1; r < 9; ++r) if (std::fabs(A[r*9 + c]) > std::fabs(A[p*9 + c])) p = r;
        if (!(std::fabs(A[p*9 + c]) > 1e-9)) return false;                         // the rows are scaled to order 1
        if (p != c) { for (int k = c; k < 9; ++k) std::swap(A[p*9 + k], A[c*9 + k]); for (int k = 0; k < nb; ++k) std::swap(b[p*nb + k], b[c*nb + k]); }
        const double d = 1/A[c*9 + c];
        for (int r = c + 1; r < 9; ++r)
        {
            const double f = A[r*9 + c]*d;
            if (f == 0) continue;
            for (int k = c + 1; k < 9; ++k) A[r*9 + k] -= f*A[c*9 + k];
            for (int k = 0; k < nb; ++k) b[r*nb + k] -= f*b[c*nb + k];
        }
    }
    for (int c = 8; c >= 0; --c) for (int k = 0; k < nb; ++k) { double t = b[c*nb + k]; for (int j = c + 1; j < 9; ++j) t -= A[c*9 + j]*b[j*nb + k]; b[c*nb + k] = t/A[c*9 + c]; }
    return true;
}
inline bool cholesky(const double a[6], double l[6])    // a = l l^T; l: 00 10 11 20 21 22
{
    if (!(a[0] > 0)) return false;
    l[0] = std::sqrt(a[0]); l[1] = a[1]/l[0];
    double t = a[3] - l[1]*l[1];
    if (!(t > 0)) return false;
    l[2] = std::sqrt(t); l[3] = a[2]/l[0]; l[4] = (a[4] - l[3]*l[1])/l[2];
    t = a[5] - l[3]*l[3] - l[4]*l[4];
    if (!(t > 0)) return false;
    l[5] = std::sqrt(t);
    return true;
}
inline double largestEigenvalue(const double a[6])      // of a trace-free symmetric matrix
{
    const double p = std::sqrt((a[0]*a[0] + a[3]*a[3] + a[5]*a[5] + 2*(a[1]*a[1] + a[2]*a[2] + a[4]*a[4]))/6);
    if (p < 1e-300) return 0;
    const double d = (a[0]*(a[3]*a[5] - a[4]*a[4]) - a[1]*(a[1]*a[5] - a[4]*a[2]) + a[2]*(a[1]*a[4] - a[3]*a[2]))/(2*p*p*p);
    return 2*p*std::cos(std::acos(std::min(1.0, std::max(-1.0, d)))/3);
}

/*  Shakhov's target M [1 + h n.e (n^2 - 5)], n the velocity over sqrt(theta), e the direction of the heat flux, is negative for some
    velocities. Particles carry its positive part only. That part has another mean velocity, temperature and heat flux; here they
    are against h, the heat flux after shifting and scaling to mean 0 and temperature 1. h is then taken so that the target has the
    heat flux (1 - Pr) q. The most it can carry is 1.486 p sqrt(theta).  */
struct ShakhovTarget
{
    std::vector<double> h, mean, T, q;
    ShakhovTarget()
    {
        const int n = 1200, nm = 200;
        const double rm = 9, c = std::sqrt(2/3.14159265358979323846);
        for (int k = 0; k <= 300; ++k)
        {
            const double a = k == 0 ? 0 : 1e-3*std::pow(1e6, (k - 1)/299.0);
            double Z = 0, m1 = 0, m2 = 0, m3 = 0, p11 = 0;
            for (int i = 0; i < n; ++i)
            {
                const double x = (i + 0.5)*rm/n, g = c*x*x*std::exp(-0.5*x*x)*rm/n/nm;
                for (int j = 0; j < nm; ++j)
                {
                    const double mu = -1 + 2*(j + 0.5)/nm;
                    double f = 1 + a*x*mu*(x*x - 5);
                    if (f <= 0) continue;
                    f *= g; Z += f; m1 += f*x*mu; p11 += f*x*x*mu*mu; m2 += f*x*x; m3 += f*x*x*x*mu;
                }
            }
            m1 /= Z; m2 /= Z; m3 /= Z; p11 /= Z;
            const double t = (m2 - m1*m1)/3, y = 0.5*(m3 - m1*m2 - 2*m1*p11 + 2*m1*m1*m1)/(t*std::sqrt(t));
            if (k > 0 && y <= q.back()) break;
            h.push_back(a); mean.push_back(m1); T.push_back(t); q.push_back(y);
        }
    }
    static double at(const std::vector<double>& X, const std::vector<double>& Y, double x)
    {
        if (x >= X.back()) return Y.back();
        const size_t i = std::upper_bound(X.begin(), X.end(), x) - X.begin();
        return i == 0 ? Y[0] : Y[i - 1] + (x - X[i - 1])/(X[i] - X[i - 1])*(Y[i] - Y[i - 1]);
    }
};

struct Counters
{
    long cells = 0;                                     // cells with collisions
    long few = 0;                                       // cells with too few particles for the nine coefficients: ESFP there
    long limited = 0;                                   // targets or noise tensors at their limit
    void operator+=(const Counters& o) { cells += o.cells; few += o.few; limited += o.limited; }
};

// ---- gas and collisions
struct Gas
{
    double mu0 = 1, omega = 1, sutherland = 0;          // viscosity mu0 theta^omega, or Sutherland's law with this constant and mu0 at theta = 1
    double mu(double th) const { return sutherland > 0 ? mu0*th*std::sqrt(th)*(1 + sutherland)/(th + sutherland) : omega == 1 ? mu0*th : mu0*std::pow(th, omega); }
};

class Collisions
{
    double e, B;                                        // DSMC: g sigma_T = B g^e per unit mass
    ShakhovTarget target;
public:
    Model model;
    Production production;
    Gas gas;
    static constexpr double Pr = 2.0/3.0;
    int fewest = 12;                                    // particles for the nine coefficients, those of the mean over time included
    int order;                                          // 2: local() for all cells, then second() for all cells, in place of the operator ()

    Collisions(Model m, Production p, const Gas& g, int o = 1) : e(2 - 2*g.omega), B(0), model(m), production(p), gas(g), order(o)
    {
        if (o != 1 && (o != 2 || m != Model::ESFP)) throw std::runtime_error("order " + std::to_string(o) + ": 1, or 2 with the model ESFP");
        // first approximation of the viscosity of variable hard spheres
        B = std::pow(4.0, -0.5*e)*2/g.mu0*std::tgamma(3.5)/std::tgamma(3.5 + 0.5*e);
        if (g.sutherland > 0 && (m == Model::DSMC || p != Production::Maxwell)) throw std::runtime_error("DSMC and the productions G13 and G26 need a viscosity ~ T^viscosityExponent, not Sutherland's law");
        if (p != Production::Maxwell && m != Model::quadraticEFP) throw std::runtime_error("the productions G13 and G26 belong to the model quadraticEFP");
    }
    bool nine() const { return model == Model::cubicFP || model == Model::quadraticEFP; }
    bool needsMeans() const { return nine() || model == Model::BGK || model == Model::ESBGK || model == Model::SBGK || model == Model::ESFP; }

    // N particles, each with the density r1 in its cell; gmax: largest g^e of a pair so far; keep: sums of the moments averaged over time with the
    // given share of the new ones, or null: moments of these particles
    void operator()(Particle* p, int N, double r1, double dt, Rng& g, double& gmax, Moments* keep, double share, Counters& count) const
    {
        if (N < 2) return;
        ++count.cells;
        if (model == Model::DSMC) { pairs(p, N, r1, dt, g, gmax); return; }

        double u[3] = {0, 0, 0};
        for (int i = 0; i < N; ++i) for (int d = 0; d < 3; ++d) u[d] += p[i].v[d];
        for (double& z : u) z /= N;
        Moments M = {};
        const bool higher = model != Model::linearFP && model != Model::ESFP;
        for (int i = 0; i < N; ++i)
        {
            double* v = p[i].v;
            v[0] -= u[0]; v[1] -= u[1]; v[2] -= u[2];
            const double a = v[0], b = v[1], c = v[2], c2 = a*a + b*b + c*c, m[6] = {a*a, a*b, a*c, b*b, b*c, c*c};
            for (int k = 0; k < 6; ++k) M.S[k] += m[k];
            M.Q[0] += c2*a; M.Q[1] += c2*b; M.Q[2] += c2*c;
            if (!higher) continue;
            M.T[0] += m[0]*a; M.T[1] += m[0]*b; M.T[2] += m[0]*c; M.T[3] += m[1]*b; M.T[4] += m[1]*c; M.T[5] += m[2]*c; M.T[6] += m[3]*b; M.T[7] += m[3]*c; M.T[8] += m[4]*c; M.T[9] += m[5]*c;
            for (int k = 0; k < 6; ++k) M.F[k] += c2*m[k];
            const double c4 = c2*c2;
            M.G[0] += c4*a; M.G[1] += c4*b; M.G[2] += c4*c;
        }
        M.n = N;
        const double E = M.S[0] + M.S[3] + M.S[5], th = E/(3.0*N);
        if (!(th > 0)) { restore(p, N, u); return; }
        // N particles have 3 N - 3 degrees of freedom. Each meets the N - 1 others, but the stress about the mean velocity of these N particles, which is
        // all that a step can change, is (N - 1)/N of the stress of the gas: N in p dt/mu
        const double t1 = E/(3.0*(N - 1)), x = N*r1*t1/gas.mu(t1)*dt;
        const double many = keep ? blend(*keep, M, share) : N;
        double tm;                                          // temperature of the means
        {
            // per particle, in units of the temperature
            const double i2 = 3/(M.S[0] + M.S[3] + M.S[5]), t = 1/(i2*M.n), i3 = i2/std::sqrt(t), i4 = i2/t, i5 = i3/t;
            tm = t;
            for (double& z : M.S) z *= i2;
            for (double& z : M.Q) z *= i3;
            for (double& z : M.T) z *= i3;
            for (double& z : M.F) z *= i4;
            for (double& z : M.G) z *= i5;
        }

        switch (model)
        {
            case Model::BGK: case Model::ESBGK: case Model::SBGK: redraw(p, N, M, t1, x, g, count); break;
            case Model::linearFP:
            {
                const double al = std::exp(-0.5*x), w = std::sqrt(t1*(1 - al*al));
                for (int i = 0; i < N; ++i) for (int d = 0; d < 3; ++d) p[i].v[d] = al*p[i].v[d] + w*g.n();
                break;
            }
            case Model::ESFP: ellipsoidal(p, N, M, t1, x, g, count); break;
            default:
                if (many < fewest || !nineCoefficients(p, N, M, th, tm, t1, x, g)) { ++count.few; ellipsoidal(p, N, M, t1, x, g, count); }
        }
        finish(p, N, u, E);
    }

    /*  The step of second order. In time: stress and heat flux fall by (2 - x)/(2 + x) and (2 - Pr x)/(2 + Pr x). Flight for dt and such a step in turn have the
        viscosity mu and the conductivity 5 mu/(2 Pr) for x of any size. In space: a particle does not meet the mean of the gas of its own cell but the gas at its own place
        (Cloud::interpolate says which). Velocity, temperature and stress there are means over time, so that few particles do no harm.  */
    struct Local { double u[3], th, al, l[6]; };        // of the gas at the centre of the mass of a cell, or at a wall: velocity and temperature; friction and shape of the noise
    struct Met                                          // the gas that a particle meets, and the mirrors in which it sees it
    {
        const Local* q;
        int n = 0;
        const double* mirror[4];                        // their normals
        void turn(double* a) const { for (int i = n - 1; i >= 0; --i) { const double *m = mirror[i], t = 2*(a[0]*m[0] + a[1]*m[1] + a[2]*m[2]); for (int d = 0; d < 3; ++d) a[d] -= t*m[d]; } }
    };

    // friction and noise for a cell with N particles, whose pressure over time is pr; G: gradient of the velocity in the cell, which is no part of the stress
    void local(const Particle* p, int N, double pr, double dt, Moments& keep, double share, Local& o, Counters& count, const double (*G)[3] = nullptr) const
    {
        if (N > 1)
        {
            double m[3] = {0, 0, 0};
            Moments M = {};
            auto along = [&](const Particle& a, int d) { return G ? G[d][0]*a.x[0] + G[d][1]*a.x[1] + G[d][2]*a.x[2] : 0.0; };
            for (int i = 0; i < N; ++i) for (int d = 0; d < 3; ++d) m[d] += (p[i].v[d] - along(p[i], d))/N;
            for (int i = 0; i < N; ++i)
            {
                const double c[3] = {p[i].v[0] - along(p[i], 0) - m[0], p[i].v[1] - along(p[i], 1) - m[1], p[i].v[2] - along(p[i], 2) - m[2]};
                for (int k = 0; k < 6; ++k) M.S[k] += c[I2[k]]*c[J2[k]];
            }
            M.n = N;
            blend(keep, M, share);
        }
        shape(keep, N, pr, dt, o, count);
    }
    // friction and noise of the gas at the temperature o.th with the pressure pr and the stress of the cell
    void shape(const Moments& keep, int N, double pr, double dt, Local& o, Counters& count) const
    {
        const double tr = (keep.S[0] + keep.S[3] + keep.S[5])/3, i = 1/tr, one[6] = {1, 0, 0, 1, 0, 1};
        double S[6];
        for (int k = 0; k < 6; ++k) S[k] = tr > 0 ? i*keep.S[k] : one[k];
        ellipsoid(S, std::max(N, 2), pr/gas.mu(o.th)*dt, o.al, o.l, count);
    }

    // met(x): the gas that a particle at x meets; um, tm: velocity and temperature of the cell over time; sum: of the velocities (3) and temperatures that the particles met
    template<class F> void second(Particle* p, int N, const double um[3], double tm, Rng& g, F met, double sum[4], Counters& count) const
    {
        if (N < 2) return;
        ++count.cells;
        double u[3] = {0, 0, 0}, E = 0;
        for (int i = 0; i < N; ++i) for (int d = 0; d < 3; ++d) u[d] += p[i].v[d];
        for (double& z : u) z /= N;
        for (int i = 0; i < N; ++i) for (int d = 0; d < 3; ++d) { p[i].v[d] -= u[d]; E += p[i].v[d]*p[i].v[d]; }
        if (!(E > 0)) { restore(p, N, u); return; }
        const double t1 = E/(3.0*(N - 1)*tm);
        for (int i = 0; i < N; ++i)
        {
            const Met m = met(p[i].x);
            const Local& o = *m.q;
            double *v = p[i].v, n[3], du[3] = {o.u[0], o.u[1], o.u[2]};
            gaussian(n, o.l, g);
            m.turn(n); m.turn(du);
            const double w = std::sqrt(t1*o.th*(1 - o.al*o.al));
            sum[3] += o.th;
            for (int d = 0; d < 3; ++d) { sum[d] += du[d]; du[d] -= um[d]; v[d] = du[d] + o.al*(v[d] - du[d]) + w*n[d]; }
        }
        finish(p, N, u, E);
    }

private:
    // M becomes the mean over time, to which it adds the given share; returns the number of particles behind it
    static double blend(Moments& keep, Moments& M, double share)
    {
        double *a = reinterpret_cast<double*>(&keep), *b = reinterpret_cast<double*>(&M);
        const double f = keep.n > 0 ? share : 1;
        for (size_t k = 0; k < sizeof(Moments)/sizeof(double); ++k) { a[k] += f*(b[k] - a[k]); b[k] = a[k]; }
        return keep.n/f;
    }

    static void restore(Particle* p, int N, const double u[3]) { for (int i = 0; i < N; ++i) for (int d = 0; d < 3; ++d) p[i].v[d] += u[d]; }

    // mean velocity and energy of the cell as before
    static void finish(Particle* p, int N, const double u[3], double E)
    {
        double m[3] = {0, 0, 0}, e = 0;
        for (int i = 0; i < N; ++i) for (int d = 0; d < 3; ++d) m[d] += p[i].v[d];
        for (double& z : m) z /= N;
        for (int i = 0; i < N; ++i) for (int d = 0; d < 3; ++d) { p[i].v[d] -= m[d]; e += p[i].v[d]*p[i].v[d]; }
        const double f = e > 0 ? std::sqrt(E/e) : 0;
        for (int i = 0; i < N; ++i) for (int d = 0; d < 3; ++d) p[i].v[d] = u[d] + f*p[i].v[d];
    }

    void pairs(Particle* p, int N, double r1, double dt, Rng& g, double& gmax) const
    {
        if (gmax <= 0) gmax = e == 0 ? 1 : std::pow(6.0, e);
        const double c = 0.5*N*(N - 1.0)*B*r1*gmax*dt;
        for (long k = long(std::floor(c + g.u())); k > 0; --k)
        {
            const int i = int(N*g.u());
            int j = int((N - 1)*g.u());
            if (j >= i) ++j;
            double *a = p[i].v, *b = p[j].v, r2 = 0;
            for (int d = 0; d < 3; ++d) r2 += (a[d] - b[d])*(a[d] - b[d]);
            if (e != 0)
            {
                const double f = std::pow(r2, 0.5*e);
                if (f > gmax) gmax = f;
                if (f < gmax*g.u()) continue;
            }
            const double r = 0.5*std::sqrt(r2), ct = 2*g.u() - 1, st = std::sqrt(1 - ct*ct), ph = 6.28318530717958647692*g.u();
            const double w[3] = {r*st*std::cos(ph), r*st*std::sin(ph), r*ct};
            for (int d = 0; d < 3; ++d) { const double G = 0.5*(a[d] + b[d]); a[d] = G + w[d]; b[d] = G - w[d]; }
        }
    }

    /*  Every particle is drawn anew from the target with the chance P = 1 - exp(-x). The mean velocity and the energy of the others about it are drawn anew too,
        from what as many particles of a Maxwellian have, and their velocities shifted and scaled accordingly; finish() brings all back to the momentum and the
        energy of the cell. With a Maxwellian as target this is an exact draw from all states with that momentum and energy.
        Scaling the others changes their stress and heat flux: fast particles among them make the energy large and the factor small. In the mean over all
        choices that takes away, per particle, P/N [s + F/3 - s C4/9] and P/N [(3 - 0.25 - 1.875 (C4/9 - 1)) Q + (G - 2 S.Q - 6 Q)/2], F without its trace, and the target
        gives it back: 1.7 s/N and 4.5 Q/N close to equilibrium.  */
    void redraw(Particle* p, int N, const Moments& M, double th, double x, Rng& g, Counters& count) const
    {
        const bool es = model == Model::ESBGK;
        const double rt = std::sqrt(th), left = std::exp(-(es ? Pr*x : x)), share = 1 - left, iN = 1.0/N;
        const double b = es ? (std::exp(-x) - left)/share : 0;                       // 1 - 1/Pr for short steps
        const double c = model == Model::SBGK ? (std::exp(-Pr*x) - left)/share : es ? 0 : (std::exp(-x*(1 + 2*iN/3)) - left)/share;   // 1 - Pr
        // stress and heat flux <C^2 C> of the target
        const double C4 = M.F[0] + M.F[3] + M.F[5];
        double A[6], q[3], l[6], Q = 0, e1[3] = {1, 0, 0};
        for (int k = 0; k < 6; ++k)
        {
            const double t = I2[k] == J2[k] ? 1 : 0, s = M.S[k] - t;
            A[k] = t + b*s + iN*(s + (M.F[k] - t*C4/3)/3 - s*C4/9);
        }
        for (int i = 0; i < 3; ++i)
        {
            double t = 0;
            for (int j = 0; j < 3; ++j) t += M.S[S2[i][j]]*M.Q[j];
            q[i] = (1 + 1.5*iN)*(c*M.Q[i] + iN*((2.75 - 1.875*(C4/9 - 1))*M.Q[i] + 0.5*(M.G[i] - 2*t - 6*M.Q[i])));
            Q += q[i]*q[i];
        }
        Q = std::sqrt(Q);
        if (!cholesky(A, l)) { ++count.limited; for (double& z : l) z = 0; l[0] = l[2] = l[5] = 1; }
        for (double& z : l) z *= rt;

        static thread_local std::vector<int> old;
        if (int(old.size()) < N) old.resize(N + 64);
        double m[3] = {0, 0, 0}, e = 0;
        int n = 0;
        auto each = [&](auto draw)
        {
            for (int i = 0; i < N; ++i)
            {
                double* v = p[i].v;
                if (g.u() < share)
                {
                    double y[3];
                    draw(y);
                    v[0] = l[0]*y[0]; v[1] = l[1]*y[0] + l[2]*y[1]; v[2] = l[3]*y[0] + l[4]*y[1] + l[5]*y[2];
                    continue;
                }
                old[n++] = i;
                for (int d = 0; d < 3; ++d) { m[d] += v[d]; e += v[d]*v[d]; }
            }
        };
        if (model != Model::SBGK)
        {
            const double f = Q > 5 ? 0.5/Q : 0.1, h[3] = {f*q[0], f*q[1], f*q[2]};     // y + h (y^2 - 3) has the heat flux 10 h
            each([&](double* y)
            {
                for (int d = 0; d < 3; ++d) y[d] = g.n();
                const double t = y[0]*y[0] + y[1]*y[1] + y[2]*y[2] - 3;
                for (int d = 0; d < 3; ++d) y[d] += h[d]*t;
            });
        }
        else
        {
            const double want = 0.5*Q;                                             // over p sqrt(theta)
            if (Q > 0) for (int d = 0; d < 3; ++d) e1[d] = q[d]/Q;
            if (want >= target.q.back()) ++count.limited;
            const double h = ShakhovTarget::at(target.q, target.h, want), m1 = ShakhovTarget::at(target.h, target.mean, h), f = 1/std::sqrt(ShakhovTarget::at(target.h, target.T, h));
            // drawn below the envelope M [1 + h n (n^2 + 5)]: a Maxwellian, or n^2 with six or four degrees of freedom in any direction
            const double k = std::sqrt(2/3.14159265358979323846), W = 1 + 18*h*k;
            each([&](double* y)
            {
                for (;;)
                {
                    const double z = g.u()*W;
                    if (z < 1) { for (int d = 0; d < 3; ++d) y[d] = g.n(); }
                    else
                    {
                        const double r = std::sqrt(-2*std::log(z < 1 + 8*h*k ? g.u()*g.u()*g.u() : g.u()*g.u())), ct = 2*g.u() - 1, st = std::sqrt(1 - ct*ct), ph = 6.28318530717958647692*g.u();
                        y[0] = r*st*std::cos(ph); y[1] = r*st*std::sin(ph); y[2] = r*ct;
                    }
                    const double r2 = y[0]*y[0] + y[1]*y[1] + y[2]*y[2], a = y[0]*e1[0] + y[1]*e1[1] + y[2]*e1[2];
                    if ((1 + h*std::sqrt(r2)*(r2 + 5))*g.u() < 1 + h*a*(r2 - 5)) break;
                }
                for (int d = 0; d < 3; ++d) y[d] = f*(y[d] - m1*e1[d]);
            });
        }
        if (n == 0 || n == N) return;
        double e0 = e, a[3];
        for (int d = 0; d < 3; ++d) { m[d] /= n; e0 -= n*m[d]*m[d]; a[d] = rt/std::sqrt(double(n))*g.n(); }
        const double f = n > 1 && e0 > 0 ? std::sqrt(2*th*gamma(1.5*(n - 1), g)/e0) : 0;
        for (int k = 0; k < n; ++k) { double* v = p[old[k]].v; for (int d = 0; d < 3; ++d) v[d] = a[d] + f*(v[d] - m[d]); }
    }

    static double gamma(double k, Rng& g)                // of the shape k > 1 (Marsaglia and Tsang)
    {
        const double d = k - 1.0/3, c = 1/std::sqrt(9*d);
        for (;;)
        {
            const double x = g.n(), t = 1 + c*x, v = t*t*t;
            if (v > 0 && std::log(g.u()) < 0.5*x*x + d*(1 - v + std::log(v))) return d*v;
        }
    }

    static void gaussian(double* v, const double l[6], Rng& g)
    {
        const double a = g.n(), b = g.n(), c = g.n();
        v[0] = l[0]*a; v[1] = l[1]*a + l[2]*b; v[2] = l[3]*a + l[4]*b + l[5]*c;
    }

    // a, but not more than b: the same within 0.2 % up to 0.3 b
    static double below(double a, double b) { const double q = a/(b + 1e-300), q2 = q*q; return a/std::sqrt(std::sqrt(1 + q2*q2)); }

    // friction al and shape l of the noise for the step x in a cell with N particles and the stress S over the pressure
    void ellipsoid(const double S[6], int N, double x, double& al, double l[6], Counters& count) const
    {
        const double s[6] = {S[0] - 1, S[1], S[2], S[3] - 1, S[4], S[5] - 1};
        al = order == 2 ? std::cbrt((2 - Pr*x)/(2 + Pr*x)) : std::exp(-Pr*x/3);
        const double lm = largestEigenvalue(s);
        // the terms with 1/N: what scaling to the energy of the cell does to the stress
        const double es = order == 2 ? (2 - x)/(2 + x) : std::exp(-x), a2 = al*al;
        double b = a2 < 1 ? ((es - a2)/(1 - a2) + (4*a2 - (2 + 2*a2)*es)/(3*N))/(1 - 4.0/(3*N)) : 0;
        if (lm > 0 && b < -0.999999/lm) { b = -0.999999/lm; ++count.limited; }
        const double A[6] = {1 + b*s[0], b*s[1], b*s[2], 1 + b*s[3], b*s[4], 1 + b*s[5]};
        if (!cholesky(A, l)) { ++count.limited; for (int k = 0; k < 6; ++k) l[k] = 0; l[0] = l[2] = l[5] = 1; }
    }

    void ellipsoidal(Particle* p, int N, const Moments& M, double th, double x, Rng& g, Counters& count) const
    {
        double al, l[6];
        ellipsoid(M.S, N, x, al, l, count);
        const double w = std::sqrt(th*(1 - al*al));
        for (int i = 0; i < N; ++i) { double n[3], *v = p[i].v; gaussian(n, l, g); for (int d = 0; d < 3; ++d) v[d] = al*v[d] + w*n[d]; }
    }

    /*  Drift -nu C_i + chi_ij C_j + gamma_i (C^2 - 3 theta) [+ 2 C_i gamma.C - 2 <C_i C_j> gamma_j] [+ Lambda (C^2 C_i - <C^2 C_i>)] and noise of the
        strength nu theta: first bracket quadraticEFP, second one cubicFP. chi and gamma follow from the nine conditions that stress and
        heat flux reach the values of the gas at the end of the step.  */
    bool nineCoefficients(Particle* p, int N, const Moments& M, double th, double tm, double t1, double x, Rng& g) const
    {
        const bool cubic = model == Model::cubicFP;
        const double *S = M.S, *Q = M.Q, *T = M.T, *F = M.F, C4 = F[0] + F[3] + F[5], e2 = S[0] + S[3] + S[5];
        const double s[6] = {S[0] - e2/3, S[1], S[2], S[3] - e2/3, S[4], S[5] - e2/3};

        double A[81] = {0};
        for (int k = 0; k < 6; ++k)
        {
            const int i = I2[k], j = J2[k];
            for (int m = 0; m < 3; ++m) { A[k*9 + S2[i][m]] += S[S2[m][j]]; A[k*9 + S2[j][m]] += S[S2[m][i]]; }
            A[k*9 + 6 + i] += Q[j]; A[k*9 + 6 + j] += Q[i];
            if (!cubic) for (int m = 0; m < 3; ++m) A[k*9 + 6 + m] += 4*T[S3[i][j][m]];
        }
        for (int i = 0; i < 3; ++i)
        {
            const int r = 6 + i;
            for (int j = 0; j < 3; ++j)
            {
                A[r*9 + S2[i][j]] += Q[j];
                for (int k = 0; k < 3; ++k) A[r*9 + S2[j][k]] += 2*T[S3[i][j][k]];
                A[r*9 + 6 + j] += (cubic ? 2 : 4)*(F[S2[i][j]] - e2*S[S2[i][j]]);
                if (!cubic) { double t = 0; for (int k = 0; k < 3; ++k) t += S[S2[i][k]]*S[S2[k][j]]; A[r*9 + 6 + j] += 4*(F[S2[i][j]] - t); }
            }
            A[r*9 + 6 + i] += C4 - e2*e2;
        }

        // columns of the right-hand side: s, a, unit tensor, terms with Lambda; Q, b
        enum { NB = 6 };
        double b[9*NB] = {0}, a13[6] = {0}, b13[3] = {0}, L = 0;
        if (production != Production::Maxwell)
        {
            double m[10] = {0}, R[6] = {0}, q[3] = {0.5*Q[0], 0.5*Q[1], 0.5*Q[2]}, D = 0;
            if (production == Production::G26)
            {
                for (int i = 0; i < 3; ++i) for (int j = i; j < 3; ++j) for (int k = j; k < 3; ++k)
                    m[S3[i][j][k]] = T[S3[i][j][k]] - ((i == j ? Q[k] : 0) + (i == k ? Q[j] : 0) + (j == k ? Q[i] : 0))/5;
                for (int k = 0; k < 6; ++k) R[k] = F[k] - (I2[k] == J2[k] ? C4/3 : 0) - 7*s[k];
                D = C4 - 15;
            }
            nonlinearProduction(gas.omega, 1.0, s, q, m, R, D, a13, b13);
            for (double& z : b13) z *= 2;                                      // of <C^2 C> = 2 q/rho
        }
        if (cubic)
        {
            const double det = s[0]*(s[3]*s[5] - s[4]*s[4]) - s[1]*(s[1]*s[5] - s[4]*s[2]) + s[2]*(s[1]*s[4] - s[3]*s[2]);
            L = -0.5*std::fabs(det);                                           // Lambda in units of p/(mu theta)
        }
        for (int k = 0; k < 6; ++k) { b[k*NB] = s[k]; b[k*NB + 1] = a13[k]; b[k*NB + 2] = I2[k] == J2[k] ? 1 : 0; b[k*NB + 3] = -2*F[k]; }
        for (int i = 0; i < 3; ++i)
        {
            double t = 0;
            for (int j = 0; j < 3; ++j) t += S[S2[i][j]]*Q[j];
            b[(6 + i)*NB + 3] = -(M.G[i] - e2*Q[i]) - 2*(M.G[i] - t);
            b[(6 + i)*NB + 4] = Q[i]; b[(6 + i)*NB + 5] = b13[i];
        }
        if (!solve9(A, b, NB)) return false;

        // friction nu in units of p/mu. cubicFP: 1/2. quadraticEFP: nu = |tr X/3| of the whole linear part X, which solves the same equations with the
        // productions on the right and the noise 2 nu
        double nu = 0.5;
        if (!cubic)
        {
            auto trace = [&](int c) { return (b[c] + b[3*NB + c] + b[5*NB + c])/3; };
            const double t = -trace(0) - trace(1) - 2.0/3*(trace(4) + trace(5)), t2 = trace(2);
            nu = std::fabs(t/(1 - 2*t2));
            if (!(nu > 0.02) || !(nu < 5)) return false;                       // 2/9 to 1/2 close to equilibrium
        }
        /*  One step: C' = al C + k N + noise, N the drift without friction, al = exp(-nu x), k = (1 - al)/nu (over p/mu). Stress: al^2 s + 2 al k sym<C N> is to be
            s exp(-x) - a (1 - exp(-x)); heat flux: al^3 Q + al^2 k <...> = Q exp(-2x/3) - b (1 - exp(-2x/3)).  */
        const double al = std::exp(-nu*x), k = (1 - al)/nu, es = std::exp(-x), eq = std::exp(-2*x/3*(1 - 1.0/N)), c1 = 1/(al*k), c2 = c1/al;
        const double f[NB] = {c1*(es - al*al), -c1*(1 - es), 0, L, c2*(eq - al*al*al), -c2*(1 - eq)};
        double X[6], gm[3], gS[3] = {0, 0, 0};
        for (int i = 0; i < 6; ++i) { X[i] = 0; for (int c = 0; c < NB; ++c) X[i] += f[c]*b[i*NB + c]; }
        for (int i = 0; i < 3; ++i) { gm[i] = 0; for (int c = 0; c < NB; ++c) gm[i] += f[c]*b[(6 + i)*NB + c]; }
        // no more than a push of the size of the thermal speed for the slow molecules: noise in cells with few particles
        double big = 0;
        for (double z : X) big = std::max(big, std::fabs(k*z));
        for (double z : gm) big = std::max(big, std::fabs(k*z));
        if (!(big < 2)) return false;
        if (!cubic) for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) gS[i] += 2*S[S2[i][j]]*gm[j];
        const double w = std::sqrt(t1*(1 - al*al));
        if (cubic)
        {
            // Velocities in units of the temperature that the means belong to, not of that of the particles at this moment: a fast molecule among few others raises the latter and would lose too
            // little speed. A molecule much faster than the others obeys dC/ds = gamma + Lambda C with ds = C^2 dt and comes to rest at gamma/|Lambda|. A step with the drift at its
            // beginning would shoot beyond that point, the farther the faster the molecule is; hence the bounds
            const double rt = std::sqrt(tm), ir = 1/rt, G = std::sqrt(gm[0]*gm[0] + gm[1]*gm[1] + gm[2]*gm[2]) + 1e-300;
            for (int n = 0; n < N; ++n)
            {
                double* v = p[n].v;
                const double y[3] = {v[0]*ir, v[1]*ir, v[2]*ir}, y2 = y[0]*y[0] + y[1]*y[1] + y[2]*y[2], s = below(k*y2, std::sqrt(y2)/G), z = -L*s, f = below(z, 1), h = z > 0 ? s*f/z : s;
                for (int d = 0; d < 3; ++d)
                    v[d] = al*v[d] + rt*(k*(X[S2[d][0]]*y[0] + X[S2[d][1]]*y[1] + X[S2[d][2]]*y[2] - gm[d]*e2 - L*Q[d]) + gm[d]*h - f*y[d]) + w*g.n();
            }
            return true;
        }
        const double rt = std::sqrt(th), ir = 1/rt;
        for (int n = 0; n < N; ++n)
        {
            double* v = p[n].v;
            const double y[3] = {v[0]*ir, v[1]*ir, v[2]*ir}, y2 = y[0]*y[0] + y[1]*y[1] + y[2]*y[2], gc = 2*(gm[0]*y[0] + gm[1]*y[1] + gm[2]*y[2]);
            for (int d = 0; d < 3; ++d)
            {
                double Z = X[S2[d][0]]*y[0] + X[S2[d][1]]*y[1] + X[S2[d][2]]*y[2] + gm[d]*(y2 - e2);
                Z += gc*y[d] - gS[d];
                v[d] = al*v[d] + rt*k*Z + w*g.n();
            }
        }
        return true;
    }
};

} // namespace kin

#endif
