/*  Relaxation of a homogeneous gas by the collision step of every model of momentFoamKinetic (src/collide.H), without OpenFOAM:
        g++ -O3 -std=c++17 -fopenmp -I../../src relaxation.C -o relaxation && ./relaxation
    Rates of stress and heat flux in units of p/mu against the exact ones, for short and long time steps; momentum and energy; and the
    cubic and quadratic models with G13 and G26 against DSMC of the same gas.  */
#include "collide.H"
#include <cstdio>
#include <cstdlib>
using namespace kin;

struct Sums { double s11 = 0, s12 = 0, q = 0, e = 0, m = 0; };
static Sums sums(const std::vector<Particle>& p, int cells, int N)
{
    Sums t;
    #pragma omp parallel
    {
        Sums l;
        #pragma omp for
        for (int c = 0; c < cells; ++c)
        {
            const Particle* a = &p[size_t(c)*N];
            double u[3] = {0, 0, 0}, S[6] = {0}, Q = 0;
            for (int i = 0; i < N; ++i) for (int d = 0; d < 3; ++d) u[d] += a[i].v[d]/N;
            for (int i = 0; i < N; ++i)
            {
                const double x = a[i].v[0] - u[0], y = a[i].v[1] - u[1], z = a[i].v[2] - u[2];
                S[0] += x*x; S[1] += x*y; S[3] += y*y; S[5] += z*z; Q += 0.5*(x*x + y*y + z*z)*x;
            }
            // without the bias of a finite number of particles
            const double tr = (S[0] + S[3] + S[5])/3, f = 1.0/(N - 1.0), h = double(N)/((N - 1.0)*(N - 2.0));
            l.s11 += (S[0] - tr)*f; l.s12 += S[1]*f; l.q += Q*h;
            l.e += tr/N + (u[0]*u[0] + u[1]*u[1] + u[2]*u[2])/3; l.m += u[0];
        }
        #pragma omp critical
        { t.s11 += l.s11/cells; t.s12 += l.s12/cells; t.q += l.q/cells; t.e += l.e/cells; t.m += l.m/cells; }
    }
    return t;
}

// two streams and a skewed part; the same mean and energy in every cell
static std::vector<Particle> skewed(int cells, int N)
{
    std::vector<Particle> p(size_t(cells)*N);
    #pragma omp parallel for
    for (int k = 0; k < cells; ++k)
    {
        Rng g(7, 1, k);
        Particle* a = &p[size_t(k)*N];
        double u[3] = {0, 0, 0}, e = 0;
        for (int i = 0; i < N; ++i)
        {
            const double b = g.u() < 0.2 ? 1.6 : -0.4;
            a[i].v[0] = b + std::sqrt(0.4)*g.n(); a[i].v[1] = 0.35*b + std::sqrt(0.7)*g.n(); a[i].v[2] = std::sqrt(0.5)*g.n();
            for (int d = 0; d < 3; ++d) u[d] += a[i].v[d]/N;
        }
        for (int i = 0; i < N; ++i) for (int d = 0; d < 3; ++d) { a[i].v[d] -= u[d]; e += a[i].v[d]*a[i].v[d]; }
        for (int i = 0; i < N; ++i) for (int d = 0; d < 3; ++d) a[i].v[d] *= std::sqrt(3.0*N/e);
    }
    return p;
}

int main(int argc, char** argv)
{
    const int cells = argc > 1 ? atoi(argv[1]) : 20000, N = argc > 2 ? atoi(argv[2]) : 200;
    struct Case { const char* model; const char* production; double omega, s, q; };
    const Case cs[] = {{"DSMC", "Maxwell", 1, 1, 2.0/3}, {"BGK", "Maxwell", 1, 1, 1}, {"ESBGK", "Maxwell", 1, 1, 2.0/3}, {"SBGK", "Maxwell", 1, 1, 2.0/3}, {"linearFP", "Maxwell", 1, 1, 1.5}, {"ESFP", "Maxwell", 1, 1, 2.0/3},
                       {"cubicFP", "Maxwell", 1, 1, 2.0/3}, {"quadraticEFP", "Maxwell", 1, 1, 2.0/3}, {"quadraticEFP", "G26", 1, 1, 2.0/3},
                       {"DSMC", "Maxwell", 0.5, 0, 0}, {"quadraticEFP", "Maxwell", 0.5, 0, 0}, {"quadraticEFP", "G13", 0.5, 0, 0}, {"quadraticEFP", "G26", 0.5, 0, 0}};
    int bad = 0;
    printf("%-13s %-8s %5s %5s | rates of stress s11, s12 and heat flux (exact)      | energy, momentum\n", "model", "product.", "omega", "x");
    for (const Case& c : cs) for (const double x : {0.05, 0.2, 0.5})
    {
        if (c.omega != 1 && x != 0.05) continue;
        Gas gas; gas.mu0 = 1; gas.omega = c.omega;
        const Collisions col(modelOf(c.model), productionOf(c.production), gas);
        if (col.model == Model::DSMC && x > 0.1) continue;
        std::vector<Particle> p = skewed(cells, N);
        std::vector<double> gmax(cells, 0.0);
        const Sums a = sums(p, cells, N);
        const int steps = int(std::lround(1/x));
        Counters n;
        for (int k = 0; k < steps; ++k)
        {
            #pragma omp parallel
            {
                Counters l;
                #pragma omp for
                for (int j = 0; j < cells; ++j) { Rng g(11, k, j); col(&p[size_t(j)*N], N, 1.0/N, x, g, gmax[j], nullptr, 1, l); }
                #pragma omp critical
                n += l;
            }
        }
        const Sums b = sums(p, cells, N);
        const double t = steps*x, r1 = -std::log(b.s11/a.s11)/t, r2 = -std::log(b.s12/a.s12)/t, r3 = -std::log(b.q/a.q)/t;
        printf("%-13s %-8s %5.2f %5.2f | %.4f %.4f %.4f", c.model, c.production, c.omega, x, r1, r2, r3);
        if (c.s > 0)
        {
            const double tol = col.model == Model::cubicFP && x > 0.2 ? 0.08 : 0.025;
            const bool ok = std::fabs(r1/c.s - 1) < tol && std::fabs(r2/c.s - 1) < tol && std::fabs(r3/c.q - 1) < tol;
            printf(" (%.4f %.4f) %s", c.s, c.q, ok ? "ok " : "BAD"); bad += !ok;
        }
        else printf("                      ");
        const bool kept = std::fabs(b.e - a.e) < 1e-12 && std::fabs(b.m - a.m) < 1e-12;
        printf(" | %.1e %.1e %s  few %ld limited %ld\n", std::fabs(b.e - a.e), std::fabs(b.m - a.m), kept ? "ok" : "BAD", n.few, n.limited); bad += !kept;
    }
    printf("ESFP of second order: what one step x leaves of stress s11, s12 and heat flux (exact)\n");
    for (const double x : {0.5, 1.5, 4.0})
    {
        const Collisions col(Model::ESFP, Production::Maxwell, Gas(), 2);
        std::vector<Particle> p = skewed(cells, N);
        const Sums a = sums(p, cells, N);
        #pragma omp parallel for
        for (int j = 0; j < cells; ++j)
        {
            Rng g(13, 1, j);
            Counters n;
            Moments keep = {};
            Collisions::Local o = {};
            Collisions::Met m;
            double met[4] = {0, 0, 0, 0};
            o.th = 1;
            col.local(&p[size_t(j)*N], N, 1, x, keep, 1, o, n);
            m.q = &o;
            col.second(&p[size_t(j)*N], N, o.u, o.th, g, [&](const double*) { return m; }, met, n);
        }
        const Sums b = sums(p, cells, N);
        const double s = (2 - x)/(2 + x), q = (2 - 2*x/3)/(2 + 2*x/3), r1 = b.s11/a.s11, r2 = b.s12/a.s12, r3 = b.q/a.q;
        const bool ok = std::fabs(r1 - s) < 0.015 && std::fabs(r2 - s) < 0.015 && std::fabs(r3 - q) < 0.015 && std::fabs(b.e - a.e) < 1e-12 && std::fabs(b.m - a.m) < 1e-12;
        printf("  x %.2f: %.4f %.4f %.4f (%.4f %.4f) | energy, momentum %.1e %.1e %s\n", x, r1, r2, r3, s, q, std::fabs(b.e - a.e), std::fabs(b.m - a.m), ok ? "ok" : "BAD"); bad += !ok;
    }
    printf(bad ? "%d checks FAILED\n" : "all checks passed\n", bad);
    return bad;
}
