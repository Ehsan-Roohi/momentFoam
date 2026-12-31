/*  Flight, walls, openings and moments of the particles of momentFoamKinetic (src/particles.H), without OpenFOAM:
        g++ -O3 -std=c++17 -fopenmp -I../../src flight.C -o flight && ./flight
    Gas without collisions between walls and through openings against exact solutions, on cells whose volumes differ by factors of up to 16; moments of
    third and fourth order against sums about the mean; the same particles with one thread and with several.  */
#include "particles.H"
#include <cstdio>
#include <cstdlib>
using namespace kin;

static int bad = 0;
static void check(const char* what, double v, double exact, double error, double allowed = 4)
{
    const bool ok = std::fabs(v - exact) <= allowed*error + 1e-12;
    printf("  %-58s %11.6f  exact %10.6f  +- %.6f%s\n", what, v, exact, error, ok ? "" : "   <<<");
    if (!ok) ++bad;
}

// box of nx x ny cells whose widths change from one to the next by the factor f; sides x0 x1 y0 y1: c cyclic, m mirror, or the number of a patch
static Geometry box(int nx, int ny, double f, const char* sides)
{
    Geometry g;
    g.dim = 2; g.N = nx*ny; g.start = {0}; g.sStart = {0}; g.fStart = {0};
    auto edges = [&](int n) { std::vector<double> e(1, 0.0); for (int i = 0; i < n; ++i) e.push_back(e.back() + (i % 2 ? 1.0 : f)); for (double& x : e) x /= e[n]; return e; };
    const std::vector<double> X = edges(nx), Y = edges(ny);
    auto side = [&](double a, double b, double d, int kind, int to, double sx, double sy) { Geometry::Side s; s.n[0] = a; s.n[1] = b; s.n[2] = 0; s.d = d; s.kind = kind; s.to = to; s.shift[0] = sx; s.shift[1] = sy; s.shift[2] = 0; g.side.push_back(s); };
    auto face = [&](int c, int k, Vec n, Vec a, Vec b)
    {
        g.bCell.push_back(c); g.bPatch.push_back(k); g.bn.push_back(n); g.bx.push_back(0.5*(a + b)); g.bA.push_back(r13::mag(b - a));
        g.piece.push_back({{a, b, b}}); g.fShare.push_back(1); g.fStart.push_back(int(g.piece.size()));
        return g.NB++;
    };
    for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i)
    {
        const int c = j*nx + i;
        const double x0 = X[i], x1 = X[i + 1], y0 = Y[j], y1 = Y[j + 1];
        const Vec p[4] = {{{x0, y0, 0}}, {{x1, y0, 0}}, {{x1, y1, 0}}, {{x0, y1, 0}}};
        g.V.push_back((x1 - x0)*(y1 - y0)); g.h.push_back(std::min(x1 - x0, y1 - y0));
        g.simplex.push_back({{p[0], p[1], p[2], p[2]}}); g.sShare.push_back(0.5);
        g.simplex.push_back({{p[0], p[2], p[3], p[3]}}); g.sShare.push_back(1.0);
        g.sStart.push_back(int(g.simplex.size()));
        const double n[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}}, d[4] = {-x0, x1, -y0, y1};
        const int at[4] = {i == 0, i == nx - 1, j == 0, j == ny - 1}, next[4] = {c - 1, c + 1, c - nx, c + nx}, over[4] = {c + nx - 1, c - nx + 1, c + (ny - 1)*nx, c - (ny - 1)*nx};
        const Vec a[4] = {p[0], p[1], p[0], p[3]}, b[4] = {p[3], p[2], p[1], p[2]};
        for (int k = 0; k < 4; ++k)
        {
            if (!at[k]) side(n[k][0], n[k][1], d[k], 0, next[k], 0, 0);
            else if (sides[k] == 'c') side(n[k][0], n[k][1], d[k], 0, over[k], -n[k][0], -n[k][1]);
            else if (sides[k] == 'm') side(n[k][0], n[k][1], d[k], 1, -1, 0, 0);
            else side(n[k][0], n[k][1], d[k], 2, face(c, sides[k] - '0', Vec{{n[k][0], n[k][1], 0}}, a[k], b[k]), 0, 0);
        }
        g.start.push_back(int(g.side.size()));
    }
    return g;
}

// mean over blocks of what f says of the cloud, and its standard error
template<class F> static std::vector<std::array<double, 2>> means(Cloud& c, int start, int blocks, int steps, int n, F f)
{
    for (int i = 0; i < start; ++i) c.advance(false, false);
    std::vector<double> m(n, 0.0), s(n, 0.0), v(n);
    for (int k = 0; k < blocks; ++k)
    {
        c.clear();
        for (int i = 0; i < steps; ++i) c.advance(true, i % 5 == 4);
        f(v.data());
        for (int i = 0; i < n; ++i) { m[i] += v[i]/blocks; s[i] += v[i]*v[i]/blocks; }
    }
    std::vector<std::array<double, 2>> r(n);
    for (int i = 0; i < n; ++i) r[i] = {{m[i], std::sqrt(std::max(s[i] - m[i]*m[i], 0.0)/(blocks - 1))}};
    return r;
}
static double load(const Cloud& c, int patch, int k) { double s = 0; for (int b = 0; b < c.g.NB; ++b) if (c.g.bPatch[b] == patch) s += c.load[size_t(b)*Cloud::NL + k]; return s/(c.sampled*c.dt); }
static double total(const Cloud& c, int k) { double s = 0; for (int i = 0; i < c.g.N; ++i) s += c.g.V[i]*c.sum[size_t(i)*Cloud::NM + k]; return s/c.samples; }

int main()
{
    Gas thin; thin.mu0 = 1e30;                                                    // no collisions
    Gas dense; dense.mu0 = 0.05;
    const Collisions none(Model::DSMC, Production::Maxwell, thin);
    const double pi = std::acos(-1.0);
    auto wall = [](double T, double ux, double chi = 1) { r13::PatchData d; d.T = T; d.U[0] = ux; d.chi = chi; return d; };
    auto port = [](int type, double p, double T, double ux) { r13::PatchData d; d.type = type; d.p = p; d.T = T; d.U[0] = ux; return d; };

    printf("moments of a sample with a large mean velocity against sums about the mean\n");
    {
        Rng r(3, 1, 4);
        const int n = 400;
        double a[Cloud::NM] = {0}, v[n][3], u[3] = {0, 0, 0}, w = 1.7/n;
        for (auto& x : v)
        {
            const double y = r.n(), z = r.n();
            x[0] = 2.5 + y + 0.2*z*z; x[1] = -1.2 + 0.5*y + r.n() - 0.1*y*y; x[2] = 0.7 + 0.8*z - 0.3*r.n();
            for (int d = 0; d < 3; ++d) u[d] += x[d]/n;
            const double m[6] = {x[0]*x[0], x[0]*x[1], x[0]*x[2], x[1]*x[1], x[1]*x[2], x[2]*x[2]}, v2 = m[0] + m[3] + m[5];
            a[0] += w; for (int d = 0; d < 3; ++d) a[1 + d] += w*x[d];
            for (int k = 0; k < 6; ++k) { a[4 + k] += w*m[k]; a[20 + k] += w*v2*m[k]; }
            for (int i = 0; i < 3; ++i) for (int j = i; j < 3; ++j) for (int k = j; k < 3; ++k) a[10 + S3[i][j][k]] += w*x[i]*x[j]*x[k];
        }
        const Moments26 m = moments26(a);
        double P[3][3] = {{0}}, C[3][3][3] = {{{0}}}, F[3][3] = {{0}}, Q[3] = {0}, tr = 0, four = 0;
        for (auto& x : v)
        {
            const double c[3] = {x[0] - u[0], x[1] - u[1], x[2] - u[2]}, c2 = c[0]*c[0] + c[1]*c[1] + c[2]*c[2];
            for (int i = 0; i < 3; ++i) { Q[i] += w*c2*c[i]; for (int j = 0; j < 3; ++j) { P[i][j] += w*c[i]*c[j]; F[i][j] += w*c2*c[i]*c[j]; for (int k = 0; k < 3; ++k) C[i][j][k] += w*c[i]*c[j]*c[k]; } }
        }
        for (int d = 0; d < 3; ++d) { tr += P[d][d]; four += F[d][d]; }
        const double rho = 1.7, th = tr/3/rho;
        double e = std::fabs(m.th - th) + std::fabs(m.D - (four - 15*rho*th*th));
        for (int i = 0; i < 3; ++i)
        {
            e += std::fabs(m.q[i] - Q[i]/2);
            for (int j = 0; j < 3; ++j)
            {
                const double t = i == j, s = P[i][j] - t*tr/3;
                e += std::fabs(m.s[S2[i][j]] - s) + std::fabs(m.R[S2[i][j]] - (F[i][j] - t*four/3 - 7*th*s));
                for (int k = 0; k < 3; ++k) e += std::fabs(m.m[S3[i][j][k]] - (C[i][j][k] - ((i == j)*Q[k] + (i == k)*Q[j] + (j == k)*Q[i])/5));
            }
        }
        check("sum of all differences", e, 0, 1e-10, 1);
    }

    printf("polynomials through the means of cells, on cells whose widths change by the factor of 3\n");
    for (int n = 1; n <= 4; ++n)
    {
        const Geometry g = box(7, 6, 3, "0011");
        const Polynomials P(g, n);
        auto power = [](double a, double b, int k) { return (std::pow(b, k + 1) - std::pow(a, k + 1))/((k + 1)*(b - a)); };         // mean of x^k
        double point = 0, mean = 0, f[42], m[42];
        Rng r(5, n, 1);
        for (int i = 0; i <= n; ++i) for (int j = 0; j <= n; ++j)
        {
            for (int c = 0; c < g.N; ++c) { const Vec &a = g.simplex[2*c][0], &b = g.simplex[2*c][2]; f[c] = power(a[0], b[0], i)*power(a[1], b[1], j); }
            for (int k = 0; k < 2000; ++k)
            {
                const int c = int(g.N*r.u());
                const Vec x = g.pointInCell(c, r);
                double v = 0;
                P(c, x.data(), [&](int q, double w) { v += w*f[q]; });
                point = std::max(point, std::fabs(v - std::pow(x[0], i)*std::pow(x[1], j)));
            }
        }
        // any numbers: the polynomials of a cell have its mean (for odd degrees each half has its own ones, whose mean over the whole cell is another)
        for (double& v : m) v = r.u();
        const double at[3] = {-std::sqrt(0.6), 0, std::sqrt(0.6)}, share[3] = {5/18.0, 8/18.0, 5/18.0};                            // exact up to the fifth power
        for (int c = 0; n % 2 == 0 && c < g.N; ++c)
        {
            const Vec &a = g.simplex[2*c][0], &b = g.simplex[2*c][2];
            double v = 0;
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
            {
                const double x[3] = {0.5*(a[0] + b[0] + at[i]*(b[0] - a[0])), 0.5*(a[1] + b[1] + at[j]*(b[1] - a[1])), 0};
                P(c, x, [&](int q, double w) { v += share[i]*share[j]*w*m[q]; });
            }
            mean = std::max(mean, std::fabs(v - m[c]));
        }
        char what[60];
        snprintf(what, sizeof what, "degree %d: products of powers up to it, at any point", n); check(what, point, 0, 1e-10, 1);
        if (n % 2 == 0) check("          mean over a cell of any other field", mean, 0, 1e-11, 1);
        double e[2];
        for (int l = 0; l < 2; ++l)
        {
            const int N = l ? 24 : 12;
            const Geometry h = box(N, N, 1, "cc00");
            const Polynomials Q(h, n);
            std::vector<double> y(h.N);
            auto S = [&](double a, double b) { return (std::cos(2*pi*a) - std::cos(2*pi*b))/(2*pi*(b - a)); };
            for (int c = 0; c < h.N; ++c) { const Vec &a = h.simplex[2*c][0], &b = h.simplex[2*c][2]; y[c] = S(a[0], b[0])*(std::exp(b[1]) - std::exp(a[1]))/(b[1] - a[1]); }
            double sum = 0;
            for (int k = 0; k < 20000; ++k)
            {
                const int c = int(h.N*r.u());
                const Vec x = h.pointInCell(c, r);
                double v = 0;
                Q(c, x.data(), [&](int q, double w) { v += w*y[q]; });
                v -= std::sin(2*pi*x[0])*std::exp(x[1]);
                sum += v*v;
            }
            e[l] = std::sqrt(sum/20000);
        }
        check("          order with sin(2 pi x) exp(y), 12 and 24 cells", std::log2(e[0]/e[1]), n + 1, 0.15, 1);
    }

    printf("gas at rest between walls, cells of unequal size\n");
    for (const double chi : {1.0, 0.4})
    {
        const Geometry g = box(16, 12, 4, "0011");
        Cloud c(g, Collisions(Model::DSMC, Production::Maxwell, chi == 1 ? thin : dense), 60);
        c.patch = {wall(1, 0, chi), wall(1, 0, chi)};
        c.fill([](int) { return GasState(); });
        c.dt = 0.02;
        const auto r = means(c, 200, 10, 400, 5, [&](double* v)
        {
            v[0] = total(c, 0); v[1] = 0; for (int b = 0; b < g.NB; ++b) { const double* l = &c.load[size_t(b)*Cloud::NL]; v[1] += (l[1]*g.bn[b][0] + l[2]*g.bn[b][1])/(c.sampled*c.dt)/4; }
            v[2] = (load(c, 0, 4) + load(c, 1, 4))/4; v[3] = (total(c, 4) + total(c, 7) + total(c, 9))/total(c, 0)/3;
            v[4] = 0; for (int i = 0; i < g.N; ++i) { const double e = c.sum[size_t(i)*Cloud::NM]/c.samples - 1; v[4] += e*g.V[i]*(g.V[i] > 1.0/g.N ? 1 : -1); }
        });
        check("mean density", r[0][0], 1, r[0][1] + 0.0002); check("pressure on the walls", r[1][0], 1, r[1][1] + 0.0005); check("heat to the walls", r[2][0], 0, r[2][1] + 0.0002);
        check("temperature", r[3][0], 1, r[3][1] + 0.0002); check("mass in large cells less that in small ones", r[4][0], 0, r[4][1] + 0.0005);
    }

    printf("gas at rest between walls, 25 particles in a cell: temperature with every model\n");
    for (const char* name : {"DSMC", "BGK", "ESBGK", "SBGK", "linearFP", "ESFP", "cubicFP", "quadraticEFP"})
    {
        const Geometry g = box(16, 12, 1, "0000");
        Cloud c(g, Collisions(modelOf(name), Production::Maxwell, dense), 25);
        c.patch = {wall(1, 0, 0.4)};
        c.fill([](int) { return GasState(); });
        c.dt = 0.005;
        const auto r = means(c, 200, 40, 400, 1, [&](double* v) { v[0] = (total(c, 4) + total(c, 7) + total(c, 9))/total(c, 0)/3; });
        check(name, r[0][0], 1, r[0][1] + 0.0005, 5);
    }

    printf("ESFP of second order on 10 cells of 5.6 mean free paths with steps of 1.5 mu/p, against first order on 160 cells with steps of 0.3 mu/p\n");
    for (const char* how : {"random", "gradient", "polynomial"})
    {
        printf("  interpolation %s\n", how);
        for (const bool heat : {false, true})
        {
            const Geometry g = box(1, 10, 1, "cc01");
            Gas gas; gas.mu0 = std::sqrt(2.0)/100;
            Cloud c(g, Collisions(Model::ESFP, Production::Maxwell, gas, 2), 400);
            c.interpolate(how, 2);
            const double T0 = heat ? 0.8 : 1, T1 = heat ? 1.2 : 1, f = heat ? 0 : 0.04;
            c.patch = {wall(T0, 0), wall(T1, 0)};
            c.force[0] = f;
            c.fill([&](int i) { GasState s; const double y = (i + 0.5)/10; s.u[0] = f/(2*gas.mu0)*y*(1 - y) + 0.72*f; s.th = T0 + (T1 - T0)*y; s.r = 1/s.th; return s; });
            c.dt = 1.5*gas.mu0;
            const auto r = means(c, 1000, 10, 2000, 2, [&](double* v) { v[0] = total(c, 1)/total(c, 0); v[1] = 0.5*(load(c, 0, 4) - load(c, 1, 4)); });
            if (heat) check("heat flux between plates of 0.8 and 1.2", r[1][0], 0.0200, r[1][1] + 0.0004);
            else check("mean velocity in a channel, body force 0.04", r[0][0], 0.2588, r[0][1] + 0.0025);
        }
        const Geometry g = box(16, 12, 1, "0000");
        Cloud c(g, Collisions(Model::ESFP, Production::Maxwell, dense, 2), 25);
        c.interpolate(how, 4);
        c.patch = {wall(1, 0)};
        c.fill([](int) { return GasState(); });
        c.dt = 0.075;
        const auto r = means(c, 200, 20, 400, 1, [&](double* v) { v[0] = (total(c, 4) + total(c, 7) + total(c, 9))/total(c, 0)/3; });
        check("gas at rest with 25 particles in a cell: temperature", r[0][0], 1, r[0][1] + 0.0005, 5);
    }

    printf("shear wave over ten cells of 38 mean free paths, steps of 12 mu/p: viscosity over that of the gas\n");
    for (const char* how : {"constant", "gradient"})
    {
        const Geometry g = box(1, 10, 1, "cccc");
        Gas gas; gas.mu0 = 2.1e-3;
        Cloud c(g, Collisions(Model::ESFP, Production::Maxwell, gas, 2), 20000);
        c.interpolate(how, 2);
        c.stateMean = c.coefficientMean = 5;                                      // the wave decays: no long means
        const double k = 2*pi, rate = gas.mu0*k*k;
        c.fill([&](int i) { GasState s; s.u[0] = 0.2*std::sin(k*(i + 0.5)/10); return s; });
        c.dt = 12*gas.mu0;
        double s0 = 0, s1 = 0, s2 = 0, a0 = 0, a1 = 0;
        for (int n = 0; n < 300; ++n)
        {
            c.advance(false, false);
            double a = 0;
            for (const Particle& q : c.p) a += 2*q.v[0]*std::sin(k*q.x[1])/c.p.size();
            if (n < 5 || a < 0.02) continue;
            const double w = a*a, l = std::log(a), t = n*c.dt;                    // straight line through ln a, whose errors go as 1/a
            s0 += w; s1 += w*t; s2 += w*t*t; a0 += w*l; a1 += w*l*t;
        }
        const double v = -(s0*a1 - s1*a0)/(s0*s2 - s1*s1)/rate;
        if (std::string(how) == "gradient") check("gradients of the cells", v, 1, 0.04);
        else printf("  %-58s %11.6f\n", "means of the cells", v);
    }

    printf("no collisions between two plates: temperatures 1 and 2, velocities -0.5 and 0.5\n");
    {
        const Geometry g = box(4, 10, 3, "cc01");
        Cloud c(g, none, 400);
        c.patch = {wall(1, -0.5), wall(2, 0.5)};
        c.fill([](int) { return GasState(); });
        c.dt = 0.05;
        const auto r = means(c, 800, 10, 1000, 6, [&](double* v) { v[0] = total(c, 0); v[1] = load(c, 0, 4); v[2] = load(c, 1, 4); v[3] = load(c, 0, 1); v[4] = load(c, 1, 2); v[5] = load(c, 0, 0); });
        const double n = r[0][0], n1 = n*std::sqrt(2.0)/(1 + std::sqrt(2.0)), J = n1*std::sqrt(2/pi), U = 1;
        const double slow = 0.003;                                                // slow molecules stay longer than a block, so the blocks give too small an error
        check("heat to the cold plate", r[1][0], J*(2*(2 - 1) + 0.5*U*U), r[1][1] + slow); check("heat to the hot plate", r[2][0], J*(2*(1 - 2) + 0.5*U*U), r[2][1] + slow);
        check("force along the plate", r[3][0], J*U, r[3][1] + slow); check("pressure on the hot plate", r[4][0], n1*1 + (n - n1)*2, r[4][1] + slow); check("mass through the plate", r[5][0], 0, 1e-12);
    }

    printf("stream through a box, no collisions: Mach 0.5 and 3\n");
    for (const double Ma : {0.5, 3.0})
    {
        const Geometry g = box(10, 4, 2, "00mm");
        Cloud c(g, none, 200);
        const double U = Ma*std::sqrt(5.0/3.0);
        c.patch = {port(r13::FREE_STREAM, 1, 1, U)};
        c.fill([&](int) { GasState s; s.u[0] = U; return s; });
        c.dt = 0.05/std::max(U, 1.0);
        if (Ma < 1)                                                               // copies that wait leave no gap at the start
        {
            const auto r = means(c, 0, 4, 30, 1, [&](double* v) { v[0] = total(c, 0); });
            check("density in the first 120 steps", r[0][0], 1, r[0][1] + 0.005);
        }
        const auto r = means(c, 500, 10, 1000, 4, [&](double* v) { v[0] = total(c, 0); v[1] = total(c, 1); v[2] = total(c, 4); v[3] = total(c, 10); });
        check("density", r[0][0], 1, r[0][1] + (Ma < 1 ? 0.002 : 0)); check("momentum", r[1][0], U, r[1][1]); check("momentum flux", r[2][0], U*U + 1, r[2][1]); check("third moment", r[3][0], U*U*U + 3*U, r[3][1]);
    }

    printf("gas at rest beside a vacuum; two pressure ports\n");
    {
        const Geometry g = box(10, 4, 2, "01mm"), g2 = box(10, 4, 2, "0122");
        Cloud c(g, none, 200);
        c.patch = {port(r13::FREE_STREAM, 1, 1, 0), port(r13::VACUUM, 1, 1, 0)};
        c.fill([](int) { return GasState(); });
        c.dt = 0.05;
        const auto r = means(c, 500, 10, 1000, 3, [&](double* v) { v[0] = load(c, 1, 0); v[1] = total(c, 0); v[2] = load(c, 1, 1); });
        check("mass into the vacuum", r[0][0], 1/std::sqrt(2*pi), r[0][1]); check("density in between", r[1][0], 0.5, r[1][1]); check("momentum into the vacuum", r[2][0], 0.5, r[2][1]);
        Cloud d(g2, Collisions(Model::DSMC, Production::Maxwell, dense), 400);
        d.patch = {port(r13::PRESSURE_INLET, 1, 1, 0), port(r13::PRESSURE_OUTLET, 1, 1, 0), wall(1, 0)};
        d.fill([](int) { return GasState(); });
        d.dt = 0.01;
        const auto s = means(d, 2000, 10, 2000, 3, [&](double* v) { v[0] = total(d, 0); v[1] = total(d, 1); v[2] = (total(d, 4) + total(d, 7) + total(d, 9))/3; });
        check("two ports of the same pressure: density", s[0][0], 1, s[0][1] + 0.001); check("    momentum", s[1][0], 0, s[1][1] + 0.001); check("    pressure", s[2][0], 1, s[2][1] + 0.001);
    }

    printf("one thread and several\n");
    {
        const Geometry g = box(20, 20, 2, "0000");
        std::vector<Particle> first;
        double e = 0, n = 0;
        for (const int t : {1, 3})
        {
            omp_set_num_threads(t);
            Cloud c(g, Collisions(Model::ESFP, Production::Maxwell, dense), 100);
            c.patch = {wall(1.5, 0)};
            c.fill([](int) { return GasState(); });
            c.dt = 0.01;
            for (int i = 0; i < 30; ++i) c.advance(true, true);
            if (t == 1) { first = c.p; continue; }
            n = double(c.p.size()) - double(first.size());
            for (size_t i = 0; i < std::min(first.size(), c.p.size()); ++i) for (int d = 0; d < 3; ++d) e = std::max(e, std::fabs(first[i].v[d] - c.p[i].v[d]) + (d < 2 ? std::fabs(first[i].x[d] - c.p[i].x[d]) : 0));
        }
        check("difference of the numbers of particles", n, 0, 0); check("largest difference of position and velocity", e, 0, 0);
    }
    printf("%s\n", bad ? "FAILED" : "passed");
    return bad != 0;
}
