// DSMC in one dimension of the layer behind an inlet through which a stream comes in and the molecules of the gas leave (patch kineticInlet; src/layer.H).
//   g++ -O3 -march=native inlet_layer.C -o inlet_layer;  ./inlet_layer <Mach number> <velocity of the gas> <omega> [particles] [steps]
// Units of the stream: density, theta = R T and, with cross sections of the relative velocity 1, the mean free path. Molecules of the stream enter at x = 0, those that
// get there leave; at x = 18 a piston runs away with the velocity of the gas. Variable hard spheres, NTC. Printed: the share of the molecules that leave again, and
// m = u/theta^(1/2), density, theta and pressure of the gas in the third and in the last quarter of its length.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

struct Molecule { double x, v[3]; };

int main(int argc, char** argv)
{
    if (argc < 4) { std::puts("inlet_layer <Mach number> <velocity of the gas> <omega> [particles per cell of density 1] [steps]"); return 1; }
    const double M = atof(argv[1]), up = atof(argv[2]), omega = atof(argv[3]), perCell = argc > 4 ? atof(argv[4]) : 40;
    const int steps = argc > 5 ? atoi(argv[5]) : 12000, cells = 200;
    const double L = 18, h = L/cells, W = h/perCell, u1 = M*std::sqrt(5/3.0);             // W: density times length of one particle
    const double th2 = M > 1 ? (5*M*M - 1)*(M*M + 3)/(16*M*M) : 1, r2 = M > 1 ? 4*M*M/(M*M + 3) : 1, dt = 0.25*h/std::sqrt(th2);
    std::mt19937_64 gen(12345);
    std::uniform_real_distribution<double> R(0, 1);
    std::normal_distribution<double> G(0, 1);
    std::vector<Molecule> p, q;
    for (int i = 0; i < int(r2*L/W); ++i) p.push_back({R(gen)*L, {up + std::sqrt(th2)*G(gen), std::sqrt(th2)*G(gen), std::sqrt(th2)*G(gen)}});
    const double J = 0.5*u1*std::erfc(-u1/std::sqrt(2.0)) + std::exp(-0.5*u1*u1)/std::sqrt(2*M_PI);        // molecules that enter
    auto flux = [&](double v) { return v*std::exp(-0.5*(v - u1)*(v - u1)); };
    const double top = flux(0.5*(u1 + std::sqrt(u1*u1 + 4)));
    double due = 0;
    long in = 0, out = 0;
    std::vector<double> most(cells, 12*std::sqrt(th2)), rest(cells, 0.0), S(4*cells, 0.0);
    std::vector<int> start(cells + 1), id;
    auto cell = [&](const Molecule& k) { return std::min(cells - 1, int(k.x/h)); };
    const int warm = int(100/dt/std::max(up, 0.3));
    for (int s = 0; s < warm + steps; ++s)
    {
        q.clear();
        for (Molecule& k : p)
        {
            k.x += dt*k.v[0];
            const double piston = L + up*dt;
            if (k.x > piston) { k.x = 2*piston - k.x; k.v[0] = 2*up - k.v[0]; }
            if (k.x < 0) out += s >= warm;
            else if (k.x < L) q.push_back(k);
        }
        for (due += J*dt/W; due >= 1; due -= 1)
        {
            double v;
            do v = R(gen)*(u1 + 7); while (flux(v) < R(gen)*top);
            q.push_back({R(gen)*dt*v, {v, G(gen), G(gen)}});
            in += s >= warm;
        }
        p.swap(q);
        std::fill(start.begin(), start.end(), 0);
        for (const Molecule& k : p) ++start[cell(k) + 1];
        for (int i = 0; i < cells; ++i) start[i + 1] += start[i];
        std::vector<int> at(start.begin(), start.end() - 1);
        id.resize(p.size());
        for (size_t i = 0; i < p.size(); ++i) id[at[cell(p[i])]++] = int(i);
        for (int i = 0; i < cells; ++i)
        {
            const int n = start[i + 1] - start[i];
            if (n < 2) continue;
            const double pairs = 0.5*n*(n - 1)*W/h*most[i]*dt + rest[i];
            rest[i] = pairs - int(pairs);
            double largest = most[i];
            for (int k = int(pairs); k > 0; --k)
            {
                const int a = int(R(gen)*n);
                int b = int(R(gen)*(n - 1));
                if (b >= a) ++b;
                Molecule &A = p[id[start[i] + a]], &B = p[id[start[i] + b]];
                double g2 = 0;
                for (int d = 0; d < 3; ++d) g2 += (A.v[d] - B.v[d])*(A.v[d] - B.v[d]);
                const double sg = std::pow(g2, 1 - omega);              // cross section times relative velocity
                largest = std::max(largest, sg);
                if (sg < R(gen)*most[i]) continue;
                const double g = std::sqrt(g2), c = 2*R(gen) - 1, e = std::sqrt(1 - c*c), f = 2*M_PI*R(gen), n3[3] = {c, e*std::cos(f), e*std::sin(f)};
                for (int d = 0; d < 3; ++d) { const double m = 0.5*(A.v[d] + B.v[d]); A.v[d] = m + 0.5*g*n3[d]; B.v[d] = m - 0.5*g*n3[d]; }
            }
            most[i] = largest;
        }
        if (s < warm) continue;
        for (const Molecule& k : p)
        {
            double* o = &S[4*cell(k)];
            o[0] += 1; o[1] += k.v[0]; o[2] += k.v[0]*k.v[0]; o[3] += k.v[1]*k.v[1] + k.v[2]*k.v[2];
        }
    }
    std::printf("Mach %.3f, omega %.2f: %.2f %% leave again", M, omega, 100.0*out/in);
    for (int part = 2; part < 4; ++part)
    {
        const int i0 = part*cells/4, i1 = std::min((part + 1)*cells/4, cells - 3);
        double z[4] = {0, 0, 0, 0};
        for (int i = i0; i < i1; ++i) for (int k = 0; k < 4; ++k) z[k] += S[4*i + k];
        const double r = z[0]*W/steps/(h*(i1 - i0)), u = z[1]/z[0], th = ((z[2] + z[3])/z[0] - u*u)/3;
        std::printf("  |  m %.4f density %.4f theta %.4f pressure %.4f", u/std::sqrt(th), r, th, r*th);
    }
    std::printf("\n");
    return 0;
}
