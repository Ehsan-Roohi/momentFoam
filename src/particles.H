/*---------------------------------------------------------------------------*\
  momentFoamKinetic: a gas of particles on a mesh of convex cells, free of OpenFOAM.

  In every time step all particles fly for dt from face to face, are sorted by cell and collide (collide.H). A particle in the
  cell c has the mass w[c], which follows the volume of the cell in steps of two, so that small cells have about as many
  particles as large ones; where it enters a cell with another w it is doubled, or dropped by chance and without bias. The copy
  goes on some steps later: two particles with the same velocity side by side make the gas around them hotter or colder than it
  is, and a gas at rest gives heat to the walls. In a closed domain all w follow the number of particles, so that the mass stays
  what it was.

  Moments of the cells are the mean of those before and after the collisions, which leaves out the first-order error of taking
  flight and collisions in turn. Loads count what the particles bring to the faces and take away.
\*---------------------------------------------------------------------------*/
#ifndef KIN_PARTICLES_H
#define KIN_PARTICLES_H

#include <array>
#include <functional>
#include <memory>
#include <omp.h>

#include "mesh.H"
#include "collide.H"
#include "polynomials.H"

namespace kin
{

using r13::Vec;

struct Geometry
{
    int dim = 3, N = 0, NB = 0;                         // planar flow: the third coordinate is not followed
    std::vector<double> V, h;                           // volume (planar: area) and smallest width of a cell
    struct Side
    {
        double n[3], d;                                 // outward normal, the plane is n.x = d
        double shift[3];                                // to the other side of a cyclic pair
        int kind, to;                                   // 0: on into the cell "to", 1: mirror, 2: boundary face "to", 3: several faces in one plane, from "to" on in split
    };
    std::vector<int> start;                             // sides of a cell
    std::vector<Side> side;
    // pieces of the surface of a cell with their edges; edge: d - n.x is the distance from it, positive within the piece
    struct Edge { double n[3], d; };
    struct Part { Side s; int e0, e1; bool last; };
    std::vector<Part> split;
    std::vector<Edge> edge;
    // cells that their planes do not bound: with warped faces (these in triangles) or not convex: from exact[c] on in split all of their surface; else -1. Between their
    // sides lies the core of the cell
    std::vector<int> exact;
    std::vector<double> size;                           // distance of the farthest corner from the first one

    // where a particle leaves such a cell within the time first
    const Side* leave(int c, const double x[3], const double v[3], double& first) const
    {
        const Side* hit = nullptr;
        const double close = 1e-9*size[c];
        for (int k = exact[c]; ; ++k)
        {
            const Side& s = split[k].s;
            const double vn = s.n[0]*v[0] + s.n[1]*v[1] + s.n[2]*v[2], y = s.d - s.n[0]*x[0] - s.n[1]*x[1] - s.n[2]*x[2];
            if (vn > 0 && y > -close && y < first*vn)
            {
                const double t = y > 0 ? y/vn : 0, h[3] = {x[0] + t*v[0], x[1] + t*v[1], x[2] + t*v[2]};
                double low = 1e300;
                for (int e = split[k].e0; e < split[k].e1; ++e) low = std::min(low, edge[e].d - edge[e].n[0]*h[0] - edge[e].n[1]*h[1] - edge[e].n[2]*h[2]);
                if (low > -close) { first = t; hit = &s; }
            }
            if (split[k].last) return hit;
        }
    }
    // the face that is hit where several share a plane
    const Side& part(int k, const double x[3]) const
    {
        const Side* best = nullptr;
        double most = -1e300;
        for (; ; ++k)
        {
            double low = 1e300;
            for (int e = split[k].e0; e < split[k].e1; ++e) low = std::min(low, edge[e].d - edge[e].n[0]*x[0] - edge[e].n[1]*x[1] - edge[e].n[2]*x[2]);
            if (low > most) { most = low; best = &split[k].s; }
            if (split[k].last) return *best;
        }
    }
    std::vector<int> sStart;                            // a cell as triangles (planar) or tetrahedra, with the running sum of their share
    std::vector<std::array<Vec, 4>> simplex;
    std::vector<double> sShare;
    std::vector<int> bCell, bPatch;                     // boundary faces, numbered as in r13::Mesh
    std::vector<Vec> bn, bx;
    std::vector<double> bA;
    std::vector<int> fStart;                            // a face as segments (planar) or triangles
    std::vector<std::array<Vec, 3>> piece;
    std::vector<double> fShare;

    Vec pointInCell(int c, Rng& g) const
    {
        const int k = pick(sStart[c], sStart[c + 1], sShare, g.u());
        double a[4], t = 0;
        const int m = dim + 1;
        for (int i = 0; i < m; ++i) { a[i] = -std::log(g.u()); t += a[i]; }
        Vec x = {{0, 0, 0}};
        for (int i = 0; i < m; ++i) for (int j = 0; j < 3; ++j) x[j] += a[i]/t*simplex[k][i][j];
        return x;
    }
    Vec pointOnFace(int b, Rng& g) const
    {
        const int k = pick(fStart[b], fStart[b + 1], fShare, g.u());
        double a[3], t = 0;
        for (int i = 0; i < dim; ++i) { a[i] = -std::log(g.u()); t += a[i]; }
        Vec x = {{0, 0, 0}};
        for (int i = 0; i < dim; ++i) for (int j = 0; j < 3; ++j) x[j] += a[i]/t*piece[k][i][j];
        return x;
    }
private:
    static int pick(int a, int b, const std::vector<double>& s, double u) { while (a < b - 1 && s[a] < u) ++a; return a; }
};

typedef PolynomialsOf<Geometry> Polynomials;

struct GasState { double r = 1, th = 1; double u[3] = {0, 0, 0}; double s[6] = {0, 0, 0, 0, 0, 0}, q[3] = {0, 0, 0}; };

class Cloud
{
public:
    // sums over the particles of a cell: 1, v (3), v v (6), v v v (10), v^2 v v (6)
    enum { NM = 26 };
    // sums at a boundary face, in minus out: mass, momentum (3), energy; in plus out, over |v_n|: 1, v (3), v v (6), v^2 v (3)
    enum { NL = 18 };

    const Geometry& g;
    std::vector<r13::PatchData> patch;
    Collisions col;
    double force[3] = {0, 0, 0};
    double dt = 0;
    uint64_t seed = 1;
    int coefficientMean = 50;                           // steps in the running mean of stress, heat flux and higher moments in the models
    int stateMean = 200;                                // steps in the running mean of density, velocity and temperature
    bool fixedMass = false;
    std::vector<double> w;                              // mass of a particle in a cell
    std::vector<Particle> p;
    std::vector<size_t> start;
    std::vector<GasState> state;                        // running means of the cells
    Counters count;
    long step = 0, lost = 0;
    double tFly = 0, tSort = 0, tCollide = 0, work = 0; // seconds; particle steps

    std::vector<double> sum, load;                      // of the block that is being sampled
    long samples = 0, sampled = 0;                      // steps with moments, steps with loads

    Cloud(const Geometry& geo, const Collisions& c, double perCell) : g(geo), col(c), w(geo.N), start(geo.N + 1, 0), state(geo.N), gmax(geo.N, 0.0)
    {
        std::vector<double> v(g.V);                     // cells within a factor of sqrt(2) of the median have the same w
        std::nth_element(v.begin(), v.begin() + g.N/2, v.end());
        for (int i = 0; i < g.N; ++i) w[i] = std::ldexp(v[g.N/2]/perCell, int(std::lround(std::log2(g.V[i]/v[g.N/2]))));
        for (int d = 0; d < g.dim; ++d)
        {
            double a = 1e300, z = -1e300;
            for (const auto& q : g.simplex) for (const Vec& x : q) { a = std::min(a, x[d]); z = std::max(z, x[d]); }
            extent = std::max(extent, z - a);
        }
        if (col.needsMeans()) { keep.resize(g.N); for (Moments& m : keep) m = Moments{}; }
        if (col.order == 2)
        {
            local.resize(g.N); above.assign(g.N, {{0, 0, 0, 0}}); atWall.resize(g.NB); gasAtWall.assign(size_t(g.NB)*5, 0.0); wallStart.assign(g.N + 1, 0);
            for (int i = 0; i < g.N; ++i)
            {
                Vec m = {{0, 0, 0}};
                double last = 0;
                for (int k = g.sStart[i]; k < g.sStart[i + 1]; ++k) { for (int j = 0; j <= g.dim; ++j) for (int d = 0; d < g.dim; ++d) m[d] += (g.sShare[k] - last)*g.simplex[k][j][d]/(g.dim + 1); last = g.sShare[k]; }
                centre.push_back(m);
            }
        }
        clear();
    }

    /*  The gas that a particle meets in the step of second order.
        random      of the cell in which a point beside it lies, chosen at random within the size of its cell (Fei and others 2021), next to a wall also the gas at the wall; on
                    average velocity and temperature then change linearly from the middle of one cell to that of the next and to the wall
        constant    the mean of its own cell
        polynomial  at its place by polynomials through the means of the cells around, on meshes of blocks (Kim, Kim and Jun 2024, polynomials.H)
        gradient    at its place with the gradients of velocity and temperature that the particles of its own cell have: the step then keeps these gradients as well as the means.
                    For cells of any form; next to walls nothing is extrapolated  */
    void interpolate(const std::string& how, int degree)
    {
        static const char* names[] = {"random", "constant", "polynomial", "gradient"};
        const int k = int(std::find(names, names + 4, how) - names);
        if (k == 4) throw std::runtime_error("interpolation " + how + ": random, constant, polynomial or gradient");
        if (k > 0 && col.order != 2) throw std::runtime_error("interpolation " + how + " is for the step of second order: order 2");
        way = Way(k);
        polynomials.reset(way == Way::POLYNOMIAL ? new Polynomials(g, degree) : nullptr);
        slope.assign(way == Way::GRADIENT ? g.N : 0, Slope());
    }

    // mass of a particle after the mass of the gas in its cell, again in steps of two: about n particles in every cell of that state. For gas that is dense in one place and thin in another
    void byMass(const std::function<GasState(int)>& gas, double n)
    {
        std::vector<double> m(g.N);
        for (int c = 0; c < g.N; ++c) m[c] = g.V[c]*gas(c).r;
        std::vector<double> v(m);
        std::nth_element(v.begin(), v.begin() + g.N/2, v.end());
        for (int c = 0; c < g.N; ++c) w[c] = std::ldexp(v[g.N/2]/n, int(std::lround(std::log2(std::max(m[c]/v[g.N/2], 1e-6)))));
    }

    // particles for a given state of the gas; stress and heat flux enter through an anisotropic Gaussian and a term of third order
    void fill(const std::function<GasState(int)>& gas)
    {
        const size_t nk = nChunks(g.N, 1024);
        fresh(nk);
        #pragma omp parallel for schedule(dynamic)
        for (size_t k = 0; k < nk; ++k)
            for (int c = int(k*1024); c < std::min(g.N, int((k + 1)*1024)); ++c)
            {
                Rng r(seed, 0x5000000000ull, c);
                GasState a = gas(c);
                a.th = std::max(a.th, 1e-9);
                state[c] = a;
                if (!(a.r > 0)) continue;               // a cell without a particle in the run it begins from
                const long n = long(std::floor(a.r*g.V[c]/w[c] + r.u()));
                const double A[6] = {a.th + a.s[0]/a.r, a.s[1]/a.r, a.s[2]/a.r, a.th + a.s[3]/a.r, a.s[4]/a.r, a.th + a.s[5]/a.r};
                double l[6];
                if (!cholesky(A, l)) { for (double& z : l) z = 0; l[0] = l[2] = l[5] = std::sqrt(a.th); }
                for (long i = 0; i < n; ++i)
                {
                    Particle b;
                    const Vec x = g.pointInCell(c, r);
                    const double y0 = r.n(), y1 = r.n(), y2 = r.n();
                    b.v[0] = l[0]*y0; b.v[1] = l[1]*y0 + l[2]*y1; b.v[2] = l[3]*y0 + l[4]*y1 + l[5]*y2;
                    // odd part: a velocity and its opposite in the proportion of Grad's distribution
                    const double c2 = (b.v[0]*b.v[0] + b.v[1]*b.v[1] + b.v[2]*b.v[2])/a.th, qc = (a.q[0]*b.v[0] + a.q[1]*b.v[1] + a.q[2]*b.v[2])/(5*a.r*a.th*a.th)*(c2 - 5);
                    if (r.u() > 0.5*(1 + std::max(-1.0, std::min(1.0, qc)))) for (double& z : b.v) z = -z;
                    for (int d = 0; d < 3; ++d) { b.x[d] = x[d]; b.v[d] += a.u[d]; }
                    b.cell = c;
                    out[k].push_back(b);
                }
            }
        gather(nk);
        mass0 = mass();
        closed = true;
        for (const r13::PatchData& d : patch) if (d.type != r13::WALL) closed = false;
    }

    double mass() const { double m = 0; for (int c = 0; c < g.N; ++c) m += double(start[c + 1] - start[c])*w[c]; return m; }
    double energy() const
    {
        double e = 0;
        #pragma omp parallel for reduction(+ : e)
        for (long i = 0; i < long(p.size()); ++i) e += 0.5*w[p[i].cell]*(p[i].v[0]*p[i].v[0] + p[i].v[1]*p[i].v[1] + p[i].v[2]*p[i].v[2]);
        return e;
    }

    /*  The longest step that the state of the gas allows: a share of the relaxation time mu/p, and of the time a molecule takes through a cell or
        through a third of a mean free path, whichever is longer (a cell much smaller than that need not be seen by every particle); no more than
        3 % of the way through the domain, for gas that hardly collides  */
    double longestStep(double ofRelaxation, double ofCell) const
    {
        double t = 1e300;
        #pragma omp parallel for reduction(min : t)
        for (int c = 0; c < g.N; ++c)
        {
            const GasState& a = state[c];
            if (!(a.r > 1e-6)) continue;
            const double tau = col.gas.mu(a.th)/(a.r*a.th), sp = std::sqrt(a.th), v = std::sqrt(a.u[0]*a.u[0] + a.u[1]*a.u[1] + a.u[2]*a.u[2]) + 1.6*sp;
            t = std::min(t, std::min(ofRelaxation*tau, std::min(ofCell*std::max(g.h[c], 0.42*tau*sp), 0.03*extent)/v));      // lambda = 1.25 tau sqrt(theta)
        }
        return t;
    }

    void clear() { sum.assign(size_t(g.N)*NM, 0.0); load.assign(size_t(g.NB)*NL, 0.0); samples = sampled = 0; }

    // one time step; moments: sample the cells too
    void advance(bool loads, bool moments)
    {
        const double t0 = omp_get_wtime();
        fly(loads);
        const double t1 = omp_get_wtime();
        tFly += t1 - t0 - tGather;
        tSort += tGather;
        collide(moments);
        tCollide += omp_get_wtime() - t1;
        work += double(p.size());
        sampled += loads; samples += moments;
        ++step;
    }

private:
    std::vector<Particle> b;
    std::vector<std::vector<Particle>> out;             // particles after their flight, by chunks of the list before it; kept, since new memory costs more than the flight
    std::vector<std::vector<unsigned>> place;           // of the threads
    std::vector<std::vector<double>> perThread;
    std::vector<double> gmax;
    std::vector<Moments> keep;
    std::vector<Collisions::Local> local, atWall;       // of the step of second order: of the cells, of the gas at the boundary faces
    std::vector<double> gasAtWall;                      // running means there: 1, v (3), v^2, over |v_n|
    std::vector<Vec> centre;                            // of the mass in the cells, over time
    std::vector<std::array<double, 4>> above;           // what velocity and temperature there have above the mean of the cell
    std::vector<int> wallStart, walls;                  // boundary faces of a cell that are walls
    enum class Way { RANDOM, CONSTANT, POLYNOMIAL, GRADIENT };
    Way way = Way::RANDOM;                              // interpolate()
    std::unique_ptr<Polynomials> polynomials;
    // of a cell: sums over time of d d, (v - u) d and (c^2/3 - theta) d, d from the centre of the mass, and the gradients of velocity and temperature that follow
    struct Slope { double m[6] = {0}, v[3][3] = {{0}}, t[3] = {0}, G[3][3] = {{0}}, h[3] = {0}; };
    std::vector<Slope> slope;
    double extent = 0, mass0 = 0, tGather = 0, bias = 1, norm = 1, passed = 0; // passed: mass that enters cells with another w in a step
    bool closed = false;
    static constexpr int CHUNK = 8192;
    static size_t nChunks(size_t n, size_t k) { return (n + k - 1)/k; }

    void fresh(size_t nk) { if (out.size() < nk) out.resize(nk); for (auto& o : out) o.clear(); }

    // the nk chunks of particles sorted by cell; the order within a cell does not depend on the number of threads
    void gather(size_t nk)
    {
        const double t0 = omp_get_wtime();
        const int nt = omp_get_max_threads();
        std::vector<std::vector<unsigned>>& n = place;
        if (int(n.size()) < nt) n.resize(nt);
        std::vector<size_t> cut(nt + 1, nk);
        size_t total = 0;
        for (size_t k = 0; k < nk; ++k) total += out[k].size();
        for (size_t k = 0, s = 0, t = 0; k < nk && t < size_t(nt); ++k) { while (t < size_t(nt) && s >= total*t/nt) cut[t++] = k; s += out[k].size(); }
        cut[0] = 0; cut[nt] = nk;
        b.resize(total);
        #pragma omp parallel num_threads(nt)
        {
            const int t = omp_get_thread_num();
            n[t].assign(g.N, 0u);
            for (size_t k = cut[t]; k < cut[t + 1]; ++k) for (const Particle& a : out[k]) ++n[t][a.cell];
            #pragma omp barrier
            #pragma omp single
            {
                size_t s = 0;
                for (int c = 0; c < g.N; ++c) { start[c] = s; for (int i = 0; i < nt; ++i) { const unsigned m = n[i][c]; n[i][c] = unsigned(s - start[c]); s += m; } }
                start[g.N] = s;
            }
            for (size_t k = cut[t]; k < cut[t + 1]; ++k) for (const Particle& a : out[k]) b[start[a.cell] + n[t][a.cell]++] = a;
        }
        p.swap(b);
        tGather = omp_get_wtime() - t0;
    }

    struct Pending { Particle a; double t; };           // on its way, with the rest of its time
    enum { LATER = 50 };                                // steps that a copy waits at most
    std::vector<std::vector<Pending>> waiting, copies;  // by the step in which they go on; of the chunks
    struct Local { std::vector<Pending>* copies = nullptr; std::vector<int> slow; double* L = nullptr; long gone = 0; double passed = 0; };       // of a thread

    // the side through which a way from x with the velocity v leaves the cell c within the time first, which becomes the time until then; null: none
    inline __attribute__((always_inline)) const Geometry::Side* next(int c, const double x[3], const double v[3], double& first) const
    {
        if (!g.exact.empty() && g.exact[c] >= 0) return g.leave(c, x, v, first);
        const Geometry::Side* hit = nullptr;
        for (int k = g.start[c], k1 = g.start[c + 1]; k < k1; ++k)
        {
            const Geometry::Side& s = g.side[k];                                   // planar: the third part of the normal is zero
            const double vn = s.n[0]*v[0] + s.n[1]*v[1] + s.n[2]*v[2], y = s.d - s.n[0]*x[0] - s.n[1]*x[1] - s.n[2]*x[2];
            if (bool(vn > 0) & bool(y < first*vn)) { first = y > 0 ? y/vn : 0; hit = &s; }
        }
        return hit;
    }

    // the gas that a particle at x in the cell c meets in the step of second order. The mean values of a cell belong to the centre of its mass. From there to a wall the chance to meet the gas at the
    // wall grows from 0 to 1. Else it is the gas of the cell at the point which is as far from x as a random point of the cell is from the centre of its mass; mirrors turn the way round,
    // walls and openings end it
    Collisions::Met beside(int c, const double x[3], Rng& r) const
    {
        Collisions::Met m;
        const Vec& o = centre[c];
        for (int k = wallStart[c]; k < wallStart[c + 1]; ++k)
        {
            const int b = walls[k];
            const Vec &n = g.bn[b], &y = g.bx[b];
            const double a = n[0]*(y[0] - x[0]) + n[1]*(y[1] - x[1]) + n[2]*(y[2] - x[2]), h = n[0]*(y[0] - o[0]) + n[1]*(y[1] - o[1]) + n[2]*(y[2] - o[2]);
            if (a < h*r.u()) { m.q = &atWall[b]; return m; }
        }
        const Vec z = g.pointInCell(c, r);
        double y[3] = {x[0], x[1], x[2]}, d[3] = {0, 0, 0}, t = 1;
        for (int k = 0; k < g.dim; ++k) d[k] = z[k] - o[k];
        for (int guard = 0; guard < 1000; ++guard)
        {
            double first = t;
            const Geometry::Side* hit = next(c, y, d, first);
            m.q = &local[c];
            if (!hit) break;
            for (int k = 0; k < g.dim; ++k) y[k] += first*d[k];
            t -= first;
            if (hit->kind == 3) hit = &g.part(hit->to, y);
            if (hit->kind == 2 || (hit->kind == 1 && m.n == 4)) break;
            if (hit->kind == 1)
            {
                m.mirror[m.n++] = hit->n;
                const double vn = hit->n[0]*d[0] + hit->n[1]*d[1] + hit->n[2]*d[2];
                for (int k = 0; k < 3; ++k) d[k] -= 2*vn*hit->n[k];
                continue;
            }
            for (int k = 0; k < g.dim; ++k) y[k] += hit->shift[k];
            c = hit->to;
        }
        return m;
    }

    // flight of one particle for the time t; what is left of it goes to out
    void flight(Particle a, double t, std::vector<Particle>& out, Rng& r, Local& o) const
    {
        const int dim = g.dim;
        double* const L = o.L;
        for (int guard = 0; ; ++guard)
        {
            if (guard > 10000) { ++o.gone; return; }
            double first = t;
            const Geometry::Side* hit = next(a.cell, a.x, a.v, first);
            for (int d = 0; d < dim; ++d) a.x[d] += first*a.v[d];
            t -= first;
            if (!hit)
            {
                if (!g.exact.empty() && g.exact[a.cell] >= 0)                      // through a gap that rounding left at an edge
                {
                    const Vec& c = g.simplex[g.sStart[a.cell]][0];
                    if (std::fabs(a.x[0] - c[0]) + std::fabs(a.x[1] - c[1]) + std::fabs(a.x[2] - c[2]) > 4*g.size[a.cell]) { ++o.gone; return; }
                }
                out.push_back(a);
                return;
            }
            if (hit->kind == 3) hit = &g.part(hit->to, a.x);
            if (hit->kind == 0)
            {
                const double m = w[a.cell], q = m/w[hit->to];
                for (int d = 0; d < dim; ++d) a.x[d] += hit->shift[d];
                a.cell = hit->to;
                if (q == 1) continue;
                o.passed += m;
                long n = long(std::floor(q*bias + r.u()));
                if (n == 0) return;
                for (; n > 1; --n)
                {
                    o.copies->push_back(Pending{a, t});
                    if (step < LATER && r.u()*LATER >= step) flight(a, t, out, r, o);   // no copies of earlier steps come back yet: without this the first ones would leave a gap in the gas
                }
                continue;
            }
            double vn = hit->n[0]*a.v[0] + hit->n[1]*a.v[1] + hit->n[2]*a.v[2];
            if (hit->kind == 1) { for (int d = 0; d < 3; ++d) a.v[d] -= 2*vn*hit->n[d]; continue; }
            const int b = hit->to;
            const r13::PatchData& pd = patch[g.bPatch[b]];
            double U[3] = {0, 0, 0};
            if (pd.type == r13::WALL) wallVelocity(pd, a.x, U);
            if (L) tally(L + size_t(b)*NL, a.v, U, vn, w[a.cell], 1);
            if (pd.type != r13::WALL) return;                                      // an opening: gone
            if (pd.chi < 1 && r.u() >= pd.chi) for (int d = 0; d < 3; ++d) a.v[d] -= 2*vn*hit->n[d];         // the wall velocity lies in the wall
            else
            {
                const double q = std::sqrt(pd.wallT(Vec{{a.x[0], a.x[1], a.x[2]}}));
                double y[3] = {q*r.n(), q*r.n(), q*r.n()};
                const double yn = y[0]*hit->n[0] + y[1]*hit->n[1] + y[2]*hit->n[2] + q*std::sqrt(-2*std::log(r.u()));
                for (int d = 0; d < 3; ++d) a.v[d] = U[d] + y[d] - yn*hit->n[d];
            }
            vn = hit->n[0]*a.v[0] + hit->n[1]*a.v[1] + hit->n[2]*a.v[2];
            if (L) tally(L + size_t(b)*NL, a.v, U, vn, w[a.cell], -1);
        }
    }

    static void wallVelocity(const r13::PatchData& pd, const double x[3], double U[3])
    {
        const double r[3] = {x[0] - pd.origin[0], x[1] - pd.origin[1], x[2] - pd.origin[2]};
        for (int d = 0; d < 3; ++d) { const int e = (d + 1) % 3, f = (d + 2) % 3; U[d] = pd.U[d] + pd.omega[e]*r[f] - pd.omega[f]*r[e]; }
    }

    // energy in the frame of the wall: heat and nothing of the work
    static void tally(double* L, const double v[3], const double U[3], double vn, double m, int way)
    {
        const double y[3] = {v[0] - U[0], v[1] - U[1], v[2] - U[2]}, f = way*m, i = m/std::max(std::fabs(vn), 1e-4), v2 = v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
        L[0] += f;
        for (int d = 0; d < 3; ++d) L[1 + d] += f*v[d];
        L[4] += 0.5*f*(y[0]*y[0] + y[1]*y[1] + y[2]*y[2]);
        L[5] += i;
        for (int d = 0; d < 3; ++d) { L[6 + d] += i*v[d]; L[15 + d] += i*v2*v[d]; }
        for (int k = 0; k < 6; ++k) L[9 + k] += i*v[I2[k]]*v[J2[k]];
    }

    // the gas behind an opening
    bool behind(int b, double& rho, double& th, double u[3]) const
    {
        const r13::PatchData& pd = patch[g.bPatch[b]];
        const GasState& a = state[g.bCell[b]];
        const Vec& n = g.bn[b];
        switch (pd.type)
        {
            case r13::FREE_STREAM: case r13::KINETIC_INLET: rho = pd.p/pd.T; th = pd.T; for (int d = 0; d < 3; ++d) u[d] = pd.U[d]; return true;
            case r13::PRESSURE_INLET:                                              // pressure and temperature given, the velocity normal to the face is that of the cell
            {
                rho = pd.p/pd.T; th = pd.T;
                const double un = a.u[0]*n[0] + a.u[1]*n[1] + a.u[2]*n[2];
                for (int d = 0; d < 3; ++d) u[d] = un*n[d];
                return true;
            }
            case r13::PRESSURE_OUTLET:                                             // pressure given; density and velocity by the waves that leave
            {
                const double c = std::sqrt(5.0/3.0*a.th), pc = a.r*a.th, un = a.u[0]*n[0] + a.u[1]*n[1] + a.u[2]*n[2], dp = std::max(-0.5*pc, std::min(pd.p - pc, pc));
                if (un > c) { rho = a.r; th = a.th; for (int d = 0; d < 3; ++d) u[d] = a.u[d]; return true; }
                rho = std::max(a.r + dp/(c*c), 0.1*a.r); th = pd.p/rho;
                if (std::fabs(pd.p - pc) > std::fabs(dp)) th = (pc + dp)/rho;
                for (int d = 0; d < 3; ++d) u[d] = a.u[d] - dp/(a.r*c)*n[d];
                return true;
            }
            default: return false;                                                 // vacuum, wall
        }
    }

    // molecules that a Maxwellian sends through a unit of area; s: speed towards the domain over sqrt(2 theta)
    static double influx(double rho, double th, double s) { return rho*std::sqrt(0.5*th/3.14159265358979323846)*(std::exp(-s*s) + 1.77245385090551602730*s*(1 + std::erf(s))); }
    static double inward(double s, Rng& r)               // speed ~ y exp(-(y - s)^2), y > 0
    {
        const double lo = std::max(0.0, s - 4.5), hi = std::max(s, 0.0) + 4.5, m = 0.5*(s + std::sqrt(s*s + 2)), top = m*std::exp(-(m - s)*(m - s));
        for (;;) { const double y = lo + (hi - lo)*r.u(); if (top*r.u() < y*std::exp(-(y - s)*(y - s))) return y; }
    }

    void fly(bool loads)
    {
        const size_t np = nChunks(p.size(), CHUNK), nf = nChunks(g.NB, 256);
        if (waiting.empty()) waiting.resize(LATER + 1);
        std::vector<Pending>& now = waiting[step % (LATER + 1)];
        const size_t nw = nChunks(now.size(), CHUNK), all = np + nf + nw;
        if (copies.size() < all) copies.resize(all);
        const int nt = omp_get_max_threads();
        fresh(all);
        std::vector<std::vector<double>>& L = perThread;
        if (int(L.size()) < nt) L.resize(nt);
        const double kick[3] = {0.5*dt*force[0], 0.5*dt*force[1], 0.5*dt*force[2]};
        const bool pushed = force[0] != 0 || force[1] != 0 || force[2] != 0;
        long gone = 0;
        // a flow with fixed mass: the pressure outlet sends in more or less than the state there says
        double more = 1;
        if (fixedMass)
        {
            double J = 0;
            for (int b = 0; b < g.NB; ++b)
            {
                double rho, th, u[3];
                if (patch[g.bPatch[b]].type != r13::PRESSURE_OUTLET || !behind(b, rho, th, u)) continue;
                J += influx(rho, th, -(u[0]*g.bn[b][0] + u[1]*g.bn[b][1] + u[2]*g.bn[b][2])/std::sqrt(2*th))*g.bA[b];
            }
            if (J > 0) more = std::max(0.0, std::min(2.0, 1 + (mass0 - mass())/(J*dt*50)));
        }
        if (closed && passed > 0)                       // all w by one factor: the mass is what it was; the chances: so is the number of particles
        {
            const double f = mass0/mass();
            for (double& a : w) a *= f;
            norm *= f; passed *= f;
            bias = 1 + std::max(-0.1, std::min(0.1, mass0*(1 - 1/norm)/(50*passed/norm)));
        }
        double turned = 0;
        #pragma omp parallel num_threads(nt) reduction(+ : gone, turned)
        {
            Local own;
            if (loads || col.order == 2) { auto& a = L[omp_get_thread_num()]; a.assign(size_t(g.NB)*NL, 0.0); own.L = a.data(); }
            #pragma omp for schedule(dynamic)
            for (size_t k = 0; k < all; ++k)
            {
                std::vector<Pending> mine;
                mine.swap(copies[k]); own.copies = &mine;
                std::vector<Particle> o;                // the head of the list on the stack of the thread: in out[k] two threads would write to one line of the cache
                o.swap(out[k]);
                Rng r(seed, step, 0x100000000ull + k);
                auto send = [&](Particle a, double t)
                {
                    const size_t n0 = o.size();
                    if (pushed) for (int d = 0; d < 3; ++d) a.v[d] += kick[d];
                    flight(a, t, o, r, own);
                    if (pushed) for (size_t i = n0; i < o.size(); ++i) for (int d = 0; d < 3; ++d) o[i].v[d] += kick[d];
                };
                if (k < np)
                {
                    // most particles stay in their cell: one look at the end of the way, without a branch
                    const size_t i0 = k*CHUNK, i1 = std::min(p.size(), i0 + CHUNK);
                    std::vector<int>& slow = own.slow;
                    slow.resize(CHUNK); o.resize(i1 - i0);
                    int ns = 0, nq = 0;
                    const Particle* const q = p.data() + i0;
                    Particle* const to = o.data();
                    const int* const at = g.start.data();
                    const Geometry::Side* const side = g.side.data();
                    const double t = pushed ? -1 : dt, tz = g.dim == 3 ? dt : 0;
                    for (int i = 0; i < int(i1 - i0); ++i)
                    {
                        const double e0 = q[i].x[0] + dt*q[i].v[0], e1 = q[i].x[1] + dt*q[i].v[1], e2 = q[i].x[2] + tz*q[i].v[2];
                        double low = t;
                        for (int j = at[q[i].cell], m = at[q[i].cell + 1]; j < m; ++j) low = std::min(low, side[j].d - side[j].n[0]*e0 - side[j].n[1]*e1 - side[j].n[2]*e2);
                        const bool in = low >= 0;
                        to[nq] = q[i]; to[nq].x[0] = e0; to[nq].x[1] = e1; to[nq].x[2] = e2;
                        slow[ns] = i;
                        nq += in; ns += !in;
                    }
                    o.resize(nq);
                    for (int i = 0; i < ns; ++i) send(q[slow[i]], dt);
                    o.swap(out[k]); mine.swap(copies[k]);
                    continue;
                }
                if (k >= np + nf)                       // copies that have waited; they had the first half of the push
                {
                    for (size_t i = (k - np - nf)*CHUNK; i < std::min(now.size(), (k - np - nf + 1)*CHUNK); ++i) flight(now[i].a, now[i].t, o, r, own);
                    if (pushed) for (Particle& a : o) for (int d = 0; d < 3; ++d) a.v[d] += kick[d];
                    o.swap(out[k]); mine.swap(copies[k]);
                    continue;
                }
                for (int b = int((k - np)*256); b < std::min(g.NB, int((k - np + 1)*256)); ++b)
                {
                    double rho, th, u[3];
                    if (!behind(b, rho, th, u)) continue;
                    const Vec& n = g.bn[b];
                    const double sp = std::sqrt(2*th), un = u[0]*n[0] + u[1]*n[1] + u[2]*n[2], s = -un/sp;
                    const int c = g.bCell[b];
                    double m = influx(rho, th, s)*g.bA[b]*dt/w[c];
                    if (fixedMass && patch[g.bPatch[b]].type == r13::PRESSURE_OUTLET) m *= more;
                    const double zero[3] = {0, 0, 0};
                    for (long i = long(std::floor(m + r.u())); i > 0; --i)
                    {
                        Particle a;
                        const Vec x = g.pointOnFace(b, r);
                        const double q = std::sqrt(th), y[3] = {q*r.n(), q*r.n(), q*r.n()}, yn = y[0]*n[0] + y[1]*n[1] + y[2]*n[2], vn = -sp*inward(s, r);
                        for (int d = 0; d < 3; ++d) { a.x[d] = x[d]; a.v[d] = u[d] - un*n[d] + y[d] - yn*n[d] + vn*n[d]; }
                        a.cell = c;
                        if (own.L) tally(own.L + size_t(b)*NL, a.v, zero, vn, w[c], -1);
                        send(a, dt*r.u());
                    }
                }
                o.swap(out[k]); mine.swap(copies[k]);
            }
            gone += own.gone; turned += own.passed;
        }
        passed += (passed > 0 ? 0.05 : 1)*(turned - passed);
        now.clear();
        Rng r(seed, step, 0x300000000ull);
        for (size_t k = 0; k < all; ++k)
        {
            for (const Pending& a : copies[k]) waiting[(step + 1 + long(LATER*r.u())) % (LATER + 1)].push_back(a);
            copies[k].clear();
        }
        if (loads)
        {
            #pragma omp parallel for
            for (long i = 0; i < long(load.size()); ++i) for (int t = 0; t < nt; ++t) load[i] += L[t][i];
        }
        if (col.order == 2)
            for (int i = 0; i < g.NB; ++i)
            {
                if (patch[g.bPatch[i]].type != r13::WALL) continue;
                double y[5] = {0, 0, 0, 0, 0};
                for (int t = 0; t < nt; ++t) { const double* l = &L[t][size_t(i)*NL]; for (int k = 0; k < 4; ++k) y[k] += l[5 + k]; y[4] += l[9] + l[12] + l[14]; }
                for (int k = 0; k < 5; ++k) gasAtWall[size_t(i)*5 + k] += share(stateMean, stateMean/4)*(y[k] - gasAtWall[size_t(i)*5 + k]);
            }
        lost += gone;
        gather(all);
    }

    static void add(double* o, const Particle* a, size_t n, double f)
    {
        double t[NM] = {0};
        for (size_t i = 0; i < n; ++i)
        {
            const double x = a[i].v[0], y = a[i].v[1], z = a[i].v[2], v2 = x*x + y*y + z*z, m[6] = {x*x, x*y, x*z, y*y, y*z, z*z};
            t[1] += x; t[2] += y; t[3] += z;
            for (int k = 0; k < 6; ++k) { t[4 + k] += m[k]; t[20 + k] += v2*m[k]; }
            t[10] += m[0]*x; t[11] += m[0]*y; t[12] += m[0]*z; t[13] += m[1]*y; t[14] += m[1]*z; t[15] += m[2]*z; t[16] += m[3]*y; t[17] += m[3]*z; t[18] += m[4]*z; t[19] += m[5]*z;
        }
        t[0] = double(n);
        for (int k = 0; k < NM; ++k) o[k] += f*t[k];
    }

    // of this step in a mean over n steps, the first ones over fewer
    double share(int n, int more = 0) const { return 1.0/std::max(1l, std::min(long(n), step + 1 + more)); }

    // the gradients of velocity and temperature in the cell c, by least squares over its own particles
    void gradients(int c, double slow)
    {
        Slope& s = slope[c];
        const GasState& a = state[c];
        const Vec& o = centre[c];
        double m[6] = {0}, v[3][3] = {{0}}, t[3] = {0};
        for (size_t i = start[c]; i < start[c + 1]; ++i)
        {
            const double d[3] = {p[i].x[0] - o[0], p[i].x[1] - o[1], g.dim > 2 ? p[i].x[2] - o[2] : 0};
            double e = 0;
            for (int j = 0; j < 3; ++j)
            {
                const double w = p[i].v[j] - a.u[j], z = w - s.G[j][0]*d[0] - s.G[j][1]*d[1] - s.G[j][2]*d[2];
                e += z*z;
                for (int k = 0; k < 3; ++k) v[j][k] += w*d[k];
            }
            e = e/3 - a.th;
            for (int k = 0; k < 3; ++k) t[k] += e*d[k];
            for (int k = 0; k < 6; ++k) m[k] += d[I2[k]]*d[J2[k]];
        }
        for (int k = 0; k < 6; ++k) s.m[k] += slow*(m[k] - s.m[k]);
        for (int k = 0; k < 3; ++k) { s.t[k] += slow*(t[k] - s.t[k]); for (int j = 0; j < 3; ++j) s.v[j][k] += slow*(v[j][k] - s.v[j][k]); }
        const double e = 1e-9*(s.m[0] + s.m[3] + s.m[5]), A[6] = {s.m[0] + e, s.m[1], s.m[2], s.m[3] + e, s.m[4], g.dim > 2 ? s.m[5] + e : 1};
        double l[6];
        if (!cholesky(A, l)) return;
        auto solve = [&](const double* b, double* x)
        {
            const double y0 = b[0]/l[0], y1 = (b[1] - l[1]*y0)/l[2], y2 = (b[2] - l[3]*y0 - l[4]*y1)/l[5];
            x[2] = y2/l[5]; x[1] = (y1 - l[4]*x[2])/l[2]; x[0] = (y0 - l[1]*x[1] - l[3]*x[2])/l[0];
        };
        for (int j = 0; j < 3; ++j) solve(s.v[j], s.G[j]);
        solve(s.t, s.h);
    }

    // the gas that a particle at x in the cell c meets; o: room for it
    Collisions::Met meets(int c, const double x[3], Rng& r, Collisions::Local& o) const
    {
        if (way == Way::RANDOM) return beside(c, x, r);
        const Collisions::Local& a = local[c];
        Collisions::Met m;
        m.q = way == Way::CONSTANT ? &a : &o;
        if (way == Way::GRADIENT)
        {
            const Slope& s = slope[c];
            const Vec& y = centre[c];
            const double d[3] = {x[0] - y[0], x[1] - y[1], g.dim > 2 ? x[2] - y[2] : 0};
            o = a;
            for (int j = 0; j < 3; ++j) o.u[j] += s.G[j][0]*d[0] + s.G[j][1]*d[1] + s.G[j][2]*d[2];
            o.th += s.h[0]*d[0] + s.h[1]*d[1] + s.h[2]*d[2];
        }
        if (way == Way::POLYNOMIAL)                     // of velocity, temperature, friction and shape of the noise. The shape is a triangular matrix, whose square is a possible one whatever
        {                                               // the polynomials give; its trace is made 3 again, or the scatter of the stress from cell to cell would cool the gas
            enum { M = sizeof(Collisions::Local)/sizeof(double) };
            double y[M] = {0}, t = 0;
            (*polynomials)(c, x, [&](int j, double f) { const double* b = reinterpret_cast<const double*>(&local[j]); for (int k = 0; k < M; ++k) y[k] += f*b[k]; });
            std::copy(y, y + M, reinterpret_cast<double*>(&o));
            o.al = std::max(-1.0, std::min(1.0, o.al));
            for (double l : o.l) t += l*l;
            t = std::sqrt(3/t);
            for (double& l : o.l) l *= t;
        }
        o.th = std::max(0.2*a.th, std::min(5*a.th, o.th));
        return m;
    }

    // sums of the particles before their collisions, and the running means of density, momentum and energy
    void before(int c, bool moments, double slow)
    {
        const Particle* a = p.data() + start[c];
        const size_t m = start[c + 1] - start[c];
        const double r1 = w[c]/g.V[c];
        if (moments) add(&sum[size_t(c)*NM], a, m, 0.5*r1);
        GasState& s = state[c];
        double e = s.r*(3*s.th + s.u[0]*s.u[0] + s.u[1]*s.u[1] + s.u[2]*s.u[2]), u[3] = {s.r*s.u[0], s.r*s.u[1], s.r*s.u[2]}, t[4] = {0, 0, 0, 0};
        for (size_t i = 0; i < m; ++i) for (int d = 0; d < 3; ++d) { t[d] += a[i].v[d]; t[3] += a[i].v[d]*a[i].v[d]; }
        const double r = s.r + slow*(m*r1 - s.r);
        e += slow*(r1*t[3] - e);
        double k = 0;
        if (r > 1e-12)
        {
            for (int d = 0; d < 3; ++d) { u[d] += slow*(r1*t[d] - u[d]); s.u[d] = u[d]/r; k += s.u[d]*s.u[d]; }
            s.th = std::max((e/r - k)/3, 1e-6);
        }
        s.r = r;
    }

    void collide(bool moments)
    {
        Counters all;
        const double part = share(coefficientMean), slow = share(stateMean, stateMean/4);
        const bool second = col.order == 2;
        if (second && step == 0)
        {
            for (int i = 0; i < g.NB; ++i) if (patch[g.bPatch[i]].type == r13::WALL) ++wallStart[g.bCell[i] + 1];
            for (int c = 0; c < g.N; ++c) wallStart[c + 1] += wallStart[c];
            walls.resize(wallStart[g.N]);
            std::vector<int> n(wallStart.begin(), wallStart.end() - 1);
            for (int i = 0; i < g.NB; ++i) if (patch[g.bPatch[i]].type == r13::WALL) walls[n[g.bCell[i]]++] = i;
        }
        #pragma omp parallel
        {
            Counters n;
            if (second)
            {
                #pragma omp for schedule(dynamic, 256)
                for (int c = 0; c < g.N; ++c)
                {
                    before(c, moments, slow);
                    if (start[c + 1] > start[c])
                    {
                        double m[3] = {0, 0, 0};
                        for (size_t i = start[c]; i < start[c + 1]; ++i) for (int d = 0; d < g.dim; ++d) m[d] += p[i].x[d];
                        for (int d = 0; d < g.dim; ++d) centre[c][d] += slow*(m[d]/double(start[c + 1] - start[c]) - centre[c][d]);
                    }
                    if (way == Way::GRADIENT) gradients(c, slow);
                    for (int d = 0; d < 3; ++d) local[c].u[d] = state[c].u[d] + above[c][d];
                    local[c].th = state[c].th + above[c][3];
                    col.local(p.data() + start[c], int(start[c + 1] - start[c]), state[c].r*state[c].th, dt, keep[c], part, local[c], n, way == Way::GRADIENT ? slope[c].G : nullptr);
                }
                #pragma omp for
                for (int i = 0; i < g.NB; ++i)
                {
                    const int c = g.bCell[i];
                    const double* a = &gasAtWall[size_t(i)*5];
                    Collisions::Local& o = atWall[i];
                    o = local[c];
                    if (!(a[0] > 0)) continue;
                    // the gas right at the wall, and from it the straight profile outside of the Knudsen layer carried on to the wall: Kramers' problem and that of the
                    // temperature jump, for velocity 1.016 - 0.707 and for temperature (1.303 - 0.854)/Pr in units of sqrt(2 theta) tau
                    const Vec &m = centre[c], &nb = g.bn[i];
                    double u2 = 0, u[3], h = nb[0]*(g.bx[i][0] - m[0]) + nb[1]*(g.bx[i][1] - m[1]) + nb[2]*(g.bx[i][2] - m[2]);
                    for (int d = 0; d < 3; ++d) { u[d] = a[1 + d]/a[0]; u2 += u[d]*u[d]; }
                    const double th = std::max((a[4]/a[0] - u2)/3, 1e-6), way = std::sqrt(2*th)*col.gas.mu(th)/(std::max(state[c].r*state[c].th, 1e-12)*h), fu = std::min(0.5, 0.309*way), ft = std::min(0.5, 0.674*way);
                    for (int d = 0; d < 3; ++d) o.u[d] = u[d] + fu*(o.u[d] - u[d]);
                    o.th = th + ft*(o.th - th);
                    col.shape(keep[c], int(start[c + 1] - start[c]), state[c].r*state[c].th, dt, o, n);
                }
            }
            #pragma omp for schedule(dynamic, 256)
            for (int c = 0; c < g.N; ++c)
            {
                Particle* a = p.data() + start[c];
                const size_t m = start[c + 1] - start[c];
                const double r1 = w[c]/g.V[c];
                if (!second) before(c, moments, slow);
                Rng r(seed, step, 0x200000000ull + c);
                if (m > 1 && second)
                {
                    double met[4] = {0, 0, 0, 0};
                    Collisions::Local here;
                    col.second(a, int(m), state[c].u, state[c].th, r, [&](const double x[3]) { return meets(c, x, r, here); }, met, n);
                    // the mean of the gas beside the particles of a cell is made the mean of the cell
                    const double most[2] = {0.3*std::sqrt(state[c].th), 0.3*state[c].th};
                    for (int d = 0; way == Way::RANDOM && d < 4; ++d) above[c][d] = std::max(-most[d == 3], std::min(most[d == 3], above[c][d] + 0.02*((d < 3 ? state[c].u[d] : state[c].th) - met[d]/double(m))));
                }
                else if (m > 1) col(a, int(m), r1, dt, r, gmax[c], keep.empty() ? nullptr : &keep[c], part, n);
                if (moments) add(&sum[size_t(c)*NM], a, m, 0.5*r1);
            }
            #pragma omp critical
            all += n;
        }
        count += all;
    }
};

// ---- the 26 moments of a cell from its sums (per unit volume)
struct Moments26 { double r = 0, th = 0, p = 0, u[3] = {0, 0, 0}, s[6] = {0}, q[3] = {0}, m[10] = {0}, R[6] = {0}, D = 0; };

inline Moments26 moments26(const double* a)
{
    Moments26 o;
    o.r = a[0];
    if (!(a[0] > 0)) return o;
    const double i = 1/a[0];
    double u2 = 0;
    for (int d = 0; d < 3; ++d) { o.u[d] = a[1 + d]*i; u2 += o.u[d]*o.u[d]; }
    const double* u = o.u;
    double P[6], T[10], E = 0;
    for (int k = 0; k < 6; ++k) P[k] = a[4 + k]*i;       // about zero
    for (int k = 0; k < 10; ++k) T[k] = a[10 + k]*i;
    E = P[0] + P[3] + P[5];
    double W[3], Tu[6] = {0}, Pu[3] = {0};               // <v^2 v>, <v v v>.u, <v v>.u
    for (int d = 0; d < 3; ++d) { W[d] = 0; for (int k = 0; k < 3; ++k) { W[d] += T[S3[d][k][k]]; Pu[d] += P[S2[d][k]]*u[k]; } }
    for (int k = 0; k < 6; ++k) for (int l = 0; l < 3; ++l) Tu[k] += T[S3[I2[k]][J2[k]][l]]*u[l];
    double S[6], C3[10], Q[3], F[6];
    for (int k = 0; k < 6; ++k) S[k] = P[k] - u[I2[k]]*u[J2[k]];
    static const int I3[10] = {0, 0, 0, 0, 0, 0, 1, 1, 1, 2}, J3[10] = {0, 0, 0, 1, 1, 2, 1, 1, 2, 2}, K3[10] = {0, 1, 2, 1, 2, 2, 1, 2, 2, 2};
    for (int n = 0; n < 10; ++n)
    {
        const int x = I3[n], y = J3[n], z = K3[n];
        C3[n] = T[n] - P[S2[x][y]]*u[z] - P[S2[x][z]]*u[y] - P[S2[y][z]]*u[x] + 2*u[x]*u[y]*u[z];
    }
    for (int d = 0; d < 3; ++d) Q[d] = C3[S3[d][0][0]] + C3[S3[d][1][1]] + C3[S3[d][2][2]];
    // <C^2 C_i C_j> with C = v - u
    for (int k = 0; k < 6; ++k)
    {
        const int x = I2[k], y = J2[k];
        F[k] = a[20 + k]*i - W[x]*u[y] - W[y]*u[x] + E*u[x]*u[y] - 2*Tu[k] + 2*Pu[x]*u[y] + 2*Pu[y]*u[x] + u2*P[k] - 3*u2*u[x]*u[y];
    }
    const double th = (S[0] + S[3] + S[5])/3, C4 = F[0] + F[3] + F[5];
    o.th = th; o.p = o.r*th;
    for (int k = 0; k < 6; ++k) { const double t = I2[k] == J2[k] ? 1 : 0; o.s[k] = o.r*(S[k] - t*th); o.R[k] = o.r*(F[k] - t*C4/3) - 7*th*o.s[k]; }
    for (int d = 0; d < 3; ++d) o.q[d] = 0.5*o.r*Q[d];
    for (int n = 0; n < 10; ++n)
    {
        const int x = I3[n], y = J3[n], z = K3[n];
        o.m[n] = o.r*(C3[n] - ((x == y ? Q[z] : 0) + (x == z ? Q[y] : 0) + (y == z ? Q[x] : 0))/5);
    }
    o.D = o.r*(C4 - 15*th*th);
    return o;
}

} // namespace kin

#endif
