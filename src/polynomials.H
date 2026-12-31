/*---------------------------------------------------------------------------*\
  Polynomials through the mean values of neighbouring cells, as in J. Kim, S. Kim and E. Jun, Phys. Fluids 36 (2024) 127171.

  In every direction of a mesh of blocks a polynomial of degree n has in n + 1 cells their mean values: for even n the cell and as many on either side of it, for odd n
  those around the half of the cell in which the point lies. Next to walls, openings and mirrors the cells further inside take part. In two and three directions it is the
  product of these polynomials. The coordinate of a direction goes from -1/2 to 1/2 through the cell, between two opposite sides of it; the widths of the cells count, so
  that the mean values are exact in cells of any width between parallel planes. Where the line of cells has fewer than n + 1 of them the degree is less, and at a corner
  that points into the gas the nearest cell stands for one that is missing.
\*---------------------------------------------------------------------------*/
#ifndef KIN_POLYNOMIALS_H
#define KIN_POLYNOMIALS_H

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <vector>

namespace kin
{

// G: kin::Geometry
template<class G> class PolynomialsOf
{
    typedef typename G::Side Side;
    enum { CELLS = 5, TERMS = 5 };                      // of a line, at most
    struct Axis { double n[2][3], d[2]; int cells, table; };        // the lower and the upper side; cells of the line that take part; their coefficients

    const G& g;
    int degree;
    std::vector<Axis> axis;                             // of every cell g.dim
    std::vector<int> start, cell;                       // cells that take part, the first direction fastest
    std::vector<double> coefficient;                    // of tables of 2 (lower and upper half of the cell) x CELLS x TERMS

    static double dot(const double* a, const double* b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }

    // the side of a cell that looks most along n
    const Side* facing(int c, const double* n) const
    {
        const Side* best = &g.side[g.start[c]];
        for (int k = g.start[c]; k < g.start[c + 1]; ++k) if (dot(g.side[k].n, n) > dot(best->n, n)) best = &g.side[k];
        return best;
    }
    // the cell behind the side that looks along n, which turns with the mesh; -1 where there is none
    int step(int c, double* n) const
    {
        const Side* s = facing(c, n);
        if (s->kind != 0) return -1;
        for (int d = 0; d < 3; ++d) n[d] = s->n[d];
        const Side* t = facing(s->to, n);
        for (int d = 0; d < 3; ++d) n[d] = t->n[d];
        return s->to;
    }
    double width(int c, const double* n) const
    {
        const double back[3] = {-n[0], -n[1], -n[2]};
        const Side *a = facing(c, n), *b = facing(c, back);
        double m[3] = {0, 0, 0}, last = 0;
        for (int k = g.sStart[c]; k < g.sStart[c + 1]; ++k) { for (int j = 0; j <= g.dim; ++j) for (int d = 0; d < g.dim; ++d) m[d] += (g.sShare[k] - last)*g.simplex[k][j][d]/(g.dim + 1); last = g.sShare[k]; }
        return a->d - dot(a->n, m) + b->d - dot(b->n, m);
    }

    // coefficients of the cells lo ... hi: a polynomial whose means between their edges are 1 in one of them and 0 in the others
    static void solve(const std::vector<double>& e, int lo, int hi, double* out)
    {
        const int n = hi - lo + 1;
        double A[CELLS][2*CELLS] = {{0}};
        for (int j = 0; j < n; ++j)
        {
            const double a = e[lo + j], b = e[lo + j + 1];
            double pa = a, pb = b;
            for (int k = 0; k < n; ++k, pa *= a, pb *= b) A[j][k] = (pb - pa)/((k + 1)*(b - a));
            A[j][n + j] = 1;
        }
        for (int k = 0; k < n; ++k)
        {
            int p = k;
            for (int j = k + 1; j < n; ++j) if (std::fabs(A[j][k]) > std::fabs(A[p][k])) p = j;
            for (int i = 0; i < 2*n; ++i) std::swap(A[k][i], A[p][i]);
            const double f = 1/A[k][k];
            for (int i = 0; i < 2*n; ++i) A[k][i] *= f;
            for (int j = 0; j < n; ++j) if (j != k) { const double q = A[j][k]; for (int i = 0; i < 2*n; ++i) A[j][i] -= q*A[k][i]; }
        }
        for (int j = 0; j < n; ++j) for (int k = 0; k < n; ++k) out[(lo + j)*TERMS + k] = A[k][n + j];
    }

public:
    PolynomialsOf(const G& geo, int n) : g(geo), degree(n), start(1, 0)
    {
        if (n < 1 || n > 4) throw std::runtime_error("polynomials of degree 1 to 4");
        std::map<std::vector<long long>, int> known;
        for (int c = 0; c < g.N; ++c)
        {
            // opposite sides belong to each other
            std::vector<const Side*> lower, upper;
            bool block = g.start[c + 1] - g.start[c] == 2*g.dim && (g.exact.empty() || g.exact[c] < 0);
            for (int k = g.start[c]; block && k < g.start[c + 1]; ++k)
            {
                const Side* s = &g.side[k];
                const double back[3] = {-s->n[0], -s->n[1], -s->n[2]};
                const Side* t = facing(c, back);
                const double again[3] = {-t->n[0], -t->n[1], -t->n[2]};
                block = s->kind != 3 && dot(t->n, back) > 0.5 && facing(c, again) == s;
                if (s < t) { lower.push_back(s); upper.push_back(t); }
            }
            if (!block) throw std::runtime_error("polynomials need a mesh of blocks: cells with two opposite plane sides in every direction and one neighbour behind each");
            std::vector<int> from(g.dim), cells(g.dim);
            for (int k = 0; k < g.dim; ++k)
            {
                Axis a;
                for (int d = 0; d < 3; ++d) { a.n[0][d] = lower[k]->n[d]; a.n[1][d] = upper[k]->n[d]; }
                a.d[0] = lower[k]->d; a.d[1] = upper[k]->d;
                const double w0 = width(c, a.n[1]);
                std::vector<double> w[2];               // widths of the cells on either side
                for (int s = 0; s < 2; ++s)
                {
                    double m[3] = {a.n[s][0], a.n[s][1], a.n[s][2]};
                    for (int i = 0, q = c; i < n; ++i) { q = step(q, m); if (q < 0 || q == c) break; w[s].push_back(width(q, m)/w0); }
                }
                const int nl = int(w[0].size()), nr = int(w[1].size()), deg = std::min(n, nl + nr);
                int lo[2], hi[2];
                for (int s = 0; s < 2; ++s)
                {
                    lo[s] = -(deg + 1 - s)/2; hi[s] = lo[s] + deg;
                    const int in = std::max(0, -nl - lo[s]) - std::max(0, hi[s] - nr);
                    lo[s] += in; hi[s] += in;
                }
                from[k] = std::min(lo[0], lo[1]); cells[k] = a.cells = std::max(hi[0], hi[1]) - from[k] + 1;
                std::vector<double> e(1, -0.5);         // edges from the first of these cells on, in widths of the cell c
                for (int i = 0; i < -from[k]; ++i) e.insert(e.begin(), e.front() - w[0][i]);
                e.push_back(0.5);
                for (int i = 0; i < from[k] + a.cells - 1; ++i) e.push_back(e.back() + w[1][i]);
                std::vector<long long> key;
                for (int s = 0; s < 2; ++s) { key.push_back(lo[s]); key.push_back(hi[s]); }
                for (const double z : e) key.push_back(std::llround(1e9*z));
                const auto old = known.find(key);
                if (old != known.end()) a.table = old->second;
                else
                {
                    a.table = int(coefficient.size()); known[key] = a.table;
                    coefficient.resize(coefficient.size() + 2*CELLS*TERMS, 0.0);
                    for (int s = 0; s < 2; ++s) solve(e, lo[s] - from[k], hi[s] - from[k], &coefficient[a.table + s*CELLS*TERMS]);
                }
                axis.push_back(a);
            }
            // the cells of all directions: from c on along the first one, from there along the next
            std::vector<int> list(1, c);
            for (int k = 0; k < g.dim; ++k)
            {
                std::vector<int> more(list.size()*cells[k]);
                for (size_t j = 0; j < list.size(); ++j) for (int s = 0; s < 2; ++s)
                {
                    const Side* t = s ? upper[k] : lower[k];
                    double m[3] = {t->n[0], t->n[1], t->n[2]};
                    for (int i = 0, q = list[j]; i <= (s ? from[k] + cells[k] - 1 : -from[k]); ++i)
                    {
                        const int at = s ? i - from[k] : -from[k] - i;
                        if (at >= 0 && at < cells[k]) more[j + at*list.size()] = q;
                        const int next = step(q, m);
                        if (next >= 0) q = next;
                    }
                }
                list.swap(more);
            }
            cell.insert(cell.end(), list.begin(), list.end());
            start.push_back(int(cell.size()));
        }
    }

    // add(j, w): at the point x of the cell c the value of the cell j has the weight w
    template<class F> void operator()(int c, const double x[3], F add) const
    {
        double w[3][CELLS];
        const Axis* a = &axis[size_t(c)*g.dim];
        for (int k = 0; k < g.dim; ++k)
        {
            const double lo = a[k].d[0] - dot(a[k].n[0], x), hi = a[k].d[1] - dot(a[k].n[1], x), y = std::max(-0.5, std::min(0.5, lo/(lo + hi) - 0.5));
            const double* q = &coefficient[a[k].table + (y > 0 ? CELLS*TERMS : 0)];
            for (int i = 0; i < a[k].cells; ++i, q += TERMS)
            {
                double s = q[degree];
                for (int j = degree - 1; j >= 0; --j) s = s*y + q[j];
                w[k][i] = s;
            }
        }
        const int* j = &cell[start[c]];
        const int n2 = g.dim > 2 ? a[2].cells : 1;
        for (int m = 0; m < n2; ++m) for (int l = 0; l < a[1].cells; ++l)
        {
            const double f = w[1][l]*(g.dim > 2 ? w[2][m] : 1);
            for (int i = 0; i < a[0].cells; ++i, ++j) if (w[0][i]*f != 0) add(*j, w[0][i]*f);
        }
    }
};

} // namespace kin

#endif
