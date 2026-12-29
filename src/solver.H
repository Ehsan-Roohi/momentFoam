/*---------------------------------------------------------------------------*\
  Pseudo-transient Newton-Krylov solution of the coupled equations, for both sets of equations (M).

    (J + D/dtau) dx = -r,   D = d(densities of the balance laws)/dx (|u| + c)/h in the cells, 0 on the rows of the faces,
    dtau: a Courant number, raised by (|r_old|/|r_new|)^1.5 and at least by 1.2 after a full step; a step is accepted if |r|
    grows by less than half, else shortened, else dtau is divided by 4.

  The linear systems are solved by GMRES. The preconditioner comes from the Jacobian, which is found by finite differences
  over a colouring of the unknowns, eight columns at a time (pack.H), and kept as long as GMRES converges with it. The
  products are matrix-free, but for those with a new direct factorisation:

    lu    sparse direct factorisation of the whole Jacobian, by blocks of the unknowns of a cell or face with MKL PARDISO, else
          with Eigen's SparseLU; for wedges and flow in one dimension, for planar flow with a kineticInlet or vacuum
          and where ilu fails
    ilu   incomplete factorisation by blocks with one or two levels of fill, one part of the mesh per thread, of the
          Jacobian of a simpler operator that couples a cell to its neighbours only (Residual::lowOrder). Above 15000 cells
          with a coarse correction: the same Jacobian summed over groups of 50 cells, solved directly, takes out the errors
          that are smooth over many cells
    clu   direct factorisation of the same simpler Jacobian (tests)
\*---------------------------------------------------------------------------*/
#ifndef R13_SOLVER_H
#define R13_SOLVER_H

#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cstdio>
#include <functional>
#include <memory>
#include <random>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <Eigen/Sparse>
#ifdef MF_USE_PARDISO
#include <Eigen/PardisoSupport>
#include <xmmintrin.h>
#else
#include <Eigen/SparseLU>
#endif
#include "residual.H"

namespace r13
{

inline double wallTime() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// OpenFOAM ends a program at the first invalid operation, overflow or division by zero (FOAM_SIGFPE, on by default). The solver
// tries steps that may be too long and looks itself at what comes out of them: a temperature that is not positive somewhere
// (Residual), a residual or factors that are no numbers. It then gives the step up. On all threads the trap is off while it works.
class NoTrap
{
    std::vector<std::fenv_t> before;
    static int thread()
    {
#ifdef _OPENMP
        return omp_get_thread_num();
#else
        return 0;
#endif
    }
public:
    explicit NoTrap(int threads) : before(threads)
    {
#pragma omp parallel num_threads(threads)
        std::feholdexcept(&before[thread()]);
    }
    ~NoTrap()
    {
#pragma omp parallel num_threads(int(before.size()))
        std::fesetenv(&before[thread()]);
    }
    NoTrap(const NoTrap&) = delete;
    NoTrap& operator=(const NoTrap&) = delete;
};

struct Controls
{
    double tol = 1e-9, krylovTol = 1e-3;
    int maxIter = 400, krylov = 0, lineSearch = 8;      // krylov 0: 30 for lu, 100 for ilu
    double leastStep = 1e-5;                            // Courant number of the pseudo-time below which a solution is given up
    std::string linear = "auto";
    int threads = 1, fill = -1;                         // fill: levels of fill of the incomplete factorisation; -1: 2, above 15000 cells in three dimensions 1
    int coarseCells = -1;                               // cells in a group of the coarse correction; 0: none, -1: 50 above 15000 cells
    double phi = 0.5, phiRC = 1.0;                      // weights of the compact terms in the operator behind it
    bool compact = true;
    bool verbose = true;
};

// M: the equations (Model at the end of residual.H and residual26.H)
template<int DIM, class M = Model> class Solver
{
public:
    typedef typename M::template Vars<DIM> Var;
    typedef typename M::Problem Problem;
    template<class T> using Res = typename M::template Residual<DIM, T>;
    enum { NV = Var::NV, NB2 = NV*NV };
    // cells and boundary faces up to which the direct factorisation is taken: about 5 GB at the most. The memory goes with NV^2
#ifdef MF_USE_PARDISO
    enum { MOST = 80000 };
#else
    enum { MOST = 6000 };
#endif
    int directLimit() const { return m.thin ? std::min(int(MOST), 6000000/NB2) : MOST*81/NB2; }
    typedef float real;                                 // of the preconditioner
    const Mesh& m;
    Problem P;
    Controls ctl;
    int NE, nCol = 0;
    size_t n;
    int nJac = 0, nLin = 0, nRes = 0;
    double tJac = 0, tFac = 0, tRes = 0, tPre = 0;
    bool fitWalls = true;                               // solve() begins with the fit of the boundary values
    int unfitted = 0;                                   // boundary faces for which the last fit found no solution
    std::function<void(const std::string&)> log = [](const std::string& s) { std::printf("%s\n", s.c_str()); std::fflush(stdout); };

    Solver(const Mesh& mesh, const Problem& prob, const Controls& c) : m(mesh), P(prob), ctl(c), NE(mesh.N + mesh.NB), n(size_t(mesh.N + mesh.NB)*NV)
    {
        ctl.threads = std::max(1, std::min(ctl.threads, NE/500));       // a thread costs more than it brings on few cells
#ifdef _OPENMP
        omp_set_num_threads(ctl.threads);
#endif
        // planar flow through openings for single molecules: long domains at small Knudsen numbers, for which the incomplete factorisation is too weak
        bool open = false;
        for (const PatchData& p : P.patch) if (DIM == 2 && (p.type == KINETIC_INLET || p.type == VACUUM)) open = true;
        setup(ctl.linear == "lu" || ctl.linear == "clu" || (ctl.linear == "auto" && (m.thin || open) && NE < directLimit()));
        if (m.thin && !direct && ctl.linear == "auto")
            log("more than " + std::to_string(directLimit()) + " cells and faces: no direct factorisation. If this does not converge: \"preconditioner lu;\" and much memory");
    }

    // Preconditioner: a direct factorisation of the whole Jacobian where a slice of cells lies between two planes of symmetry (wedges,
    // flow in one dimension), else the incomplete one of the simpler operator
    void setup(bool d)
    {
        direct = d;
        low = ctl.compact && (!direct || ctl.linear == "clu");
        groupSize = ctl.coarseCells >= 0 ? ctl.coarseCells : m.N > 15000 ? 50 : 0;
        coarse = !direct && groupSize > 0 && m.N > 20*groupSize;
        fill = ctl.fill >= 0 ? ctl.fill : DIM == 3 && m.N > 15000 ? 1 : 2;
        krylov = ctl.krylov > 0 ? ctl.krylov : direct ? 30 : 100;
        haveFactor = false;
        fp.clear(); group.clear(); clu.reset();
#ifdef MF_USE_PARDISO
        lu4.reset(); lu8.reset(); twice = false;
#else
        lu.reset(); Sval.clear();
#endif
        buildPattern();
        colour();
        resD.reset(new Res<double>(m, P));
        char s[200];
        std::snprintf(s, sizeof s, "%d unknowns, %.1f blocks of %d x %d per row, %d colours, %s, %d threads", int(n), double(ci.size())/NE, int(NV), int(NV),
                      nCol, direct ? "direct factorisation" : "incomplete factorisation", ctl.threads);
        log(s);
    }

    // where the incomplete factorisation is too weak or has not led to a solution: planar flow by a direct one
    bool switchToDirect()
    {
        if (direct || ctl.linear != "auto" || DIM == 3 || NE >= directLimit()) return false;
        setup(true);
        return true;
    }

    const Res<double>& last() const { return *resD; }

    bool residual(const std::vector<double>& X, std::vector<double>& R)
    {
        const double t = wallTime();
        R.resize(n);
        resD->P = P;
        resD->threads = ctl.threads;
        const bool ok = (*resD)(X.data(), R.data());
        tRes += wallTime() - t;
        ++nRes;
        return ok;
    }

    bool solve(std::vector<double>& X, double tol, double dtau0)
    {
        const NoTrap quiet(ctl.threads);
        char s[256];
        std::vector<double> r, rt, Y(n), dx(n);
        if (!residual(X, r)) { log("start state: density or temperature not positive in a cell or at a face"); return false; }
        timeScales(X);
        if (fitWalls) projectFaces(X, r, tol);
        const double r0 = norm(r);
        double dtau = dtau0, facDtau = dtau0;
        if (peak(r) < 100.0*ctl.tol) dtau = 1e12;
        bool fresh = false;
        haveFactor = false;
        int polish = 0, weak = 0;
        std::vector<double> hist;
        for (int it = 0; it < ctl.maxIter; ++it)
        {
            timeScales(X);
            const double pk = peak(r);
            if (pk < tol && polish++ >= 1) { std::snprintf(s, sizeof s, "  %3d  max|r| %.2e  converged", it, pk); log(s); return true; }
            if (pk < 100.0*ctl.tol && dtau < 1e12) dtau = 1e12;
            if (dtau >= 1e11)
            {
                hist.push_back(pk);
                if (hist.size() > 5) hist.erase(hist.begin());
                if (hist.size() == 5 && pk < 100.0*tol && *std::max_element(hist.begin(), hist.end()) < 2.0*(*std::min_element(hist.begin(), hist.end())))
                {
                    std::snprintf(s, sizeof s, "  %3d  max|r| %.2e  round-off floor, accepted (tolerance %.1e)", it, pk, tol); log(s);
                    return true;
                }
            }
            else hist.clear();
            fresh = false;
            if (!haveFactor)
            {
                if (!jacobian(X) || !factorise(X, dtau)) { log("no Jacobian or no factorisation"); return false; }
                facDtau = dtau;
                fresh = true;
            }
            double rel = 1;
            int its = 0;
            const bool lin = gmres(X, r, dtau, dx, its, rel, fresh && direct && !low);
            nLin += its;
#ifdef MF_USE_PARDISO
            if (fresh && direct && !twice && (!lin || rel > ctl.krylovTol))
            {
                twice = true;
                haveFactor = false;
                log("   single precision is not enough for the factors: double precision from here on");
                continue;
            }
#endif
            const double limit = 10.0*ctl.krylovTol;
            // planar flow: where all iterations are used up with three new factorisations in a row, a direct one goes on from here
            if (fresh) weak = !lin || its >= krylov ? weak + 1 : 0;
            if (weak > 2)
            {
                weak = 0;
                if (switchToDirect())
                {
                    log("   " + std::to_string(its) + " iterations are not enough for the linear systems: direct factorisation from here on");
                    if (!residual(X, r)) return false;               // by the new evaluator: the products in GMRES are differences to it
                    haveFactor = false;
                    continue;
                }
            }
            if ((!lin || rel > limit) && !fresh) { haveFactor = false; continue; }
            if ((!lin || rel > 0.3) && dtau > 1.0) { dtau *= 0.2; haveFactor = false; continue; }       // too long a step for the linear solver
            // step
            double alpha = 1.0;
            bool ok = false, damped = false;
            const double rn = norm(r);
            double tn = -1;
            for (int k = 0; k <= ctl.lineSearch; ++k, alpha *= 0.5)
            {
                for (size_t i = 0; i < n; ++i) Y[i] = X[i] + alpha*dx[i];
                tn = -1;
                if (residual(Y, rt)) { tn = norm(rt); ok = k == 0 ? tn < 1.5*rn : tn < (1.0 - 1e-4*alpha)*rn; }
                if (ok) { damped = k > 0; break; }
            }
            if (ctl.verbose || it % 10 == 0)
            {
                size_t k = 0;
                for (size_t i = 0; i < n; ++i) if (std::fabs(r[i]) > std::fabs(r[k])) k = i;
                const int e = int(k/NV), v = int(k % NV);
                const Vec& x = e < m.N ? m.C[e] : m.bx[e - m.N];
                char w[80];
                std::snprintf(w, sizeof w, "  %s (%.3g %.3g %.3g)", e >= m.N ? "wall or port" : M::template row<DIM>(v), x[0], x[1], x[2]);
                std::snprintf(s, sizeof s, "  %3d  max|r| %.2e  dtau %.2e  %s %3d its %.0e  step %.3g  |r| %.2e -> %.2e%s", it, pk, dtau,
                              fresh ? "new" : "   ", its, rel, ok ? alpha : 0.0, rn, tn, w);
                log(s);
            }
            if (pk < tol && (!ok || peak(rt) > pk)) return true;
            if (!ok)
            {
                dtau *= 0.25;
                haveFactor = false;
                if (dtau < ctl.leastStep) { log("the pseudo-time step has become too small"); return false; }
                continue;
            }
            X.swap(Y);
            r.swap(rt);
            // the residual may grow on the way through a transient: then the step still becomes longer, slowly
            const double f = rn/std::max(tn, 1e-300);
            if (damped) dtau *= 0.5;
            else if (rel < limit || f > 2.0) dtau = std::min(1e12, dtau*(f < 0.8 ? 0.8 : std::max(1.2, std::pow(f, 1.5))));
            if (its > krylov*2/3 || (dtau > 8.0*facDtau && facDtau < 30.0)) haveFactor = false;
        }
        return false;
    }

    // sums on several threads, added up in a fixed order: a run repeats itself to the last digit
    double dot(const std::vector<double>& a, const std::vector<double>& b) const
    {
        const int nt = ctl.threads;
        const size_t N = a.size();
        std::vector<double> sum(size_t(nt)*8, 0.0);
#pragma omp parallel for num_threads(nt) schedule(static)
        for (int t = 0; t < nt; ++t)
        {
            const size_t q1 = N*(t + 1)/nt;
            double s = 0;
            for (size_t q = N*t/nt; q < q1; ++q) s += a[q]*b[q];
            sum[size_t(t)*8] = s;
        }
        double s = 0;
        for (int t = 0; t < nt; ++t) s += sum[size_t(t)*8];
        return s;
    }
    void axpy(double f, const std::vector<double>& x, std::vector<double>& y) const
    {
#pragma omp parallel for num_threads(ctl.threads) schedule(static)
        for (size_t q = 0; q < x.size(); ++q) y[q] += f*x[q];
    }
    double norm(const std::vector<double>& a) const { return std::sqrt(dot(a, a)); }

    // The Krylov vectors, few parallel regions whatever their number (a region can wait long where other programs run too).
    // y += f sum_i c_i V[i], i < k; returns the square of the norm of the new y
    double combine(int k, const std::vector<double>& c, double f, std::vector<double>& y) const
    {
        const int nt = ctl.threads;
        std::vector<double> sum(size_t(nt)*8, 0.0);
#pragma omp parallel for num_threads(nt) schedule(static)
        for (int t = 0; t < nt; ++t)
        {
            double s = 0;
            const size_t q1 = n*(t + 1)/nt;
            for (size_t a = n*t/nt; a < q1; a += 1024)
            {
                const size_t b = std::min(a + 1024, q1);
                double* w = y.data();
                for (int i = 0; i < k; ++i) { const double* v = V[i].data(); const double z = f*c[i]; for (size_t q = a; q < b; ++q) w[q] += z*v[q]; }
                for (size_t q = a; q < b; ++q) s += w[q]*w[q];
            }
            sum[size_t(t)*8] = s;
        }
        double s = 0;
        for (int t = 0; t < nt; ++t) s += sum[size_t(t)*8];
        return s;
    }
    // w against V[0..j] by classical Gram-Schmidt, a second time where much of w has gone; h: the products; returns |w|
    double orthogonalise(int j, std::vector<double>& w, std::vector<double>& h) const
    {
        const int nt = ctl.threads, k = j + 1, m1 = k + 1 + 8;
        h.assign(k, 0.0);
        std::vector<double> c(k), S;
        double now = 0;
        for (int pass = 0; pass < 2; ++pass)
        {
            S.assign(size_t(nt)*m1, 0.0);
#pragma omp parallel for num_threads(nt) schedule(static)
            for (int t = 0; t < nt; ++t)
            {
                double* s = &S[size_t(t)*m1];
                const size_t q1 = n*(t + 1)/nt;
                for (size_t a = n*t/nt; a < q1; a += 1024)
                {
                    const size_t b = std::min(a + 1024, q1);
                    const double* x = w.data();
                    for (int i = 0; i < k; ++i) { const double* v = V[i].data(); double z = 0; for (size_t q = a; q < b; ++q) z += v[q]*x[q]; s[i] += z; }
                    double z = 0;
                    for (size_t q = a; q < b; ++q) z += x[q]*x[q];
                    s[k] += z;
                }
            }
            double before = 0;
            for (int i = 0; i < k; ++i) { c[i] = 0; for (int t = 0; t < nt; ++t) c[i] += S[size_t(t)*m1 + i]; h[i] += c[i]; }
            for (int t = 0; t < nt; ++t) before += S[size_t(t)*m1 + k];
            now = combine(k, c, -1.0, w);
            if (now > 0.5*before) break;
        }
        return std::sqrt(now);
    }
    static double peak(const std::vector<double>& a) { double s = 0; for (double x : a) s = std::max(s, std::fabs(x)); return s; }

private:
    bool direct = false, low = false, coarse = false, haveFactor = false;
    int groupSize = 0, fill = 1, krylov = 100;
    std::vector<double> rc, xc;
    std::vector<int> row, ent;                          // entity -> row and back
    std::vector<int> rp, ci, dp;                        // block rows: start, columns (sorted), position of the diagonal
    std::vector<int> cp, crow, cpos;                    // block columns: start, rows, position in ci
    std::vector<int> col;                               // colour of an entity
    std::vector<std::vector<int>> members, faceMembers;
    std::vector<int> part;                              // first row of every part
    std::vector<real> A, F;
    std::unique_ptr<Res<double>> resD;
    std::vector<std::unique_ptr<Res<Pack>>> resP;
    std::vector<std::vector<Pack>> Xp, Rp;

    void buildPattern()
    {
        const int N = m.N, NB = m.NB;
        // order: breadth first through the cells, every boundary face behind its cell
        row.assign(NE, -1);
        ent.clear();
        std::vector<int> deg(N), q;
        for (int c = 0; c < N; ++c) deg[c] = m.cStart[c + 1] - m.cStart[c];
        std::vector<char> seen(N, 0);
        auto bfs = [&](int s, std::vector<int>& o)
        {
            o.assign(1, s);
            seen[s] = 1;
            for (size_t h = 0; h < o.size(); ++h)
            {
                const int c = o[h];
                std::vector<int> x;
                for (int k = m.cStart[c]; k < m.cStart[c + 1]; ++k) { const int b = m.other(c, k); if (b >= 0 && !seen[b]) { seen[b] = 1; x.push_back(b); } }
                std::sort(x.begin(), x.end(), [&](int a, int b) { return deg[a] != deg[b] ? deg[a] < deg[b] : a < b; });
                o.insert(o.end(), x.begin(), x.end());
            }
        };
        std::vector<int> order;
        for (int c0 = 0; c0 < N; ++c0)
        {
            if (seen[c0]) continue;
            std::vector<int> o;
            bfs(c0, o);
            for (int c : o) seen[c] = 0;                // once more from the far end
            const int far = o.back();
            bfs(far, o);
            order.insert(order.end(), o.rbegin(), o.rend());
        }
        for (int c : order)
        {
            row[c] = int(ent.size()); ent.push_back(c);
            for (int k = m.cStart[c]; k < m.cStart[c + 1]; ++k)
                if (m.cKind[k] == 3) { row[N + m.cFace[k]] = int(ent.size()); ent.push_back(N + m.cFace[k]); }
        }
        // entities that a cell gradient reads
        std::vector<std::vector<int>> S(N), deps(NB);
        for (int c = 0; c < N; ++c)
        {
            S[c].push_back(c);
            for (int k = m.cStart[c]; k < m.cStart[c + 1]; ++k)
            {
                const int b = m.other(c, k);
                if (b >= 0) S[c].push_back(b);
                if (m.cKind[k] == 3) S[c].push_back(N + m.cFace[k]);
            }
        }
        for (int b = 0; b < NB; ++b)
        {
            std::vector<int>& x = deps[b];
            x = {N + b, m.bown[b], m.bback[b]};
            if (low) continue;
            for (int k = m.tStart[b]; k < m.tStart[b + 1]; ++k) x.push_back(N + m.tIdx[k]);
            const bool ex = Res<double>::extrapolatesClosure(P.patch[m.bpatch[b]], m.bn[b]);
            if (ex || mag(m.be1[b]) > 0) x.insert(x.end(), S[m.bown[b]].begin(), S[m.bown[b]].end());
            if (ex || mag(m.be2[b]) > 0) x.insert(x.end(), S[m.bback[b]].begin(), S[m.bback[b]].end());
        }
        rp.assign(NE + 1, 0); ci.clear(); dp.assign(NE, 0);
        for (int i = 0; i < NE; ++i)
        {
            const int e = ent[i];
            std::vector<int> x;
            if (e >= N) x = deps[e - N];
            else
            {
                x = S[e];
                for (int k = m.cStart[e]; k < m.cStart[e + 1]; ++k)
                {
                    const int b = m.other(e, k);
                    if (b >= 0 && !low) x.insert(x.end(), S[b].begin(), S[b].end());
                    if (m.cKind[k] == 3) x.insert(x.end(), deps[m.cFace[k]].begin(), deps[m.cFace[k]].end());
                }
            }
            for (int& y : x) y = row[y];
            std::sort(x.begin(), x.end());
            x.erase(std::unique(x.begin(), x.end()), x.end());
            dp[i] = int(ci.size() + (std::lower_bound(x.begin(), x.end(), i) - x.begin()));
            ci.insert(ci.end(), x.begin(), x.end());
            rp[i + 1] = int(ci.size());
        }
        cp.assign(NE + 1, 0);
        for (int j : ci) ++cp[j + 1];
        for (int j = 0; j < NE; ++j) cp[j + 1] += cp[j];
        crow.resize(ci.size()); cpos.resize(ci.size());
        std::vector<int> at(cp.begin(), cp.end() - 1);
        for (int i = 0; i < NE; ++i) for (int k = rp[i]; k < rp[i + 1]; ++k) { crow[at[ci[k]]] = i; cpos[at[ci[k]]++] = k; }
        part.assign(ctl.threads + 1, 0);
        for (int t = 1; t <= ctl.threads; ++t) part[t] = int(size_t(NE)*t/ctl.threads);
    }

    void colour()
    {
        col.assign(NE, -1);
        members.clear();                                    // of the pattern before, after a change to the direct factorisation
        std::vector<int> mark;
        for (int j = 0; j < NE; ++j)
        {
            for (int a = cp[j]; a < cp[j + 1]; ++a)
                for (int k = rp[crow[a]]; k < rp[crow[a] + 1]; ++k)
                {
                    const int c = col[ci[k]];
                    if (c >= 0) { if (c >= int(mark.size())) mark.resize(c + 1, -1); mark[c] = j; }
                }
            int c = 0;
            while (c < int(mark.size()) && mark[c] == j) ++c;
            col[j] = c;
            if (c >= int(members.size())) members.resize(c + 1);
            members[c].push_back(j);
        }
        nCol = int(members.size());
        // the boundary faces alone, for the rows of the boundary faces alone
        std::vector<int> own(NE, -1);
        faceMembers.clear();
        mark.clear();
        for (int j = 0; j < NE; ++j)
        {
            if (ent[j] < m.N) continue;
            for (int a = cp[j]; a < cp[j + 1]; ++a)
            {
                if (ent[crow[a]] < m.N) continue;
                for (int k = rp[crow[a]]; k < rp[crow[a] + 1]; ++k)
                {
                    const int c = own[ci[k]];
                    if (c >= 0) { if (c >= int(mark.size())) mark.resize(c + 1, -1); mark[c] = j; }
                }
            }
            int c = 0;
            while (c < int(mark.size()) && mark[c] == j) ++c;
            own[j] = c;
            if (c >= int(faceMembers.size())) faceMembers.resize(c + 1);
            faceMembers[c].push_back(j);
        }
    }

    bool evaluate(Res<Pack>& res, const std::vector<Pack>& x, std::vector<Pack>& R) const
    {
        return !low ? res(x.data(), R.data()) : res.lowOrder(x.data(), R.data(), ctl.phi, ctl.phiRC);
    }

    std::vector<int> behind;                            // cells behind the boundary faces, without repetition
    // the rows of the boundary faces alone, those of the cells are left as they are
    bool wallRows(const std::vector<double>& X, std::vector<double>& R)
    {
        resD->behind = &behind;
        const bool ok = residual(X, R);
        resD->behind = nullptr;
        return ok;
    }

    // faces: only the derivatives of the rows of the boundary faces with respect to the values on boundary faces
    bool jacobian(const std::vector<double>& X, bool random = false, bool faces = false)
    {
        const std::vector<std::vector<int>>& group = faces ? faceMembers : members;
        if (P.kp && !random) resD->precursor(X.data());
        const double t0 = wallTime();
        A.assign(ci.size()*NB2, real(0));
        const int W = Pack::W, ntask = int(group.size())*NV, nblk = (ntask + W - 1)/W, nt = ctl.threads;
        resP.resize(nt); Xp.resize(nt); Rp.resize(nt);
        std::vector<double> base(n);
        bool failed = false;
        const double rel = 1e-7;
#pragma omp parallel num_threads(nt)
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            if (!resP[tid]) resP[tid].reset(new Res<Pack>(m, P));
            Res<Pack>& res = *resP[tid];
            res.P = P;
            res.P.pinLocal = true;                      // the preconditioner pins the density of one cell
            res.behind = faces ? &behind : nullptr;
            std::vector<Pack>&x = Xp[tid], &R = Rp[tid];
            x.resize(n); R.resize(n);
            for (size_t k = 0; k < n; ++k) x[k] = Pack(X[k]);
#pragma omp single
            {
                if (!evaluate(res, x, R)) failed = true;
                for (size_t k = 0; k < n; ++k) base[k] = R[k].x[0];
            }
            std::vector<double> eps[Pack::W];
#pragma omp for schedule(dynamic, 1)
            for (int blk = 0; blk < nblk; ++blk)
            {
                if (failed) continue;
                const int nl = std::min(W, ntask - blk*W);
                for (int l = 0; l < nl; ++l)
                {
                    const int task = blk*W + l, v = task % NV;
                    const std::vector<int>& js = group[task/NV];
                    eps[l].resize(js.size());
                    for (size_t a = 0; a < js.size(); ++a)
                    {
                        const size_t k = size_t(ent[js[a]])*NV + v;
                        const double y = X[k] + rel*std::max(1.0, std::fabs(X[k]));
                        eps[l][a] = y - X[k];
                        x[k].x[l] = y;
                    }
                }
                if (!evaluate(res, x, R))
                {
#pragma omp atomic write
                    failed = true;
                    continue;
                }
                for (int l = 0; l < nl; ++l)
                {
                    const int task = blk*W + l, v = task % NV;
                    const std::vector<int>& js = group[task/NV];
                    for (size_t a = 0; a < js.size(); ++a)
                    {
                        const int j = js[a];
                        const double ie = 1.0/eps[l][a];
                        for (int q = cp[j]; q < cp[j + 1]; ++q)
                        {
                            if (faces && ent[crow[q]] < m.N) continue;
                            const size_t r0 = size_t(ent[crow[q]])*NV;
                            real* B = &A[size_t(cpos[q])*NB2];
                            for (int i = 0; i < NV; ++i) B[i*NV + v] = real((R[r0 + i].x[l] - base[r0 + i])*ie);
                        }
                        const size_t k = size_t(ent[j])*NV + v;
                        x[k].x[l] = X[k];
                    }
                }
            }
        }
        if (!random) { tJac += wallTime() - t0; ++nJac; }
        return !failed;
    }

    // The pseudo-time term: d/dtau of the densities rho, rho u, rho (3/2 theta + u^2/2), q, sigma that the rows balance, with a
    // time step for every cell in proportion to its size over the fastest signal.
    std::vector<double> itau;                           // per cell: largest step / own step
    void timeScales(const std::vector<double>& X)
    {
        itau.resize(m.N);
        double top = 0;
        for (int e = 0; e < m.N; ++e)
        {
            const auto s = Var::state(&X[size_t(e)*NV]);
            itau[e] = (std::sqrt(s.u[0]*s.u[0] + s.u[1]*s.u[1] + s.u[2]*s.u[2]) + M::signal*std::sqrt(s.th))/std::sqrt(m.hc2[e]);
            top = std::max(top, itau[e]);
        }
        (void)top;
    }
    // block of cell e, added to B (row by row), or its product with v, added to o
    template<class R> void addTime(int e, const std::vector<double>& X, double ic, R* B) const
    {
        const auto s = Var::state(&X[size_t(e)*NV]);
        const double f = ic*itau[e];
        const int iT = Var::iT;
        if (e != P.pinCell) B[0] += R(f);
        double k = 0;
        for (int i = 0; i < DIM; ++i)
        {
            k += 0.5*s.u[i]*s.u[i];
            B[(1 + i)*NV] += R(f*s.u[i]);
            B[(1 + i)*NV + 1 + i] += R(f*s.r);
            B[iT*NV + 1 + i] += R(f*s.r*s.u[i]);
        }
        B[iT*NV] += R(f*(1.5*s.th + k));
        B[iT*NV + iT] += R(f*1.5*s.r);
        for (int v = iT + 1; v < NV; ++v) B[v*NV + v] += R(f);
    }
    void timeProduct(int e, const std::vector<double>& X, double ic, const double* v, double* o) const
    {
        const auto s = Var::state(&X[size_t(e)*NV]);
        const double f = ic*itau[e];
        const int iT = Var::iT;
        if (e != P.pinCell) o[0] += f*v[0];
        double k = 0, w = 0;
        for (int i = 0; i < DIM; ++i)
        {
            k += 0.5*s.u[i]*s.u[i];
            w += s.u[i]*v[1 + i];
            o[1 + i] += f*(s.u[i]*v[0] + s.r*v[1 + i]);
        }
        o[iT] += f*((1.5*s.th + k)*v[0] + s.r*w + 1.5*s.r*v[iT]);
        for (int a = iT + 1; a < NV; ++a) o[a] += f*v[a];
    }

    std::vector<double> Xf;                             // state of the factorisation
    bool factorise(const std::vector<double>& X, double dtau)
    {
        const double t0 = wallTime();
        Xf = X;
        dtauF = dtau;
        const bool ok = direct ? factoriseLU(dtau) : factoriseILU(dtau) && (!coarse || factoriseCoarse());
        tFac += wallTime() - t0;
        haveFactor = ok;
        return ok;
    }

    // ---- incomplete factorisation
    static bool invert(double* a)                       // a <- a^-1, partial pivoting
    {
        int p[NV];
        for (int k = 0; k < NV; ++k)
        {
            int q = k;
            for (int i = k + 1; i < NV; ++i) if (std::fabs(a[i*NV + k]) > std::fabs(a[q*NV + k])) q = i;
            p[k] = q;
            if (!(std::fabs(a[q*NV + k]) > 1e-300)) return false;
            if (q != k) for (int j = 0; j < NV; ++j) std::swap(a[q*NV + j], a[k*NV + j]);
            const double d = 1.0/a[k*NV + k];
            a[k*NV + k] = 1.0;
            for (int j = 0; j < NV; ++j) a[k*NV + j] *= d;
            for (int i = 0; i < NV; ++i)
            {
                if (i == k) continue;
                const double f = a[i*NV + k];
                if (f == 0.0) continue;
                a[i*NV + k] = 0.0;
                for (int j = 0; j < NV; ++j) a[i*NV + j] -= f*a[k*NV + j];
            }
        }
        for (int k = NV - 1; k >= 0; --k) if (p[k] != k) for (int i = 0; i < NV; ++i) std::swap(a[i*NV + p[k]], a[i*NV + k]);
        return true;
    }

    // pattern of the factors: the blocks of the matrix inside every part of the rows, and the fill up to the level ctl.fill
    std::vector<int> fp, fi, fd, fromA;                 // rows, columns, diagonal, position in A (-1: fill)
    void symbolicILU()
    {
        const int nt = ctl.threads;
        std::vector<std::vector<int>> col_(NE), lev_(NE), pos_(NE);
#pragma omp parallel num_threads(nt)
        {
            int t = 0;
#ifdef _OPENMP
            t = omp_get_thread_num();
#endif
            const int i0 = part[t], i1 = part[t + 1];
            std::vector<int> lev(NE, -1), at(NE, -1);
            for (int i = i0; i < i1; ++i)
            {
                std::vector<int> x;
                for (int k = rp[i]; k < rp[i + 1]; ++k) if (ci[k] >= i0 && ci[k] < i1) { x.push_back(ci[k]); lev[ci[k]] = 0; at[ci[k]] = k; }
                if (fill > 0)
                {
                    std::sort(x.begin(), x.end());
                    for (size_t q = 0; q < x.size() && x[q] < i; ++q)            // x grows behind q and stays sorted
                    {
                        const int j = x[q], l = lev[j];
                        if (l >= fill) continue;
                        for (size_t k = 0; k < col_[j].size(); ++k)
                        {
                            const int c = col_[j][k], n_ = l + lev_[j][k] + 1;
                            if (c <= j || n_ > fill) continue;
                            if (lev[c] < 0) { lev[c] = n_; x.insert(std::lower_bound(x.begin() + q + 1, x.end(), c), c); }
                            else lev[c] = std::min(lev[c], n_);
                        }
                    }
                }
                col_[i] = x;
                for (int c : x) { lev_[i].push_back(lev[c]); pos_[i].push_back(at[c]); lev[c] = at[c] = -1; }
            }
        }
        fp.assign(NE + 1, 0); fd.assign(NE, 0); fi.clear(); fromA.clear();
        for (int i = 0; i < NE; ++i)
        {
            fd[i] = int(fi.size() + (std::lower_bound(col_[i].begin(), col_[i].end(), i) - col_[i].begin()));
            fi.insert(fi.end(), col_[i].begin(), col_[i].end());
            fromA.insert(fromA.end(), pos_[i].begin(), pos_[i].end());
            fp[i + 1] = int(fi.size());
        }
        char s[120];
        std::snprintf(s, sizeof s, "factors: %.1f blocks per row, %.0f MB", double(fi.size())/NE, 1e-6*fi.size()*NB2*sizeof(real));
        log(s);
    }

    bool factoriseILU(double dtau)
    {
        if (fp.empty()) symbolicILU();
        F.resize(fi.size()*NB2);
        bool ok = true;
#pragma omp parallel num_threads(ctl.threads)
        {
            int t = 0;
#ifdef _OPENMP
            t = omp_get_thread_num();
#endif
            std::vector<int> pos(NE, -1);
            real C[NB2];
            for (int i = part[t]; i < part[t + 1]; ++i)
            {
                const int e = ent[i];
                for (int k = fp[i]; k < fp[i + 1]; ++k)
                {
                    pos[fi[k]] = k;
                    real* T = &F[size_t(k)*NB2];
                    if (fromA[k] >= 0) { const real* B = &A[size_t(fromA[k])*NB2]; for (int a = 0; a < NB2; ++a) T[a] = B[a]; }
                    else for (int a = 0; a < NB2; ++a) T[a] = real(0);
                }
                if (e < m.N) addTime(e, Xf, 1.0/dtau, &F[size_t(fd[i])*NB2]);
                for (int k = fp[i]; k < fd[i]; ++k)
                {
                    const int j = fi[k];
                    real* L = &F[size_t(k)*NB2];
                    const real* D = &F[size_t(fd[j])*NB2];           // inverse of the diagonal block of row j
                    for (int a = 0; a < NV; ++a)
                    {
                        real x[NV];
                        for (int b = 0; b < NV; ++b) x[b] = 0;
                        for (int c = 0; c < NV; ++c) { const real y = L[a*NV + c]; for (int b = 0; b < NV; ++b) x[b] += y*D[c*NV + b]; }
                        for (int b = 0; b < NV; ++b) C[a*NV + b] = x[b];
                    }
                    for (int a = 0; a < NB2; ++a) L[a] = C[a];
                    for (int q = fd[j] + 1; q < fp[j + 1]; ++q)
                    {
                        const int z = pos[fi[q]];
                        if (z < 0) continue;
                        real* T = &F[size_t(z)*NB2];
                        const real* U = &F[size_t(q)*NB2];
                        for (int a = 0; a < NV; ++a) for (int c = 0; c < NV; ++c)
                        {
                            const real y = L[a*NV + c];
                            for (int b = 0; b < NV; ++b) T[a*NV + b] -= y*U[c*NV + b];
                        }
                    }
                }
                double d[NB2];
                real* D = &F[size_t(fd[i])*NB2];
                for (int a = 0; a < NB2; ++a) d[a] = D[a];
                if (!invert(d)) ok = false;
                for (int a = 0; a < NB2; ++a) D[a] = real(d[a]);
                for (int k = fp[i]; k < fp[i + 1]; ++k) pos[fi[k]] = -1;
            }
        }
        return ok;
    }

    void applyILU(const std::vector<double>& b, std::vector<double>& x) const
    {
#pragma omp parallel num_threads(ctl.threads)
        {
            int t = 0;
#ifdef _OPENMP
            t = omp_get_thread_num();
#endif
            const int i0 = part[t], i1 = part[t + 1];
            std::vector<real> y(size_t(i1 - i0)*NV);
            for (int i = i0; i < i1; ++i)
            {
                real z[NV];
                for (int a = 0; a < NV; ++a) z[a] = real(b[size_t(ent[i])*NV + a]);
                for (int k = fp[i]; k < fd[i]; ++k)
                {
                    const real *B = &F[size_t(k)*NB2], *u = &y[size_t(fi[k] - i0)*NV];
                    for (int a = 0; a < NV; ++a) { real s = 0; for (int c = 0; c < NV; ++c) s += B[a*NV + c]*u[c]; z[a] -= s; }
                }
                for (int a = 0; a < NV; ++a) y[size_t(i - i0)*NV + a] = z[a];
            }
            for (int i = i1 - 1; i >= i0; --i)
            {
                real* z = &y[size_t(i - i0)*NV];
                for (int k = fd[i] + 1; k < fp[i + 1]; ++k)
                {
                    const real *B = &F[size_t(k)*NB2], *u = &y[size_t(fi[k] - i0)*NV];
                    for (int a = 0; a < NV; ++a) { real s = 0; for (int c = 0; c < NV; ++c) s += B[a*NV + c]*u[c]; z[a] -= s; }
                }
                const real* D = &F[size_t(fd[i])*NB2];
                real w[NV];
                for (int a = 0; a < NV; ++a) { w[a] = 0; for (int c = 0; c < NV; ++c) w[a] += D[a*NV + c]*z[c]; }
                for (int a = 0; a < NV; ++a) { z[a] = w[a]; x[size_t(ent[i])*NV + a] = w[a]; }
            }
        }
    }

    // ---- coarse correction behind the incomplete factorisation: the cells in groups, one constant for every unknown and
    // group. It takes out the errors that are smooth over many cells, so that the number of iterations grows little with the mesh
    typedef Eigen::SparseMatrix<double, Eigen::RowMajor, int> CSR;
#ifdef MF_USE_PARDISO
    typedef Eigen::PardisoLU<CSR> LU;
#else
    typedef Eigen::SparseLU<Eigen::SparseMatrix<double, Eigen::ColMajor, int>, Eigen::COLAMDOrdering<int>> LU;
#endif
    int nGroup = 0;
    double dtauF = 1.0;                                 // of the factorisation
    std::vector<int> group, inGroup, gStart;            // group of a cell; cells ordered by group
    std::vector<int> faceBlocks, faceRow, ownerOf;      // blocks between a cell (row) and a face; owner of a face
    std::vector<double> Df, Pf;                         // faces: inverse of their own blocks, answer to a constant change of the cells
    std::vector<int> Cp, Cj;                            // pattern of the coarse matrix in blocks
    std::vector<int> cPos;                              // block of the matrix -> block of the coarse matrix
    CSR Cm;
    std::unique_ptr<LU> clu;

    void buildGroups()
    {
        const int N = m.N, size = std::max(groupSize, N/3000);
        group.assign(N, -1);
        nGroup = 0;
        std::vector<int> q, count;
        for (int s0 = 0; s0 < NE; ++s0)                 // rows run breadth first through the mesh
        {
            if (ent[s0] >= N || group[ent[s0]] >= 0) continue;
            q.assign(1, s0);
            group[ent[s0]] = nGroup;
            for (size_t h = 0; h < q.size() && int(q.size()) < size; ++h)
                for (int k = rp[q[h]]; k < rp[q[h] + 1] && int(q.size()) < size; ++k)
                {
                    const int e = ent[ci[k]];
                    if (e < N && group[e] < 0) { group[e] = nGroup; q.push_back(ci[k]); }
                }
            if (int(q.size()) < size/3)                 // a rest: to the group of a neighbour
            {
                int to = -1;
                for (int i : q) for (int k = rp[i]; k < rp[i + 1]; ++k) if (ent[ci[k]] < N && group[ent[ci[k]]] != nGroup && group[ent[ci[k]]] >= 0) to = group[ent[ci[k]]];
                if (to >= 0) { for (int i : q) group[ent[i]] = to; count[to] += int(q.size()); continue; }
            }
            count.push_back(int(q.size()));
            ++nGroup;
        }
        gStart.assign(nGroup + 1, 0);
        for (int e = 0; e < N; ++e) ++gStart[group[e] + 1];
        for (int g = 0; g < nGroup; ++g) gStart[g + 1] += gStart[g];
        inGroup.resize(N);
        {
            std::vector<int> at(gStart);
            for (int e = 0; e < N; ++e) inGroup[at[group[e]]++] = e;
        }
        faceBlocks.clear(); faceRow.clear();
        ownerOf.assign(m.NB, 0);
        std::vector<std::vector<int>> nb(nGroup);
        for (int i = 0; i < NE; ++i) for (int k = rp[i]; k < rp[i + 1]; ++k)
        {
            const int e = ent[i], c = ent[ci[k]];
            if (e >= N && c < N) ownerOf[e - N] = c;     // the last cell in the row; the compact operator has one
            if (e < N && c >= N) { faceRow.push_back(i); faceBlocks.push_back(k); }
        }
        auto groupOf = [&](int e) { return e < N ? group[e] : group[ownerOf[e - N]]; };
        for (int i = 0; i < NE; ++i) if (ent[i] < N) for (int k = rp[i]; k < rp[i + 1]; ++k) nb[group[ent[i]]].push_back(groupOf(ent[ci[k]]));
        Cp.assign(1, 0); Cj.clear();
        for (auto& x : nb) { std::sort(x.begin(), x.end()); x.erase(std::unique(x.begin(), x.end()), x.end()); Cj.insert(Cj.end(), x.begin(), x.end()); Cp.push_back(int(Cj.size())); }
        cPos.assign(ci.size(), -1);
        for (int i = 0; i < NE; ++i) if (ent[i] < N) for (int k = rp[i]; k < rp[i + 1]; ++k)
        {
            const int g = group[ent[i]];
            cPos[k] = int(std::lower_bound(Cj.begin() + Cp[g], Cj.begin() + Cp[g + 1], groupOf(ent[ci[k]])) - Cj.begin());
        }
        std::vector<int> outer(size_t(nGroup)*NV + 1, 0), inner;
        for (int g = 0; g < nGroup; ++g) for (int a = 0; a < NV; ++a)
        {
            for (int k = Cp[g]; k < Cp[g + 1]; ++k) for (int b = 0; b < NV; ++b) inner.push_back(Cj[k]*NV + b);
            outer[size_t(g)*NV + a + 1] = int(inner.size());
        }
        Cm.resize(nGroup*NV, nGroup*NV);
        Cm.resizeNonZeros(int(inner.size()));
        std::copy(outer.begin(), outer.end(), Cm.outerIndexPtr());
        std::copy(inner.begin(), inner.end(), Cm.innerIndexPtr());
        char t[120];
        std::snprintf(t, sizeof t, "coarse correction: %d groups of %d cells, %.0f MB", nGroup, size, 12e-6*inner.size());
        log(t);
    }

    bool factoriseCoarse()
    {
        const int N = m.N;
        if (group.empty()) buildGroups();
        Df.resize(size_t(m.NB)*NB2); Pf.resize(size_t(m.NB)*NB2);
        bool ok = true;
#pragma omp parallel for num_threads(ctl.threads) schedule(static)
        for (int i = 0; i < NE; ++i)
        {
            const int f = ent[i] - N;
            if (f < 0) continue;
            double D[NB2], C[NB2];
            for (int a = 0; a < NB2; ++a) D[a] = C[a] = 0;
            for (int k = rp[i]; k < rp[i + 1]; ++k) { const real* B = &A[size_t(k)*NB2]; double* T = ent[ci[k]] < N ? C : D; for (int a = 0; a < NB2; ++a) T[a] += B[a]; }
            if (!invert(D))
#pragma omp atomic write
                ok = false;
            double *Q = &Pf[size_t(f)*NB2], *I = &Df[size_t(f)*NB2];
            for (int a = 0; a < NV; ++a) for (int b = 0; b < NV; ++b) { double y = 0; for (int c = 0; c < NV; ++c) y -= D[a*NV + c]*C[c*NV + b]; Q[a*NV + b] = y; I[a*NV + b] = D[a*NV + b]; }
        }
        if (!ok) return false;
        std::vector<double> W(Cj.size()*NB2, 0.0);
        for (int i = 0; i < NE; ++i)
        {
            const int e = ent[i];
            if (e >= N) continue;
            const double v = m.V[e];
            for (int k = rp[i]; k < rp[i + 1]; ++k)
            {
                const real* B = &A[size_t(k)*NB2];
                double* T = &W[size_t(cPos[k])*NB2];
                const int f = ent[ci[k]] - N;
                if (f < 0) { for (int a = 0; a < NB2; ++a) T[a] += v*B[a]; continue; }
                const double* Q = &Pf[size_t(f)*NB2];
                for (int a = 0; a < NV; ++a) for (int c = 0; c < NV; ++c) { const double y = v*B[a*NV + c]; for (int b = 0; b < NV; ++b) T[a*NV + b] += y*Q[c*NV + b]; }
            }
            double D[NB2];
            for (int a = 0; a < NB2; ++a) D[a] = 0;
            addTime(e, Xf, 1.0/dtauF, D);
            const int g = group[e];
            double* T = &W[size_t(std::lower_bound(Cj.begin() + Cp[g], Cj.begin() + Cp[g + 1], g) - Cj.begin())*NB2];
            for (int a = 0; a < NB2; ++a) T[a] += v*D[a];
        }
        double* o = Cm.valuePtr();
        for (int g = 0; g < nGroup; ++g) for (int a = 0; a < NV; ++a) for (int k = Cp[g]; k < Cp[g + 1]; ++k) for (int b = 0; b < NV; ++b) *o++ = W[size_t(k)*NB2 + a*NV + b];
        if (!clu) { clu.reset(new LU); clu->analyzePattern(Cm); }
        clu->factorize(Cm);
        return clu->info() == Eigen::Success;
    }

    // x: correction by the groups for the right-hand side r, which then holds what is left
    void applyCoarse(std::vector<double>& r, std::vector<double>& x) const
    {
        const int N = m.N;
        std::vector<double> t(size_t(m.NB)*NV);
#pragma omp parallel for num_threads(ctl.threads) schedule(static)
        for (int f = 0; f < m.NB; ++f)
        {
            const double *D = &Df[size_t(f)*NB2], *b = &r[size_t(N + f)*NV];
            for (int a = 0; a < NV; ++a) { double y = 0; for (int c = 0; c < NV; ++c) y += D[a*NV + c]*b[c]; t[size_t(f)*NV + a] = y; }
        }
        Eigen::VectorXd b = Eigen::VectorXd::Zero(nGroup*NV);
#pragma omp parallel for num_threads(ctl.threads) schedule(static)
        for (int g = 0; g < nGroup; ++g)
        {
            double y[NV];
            for (int a = 0; a < NV; ++a) y[a] = 0;
            for (int j = gStart[g]; j < gStart[g + 1]; ++j) { const int e = inGroup[j]; const double v = m.V[e], *q = &r[size_t(e)*NV]; for (int a = 0; a < NV; ++a) y[a] += v*q[a]; }
            for (int a = 0; a < NV; ++a) b[g*NV + a] = y[a];
        }
        for (size_t j = 0; j < faceBlocks.size(); ++j)
        {
            const int e = ent[faceRow[j]];
            const real* B = &A[size_t(faceBlocks[j])*NB2];
            const double v = m.V[e], *u = &t[size_t(ent[ci[faceBlocks[j]]] - N)*NV];
            double* y = &b[group[e]*NV];
            for (int a = 0; a < NV; ++a) { double w = 0; for (int c = 0; c < NV; ++c) w += B[a*NV + c]*u[c]; y[a] -= v*w; }
        }
        const Eigen::VectorXd z = clu->solve(b);
#pragma omp parallel num_threads(ctl.threads)
        {
#pragma omp for schedule(static)
            for (int e = 0; e < N; ++e) for (int a = 0; a < NV; ++a) x[size_t(e)*NV + a] = z[group[e]*NV + a];
#pragma omp for schedule(static)
            for (int f = 0; f < m.NB; ++f)
            {
                const double *Q = &Pf[size_t(f)*NB2], *u = &z[group[ownerOf[f]]*NV];
                for (int a = 0; a < NV; ++a) { double y = t[size_t(f)*NV + a]; for (int c = 0; c < NV; ++c) y += Q[a*NV + c]*u[c]; x[size_t(N + f)*NV + a] = y; }
            }
#pragma omp for schedule(static)
            for (int i = 0; i < NE; ++i)
            {
                double o[NV];
                for (int a = 0; a < NV; ++a) o[a] = 0;
                for (int k = rp[i]; k < rp[i + 1]; ++k)
                {
                    const real* B = &A[size_t(k)*NB2];
                    const double* u = &x[size_t(ent[ci[k]])*NV];
                    for (int a = 0; a < NV; ++a) for (int c = 0; c < NV; ++c) o[a] += B[a*NV + c]*u[c];
                }
                const int e = ent[i];
                if (e < N) timeProduct(e, Xf, 1.0/dtauF, &x[size_t(e)*NV], o);
                for (int a = 0; a < NV; ++a) r[size_t(e)*NV + a] -= o[a];
            }
        }
    }

    // ---- direct factorisation
#ifdef MF_USE_PARDISO
    // By blocks. Every row of blocks is multiplied by the inverse of its diagonal block first: then no row needs a search for its
    // large entries, and the order of elimination is found on the cells and faces instead of the unknowns. The factors are in
    // single precision, with half the memory and half the time; in double precision if GMRES does not converge with them.
    template<class F> struct BlockLU
    {
        void* pt[64];
        MKL_INT ip[64], N, err = 0;
        std::vector<MKL_INT> ia, ja;
        std::vector<int> from, diag;                    // where a block is in A; where the one on the diagonal of a row is
        std::vector<F> a;
        std::vector<double> inv;                        // inverse of the blocks on the diagonal
        bool analysed = false;

        BlockLU(const std::vector<int>& rp, const std::vector<int>& ci)
        :
            N(MKL_INT(rp.size()) - 1), ia(rp.begin(), rp.end()), ja(ci.size()), from(ci.size()), diag(rp.size() - 1), a(ci.size()*NB2), inv(diag.size()*NB2)
        {
            for (size_t i = 0; i + 1 < rp.size(); ++i)
            {
                std::vector<std::pair<int, int>> c;
                for (int k = rp[i]; k < rp[i + 1]; ++k) { c.emplace_back(ci[k], k); if (ci[k] == int(i)) diag[i] = k; }
                std::sort(c.begin(), c.end());
                for (size_t k = 0; k < c.size(); ++k) { ja[rp[i] + k] = c[k].first; from[rp[i] + k] = c[k].second; }
            }
            std::fill(pt, pt + 64, nullptr);
            std::fill(ip, ip + 64, MKL_INT(0));
            ip[0] = 1;                                  // own parameters:
            ip[1] = 2;                                  // nested dissection
            ip[9] = 13;                                 // pivots below 1e-13 are raised
            ip[27] = sizeof(F) == 4;                    // precision
            ip[34] = 1;                                 // numbers from 0
            ip[36] = NV;                                // size of a block
        }
        BlockLU(const BlockLU&) = delete;
        BlockLU& operator=(const BlockLU&) = delete;
        ~BlockLU() { call(-1, nullptr, nullptr); }
        bool call(MKL_INT phase, F* b, F* x)
        {
            const MKL_INT one = 1, type = 11, quiet = 0;
            MKL_INT none = 0;
            // with short pseudo-time steps the factors have many entries below the smallest normal number, which are slow: zero for them
            const unsigned mode = _mm_getcsr();
            arithmetic(mode | 0x9FC0);
            pardiso(pt, &one, &one, &type, &phase, &N, a.data(), ia.data(), ja.data(), &none, &one, ip, &quiet, b, x, &err);
            arithmetic(mode);
            return err == 0;
        }
        static void arithmetic(unsigned mode)
        {
#pragma omp parallel
            _mm_setcsr(mode);
        }
        double megabytes() const { return std::max(double(ip[14]), double(ip[15]) + double(ip[16]))/1024.0; }
    };
    std::unique_ptr<BlockLU<float>> lu4;
    std::unique_ptr<BlockLU<double>> lu8;
    bool twice = false;                                 // factors in double precision

    template<class F> bool factoriseBlocks(std::unique_ptr<BlockLU<F>>& p, double dtau)
    {
        if (!p) p.reset(new BlockLU<F>(rp, ci));
        BlockLU<F>& L = *p;
        int bad = 0;
#pragma omp parallel for num_threads(ctl.threads) schedule(static) reduction(+:bad)
        for (int i = 0; i < NE; ++i)
        {
            double* D = &L.inv[size_t(i)*NB2];
            for (int q = 0; q < NB2; ++q) D[q] = A[size_t(L.diag[i])*NB2 + q];
            if (ent[i] < m.N) addTime(ent[i], Xf, 1.0/dtau, D);
            if (!invert(D)) { ++bad; continue; }
            for (int k = rp[i]; k < rp[i + 1]; ++k)
            {
                F* o = &L.a[size_t(k)*NB2];
                if (L.from[k] == L.diag[i]) { for (int q = 0; q < NB2; ++q) o[q] = q % (NV + 1) == 0; continue; }
                const real* B = &A[size_t(L.from[k])*NB2];
                for (int v = 0; v < NV; ++v)
                {
                    double s[NV];
                    for (int u = 0; u < NV; ++u) s[u] = 0;
                    for (int w = 0; w < NV; ++w) for (int u = 0; u < NV; ++u) s[u] += D[v*NV + w]*B[w*NV + u];
                    for (int u = 0; u < NV; ++u) o[v*NV + u] = F(s[u]);
                }
            }
        }
        if (bad > 0) return false;
        const bool first = !L.analysed;
        if (first && !(L.analysed = L.call(11, nullptr, nullptr))) return false;
        const bool ok = L.call(22, nullptr, nullptr);
        if (first) { char s[80]; std::snprintf(s, sizeof s, "   factors: %.0f MB", L.megabytes()); log(s); }
        return ok;
    }
    bool factoriseLU(double dtau) { return twice ? factoriseBlocks(lu8, dtau) : factoriseBlocks(lu4, dtau); }

    template<class F> void solveBlocks(BlockLU<F>& L, const std::vector<double>& b, std::vector<double>& x) const
    {
        std::vector<F> c(n), y(n);
#pragma omp parallel for num_threads(ctl.threads) schedule(static)
        for (int i = 0; i < NE; ++i)
        {
            const double *D = &L.inv[size_t(i)*NB2], *u = &b[size_t(ent[i])*NV];
            for (int v = 0; v < NV; ++v) { double s = 0; for (int w = 0; w < NV; ++w) s += D[v*NV + w]*u[w]; c[size_t(i)*NV + v] = F(s); }
        }
        L.call(33, c.data(), y.data());
        for (int i = 0; i < NE; ++i) for (int v = 0; v < NV; ++v) x[size_t(ent[i])*NV + v] = y[size_t(i)*NV + v];
    }
    void solveLU(const std::vector<double>& b, std::vector<double>& x) const { if (twice) solveBlocks(*lu8, b, x); else solveBlocks(*lu4, b, x); }
#else
    CSR S;
    std::vector<size_t> Sval;
    std::unique_ptr<LU> lu;

    // the entries that are not zero in a state with random fields
    void sparsity()
    {
        std::vector<real> keep;
        keep.swap(A);
        std::mt19937 gen(20261225);
        std::uniform_real_distribution<double> rnd(-1.0, 1.0);
        std::vector<double> Y(n);
        for (int e = 0; e < NE; ++e) for (int v = 0; v < NV; ++v)
            Y[size_t(e)*NV + v] = v == 0 || v == Var::iT ? 1.0 + 0.1*rnd(gen) : 0.05*rnd(gen);
        jacobian(Y, true);
        std::vector<int> outer(n + 1, 0), inner;
        Sval.clear();
        for (int i = 0; i < NE; ++i) for (int a = 0; a < NV; ++a)
        {
            double top = 0;
            for (int k = rp[i]; k < rp[i + 1]; ++k) for (int b = 0; b < NV; ++b) top = std::max(top, std::fabs(double(A[size_t(k)*NB2 + a*NV + b])));
            for (int k = rp[i]; k < rp[i + 1]; ++k) for (int b = 0; b < NV; ++b)
                if (std::fabs(A[size_t(k)*NB2 + a*NV + b]) > 1e-8*top || (ci[k] == i && (a == b || (a <= Var::iT && b <= Var::iT))))
                {
                    inner.push_back(ci[k]*NV + b);
                    Sval.push_back(size_t(k)*NB2 + a*NV + b);
                }
            outer[size_t(i)*NV + a + 1] = int(inner.size());
        }
        S.resize(int(n), int(n));
        S.resizeNonZeros(int(inner.size()));
        std::copy(outer.begin(), outer.end(), S.outerIndexPtr());
        std::copy(inner.begin(), inner.end(), S.innerIndexPtr());
        A.swap(keep);
        char s[100];
        std::snprintf(s, sizeof s, "Jacobian: %ld entries, %.0f per row", long(inner.size()), double(inner.size())/n);
        log(s);
    }

    bool factoriseLU(double dtau)
    {
        if (Sval.empty()) sparsity();
        double* v = S.valuePtr();
        for (size_t k = 0; k < Sval.size(); ++k) v[k] = A[Sval[k]];
        for (int i = 0; i < NE; ++i)
        {
            if (ent[i] >= m.N) continue;
            double B[NB2];
            for (int a = 0; a < NB2; ++a) B[a] = 0;
            addTime(ent[i], Xf, 1.0/dtau, B);
            for (int a = 0; a <= Var::iT; ++a) for (int b = 0; b <= Var::iT; ++b) if (B[a*NV + b] != 0) S.coeffRef(i*NV + a, i*NV + b) += B[a*NV + b];
            for (int a = Var::iT + 1; a < NV; ++a) S.coeffRef(i*NV + a, i*NV + a) += B[a*NV + a];
        }
        for (int pass = 0; pass < 2; ++pass)
        {
            const bool analyse = pass == 1 || !lu;
            if (analyse) { lu.reset(new LU); lu->analyzePattern(S); }
            lu->factorize(S);
            if (lu->info() == Eigen::Success) return true;
        }
        return false;
    }
    void solveLU(const std::vector<double>& b, std::vector<double>& x) const
    {
        Eigen::VectorXd y(static_cast<Eigen::Index>(n));
        for (int i = 0; i < NE; ++i) for (int a = 0; a < NV; ++a) y[size_t(i)*NV + a] = b[size_t(ent[i])*NV + a];
        const Eigen::VectorXd z = lu->solve(y);
        for (int i = 0; i < NE; ++i) for (int a = 0; a < NV; ++a) x[size_t(ent[i])*NV + a] = z[size_t(i)*NV + a];
    }
#endif

    void precondition(const std::vector<double>& b, std::vector<double>& x)
    {
        const double t = wallTime();
        if (!direct && !coarse) applyILU(b, x);
        else if (!direct)
        {
            rc = b;
            xc.resize(n);
            applyCoarse(rc, xc);
            applyILU(rc, x);
            axpy(1.0, xc, x);
        }
        else
        {
            solveLU(b, x);
        }
        tPre += wallTime() - t;
    }

    // o <- (A + D id) v with the assembled Jacobian at the state X
    void product(const std::vector<double>& v, const std::vector<double>& X, double id, std::vector<double>& o) const
    {
#pragma omp parallel for num_threads(ctl.threads) schedule(static)
        for (int i = 0; i < NE; ++i)
        {
            double s[NV];
            for (int a = 0; a < NV; ++a) s[a] = 0;
            for (int k = rp[i]; k < rp[i + 1]; ++k)
            {
                const real* B = &A[size_t(k)*NB2];
                const double* u = &v[size_t(ent[ci[k]])*NV];
                for (int a = 0; a < NV; ++a) for (int c = 0; c < NV; ++c) s[a] += B[a*NV + c]*u[c];
            }
            const int e = ent[i];
            if (e < m.N) timeProduct(e, X, id, &v[size_t(e)*NV], s);
            for (int a = 0; a < NV; ++a) o[size_t(e)*NV + a] = s[a];
        }
    }

    // ---- GMRES, right preconditioned, on (dr/dX + D/dtau) x = -r
    std::vector<std::vector<double>> V;
    bool gmres(const std::vector<double>& X, const std::vector<double>& r, double dtau, std::vector<double>& x, int& its, double& rel, bool assembled = false)
    {
        const int mm = krylov;
        const double goal = assembled ? 1e-8 : ctl.krylovTol;
        double xm = 1.0;
        for (double y : X) xm = std::max(xm, std::fabs(y));
        std::vector<double> Y(n), rp1, z(n), w(n);
        auto apply = [&](const std::vector<double>& v, std::vector<double>& o) -> bool
        {
            if (assembled) { product(v, X, 1.0/dtau, o); return true; }
            double vm = 0;
            for (double y : v) vm = std::max(vm, std::fabs(y));
            if (!(vm > 0)) { std::fill(o.begin(), o.end(), 0.0); return true; }
            const double eps = 1e-7*xm/vm, ie = 1.0/eps;
#pragma omp parallel for num_threads(ctl.threads) schedule(static)
            for (size_t k = 0; k < n; ++k) Y[k] = X[k] + eps*v[k];
            if (!residual(Y, rp1)) return false;
            const double id = 1.0/dtau;
#pragma omp parallel for num_threads(ctl.threads) schedule(static)
            for (int e = 0; e < NE; ++e)
            {
                for (size_t k = size_t(e)*NV; k < size_t(e + 1)*NV; ++k) o[k] = (rp1[k] - r[k])*ie;
                if (e < m.N) timeProduct(e, X, id, &v[size_t(e)*NV], &o[size_t(e)*NV]);
            }
            return true;
        };
        const double beta = norm(r);
        std::fill(x.begin(), x.end(), 0.0);
        its = 0; rel = 0;
        if (!(beta > 0)) return true;
        V.resize(1);
        V[0].resize(n);
        for (size_t k = 0; k < n; ++k) V[0][k] = -r[k]/beta;
        std::vector<double> H(size_t(mm + 1)*mm, 0.0), cs(mm), sn(mm), g(mm + 1, 0.0);
        g[0] = beta;
        std::vector<double> h;
        int k = 0;
        bool ok = true;
        for (int j = 0; j < mm; ++j)
        {
            precondition(V[j], z);
            if (!apply(z, w)) { ok = false; break; }
            const double hn = orthogonalise(j, w, h);
            for (int i = 0; i <= j; ++i) H[size_t(i)*mm + j] = h[i];
            for (int i = 0; i < j; ++i)
            {
                const double a = H[size_t(i)*mm + j], b = H[size_t(i + 1)*mm + j];
                H[size_t(i)*mm + j] = cs[i]*a + sn[i]*b;
                H[size_t(i + 1)*mm + j] = -sn[i]*a + cs[i]*b;
            }
            const double a = H[size_t(j)*mm + j], d = std::hypot(a, hn);
            if (!(d > 0)) break;
            cs[j] = a/d; sn[j] = hn/d;
            H[size_t(j)*mm + j] = d;
            g[j + 1] = -sn[j]*g[j];
            g[j] = cs[j]*g[j];
            k = j + 1;
            rel = std::fabs(g[j + 1])/beta;
            if (rel <= goal || !(hn > 0)) break;
            if (int(V.size()) < j + 2) V.emplace_back(n);
#pragma omp parallel for num_threads(ctl.threads) schedule(static)
            for (size_t q = 0; q < n; ++q) V[j + 1][q] = w[q]/hn;
        }
        its = k;
        if (k == 0) return false;
        std::vector<double> y(k);
        for (int i = k - 1; i >= 0; --i)
        {
            double s = g[i];
            for (int j = i + 1; j < k; ++j) s -= H[size_t(i)*mm + j]*y[j];
            y[i] = s/H[size_t(i)*mm + i];
        }
        std::fill(w.begin(), w.end(), 0.0);
        combine(k, y, 1.0, w);
        precondition(w, x);
        return ok;
    }

    // ---- values on the boundary faces
    // Their rows have no pseudo-time term. Before the first step they are brought into line with a new start state or new boundary
    // data, the cells held still, by Newton's method. Every face shortens its own step until its density and temperature are
    // near those of its cell and its residual goes down; the residual is measured by the change of the unknowns that it asks for, since the norm
    // of the components themselves leaves some faces of R26 where they are. A face that does not get to a solution begins again
    // with the values of the nearest one that did, or of its cell. Without all this the first steps of the whole system are far too long next to
    // walls, and R26 in a fast stream often finds no way from there.
    std::vector<double> faceInv;                        // inverse of the block on the diagonal of every boundary face
    void projectFaces(std::vector<double>& X, std::vector<double>& r, double tol)
    {
        unfitted = 0;
        const size_t nc = size_t(m.N)*NV;
        auto at = [&](int f) { return nc + size_t(f)*NV; };
        auto size = [&](const std::vector<double>& b, int f) { double s = 0; for (size_t k = at(f), e = k + NV; k < e; ++k) s += b[k]*b[k]; return std::sqrt(s); };
        auto largest = [&](const std::vector<double>& b) { double s = 0; for (size_t k = nc; k < n; ++k) s = std::max(s, std::fabs(b[k])); return s; };
        auto total = [&](const std::vector<double>& b) { double s = 0; for (int f = 0; f < m.NB; ++f) s += size(b, f); return s; };
        auto change = [&](const std::vector<double>& b, int f)
        {
            double s = 0;
            for (int v = 0; v < NV; ++v)
            {
                const double *D = &faceInv[size_t(f)*NB2 + size_t(v)*NV], *u = &b[at(f)];
                double y = 0;
                for (int w = 0; w < NV; ++w) y += D[w]*u[w];
                s += y*y;
            }
            return std::sqrt(s);
        };
        const double p0 = largest(r), small = std::max(1e-6*p0, 0.01*tol);
        if (p0 < tol) return;
        if (behind.empty())
        {
            behind.assign(m.bown.begin(), m.bown.end());
            behind.insert(behind.end(), m.bback.begin(), m.bback.end());
            std::sort(behind.begin(), behind.end());
            behind.erase(std::unique(behind.begin(), behind.end()), behind.end());
        }
        const std::vector<double> X0(X), r0(r);
        std::vector<double> Y, rt(r), dx(n, 0.0), a(m.NB), q(m.NB);
        std::vector<char> open(m.NB);
        double pk = p0;
        auto step = [&](bool all) { Y = X; for (int f = 0; f < m.NB; ++f) if (all || !open[f]) for (size_t k = at(f), e = k + NV; k < e; ++k) Y[k] += a[f]*dx[k]; };
        auto newton = [&]()
        {
            double sum = total(r);
            bool renew = true;
            for (int k = 0, idle = 0; k < 40 && idle < 4 && pk > 1e-5*p0 && pk > 0.1*tol; ++k)
            {
                const bool fresh = renew;
                if (fresh && !faceDerivatives(X)) return;
                renew = true;
                if (!faceStep(r, dx)) { if (fresh) return; continue; }
                for (int f = 0; f < m.NB; ++f)
                {
                    double l = 0, x = 1;
                    for (size_t k = at(f), e = k + NV; k < e; ++k) { l = std::max(l, std::fabs(dx[k])); x = std::max(x, std::fabs(X[k])); }
                    a[f] = l > 0.5*x ? 0.5*x/l : 1.0; q[f] = change(r, f); open[f] = 1;
                    for (const int v : {0, int(Var::iT)})
                    {
                        const size_t k = at(f) + v;
                        const double c = X[size_t(m.bown[f])*NV + v], lo = std::min(X[k], std::max(0.2*c, 0.5*X[k])), hi = std::max(X[k], std::min(5.0*c, 2.0*X[k]));
                        while (a[f] > 1e-6 && (X[k] + a[f]*dx[k] < lo || X[k] + a[f]*dx[k] > hi)) a[f] *= 0.5;
                    }
                }
                int left = m.NB;
                for (int j = 0; j < 14 && left > 0; ++j)
                {
                    step(true);
                    const bool ok = wallRows(Y, rt);
                    left = 0;
                    for (int f = 0; f < m.NB; ++f) if (open[f])
                    {
                        if (ok && (change(rt, f) < (1.0 - 0.1*a[f])*q[f] || size(rt, f) < small)) open[f] = 0;
                        else { a[f] *= 0.5; ++left; }
                    }
                }
                if (left > 0) { step(false); if (!wallRows(Y, rt)) { if (fresh) return; continue; } }        // the faces left over keep their values
                const double p1 = largest(rt), s1 = total(rt);
                renew = p1 > 0.1*pk;
                if (p1 < 0.9*pk || s1 < 0.9*sum) idle = 0; else idle += fresh;
                X.swap(Y); r.swap(rt); pk = p1; sum = s1;
            }
        };
        std::vector<int> lost;
        auto count = [&]() { lost.clear(); for (int f = 0; f < m.NB; ++f) { open[f] = size(r, f) > std::max(1e-3*p0, 10.0*tol); if (open[f]) lost.push_back(f); } return !lost.empty(); };
        newton();
        for (int round = 0; round < 4 && count() && 5*int(lost.size()) < m.NB; ++round)
        {
            Y = X;
            for (const int f : lost)
            {
                int g = -1;
                double l = 0;
                for (int h = 0; h < m.NB; ++h) if (!open[h] && m.bpatch[h] == m.bpatch[f])
                {
                    const Vec d = m.bx[h] - m.bx[f];
                    const double s = r13::dot(d, d);
                    if (g < 0 || s < l) { g = h; l = s; }
                }
                const double *from = round % 2 == 0 && g >= 0 ? &X[at(g)] : &X[size_t(m.bown[f])*NV];
                std::copy(from, from + NV, &Y[at(f)]);
            }
            if (!wallRows(Y, rt)) break;
            X.swap(Y); r.swap(rt); pk = largest(r);
            newton();
        }
        if (count())                                    // values that are farther from a solution than the first ones are given up
        {
            Y = X;
            for (const int f : lost) if (size(r, f) > size(r0, f)) std::copy(&X0[at(f)], &X0[at(f)] + NV, &Y[at(f)]);
            if (wallRows(Y, rt) && total(rt) < total(r)) { X.swap(Y); r.swap(rt); pk = largest(r); }
            count();
        }
        unfitted = int(lost.size());
        char s[160];
        std::snprintf(s, sizeof s, "boundary values fitted to the start state: %.2e -> %.2e%s", p0, pk, lost.empty() ? "" : (", " + std::to_string(lost.size()) + " faces without a solution").c_str());
        log(s);
        residual(X, r);
        haveFactor = false;
    }
    bool faceDerivatives(const std::vector<double>& X)
    {
        if (!jacobian(X, false, true)) return false;
        faceInv.resize(size_t(m.NB)*NB2);
        for (int i = 0; i < NE; ++i)
        {
            if (ent[i] < m.N) continue;
            double* D = &faceInv[size_t(ent[i] - m.N)*NB2];
            const real* B = &A[size_t(dp[i])*NB2];
            for (int q = 0; q < NB2; ++q) D[q] = B[q];
            if (!invert(D)) return false;
        }
        return true;
    }
    // J dx = -r between the boundary faces, by sweeps with the blocks on the diagonal; the first sweep alone where they diverge
    bool faceStep(const std::vector<double>& r, std::vector<double>& dx) const
    {
        const size_t nc = size_t(m.N)*NV;
        auto size = [&](const std::vector<double>& a) { double s = 0; for (size_t k = nc; k < n; ++k) s += a[k]*a[k]; return std::sqrt(s); };
        std::vector<double> e(r), first;
        std::fill(dx.begin(), dx.end(), 0.0);
        const double b = size(r);
        double rel = 1;
        for (int its = 0; its < 60 && rel > 1e-3; ++its)
        {
#pragma omp parallel for num_threads(ctl.threads) schedule(static)
            for (int f = 0; f < m.NB; ++f) for (int v = 0; v < NV; ++v)
            {
                const double *D = &faceInv[size_t(f)*NB2 + size_t(v)*NV], *u = &e[nc + size_t(f)*NV];
                double s = 0;
                for (int w = 0; w < NV; ++w) s += D[w]*u[w];
                dx[nc + size_t(f)*NV + v] -= s;
            }
            if (its == 0) first = dx;
#pragma omp parallel for num_threads(ctl.threads) schedule(static)
            for (int i = 0; i < NE; ++i)
            {
                if (ent[i] < m.N) continue;
                double* y = &e[size_t(ent[i])*NV];
                for (int a = 0; a < NV; ++a) y[a] = r[size_t(ent[i])*NV + a];
                for (int k = rp[i]; k < rp[i + 1]; ++k)
                {
                    if (ent[ci[k]] < m.N) continue;
                    const real* B = &A[size_t(k)*NB2];
                    const double* u = &dx[size_t(ent[ci[k]])*NV];
                    for (int a = 0; a < NV; ++a) for (int c = 0; c < NV; ++c) y[a] += double(B[a*NV + c])*u[c];
                }
            }
            rel = size(e)/b;
            if (!(rel < 1e3)) break;
        }
        if (!(rel < 0.5)) dx = first;
        for (size_t k = nc; k < n; ++k) if (!std::isfinite(dx[k])) return false;
        return true;
    }
};

} // namespace r13

#endif
