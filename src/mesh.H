/*---------------------------------------------------------------------------*\
  momentFoam: what the solver needs of a finite-volume mesh, free of OpenFOAM.

  Any polyhedral mesh. Interior faces (pairs of cyclic faces among them), faces on planes of symmetry, and boundary
  faces that carry their own thirteen unknowns (walls, free stream, pressure ports).
\*---------------------------------------------------------------------------*/
#ifndef R13_MESH_H
#define R13_MESH_H

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace r13
{

struct Vec
{
    double v[3];
    double& operator[](int i) { return v[i]; }
    double operator[](int i) const { return v[i]; }
    const double* data() const { return v; }
};
inline Vec operator+(const Vec& a, const Vec& b) { return {{a[0] + b[0], a[1] + b[1], a[2] + b[2]}}; }
inline Vec operator-(const Vec& a, const Vec& b) { return {{a[0] - b[0], a[1] - b[1], a[2] - b[2]}}; }
inline Vec operator*(double k, const Vec& a) { return {{k*a[0], k*a[1], k*a[2]}}; }
inline double dot(const Vec& a, const Vec& b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
inline double mag(const Vec& a) { return std::sqrt(dot(a, a)); }
inline Vec cross(const Vec& a, const Vec& b) { return {{a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]}}; }

enum PatchType { WALL = 0, PRESSURE_INLET, PRESSURE_OUTLET, FREE_STREAM, KINETIC_INLET, VACUUM };

struct Mesh
{
    int dim = 3;                                        // 2: planar flow in the directions 0 and 1
    int N = 0, NF = 0, NS = 0, NB = 0;
    std::vector<Vec> C;                                 // cells
    std::vector<double> V;
    std::vector<int> own, nei;                          // interior faces
    std::vector<Vec> n, d, off;                         //   normal owner -> neighbour, C_N - C_P, C_f - x_i (skewness)
    std::vector<double> A, w, delta;                    //   area, weight of the owner, d.n
    std::vector<int> sown;                              // symmetry faces
    std::vector<Vec> sn, soff;                          //   outward normal, C_f - foot of the owner's normal
    std::vector<double> sA, ss1;                        //   area, distance of the owner from the plane
    bool thin = false;
    std::vector<char> sThin;                            //   the owner lies between two planes (wedge, one cell across)
    std::vector<int> bown, bback, bpatch;               // boundary faces with unknowns
    std::vector<Vec> bn, bx, be1, be2;                  //   outward normal, centre, offsets of owner and second cell from the normal
    std::vector<double> bA, bs1, bs2;
    std::vector<int> tStart, tIdx;                      //   gradient along the wall: sum_k tW[k] F[tIdx[k]]
    std::vector<Vec> tW, tN;                            //   tN not zero: the mirror image of F[tIdx[k]] at a plane with this normal
    std::vector<char> corner;                           //   touches a concave edge of two walls

    // derived by finish()
    std::vector<int> cStart;                            // faces of a cell: kind 0 owner, 1 neighbour, 2 symmetry, 3 boundary
    std::vector<int> cKind, cFace;
    std::vector<Vec> cG;                                // least-squares weights: G = sum_k cG[k] (U_k - U_c)
    std::vector<double> hc2;                            // V/sum(A/delta): the inverse diagonal of the momentum balance is hc2/mu
    double maxNonOrth = 0, maxSkew = 0;
    int nNonOrth = 0, nSkew = 0, nOffset = 0;

    int other(int c, int k) const { return cKind[k] == 0 ? nei[cFace[k]] : cKind[k] == 1 ? own[cFace[k]] : -1; }

    // rc: 0 from the faces, 1 V^(2/dim)/4 as in momentFoam2, > 1: the value itself (tests)
    void finish(double rc = 0)
    {
        std::vector<int> cnt(N + 1, 0);
        for (int f = 0; f < NF; ++f) { ++cnt[own[f] + 1]; ++cnt[nei[f] + 1]; }
        for (int f = 0; f < NS; ++f) ++cnt[sown[f] + 1];
        for (int b = 0; b < NB; ++b) ++cnt[bown[b] + 1];
        for (int c = 0; c < N; ++c) cnt[c + 1] += cnt[c];
        cStart = cnt;
        cKind.resize(cStart[N]); cFace.resize(cStart[N]); cG.resize(cStart[N]);
        std::vector<int> at(cStart.begin(), cStart.end() - 1);
        auto add = [&](int c, int kind, int f) { cKind[at[c]] = kind; cFace[at[c]++] = f; };
        for (int f = 0; f < NF; ++f) { add(own[f], 0, f); add(nei[f], 1, f); }
        for (int f = 0; f < NS; ++f) add(sown[f], 2, f);
        for (int b = 0; b < NB; ++b) add(bown[b], 3, b);

        sThin.assign(NS, 0);
        for (int f = 0; f < NS; ++f)
            for (int k = cStart[sown[f]]; k < cStart[sown[f] + 1]; ++k)
                if (cKind[k] == 2) { const Vec &a = sn[f], &b = sn[cFace[k]]; if (a[0]*b[0] + a[1]*b[1] + a[2]*b[2] < -0.9) { sThin[f] = 1; thin = true; } }
        hc2.assign(N, 0.0);
        for (int c = 0; c < N; ++c)
        {
            double M[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, S = 0;
            std::vector<Vec> x;
            for (int k = cStart[c]; k < cStart[c + 1]; ++k)
            {
                const int f = cFace[k];
                Vec r;
                switch (cKind[k])
                {
                    case 0: r = d[f]; S += A[f]/delta[f]; break;
                    case 1: r = -1.0*d[f]; S += A[f]/delta[f]; break;
                    case 2: r = 2.0*ss1[f]*sn[f]; S += 0.5*sA[f]/ss1[f]; break;
                    default: r = bx[f] - C[c]; S += bA[f]/bs1[f];
                }
                if (dim == 2) r[2] = 0;
                x.push_back(r);
                const double wg = 1.0/dot(r, r);
                for (int i = 0; i < dim; ++i) for (int j = 0; j < dim; ++j) M[i][j] += wg*r[i]*r[j];
            }
            hc2[c] = rc == 0 ? V[c]/S : rc == 1 ? std::pow(V[c], 2.0/dim)/4.0 : rc - 1.0;
            double I[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
            const double tr = M[0][0] + M[1][1] + M[2][2];
            if (dim == 2)
            {
                const double D = M[0][0]*M[1][1] - M[0][1]*M[1][0];
                if (!(D > 1e-10*tr*tr)) throw std::runtime_error("cell " + std::to_string(c) + ": its neighbours do not span the plane");
                I[0][0] = M[1][1]/D; I[1][1] = M[0][0]/D; I[0][1] = I[1][0] = -M[0][1]/D;
            }
            else
            {
                const double D = M[0][0]*(M[1][1]*M[2][2] - M[1][2]*M[2][1]) - M[0][1]*(M[1][0]*M[2][2] - M[1][2]*M[2][0])
                               + M[0][2]*(M[1][0]*M[2][1] - M[1][1]*M[2][0]);
                if (!(D > 1e-12*tr*tr*tr)) throw std::runtime_error("cell " + std::to_string(c) + ": its neighbours do not span the space");
                for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
                {
                    const int a = (j + 1)%3, b = (j + 2)%3, e = (i + 1)%3, g = (i + 2)%3;
                    I[i][j] = (M[a][e]*M[b][g] - M[a][g]*M[b][e])/D;
                }
            }
            for (size_t k = 0; k < x.size(); ++k)
            {
                const Vec& r = x[k];
                const double wg = 1.0/dot(r, r);
                Vec g;
                for (int i = 0; i < 3; ++i) g[i] = wg*(I[i][0]*r[0] + I[i][1]*r[1] + I[i][2]*r[2]);
                cG[cStart[c] + k] = g;
            }
        }
        const double tol = 1e-9;
        nNonOrth = nSkew = nOffset = 0; maxNonOrth = maxSkew = 0;
        for (int f = 0; f < NF; ++f)
        {
            const double dl = mag(d[f]);
            if (mag(d[f] - delta[f]*n[f]) > tol*dl)
            {
                ++nNonOrth;
                maxNonOrth = std::max(maxNonOrth, std::acos(std::min(1.0, delta[f]/dl))*45.0/std::atan(1.0));
            }
            else d[f] = delta[f]*n[f];
            if (mag(off[f]) > tol*dl) { ++nSkew; maxSkew = std::max(maxSkew, mag(off[f])/dl); }
            else off[f] = Vec{{0, 0, 0}};
        }
        for (int f = 0; f < NS; ++f) if (!(mag(soff[f]) > tol*ss1[f])) soff[f] = Vec{{0, 0, 0}};
        for (int b = 0; b < NB; ++b)
        {
            if (!(mag(be1[b]) > tol*bs1[b])) be1[b] = Vec{{0, 0, 0}};
            if (!(mag(be2[b]) > tol*bs2[b])) be2[b] = Vec{{0, 0, 0}};
            if (mag(be1[b]) + mag(be2[b]) > 0) ++nOffset;
        }
    }
};

class InletLayer;                                       // layer.H

struct PatchData
{
    int type = WALL;
    double p = 1.0, T = 1.0, chi = 1.0;                 // pressure; temperature (theta = R T); accommodation
    double U[3] = {0, 0, 0};                            // wall velocity at the origin or stream velocity
    double omega[3] = {0, 0, 0}, origin[3] = {0, 0, 0}; // rotating walls: U + omega x (x - origin)
    double gradT[3] = {0, 0, 0};                        // wall temperature T + gradT.(x - origin)
    double wallT(const Vec& x) const { return T + gradT[0]*(x[0] - origin[0]) + gradT[1]*(x[1] - origin[1]) + gradT[2]*(x[2] - origin[2]); }
    bool relaxed = false;                               // pressure outlet: u_t free as well
    bool fast() const { return U[0]*U[0] + U[1]*U[1] + U[2]*U[2] > 5.0/3.0*T; }      // a stream faster than sound
    std::shared_ptr<const InletLayer> layer;            // kinetic inlet: the gas behind it from the kinetic equation; none: closed relations
};

} // namespace r13

#endif
