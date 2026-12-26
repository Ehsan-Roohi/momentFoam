/*---------------------------------------------------------------------------*\
  momentFoamR13: r13::Mesh from any OpenFOAM mesh.

  Three dimensions, or planar flow on a mesh one cell thick with empty patches. The patch types of OpenFOAM decide
  about cyclic, symmetryPlane, symmetry and wedge patches (a wedge is solved as a slice between two planes of
  symmetry: flow with axial symmetry, no swirl); all other patches get their condition from momentProperties.
\*---------------------------------------------------------------------------*/
#ifndef R13_CONVERTMESH_H
#define R13_CONVERTMESH_H

#include "fvMesh.H"
#include "emptyPolyPatch.H"
#include "cyclicPolyPatch.H"
#include "symmetryPolyPatch.H"
#include "symmetryPlanePolyPatch.H"
#include "wedgePolyPatch.H"
#include "EdgeMap.H"
#include "mesh.H"

namespace Foam
{

struct MeshMap
{
    label ax[3] = {0, 1, 2};                            // solver direction -> OpenFOAM direction
    scalar L = 1, depth = 1;                            // length scale, thickness of a planar mesh (scaled)
    labelList patchOf;                                  // number of a condition -> OpenFOAM patch
    labelList start;                                    // first boundary face of a condition
    r13::Vec in(const vector& v) const { return r13::Vec{{v[ax[0]], v[ax[1]], v[ax[2]]}}; }
    r13::Vec point(const vector& v) const { return r13::Vec{{v[ax[0]]/L, v[ax[1]]/L, v[ax[2]]/L}}; }
    vector out(const double* v) const { vector r; r[ax[0]] = v[0]; r[ax[1]] = v[1]; r[ax[2]] = v[2]; return r; }
    symmTensor outS(const double* s) const
    {
        static const int S[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
        int back[3];
        for (int i = 0; i < 3; ++i) back[ax[i]] = i;
        return symmTensor(s[S[back[0]][back[0]]], s[S[back[0]][back[1]]], s[S[back[0]][back[2]]],
                          s[S[back[1]][back[1]]], s[S[back[1]][back[2]]], s[S[back[2]][back[2]]]);
    }
};

// typeOf(patch) = r13::PatchType, or -1 where the mesh itself says what the patch is
inline r13::Mesh convertMesh(const fvMesh& mesh, const labelList& typeOf, const scalar L, MeshMap& map, const scalar portRatio, const scalar wallRatio)
{
    using r13::Vec;
    r13::Mesh m;
    const Vector<label>& sd = mesh.solutionD();
    label nd = 0, empty = -1;
    for (direction d = 0; d < 3; ++d) { if (sd[d] == 1) ++nd; else empty = d; }
    if (nd < 2) FatalErrorInFunction << "the mesh has " << nd << " solved direction(s); momentFoamR13 needs two or three" << exit(FatalError);
    m.dim = nd;
    // a wedge has no empty direction but its slice is one cell thick: three dimensions
    if (nd == 2) { map.ax[2] = empty; map.ax[0] = empty == 0 ? 1 : 0; map.ax[1] = empty == 2 ? 1 : 2; }
    map.L = L;
    const pointField& C = mesh.cellCentres();
    const scalarField& V = mesh.cellVolumes();
    const vectorField& Sf = mesh.faceAreas();
    const pointField& Cf = mesh.faceCentres();
    const labelUList& own = mesh.faceOwner();
    const labelUList& nei = mesh.faceNeighbour();
    if (nd == 2) map.depth = mesh.bounds().span()[empty]/L;
    const scalar aS = nd == 2 ? 1.0/(L*L*map.depth) : 1.0/(L*L), vS = nd == 2 ? 1.0/(L*L*L*map.depth) : 1.0/(L*L*L);

    m.N = mesh.nCells();
    m.C.resize(m.N); m.V.resize(m.N);
    for (label c = 0; c < m.N; ++c)
    {
        m.C[c] = map.point(C[c]);
        if (nd == 2) m.C[c][2] = 0;
        m.V[c] = V[c]*vS;
    }
    auto unit = [&](label f) { Vec n = map.in(Sf[f]/mag(Sf[f])); if (nd == 2) n[2] = 0; return n; };
    auto centre = [&](label f) { Vec x = map.point(Cf[f]); if (nd == 2) x[2] = 0; return x; };
    auto addFace = [&](label o, label nb, const Vec& n, scalar A, const Vec& dO, const Vec& dN)     // dO = C_f - C_o, dN = C_n - C_f
    {
        const scalar a = r13::dot(dO, n), b = r13::dot(dN, n);
        if (!(a > 0) || !(b > 0)) FatalErrorInFunction << "a face between the cells " << o << " and " << nb << " does not lie between their centres" << exit(FatalError);
        m.own.push_back(o); m.nei.push_back(nb); m.n.push_back(n); m.A.push_back(A);
        const scalar w = b/(a + b);
        m.w.push_back(w); m.delta.push_back(a + b);
        const Vec d = dO + dN;
        m.d.push_back(d);
        m.off.push_back(dO - (1.0 - w)*d);              // x_i = C_o + (1 - w) d
    };
    for (label f = 0; f < mesh.nInternalFaces(); ++f)
        addFace(own[f], nei[f], unit(f), mag(Sf[f])*aS, centre(f) - m.C[own[f]], m.C[nei[f]] - centre(f));

    const polyBoundaryMesh& pbm = mesh.boundaryMesh();
    label nb = 0;
    labelList bIndex(mesh.nFaces() - mesh.nInternalFaces(), -1);
    labelList first(pbm.size(), -1);
    forAll(pbm, pi)
    {
        const polyPatch& pp = pbm[pi];
        if (isA<emptyPolyPatch>(pp)) continue;
        if (isA<cyclicPolyPatch>(pp))
        {
            const cyclicPolyPatch& cp = refCast<const cyclicPolyPatch>(pp);
            if (!cp.owner()) continue;
            if (!cp.parallel()) FatalErrorInFunction << "patch " << pp.name() << ": only translational cyclic patches" << exit(FatalError);
            const cyclicPolyPatch& cn = cp.neighbPatch();
            forAll(pp, i)
            {
                const label f = pp.start() + i, g = cn.start() + i;
                addFace(own[f], own[g], unit(f), mag(Sf[f])*aS, centre(f) - m.C[own[f]], m.C[own[g]] - centre(g));
            }
            continue;
        }
        if (isA<symmetryPolyPatch>(pp) || isA<symmetryPlanePolyPatch>(pp) || isA<wedgePolyPatch>(pp))
        {
            forAll(pp, i)
            {
                const label f = pp.start() + i, o = own[f];
                const Vec n = unit(f), r = centre(f) - m.C[o];
                const scalar s1 = r13::dot(r, n);
                m.sown.push_back(o); m.sn.push_back(n); m.sA.push_back(mag(Sf[f])*aS); m.ss1.push_back(s1);
                m.soff.push_back(r - s1*n);
            }
            continue;
        }
        if (typeOf[pi] < 0) FatalErrorInFunction << "no condition for patch " << pp.name() << " in constant/momentProperties (boundary)" << exit(FatalError);
        first[pi] = nb;
        map.patchOf.append(pi);
        map.start.append(nb);
        forAll(pp, i) bIndex[pp.start() + i - mesh.nInternalFaces()] = nb++;
    }
    m.NF = m.own.size(); m.NS = m.sown.size(); m.NB = nb;
    m.bown.resize(nb); m.bback.resize(nb); m.bpatch.resize(nb); m.bn.resize(nb); m.bx.resize(nb); m.be1.resize(nb); m.be2.resize(nb);
    m.bA.resize(nb); m.bs1.resize(nb); m.bs2.resize(nb);

    // neighbours of a cell over inner and cyclic faces
    std::vector<std::vector<int>> nbr(m.N);
    for (int f = 0; f < m.NF; ++f) { nbr[m.own[f]].push_back(m.nei[f]); nbr[m.nei[f]].push_back(m.own[f]); }
    struct Term { int i; Vec w, n; };                   // weight of a face value; n not zero: of its mirror image
    std::vector<std::vector<Term>> tw(nb);
    const Vec O = {{0, 0, 0}};
    // edges on planes of symmetry: normal and a point of the plane
    EdgeMap<std::pair<Vec, Vec>> plane;
    forAll(pbm, pi)
        if (isA<symmetryPolyPatch>(pbm[pi]) || isA<symmetryPlanePolyPatch>(pbm[pi]) || isA<wedgePolyPatch>(pbm[pi]))
            forAll(pbm[pi], i)
            {
                const label f = pbm[pi].start() + i;
                for (const edge& e : mesh.faces()[f].edges()) plane.set(e, std::make_pair(unit(f), centre(f)));
            }
    label nFar = 0;
    forAll(map.patchOf, k)
    {
        const label pi = map.patchOf[k];
        const polyPatch& pp = pbm[pi];
        const bool port = typeOf[pi] != r13::WALL;
        forAll(pp, i)
        {
            const label f = pp.start() + i, b = first[pi] + i, o = own[f];
            const Vec n = unit(f), x = centre(f);
            m.bown[b] = o; m.bpatch[b] = k; m.bn[b] = n; m.bx[b] = x; m.bA[b] = mag(Sf[f])*aS;
            const Vec r1 = m.C[o] - x;
            const scalar s1 = -r13::dot(r1, n);
            // second cell of the one-sided normal derivative: within two face steps of the owner, at s2 >= ratio s1 (1.5 s1
            // where there is none), its centre closest to the normal line of the face relative to s2
            label back = -1;
            for (const scalar ratio : {port ? portRatio : wallRatio, scalar(1.5), scalar(1.2)})
            {
                scalar best = GREAT;
                auto test = [&](label c)
                {
                    if (c == o) return;
                    const Vec r = m.C[c] - x;
                    const scalar s2 = -r13::dot(r, n);
                    if (s2 < ratio*s1*(1 - 1e-9)) return;
                    const scalar e = r13::mag(r + s2*n)/s2, score = e + 1e-3*s2/s1;
                    if (score < best - 1e-12 || (mag(score - best) <= 1e-12 && c < back)) { best = score; back = c; }
                };
                // first choice: the cell behind the face of the owner opposite to this one
                {
                    scalar low = 2;
                    label op = -1;
                    for (const label g : mesh.cells()[o])
                    {
                        if (g == f) continue;
                        const vector sg = (own[g] == o ? 1.0 : -1.0)*Sf[g]/mag(Sf[g]);
                        const Vec ng = map.in(sg);
                        if (nd == 2 && mag(ng[2]) > 0.5) continue;
                        const scalar cs = r13::dot(ng, n);
                        if (cs < low) { low = cs; op = g; }
                    }
                    if (op >= 0 && op < mesh.nInternalFaces() && low <= -0.5)
                    {
                        const label c = own[op] == o ? nei[op] : own[op];
                        const Vec r = m.C[c] - x;
                        const scalar s2 = -r13::dot(r, n);
                        if (s2 >= ratio*s1 && r13::mag(r + s2*n) <= 0.5*max(s2, VSMALL)) back = c;
                    }
                }
                if (back >= 0) break;
                for (const int a : nbr[o]) { test(a); for (const int c : nbr[a]) test(c); }
                if (back >= 0) break;
                ++nFar;
            }
            if (back < 0) FatalErrorInFunction << "face " << f << " of patch " << pp.name() << ": no second cell behind its cell; the mesh needs at least two layers of cells at every boundary" << exit(FatalError);
            m.bback[b] = back;
            m.bs1[b] = s1;
            const Vec r2 = m.C[back] - x;
            m.bs2[b] = -r13::dot(r2, n);
            m.be1[b] = r1 + s1*n;
            m.be2[b] = r2 + m.bs2[b]*n;
        }

        // derivative along the wall
        const labelListList& ff = pp.faceFaces();
        const scalar smooth = 0.7;                      // neighbours whose normals enclose less than 45 degrees
        auto sameSurface = [&](label i, label j) { return r13::dot(m.bn[first[pi] + i], m.bn[first[pi] + j]) > smooth; };
        // a face at a plane of symmetry has its own mirror image as a neighbour
        struct Nb { label j; Vec x, n; };
        auto images = [&](label i)
        {
            std::vector<Nb> r;
            const label b = first[pi] + i;
            for (const edge& e : mesh.faces()[pp.start() + i].edges())
            {
                if (!plane.found(e)) continue;
                const std::pair<Vec, Vec>& q = plane[e];
                if (mag(r13::dot(q.first, m.bn[b])) > smooth) continue;
                if (nd == 2 && r13::mag(q.first) < 0.5) continue;
                bool have = false;
                for (const Nb& z : r) have = have || mag(r13::dot(z.n, q.first)) > 0.99;
                if (!have) r.push_back(Nb{i, m.bx[b] - 2*r13::dot(m.bx[b] - q.second, q.first)*q.first, q.first});
            }
            return r;
        };
        if (nd == 2)
        {
            // chains of faces; three-point formula in the arc length, one-sided at the ends
            boolList done(pp.size(), false);
            auto nextOf = [&](label i, label prev, bool fresh)
            {
                for (const label j : ff[i]) if (j != prev && sameSurface(i, j) && (!fresh || !done[j])) return j;
                return label(-1);
            };
            forAll(pp, i0)
            {
                if (done[i0]) continue;
                label s = i0, prev = -1;
                for (label guard = 0; guard < pp.size(); ++guard)
                {
                    const label nx = nextOf(s, prev, false);
                    if (nx < 0 || nx == i0) break;
                    prev = s; s = nx;
                }
                DynamicList<label> ch;
                for (label cur = s, pr = -1; cur >= 0 && !done[cur];)
                {
                    ch.append(cur); done[cur] = true;
                    const label nx = nextOf(cur, pr, true);
                    pr = cur; cur = nx;
                }
                const label n = ch.size();
                const bool closed = n > 3 && sameSurface(ch[0], ch[n - 1]) && [&]() { for (const label j : ff[ch[0]]) if (j == ch[n - 1]) return true; return false; }();
                // the chain with the mirror images of its ends where they lie on a plane of symmetry
                std::vector<Nb> c;
                for (label q = 0; q < n; ++q) c.push_back(Nb{ch[q], m.bx[first[pi] + ch[q]], O});
                label lo = 0;
                if (!closed)
                {
                    const std::vector<Nb> i0 = images(ch[0]), i1 = images(ch[n - 1]);
                    if (n == 1) { for (const Nb& z : i0) { if (z.j >= 0) c.push_back(z); } if (c.size() == 3) { std::swap(c[0], c[1]); lo = 1; } }
                    else
                    {
                        if (!i1.empty()) c.push_back(i1[0]);
                        if (!i0.empty()) { c.insert(c.begin(), i0[0]); lo = 1; }
                    }
                }
                const label nc = c.size();
                auto X = [&](label q) { return c[(q + nc) % nc].x; };
                for (label q = lo; q < lo + n; ++q)
                {
                    const label b = first[pi] + c[q].j;
                    if (nc < 2) continue;
                    if (nc == 2)
                    {
                        Vec t = X(1) - X(0);
                        const scalar l = r13::mag(t);
                        t = (1/l)*t;
                        for (int j = 0; j < 2; ++j) tw[b].push_back(Term{first[pi] + c[j].j, ((j ? 1 : -1)/l)*t, c[j].n});
                        continue;
                    }
                    const label a = closed ? q - 1 : q == 0 ? 0 : q == nc - 1 ? nc - 3 : q - 1;
                    scalar s[3];
                    s[0] = 0; s[1] = r13::mag(X(a + 1) - X(a)); s[2] = s[1] + r13::mag(X(a + 2) - X(a + 1));
                    const scalar x0 = s[q - a];
                    const scalar w[3] = {((x0 - s[1]) + (x0 - s[2]))/((s[0] - s[1])*(s[0] - s[2])), ((x0 - s[0]) + (x0 - s[2]))/((s[1] - s[0])*(s[1] - s[2])),
                                         ((x0 - s[0]) + (x0 - s[1]))/((s[2] - s[0])*(s[2] - s[1]))};
                    Vec t = (closed || (q > 0 && q < nc - 1)) ? X(q + 1) - X(q - 1) : q == 0 ? X(1) - X(0) : X(nc - 1) - X(nc - 2);
                    t = t - r13::dot(t, m.bn[b])*m.bn[b];
                    t = (1/r13::mag(t))*t;
                    for (int j = 0; j < 3; ++j) { const Nb& z = c[(a + j + nc) % nc]; tw[b].push_back(Term{first[pi] + z.j, w[j]*t, z.n}); }
                }
            }
        }
        else
        {
            // least squares in the tangent plane: linear over the edge neighbours where they surround the face, else
            // quadratic over two rings of neighbours
            forAll(pp, i)
            {
                const label b = first[pi] + i;
                const Vec n = m.bn[b];
                Vec e1 = {{0, 0, 0}};
                int a = 0;
                for (int d = 1; d < 3; ++d) if (std::fabs(n[d]) < std::fabs(n[a])) a = d;
                e1[a] = 1; e1 = e1 - n[a]*n; e1 = (1/r13::mag(e1))*e1;
                const Vec e2 = r13::cross(n, e1);
                std::vector<Nb> ring = images(i);
                for (const label j : ff[i]) if (sameSurface(i, j)) ring.push_back(Nb{j, m.bx[first[pi] + j], O});
                auto solveLS = [&](const std::vector<Nb>& js, int nc) -> bool
                {
                    // unknowns: a1 a2 (b11 b12 b22); weights 1/|xi|^2
                    double M[5][5] = {}, I[5][5] = {};
                    std::vector<std::array<double, 5>> row;
                    std::vector<double> wg;
                    double h = 0, top = 0;
                    for (const Nb& z : js) h = std::max(h, r13::mag(z.x - m.bx[b]));
                    for (const Nb& z : js)
                    {
                        const Vec r = z.x - m.bx[b];
                        const double u = r13::dot(r, e1)/h, v = r13::dot(r, e2)/h, w = 1.0/(u*u + v*v + 1e-12);
                        row.push_back({{u, v, 0.5*u*u, u*v, 0.5*v*v}}); wg.push_back(w);
                        for (int p = 0; p < nc; ++p) for (int q = 0; q < nc; ++q) M[p][q] += w*row.back()[p]*row.back()[q];
                    }
                    for (int p = 0; p < nc; ++p) { I[p][p] = 1; top = std::max(top, M[p][p]); }
                    for (int p = 0; p < nc; ++p)
                    {
                        int q = p;
                        for (int s = p + 1; s < nc; ++s) if (std::fabs(M[s][p]) > std::fabs(M[q][p])) q = s;
                        if (!(std::fabs(M[q][p]) > 1e-6*top)) return false;
                        for (int s = 0; s < nc; ++s) { std::swap(M[q][s], M[p][s]); std::swap(I[q][s], I[p][s]); }
                        const double d = 1/M[p][p];
                        for (int s = 0; s < nc; ++s) { M[p][s] *= d; I[p][s] *= d; }
                        for (int s = 0; s < nc; ++s) if (s != p) { const double f = M[s][p]; for (int z = 0; z < nc; ++z) { M[s][z] -= f*M[p][z]; I[s][z] -= f*I[p][z]; } }
                    }
                    Vec sum = O;
                    for (size_t k = 0; k < js.size(); ++k)
                    {
                        double g1 = 0, g2 = 0;
                        for (int q = 0; q < nc; ++q) { g1 += I[0][q]*row[k][q]; g2 += I[1][q]*row[k][q]; }
                        const Vec w = (wg[k]*g1/h)*e1 + (wg[k]*g2/h)*e2;
                        tw[b].push_back(Term{first[pi] + js[k].j, w, js[k].n});
                        sum = sum + w;
                    }
                    tw[b].push_back(Term{b, -1.0*sum, O});
                    return true;
                };
                Vec s = O;
                for (const Nb& z : ring) { const Vec r = z.x - m.bx[b]; s = s + (1/r13::mag(r))*r; }
                const bool around = ring.size() >= 3 && r13::mag(s) < 0.5;      // a missing neighbour leaves a sum near 1
                if (around && solveLS(ring, 2)) continue;
                std::vector<Nb> two(ring);
                auto addNew = [&](const Nb& z)
                {
                    if (r13::mag(z.x - m.bx[b]) < 1e-9) return;
                    for (const Nb& y : two) if (y.j == z.j && r13::mag(y.x - z.x) < 1e-9*r13::mag(z.x - m.bx[b])) return;
                    two.push_back(z);
                };
                for (const Nb& z : ring)
                {
                    if (r13::mag(z.n) > 0) continue;
                    for (const label k : ff[z.j]) if (k != i && sameSurface(i, k)) addNew(Nb{k, m.bx[first[pi] + k], O});
                    for (const Nb& y : images(z.j)) addNew(y);
                }
                if (two.size() >= 5 && solveLS(two, 5)) continue;
                if (ring.size() >= 2 && solveLS(ring, 2)) continue;
                if (two.size() >= 2 && solveLS(two, 2)) continue;
                if (!ring.empty())
                {
                    const Vec r = ring[0].x - m.bx[b];
                    const Vec w = (1/r13::dot(r, r))*(r - r13::dot(r, n)*n);
                    tw[b].push_back(Term{first[pi] + ring[0].j, w, ring[0].n}); tw[b].push_back(Term{b, -1.0*w, O});
                }
            }
        }
    }
    m.tStart.assign(nb + 1, 0);
    for (label b = 0; b < nb; ++b)
    {
        for (const auto& e : tw[b]) { m.tIdx.push_back(e.i); m.tW.push_back(e.w); m.tN.push_back(e.n); }
        m.tStart[b + 1] = m.tIdx.size();
    }

    // concave edges of two walls
    m.corner.assign(nb, 0);
    {
        EdgeMap<DynamicList<label>> at;
        forAll(map.patchOf, k)
        {
            const label pi = map.patchOf[k];
            if (typeOf[pi] != r13::WALL) continue;
            forAll(pbm[pi], i) for (const edge& e : mesh.faces()[pbm[pi].start() + i].edges()) at(e).append(first[pi] + i);
        }
        forAllConstIters(at, it)
        {
            const DynamicList<label>& l = it.val();
            if (l.size() != 2) continue;
            const label a = l[0], b = l[1];
            if (std::fabs(r13::dot(m.bn[a], m.bn[b])) >= 0.5) continue;
            if (r13::dot(m.bx[b] - m.bx[a], m.bn[a]) < 0) m.corner[a] = m.corner[b] = 1;
        }
    }
    if (nFar > 0) Info<< "second cells: " << nFar << " boundary faces with none at the wanted distance" << endl;
    return m;
}

} // namespace Foam

#endif
