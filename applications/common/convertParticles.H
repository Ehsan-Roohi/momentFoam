/*---------------------------------------------------------------------------*\
  momentFoamKinetic: kin::Geometry from an OpenFOAM mesh that convertMesh.H has read, in the same units, with the same axes
  and the same numbers of cells and boundary faces.

  Convex cells with plane faces are the space between the planes of their faces; faces in one plane, as at the edge of a refined region, make one side. Other cells keep
  their faces piece by piece, warped ones as triangles about the face centre, the same for both cells: the cells have to fill the space without a gap, or particles get lost.
\*---------------------------------------------------------------------------*/
#ifndef KIN_CONVERTPARTICLES_H
#define KIN_CONVERTPARTICLES_H

#include "convertMesh.H"
#include "particles.H"

namespace Foam
{

inline kin::Geometry convertParticles(const fvMesh& mesh, const MeshMap& map, const r13::Mesh& m)
{
    using r13::Vec;
    kin::Geometry g;
    const polyBoundaryMesh& pbm = mesh.boundaryMesh();
    forAll(pbm, pi) if (isA<wedgePolyPatch>(pbm[pi])) FatalErrorInFunction << "patch " << pbm[pi].name() << ": particles need a mesh in three dimensions, not a wedge" << exit(FatalError);
    const bool flat = m.dim == 2;
    g.dim = m.dim; g.N = m.N; g.NB = m.NB; g.V = m.V;
    const vectorField& Sf = mesh.faceAreas();
    const pointField &Cf = mesh.faceCentres(), &pts = mesh.points();
    const labelUList &own = mesh.faceOwner(), &nei = mesh.faceNeighbour();
    auto at = [&](const point& x) { Vec r = map.point(x); if (flat) r[2] = 0; return r; };

    labelList first(pbm.size(), -1);
    forAll(map.patchOf, k) first[map.patchOf[k]] = map.start[k];
    // corners of a face: planar the two ends of its trace, else all of them
    auto corners = [&](label f)
    {
        std::vector<Vec> r;
        for (const label q : mesh.faces()[f])
        {
            const Vec x = at(pts[q]);
            bool have = false;
            if (flat) for (const Vec& y : r) have = have || r13::mag(x - y) < 1e-10*(1 + r13::mag(x));
            if (!have) r.push_back(x);
        }
        return r;
    };

    // distances from the edges of a face, within its plane
    auto edges = [&](const std::vector<Vec>& v, const Vec& x, const Vec& n)
    {
        for (size_t i = 0; i < v.size(); ++i)
        {
            const Vec t = v[(i + 1) % v.size()] - v[i];
            Vec e = flat ? t : r13::cross(n, t);
            const double m = r13::mag(e);
            if (!(m > 0)) continue;
            e = ((r13::dot(e, x - v[i]) > 0 ? -1 : 1)/m)*e;
            g.edge.push_back(kin::Geometry::Edge{{e[0], e[1], e[2]}, r13::dot(e, v[i])});
        }
    };

    // distance of the corners of a face from its plane, over its width
    std::vector<scalar> warp(mesh.nFaces(), 0);
    if (!flat) for (label f = 0; f < mesh.nFaces(); ++f)
    {
        const vector n = Sf[f]/mag(Sf[f]);
        for (const label q : mesh.faces()[f]) warp[f] = max(warp[f], mag((pts[q] - Cf[f]) & n)/sqrt(mag(Sf[f])));
    }

    g.start.assign(1, 0); g.sStart.assign(1, 0); g.h.resize(g.N); g.exact.assign(g.N, -1); g.size.assign(g.N, 0);
    scalar worst = 0;
    label together = 0, exact = 0;
    for (label c = 0; c < g.N; ++c)
    {
        double sum = 0, low = GREAT;
        const size_t s0 = g.simplex.size();
        std::vector<kin::Geometry::Side> sides;
        std::vector<label> faces;
        for (const label f : mesh.cells()[c])
        {
            const label pi = f < mesh.nInternalFaces() ? -1 : pbm.whichPatch(f);
            if (pi >= 0 && isA<emptyPolyPatch>(pbm[pi])) continue;
            const Vec n = map.in((own[f] == c ? 1.0 : -1.0)*Sf[f]/mag(Sf[f])), x = at(Cf[f]);
            kin::Geometry::Side s;
            for (int d = 0; d < 3; ++d) { s.n[d] = flat && d == 2 ? 0 : n[d]; s.shift[d] = 0; }
            s.d = s.n[0]*x[0] + s.n[1]*x[1] + s.n[2]*x[2];
            if (pi < 0) { s.kind = 0; s.to = own[f] == c ? nei[f] : own[f]; }
            else if (isA<cyclicPolyPatch>(pbm[pi]))
            {
                const cyclicPolyPatch& cn = refCast<const cyclicPolyPatch>(pbm[pi]).neighbPatch();
                const label o = cn.start() + f - pbm[pi].start();
                const Vec d = at(Cf[o]) - x;
                s.kind = 0; s.to = own[o];
                for (int i = 0; i < 3; ++i) s.shift[i] = d[i];
            }
            else if (first[pi] < 0) { s.kind = 1; s.to = -1; }
            else { s.kind = 2; s.to = first[pi] + f - pbm[pi].start(); }
            sides.push_back(s); faces.push_back(f);
            const double y = s.d - (s.n[0]*m.C[c][0] + s.n[1]*m.C[c][1] + s.n[2]*m.C[c][2]);
            if (y > 0) low = min(low, 2*y);

            const std::vector<Vec> v = corners(f);
            if (flat)
            {
                if (v.size() != 2) FatalErrorInFunction << "face " << f << " of a planar mesh has " << label(v.size()) << " corners in the plane" << exit(FatalError);
                const Vec a = v[0] - m.C[c], b = v[1] - m.C[c];
                sum += 0.5*std::fabs(a[0]*b[1] - a[1]*b[0]);
                g.simplex.push_back({{m.C[c], v[0], v[1], v[1]}}); g.sShare.push_back(sum);
            }
            else for (size_t i = 0; i < v.size(); ++i)
            {
                const Vec a = x - m.C[c], b = v[i] - m.C[c], e = v[(i + 1) % v.size()] - m.C[c];
                sum += std::fabs(r13::dot(a, r13::cross(b, e)))/6;
                g.simplex.push_back({{m.C[c], x, v[i], v[(i + 1) % v.size()]}}); g.sShare.push_back(sum);
            }
        }
        for (size_t i = s0; i < g.sShare.size(); ++i) g.sShare[i] /= sum;
        bool planes = true;                             // is the cell what lies between the planes of its faces
        {
            std::vector<Vec> all;
            for (const label f : faces) { planes = planes && warp[f] < 1e-9; for (const Vec& v : corners(f)) { all.push_back(v); g.size[c] = max(g.size[c], r13::mag(v - all[0])); } }
            for (const auto& s : sides) for (const Vec& v : all) if (s.n[0]*v[0] + s.n[1]*v[1] + s.n[2]*v[2] - s.d > 1e-9*g.size[c]) planes = false;
        }
        if (!planes)
        {
            ++exact;
            g.exact[c] = g.split.size();
            for (size_t i = 0; i < sides.size(); ++i)
            {
                const std::vector<Vec> v = corners(faces[i]);
                const Vec x = at(Cf[faces[i]]), n = {{sides[i].n[0], sides[i].n[1], sides[i].n[2]}};
                const bool whole = warp[faces[i]] < 1e-9;
                Vec all = {{0, 0, 0}};                    // the corners run round the face one way: outward or inward for all of its triangles
                for (size_t j = 0; j < v.size(); ++j) all = all + r13::cross(v[j] - x, v[(j + 1) % v.size()] - x);
                const double way = r13::dot(all, n) > 0 ? 1 : -1;
                for (size_t j = 0; j < (whole ? 1 : v.size()); ++j)
                {
                    kin::Geometry::Part q;
                    q.s = sides[i]; q.e0 = g.edge.size(); q.last = false;
                    if (whole) edges(v, x, n);
                    else
                    {
                        const Vec &a = v[j], &b = v[(j + 1) % v.size()];
                        Vec k = r13::cross(a - x, b - x);
                        const double m = r13::mag(k);
                        if (!(m > 1e-12*sqr(g.size[c]))) continue;
                        k = (way/m)*k;
                        for (int d = 0; d < 3; ++d) q.s.n[d] = k[d];
                        q.s.d = r13::dot(k, x);
                        edges({x, a, b}, (1.0/3)*(x + a + b), k);
                    }
                    q.e1 = g.edge.size();
                    g.split.push_back(q);
                }
            }
            g.split.back().last = true;
            // planes through the innermost corners of the faces: what lies between them lies in the cell, and a particle that ends there needs no search
            const Vec x = m.C[c];
            bool core = true;
            for (size_t i = 0; i < sides.size(); ++i)
            {
                kin::Geometry::Side& s = sides[i];
                s.kind = 1; s.to = -1;
                for (const Vec& v : corners(faces[i])) s.d = min(s.d, s.n[0]*v[0] + s.n[1]*v[1] + s.n[2]*v[2]);
                core = core && s.n[0]*x[0] + s.n[1]*x[1] + s.n[2]*x[2] < s.d;
            }
            if (!core) { sides.resize(1); for (int d = 0; d < 3; ++d) sides[0].n[d] = 0; sides[0].d = -1; }
            g.side.insert(g.side.end(), sides.begin(), sides.end());
        }
        else for (size_t i = 0; i < sides.size(); ++i)
        {
            if (faces[i] < 0) continue;
            std::vector<size_t> same(1, i);
            for (size_t j = i + 1; j < sides.size(); ++j)
            {
                const auto &a = sides[i], &b = sides[j];
                bool plane = faces[j] >= 0 && a.n[0]*b.n[0] + a.n[1]*b.n[1] + a.n[2]*b.n[2] > 0.9;
                if (plane) for (const Vec& v : corners(faces[j])) plane = plane && mag(a.n[0]*v[0] + a.n[1]*v[1] + a.n[2]*v[2] - a.d) < 1e-9*g.size[c];
                if (plane) same.push_back(j);
            }
            if (same.size() == 1) { g.side.push_back(sides[i]); continue; }
            // the plane that cuts off least of the cell stands for all
            kin::Geometry::Side a = sides[i];
            for (size_t j : same) if (sides[j].d > a.d) a = sides[j];
            a.kind = 3; a.to = g.split.size();
            for (size_t j : same)
            {
                kin::Geometry::Part q;
                q.s = sides[j]; q.e0 = g.edge.size();
                edges(corners(faces[j]), at(Cf[faces[j]]), Vec{{a.n[0], a.n[1], a.n[2]}});
                q.e1 = g.edge.size(); q.last = j == same.back();
                g.split.push_back(q);
                faces[j] = -1;
            }
            g.side.push_back(a);
            ++together;
        }
        worst = max(worst, mag(sum/g.V[c] - 1));
        g.h[c] = low;
        g.start.push_back(g.side.size()); g.sStart.push_back(g.simplex.size());
    }
    if (exact) Info<< "cells with warped faces or not convex: " << exact << nl;
    if (together) Info<< "sides of cells with several faces: " << together << nl;
    if (worst > 1e-3) Info<< "cells with curved faces: volumes from the flat pieces differ by up to " << 100*worst << " %" << nl;

    g.bCell = m.bown; g.bPatch = m.bpatch; g.bn = m.bn; g.bx = m.bx; g.bA = m.bA;
    g.fStart.assign(1, 0);
    forAll(map.patchOf, k)
    {
        const polyPatch& pp = pbm[map.patchOf[k]];
        forAll(pp, i)
        {
            const label f = pp.start() + i;
            const std::vector<Vec> v = corners(f);
            const Vec x = at(Cf[f]);
            const size_t s0 = g.piece.size();
            double sum = 0;
            if (flat) { g.piece.push_back({{v[0], v[1], v[1]}}); g.fShare.push_back(sum = 1); }
            else for (size_t j = 0; j < v.size(); ++j)
            {
                const Vec &a = v[j], &b = v[(j + 1) % v.size()];
                sum += 0.5*r13::mag(r13::cross(a - x, b - x));
                g.piece.push_back({{x, a, b}}); g.fShare.push_back(sum);
            }
            for (size_t j = s0; j < g.fShare.size(); ++j) g.fShare[j] /= sum;
            g.fStart.push_back(g.piece.size());
        }
    }
    return g;
}

} // namespace Foam

#endif
