/*---------------------------------------------------------------------------*\
Application
    momentFoamR13, momentFoamR26

Description
    Steady rarefied gas flow by the nonlinear regularized 13-moment (R13)
    or 26-moment (R26) equations on any OpenFOAM mesh in two or three
    dimensions: walls of any shape with slip and temperature jump, free
    stream, pressure inlets and outlets, planes of symmetry, wedges and
    cyclic patches. One source for two programs: MF_MODEL = 13 or 26
    (../momentFoamR26/Make).

    Input:  constant/momentProperties, system/momentSolution (optional),
            fields rho U T q sigma of the start time (optional; R26: also
            mx my mz R Delta, zero if they are missing).
    Output: rho p T U q sigma (R26: also mx my mz R Delta), forces and heat
            of every patch, and
            postProcessing/<program>/<time>/{patches,surface}.csv.
\*---------------------------------------------------------------------------*/

#include "argList.H"
#include "Time.H"
#include "fvMesh.H"
#include "volFields.H"
#include "columnFvMesh.H"
#include "IOdictionary.H"
#include "OFstream.H"
#include "OSspecific.H"

#include <cstdlib>
#include <unistd.h>

#include "solver.H"
#include "patchWave.H"
#include "convertMesh.H"

using namespace Foam;

#ifndef MF_MODEL
#define MF_MODEL 13
#endif
#if MF_MODEL == 26
#define MF_NAME "momentFoamR26"
enum { MODEL = 100 };                                   // r13::Vars<102>, <103>
#else
#define MF_NAME "momentFoamR13"
enum { MODEL = 0 };                                     // r13::Vars<2>, <3>
#endif

struct Scales { scalar L, p, T, R, rho, a, q; };

template<class Type>
autoPtr<GeometricField<Type, fvPatchField, volMesh>> field(const fvMesh& mesh, const word& name, const dimensionSet& dims, const Type& init, const wordList& types, bool& found)
{
    typedef GeometricField<Type, fvPatchField, volMesh> F;
    IOobject io(name, mesh.time().timeName(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE);
    if (io.typeHeaderOk<F>(true)) { found = true; return autoPtr<F>::New(io, mesh); }
#if OPENFOAM < 2006
    io.readOpt() = IOobject::NO_READ;
#else
    io.readOpt(IOobject::NO_READ);
#endif
    return autoPtr<F>::New(io, mesh, dimensioned<Type>("init", dims, init), types);
}

// the moments that R26 has beyond R13: mx_jk = m_xjk, my, mz, R and Delta as fields
struct Higher
{
    typedef GeometricField<symmTensor, fvPatchField, volMesh> F2;
    typedef GeometricField<scalar, fvPatchField, volMesh> F0;
    autoPtr<F2> m[3], R;
    autoPtr<F0> D;
    bool found = false;
    void read(const fvMesh& mesh, const wordList& types)
    {
        static const char* name[3] = {"mx", "my", "mz"};
        const dimensionSet d3(dimMass/pow3(dimTime)), d4(dimPressure*sqr(dimVelocity));
        for (int i = 0; i < 3; ++i) m[i] = field<symmTensor>(mesh, name[i], d3, Zero, types, found);
        R = field<symmTensor>(mesh, "R", d4, Zero, types, found);
        D = field<scalar>(mesh, "Delta", d4, 0, types, found);
    }
    void write() { for (int i = 0; i < 3; ++i) m[i]->write(); R->write(); D->write(); }
    void constraints(label pi)
    {
        for (int i = 0; i < 3; ++i) m[i]->boundaryFieldRef()[pi].evaluate();
        R->boundaryFieldRef()[pi].evaluate(); D->boundaryFieldRef()[pi].evaluate();
    }
};
// one entity: cell i (pi < 0) or face i of the patch pi
inline void getHigher(r13::State<double>&, const Higher&, label, label, const MeshMap&, const Scales&) {}
inline void putHigher(const r13::State<double>&, Higher&, label, label, const MeshMap&, const Scales&) {}
template<class F> auto at(F& f, label pi, label i) -> decltype(f[i]) { return pi < 0 ? f[i] : f.boundaryField()[pi][i]; }
inline void getHigher(r13::State26<double>& a, const Higher& h, label pi, label i, const MeshMap& map, const Scales& s)
{
    tensor M[3];
    for (int k = 0; k < 3; ++k) M[k] = tensor(at(*h.m[k], pi, i));
    const tensor R(at(*h.R, pi, i));
    for (int k = 0; k < 10; ++k) a.m[k] = M[map.ax[r13::S3I[k]]][3*map.ax[r13::S3J[k]] + map.ax[r13::S3K[k]]]/s.q;
    static const int I[6] = {0, 0, 0, 1, 1, 2}, J[6] = {0, 1, 2, 1, 2, 2};
    for (int k = 0; k < 6; ++k) a.R[k] = R[3*map.ax[I[k]] + map.ax[J[k]]]/(s.p*sqr(s.a));
    a.D = at(*h.D, pi, i)/(s.p*sqr(s.a));
}
inline void putHigher(const r13::State26<double>& a, Higher& h, label pi, label i, const MeshMap& map, const Scales& s)
{
    for (int k = 0; k < 3; ++k)                         // solver direction k
    {
        double t[6];
        for (int j = 0; j < 3; ++j) for (int l = j; l < 3; ++l) t[r13::SY[j][l]] = a.m[r13::SY3[k][j][l]];
        const symmTensor x(map.outS(t)*s.q);
        Higher::F2& f = *h.m[map.ax[k]];
        if (pi < 0) f.primitiveFieldRef()[i] = x; else f.boundaryFieldRef()[pi][i] = x;
    }
    const symmTensor x(map.outS(a.R)*(s.p*sqr(s.a)));
    const scalar d = a.D*s.p*sqr(s.a);
    if (pi < 0) { h.R->primitiveFieldRef()[i] = x; h.D->primitiveFieldRef()[i] = d; }
    else { h.R->boundaryFieldRef()[pi][i] = x; h.D->boundaryFieldRef()[pi][i] = d; }
}

inline void scaleHigher(r13::State<double>&, scalar, scalar) {}
inline void scaleHigher(r13::State26<double>& a, scalar f3, scalar f4)
{
    for (int i = 0; i < 10; ++i) a.m[i] *= f3;
    for (int i = 0; i < 6; ++i) a.R[i] *= f4;
    a.D *= f4;
}

template<int K>
int run(Time& runTime, fvMesh& mesh, const r13::Mesh& md, const MeshMap& map, r13::Problem P, r13::Controls ctl, const Scales& s,
        const dictionary& props, const dictionary& sol, std::vector<double>* result = nullptr);

// R26 starts from the solution of the R13 equations: m, R and Delta from their closure
template<int K> struct FromR13
{
    enum { L = K - 100, NV = r13::Vars<K>::NV, NL = r13::Vars<L>::NV };
    static int solve(Time& runTime, fvMesh& mesh, const r13::Mesh& md, const MeshMap& map, const r13::Problem& P, r13::Controls ctl, const Scales& s,
                     const dictionary& props, const dictionary& sol, std::vector<double>& X)
    {
        ctl.tol = std::max(ctl.tol, 1e-4);
        return run<L>(runTime, mesh, md, map, P, ctl, s, props, sol, &X);
    }
    static void convert(const r13::Mesh& md, const r13::Problem& P, const std::vector<double>& Y, std::vector<double>& X)
    {
        r13::Residual<L, double> res(md, P);
        std::vector<double> R(Y.size());
        if (!res(Y.data(), R.data())) return;
        for (int e = 0; e < md.N + md.NB; ++e)
        {
            const r13::State<double> a = r13::Vars<L>::state(&Y[size_t(e)*NL]);
            const int b = e - md.N;
            r13::Closure<double> c = res.cc[b < 0 ? e : md.bown[b]];
            if (b >= 0 && P.patch[md.bpatch[b]].type == r13::WALL)
            {
                r13::Grad<double> g;
                r13::gradient<L>(&res.Gb[size_t(b)*r13::Vars<L>::DIM*NL], g);
                c = r13::closure(a, g, r13::viscosity(P.mu0, P.omega, a.th), P.wallVariant);
            }
            r13::State26<double> x;
            x.r = a.r; x.th = a.th; x.D = c.D;
            for (int i = 0; i < 3; ++i) { x.u[i] = a.u[i]; x.q[i] = a.q[i]; }
            for (int i = 0; i < 6; ++i) { x.s[i] = a.s[i]; x.R[i] = c.R[i]; }
            for (int i = 0; i < 10; ++i) x.m[i] = c.m[i];
            r13::Vars<K>::put(x, &X[size_t(e)*NV]);
        }
    }
    // the 13 moments of X
    static std::vector<double> lower(const std::vector<double>& X)
    {
        std::vector<double> Y(X.size()/NV*NL);
        for (size_t e = 0; e < X.size()/NV; ++e)
        {
            const r13::State26<double> a = r13::Vars<K>::state(&X[e*NV]);
            r13::State<double> x;
            x.r = a.r; x.th = a.th;
            for (int i = 0; i < 3; ++i) { x.u[i] = a.u[i]; x.q[i] = a.q[i]; }
            for (int i = 0; i < 6; ++i) x.s[i] = a.s[i];
            r13::Vars<L>::put(x, &Y[e*NL]);
        }
        return Y;
    }
};
struct NoR13
{
    static int solve(Time&, fvMesh&, const r13::Mesh&, const MeshMap&, const r13::Problem&, const r13::Controls&, const Scales&, const dictionary&, const dictionary&, std::vector<double>&) { return 1; }
    static void convert(const r13::Mesh&, const r13::Problem&, const std::vector<double>&, std::vector<double>&) {}
    static std::vector<double> lower(const std::vector<double>& X) { return X; }
};
template<> struct FromR13<2> : NoR13 {};
template<> struct FromR13<3> : NoR13 {};

template<int K>
int run(Time& runTime, fvMesh& mesh, const r13::Mesh& md, const MeshMap& map, r13::Problem P, r13::Controls ctl, const Scales& s,
        const dictionary& props, const dictionary& sol, std::vector<double>* result)
{
    typedef r13::Vars<K> Var;
    typedef typename Var::template StateOf<double> St;
    enum { NV = Var::NV, DIM = Var::DIM };
    const polyBoundaryMesh& pbm = mesh.boundaryMesh();
    const label N = md.N, NB = md.NB;

    wordList types(pbm.size(), "calculated");
    forAll(pbm, pi)
        if (polyPatch::constraintType(pbm[pi].type())) types[pi] = pbm[pi].type();
    const dictionary& ini = props.subOrEmptyDict("initial");
    vector U0(Zero);
    scalar p0 = s.p, T0 = s.T;
    for (const r13::PatchData& d : P.patch)
        if (d.type == r13::FREE_STREAM) { p0 = d.p*s.p; T0 = d.T*s.T; U0 = map.out(d.U)*s.a; break; }
    p0 = ini.getOrDefault<scalar>("p", p0);
    T0 = ini.getOrDefault<scalar>("T", T0);
    U0 = ini.getOrDefault<vector>("U", U0);

    bool found = false;
    autoPtr<volScalarField> rho = field<scalar>(mesh, "rho", dimDensity, p0/(s.R*T0), types, found);
    autoPtr<volScalarField> T = field<scalar>(mesh, "T", dimTemperature, T0, types, found);
    autoPtr<volVectorField> U = field<vector>(mesh, "U", dimVelocity, U0, types, found);
    autoPtr<volVectorField> q = field<vector>(mesh, "q", dimMass/pow3(dimTime), Zero, types, found);
    autoPtr<volSymmTensorField> S = field<symmTensor>(mesh, "sigma", dimPressure, Zero, types, found);

    const bool is26 = K > 100;
    Higher higher;
    if (is26) higher.read(mesh, types);

    std::vector<double> X(size_t(N + NB)*NV);
    auto get = [&](double* x, label pi, label i, scalar r, scalar t, const vector& u, const vector& qq, const symmTensor& sg)
    {
        St a;
        const r13::Vec v = map.in(u), w = map.in(qq);
        const tensor g(sg);
        a.r = r/s.rho; a.th = t/s.T;
        for (int i = 0; i < 3; ++i) { a.u[i] = v[i]/s.a; a.q[i] = w[i]/s.q; }
        static const int I[6] = {0, 0, 0, 1, 1, 2}, J[6] = {0, 1, 2, 1, 2, 2};
        for (int k = 0; k < 6; ++k) a.s[k] = g[3*map.ax[I[k]] + map.ax[J[k]]]/s.p;
        getHigher(a, higher, pi, i, map, s);
        Var::put(a, x);
    };
    for (label c = 0; c < N; ++c) get(&X[size_t(c)*NV], -1, c, (*rho)[c], (*T)[c], (*U)[c], (*q)[c], (*S)[c]);
    forAll(map.patchOf, k)
    {
        const label pi = map.patchOf[k];
        forAll(pbm[pi], i)
            get(&X[size_t(N + map.start[k] + i)*NV], pi, i, rho->boundaryField()[pi][i], T->boundaryField()[pi][i], U->boundaryField()[pi][i],
                q->boundaryField()[pi][i], S->boundaryField()[pi][i]);
    }
    if (!is26 || found) Info<< (found ? "start from the fields of time " : "start from a uniform gas, time ") << runTime.timeName() << nl;
    if (is26 && !higher.found && (found || sol.getOrDefault<word>("startFrom", "R13") == "R13"))
    {
        std::vector<double> Y;
        if (found) Y = FromR13<K>::lower(X);
        else
        {
            Info<< "start from the solution of the R13 equations" << nl;
            if (FromR13<K>::solve(runTime, mesh, md, map, P, ctl, s, props, sol, Y)) Info<< "    (not converged)" << nl;
            Info<< nl;
        }
        FromR13<K>::convert(md, P, Y, X);
        found = true;
    }

    // a normal shock as the start state: the stream in front of the plane, the Rankine-Hugoniot state behind it. Above
    // startMach the shock of this Mach number comes first (below)
    auto rhoRatio = [](scalar M) { return 4*sqr(M)/(sqr(M) + 3); };
    auto pRatio = [](scalar M) { return (5*sqr(M) - 1)/4; };
    scalar shockMach = 0, startMach = 0;
    if (!found && ini.found("shock"))
    {
        const dictionary& d = ini.subDict("shock");
        const scalar M = mag(U0)/Foam::sqrt(5.0/3.0*s.R*T0), w = d.getOrDefault<scalar>("thickness", 0)/s.L;
        if (M <= 1) FatalIOErrorInFunction(d) << "the stream is not faster than sound" << exit(FatalIOError);
        shockMach = M; startMach = min(M, sol.getOrDefault<scalar>("startMach", 4));
        const scalar rr = rhoRatio(startMach), pr = pRatio(startMach);
        const r13::Vec n = map.in(U0/mag(U0)), x0 = map.point(d.getOrDefault<vector>("position", vector::zero)), u = map.in(startMach/M*U0/s.a);
        auto start = [&](double* x, const r13::Vec& c)
        {
            const scalar y = (c[0] - x0[0])*n[0] + (c[1] - x0[1])*n[1] + (c[2] - x0[2])*n[2];
            const scalar f = w > 0 ? 0.5*(1 + Foam::tanh(2*y/w)) : (y > 0 ? 1.0 : 0.0);
            const scalar r = 1 + f*(rr - 1), pp = 1 + f*(pr - 1);        // mass flux kept
            St a = Var::state(x);
            a.r = p0/(s.R*T0)/s.rho*r; a.th = T0/s.T*pp/r;
            for (int i = 0; i < 3; ++i) a.u[i] = u[i]/r;
            Var::put(a, x);
        };
        for (label c = 0; c < N; ++c) start(&X[size_t(c)*NV], md.C[c]);
        for (label b = 0; b < NB; ++b) start(&X[size_t(N + b)*NV], md.bx[b]);
        Info<< "    shock at Mach " << startMach << ", density ratio " << rr << ", pressure ratio " << pr << nl;
    }

    bool closed = true;
    for (const r13::PatchData& d : P.patch) if (d.type != r13::WALL) closed = false;
    // a stream faster than sound: gas at rest on the walls at the start, over a layer of the thickness startLayer
    if (!found && !ini.found("shock"))
    {
        const scalar w = ini.getOrDefault<scalar>("startLayer", mag(U0) > 0.7*Foam::sqrt(5.0/3.0*s.R*T0) ? s.L : 0)/s.L;
        std::vector<int> wall;
        for (label b = 0; b < NB; ++b) if (P.patch[md.bpatch[b]].type == r13::WALL) wall.push_back(b);
        if (w > 0 && !wall.empty())
        {
            auto start = [&](double* x, const r13::Vec& c)
            {
                scalar d = GREAT;
                int near = wall[0];
                for (const int b : wall) { const scalar y = r13::mag(c - md.bx[b]); if (y < d) { d = y; near = b; } }
                const r13::PatchData& pd = P.patch[md.bpatch[near]];
                St a = Var::state(x);
                const scalar f = Foam::tanh(d/w), pp = a.r*a.th;
                for (int i = 0; i < 3; ++i) a.u[i] = f*a.u[i];
                a.th = f*a.th + (1 - f)*pd.T;
                a.r = pp/a.th;
                Var::put(a, x);
            };
            for (label c = 0; c < N; ++c) start(&X[size_t(c)*NV], md.C[c]);
            for (label b = 0; b < NB; ++b) start(&X[size_t(N + b)*NV], md.bx[b]);
            Info<< "    gas at rest on the walls, layer of " << w*s.L << nl;
        }
    }

    const bool fixedMass = props.getOrDefault<Switch>("fixedMass", false);        // keep the mass of the start state
    if (closed || fixedMass)
    {
        P.pinCell = 0;
        scalar best = GREAT;
        r13::Vec mid = {{0, 0, 0}};
        for (label c = 0; c < N; ++c) mid = mid + (1.0/N)*md.C[c];
        for (label c = 0; c < N; ++c) { const scalar d = r13::mag(md.C[c] - mid); if (d < best) { best = d; P.pinCell = c; } }
        scalar a = 0, v = 0;
        for (label c = 0; c < N; ++c) { a += md.V[c]*X[size_t(c)*NV]; v += md.V[c]; }
        P.meanRho = fixedMass ? a/v : props.getOrDefault<scalar>("meanDensity", p0/(s.R*T0))/s.rho;
        for (size_t e = 0; e < X.size(); e += NV) X[e] *= P.meanRho*v/a;
        Info<< (fixedMass ? "mass of the start state kept" : "closed domain") << ": mean density " << P.meanRho*s.rho << nl;
    }

    r13::Solver<K> sv(md, P, ctl);
    sv.log = [](const std::string& t) { Info<< "   " << t.c_str() << endl; };
    // Stages on the way to the equations as given: a larger viscosity, a slower stream, first-order dissipation. A body in a
    // stream above startMach (2.5) is brought up to its speed by factors of 1.3, a normal shock above startMach (4) by steps
    // of one Mach number; where a stage fails the step is halved.
    scalarList factors(sol.getOrDefault<scalarList>("viscosityFactors", scalarList(1, 1.0))), eps(1, 0.0);
    if (mag(factors.last() - 1) > SMALL) factors.append(1.0);
    if (P.eps4 > 0 && !found) { eps.setSize(4); eps[0] = 1; eps[1] = 0.3; eps[2] = 0.1; eps[3] = 0; }
    sol.readIfPresent("dissipationStages", eps);
    scalar mach = 0;
    for (const r13::PatchData& d : P.patch)
        if (d.type == r13::FREE_STREAM) mach = max(mach, Foam::sqrt((sqr(d.U[0]) + sqr(d.U[1]) + sqr(d.U[2]))/(5.0/3.0*d.T)));
    const bool shock = shockMach > 0;
    if (!shock) startMach = found || P.eps4 <= 0 ? mach : min(mach, sol.getOrDefault<scalar>("startMach", 2.5));
    if (mag(startMach - mach) < 1e-9*mach) startMach = mach;            // equal but for rounding: then this is the last stage

    struct Stage { scalar mu, eps, mach; };
    const double mu1 = P.mu0;
    const std::vector<r13::PatchData> patch1(P.patch);
    auto set = [&](const Stage& g)
    {
        sv.P.mu0 = mu1*g.mu;
        sv.P.eps2 = g.eps;
        const scalar f = mach > 0 ? g.mach/mach : 1;
        for (size_t k = 0; k < patch1.size(); ++k)
        {
            if (patch1[k].type == r13::FREE_STREAM) for (int i = 0; i < 3; ++i) sv.P.patch[k].U[i] = f*patch1[k].U[i];
            if (patch1[k].type == r13::PRESSURE_OUTLET && shock) sv.P.patch[k].p = patch1[k].p*pRatio(g.mach)/pRatio(shockMach);
        }
    };
    // the state for another speed. Shock: density and pressure in the same place between the values in front and behind
    auto rescaleShock = [&](scalar M1, scalar M2)
    {
        const scalar r1 = p0/(s.R*T0)/s.rho, q1 = p0/s.p, fr = (rhoRatio(M2) - 1)/(rhoRatio(M1) - 1), fp = (pRatio(M2) - 1)/(pRatio(M1) - 1), fs = pRatio(M2)/pRatio(M1);
        scalar a = 0, v = 0;
        for (size_t e = 0; e < X.size(); e += NV)
        {
            St b = Var::state(&X[e]);
            const scalar r = r1 + (b.r - r1)*fr, pp = q1 + (b.r*b.th - q1)*fp, fu = M2/M1*b.r/r;
            b.r = r; b.th = pp/r;
            for (int i = 0; i < 3; ++i) { b.u[i] *= fu; b.q[i] *= fs*M2/M1; }
            scaleHigher(b, fs*M2/M1, fs*sqr(M2/M1));
            for (int i = 0; i < 6; ++i) b.s[i] *= fs;
            Var::put(b, &X[e]);
            const size_t c = e/NV;
            if (c < size_t(N)) { a += md.V[c]*r; v += md.V[c]; }
        }
        if (sv.P.pinCell >= 0) sv.P.meanRho = a/v;
    };
    // body: velocity in proportion to the speed, temperature rise to its square
    auto rescale = [&](scalar f)
    {
        const scalar th0 = T0/s.T;
        for (size_t e = 0; e < X.size(); e += NV)
        {
            St a = Var::state(&X[e]);
            for (int i = 0; i < 3; ++i) { a.u[i] *= f; a.q[i] *= f*f*f; }
            for (int i = 0; i < 6; ++i) a.s[i] *= f*f;
            scaleHigher(a, f*f*f, f*f*f*f);
            a.th = max(th0 + (a.th - th0)*f*f, 0.2*a.th);
            Var::put(a, &X[e]);
        }
    };

    const double t0 = r13::wallTime();
    label time = label(std::lround(runTime.value()));
    // first pseudo-time steps to try: nearly Newton's method, then shorter ones
    scalarList courant(3);
    courant[0] = 1e4; courant[1] = 2; courant[2] = 0.05;
    if (sol.found("courant0")) { courant[0] = sol.get<scalar>("courant0"); courant[1] = 0.1*courant[0]; courant[2] = 0.01*courant[0]; }
    Stage now{factors[0], eps[0], startMach};
    const bool stages = factors.size() + eps.size() > 2 || startMach < mach;
    auto say = [&](const Stage& g)
    {
        Info<< (shock ? "shock at Mach " : "Mach ") << g.mach << ", viscosity times " << g.mu << ", first-order dissipation times " << g.eps;
    };
    // from the state of the stage "now" to the stage g; if it fails the state stays that of "now"
    auto go = [&](const Stage& g, bool first, label tries)
    {
        const std::vector<double> X0(X);
        const scalar mean = sv.P.meanRho;
        const bool end = g.mu == 1 && g.eps == eps.last() && g.mach == mach;
        const double tol = end ? ctl.tol : max(ctl.tol, sol.getOrDefault<scalar>("stageTolerance", g.mach < mach ? 1e-2 : 1e-3));
        if (stages) { Info<< nl << "stage: "; say(g); Info<< endl; }
        set(g);
        bool ok = false;
        do
        {
            for (label i = 0; i < tries && !ok; ++i)
            {
                if (i > 0) Info<< "   again from a Courant number of " << courant[i] << endl;
                X = X0;
                sv.P.meanRho = mean;
                if (!first && g.mach != now.mach) { if (shock) rescaleShock(now.mach, g.mach); else rescale(g.mach/now.mach); }
                ok = sv.solve(X, tol, courant[i]);
            }
        } while (!ok && tries > 1 && sv.switchToDirect());
        if (ok) now = g;
        else if (!first) { X = X0; sv.P.meanRho = mean; set(now); }
        return ok;
    };
    auto climb = [&](scalar e)
    {
        scalar h = 1;                                   // 1: a step of one Mach number (shock) or a factor of 1.3 (body)
        while (now.mach < mach)
        {
            scalar M = shock ? now.mach + h : now.mach*Foam::pow(1.3, h);
            if (M > mach - 1e-6) M = mach;
            if (go(Stage{1, e, M}, false, 1)) h = min(2*h, scalar(1));
            else if ((h /= 2) < 0.06) return false;
        }
        return true;
    };
    if (!shock && startMach < mach) rescale(startMach/mach);
    bool ok = go(now, true, 3);
    const bool begun = ok;
    for (label i = 1; ok && i < factors.size(); ++i) ok = go(Stage{factors[i], eps[0], now.mach}, false, 3);
    for (label i = 1; ok && i < eps.size(); ++i) ok = go(Stage{1, eps[i], now.mach}, false, 3);
    if (ok) ok = climb(eps.last());
    if (!ok && begun) { Info<< nl << "the next stage did not converge: the results are those of the stage "; say(now); Info<< endl; }
    std::vector<double> r;
    sv.residual(X, r);
    const word name(is26 || !MODEL ? MF_NAME : "R13");
    Info<< nl << name << (ok ? " converged: " : " NOT converged: ") << r13::wallTime() - t0 << " s, max|r| " << sv.peak(r)
        << ", " << sv.nJac << " Jacobians (" << sv.tJac << " s), factorisations " << sv.tFac << " s, " << sv.nLin << " linear iterations ("
        << sv.tPre << " s in the preconditioner), " << sv.nRes << " residuals (" << sv.tRes << " s)" << endl;

    if (result) { result->swap(X); return ok ? 0 : 1; }

    // ---- fields
    ++time;
    runTime.setTime(scalar(time), time);
    volScalarField p(IOobject("p", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::NO_WRITE), mesh, dimensionedScalar("p", dimPressure, 0), types);
    auto put = [&](const double* x, label pi, label i, scalar& r_, scalar& t_, vector& u_, vector& q_, symmTensor& s_, scalar& p_)
    {
        const St a = Var::state(x);
        r_ = a.r*s.rho; t_ = a.th*s.T; p_ = a.r*a.th*s.p;
        u_ = map.out(a.u)*s.a; q_ = map.out(a.q)*s.q; s_ = map.outS(a.s)*s.p;
        putHigher(a, higher, pi, i, map, s);
    };
    for (label c = 0; c < N; ++c)
        put(&X[size_t(c)*NV], -1, c, rho->primitiveFieldRef()[c], T->primitiveFieldRef()[c], U->primitiveFieldRef()[c], q->primitiveFieldRef()[c], S->primitiveFieldRef()[c], p.primitiveFieldRef()[c]);
    forAll(map.patchOf, k)
    {
        const label pi = map.patchOf[k];
        forAll(pbm[pi], i)
            put(&X[size_t(N + map.start[k] + i)*NV], pi, i, rho->boundaryFieldRef()[pi][i], T->boundaryFieldRef()[pi][i], U->boundaryFieldRef()[pi][i],
                q->boundaryFieldRef()[pi][i], S->boundaryFieldRef()[pi][i], p.boundaryFieldRef()[pi][i]);
    }
    forAll(pbm, pi)
        if (polyPatch::constraintType(pbm[pi].type()))
        {
            rho->boundaryFieldRef()[pi].evaluate(); T->boundaryFieldRef()[pi].evaluate(); p.boundaryFieldRef()[pi].evaluate();
            U->boundaryFieldRef()[pi].evaluate(); q->boundaryFieldRef()[pi].evaluate(); S->boundaryFieldRef()[pi].evaluate();
            if (is26) higher.constraints(pi);
        }
    rho->write(); T->write(); U->write(); q->write(); S->write(); p.write();
    if (is26) higher.write();

    // ---- loads
    const fileName dir(runTime.path()/"postProcessing"/MF_NAME/runTime.timeName());
    mkDir(dir);
    OFstream pf(dir/"patches.csv"), sf(dir/"surface.csv");
    pf.precision(12); sf.precision(9);
    pf << "patch,area,Fx,Fy,Fz,heat,massFlow" << nl;
    sf << "patch,x,y,z,area,nx,ny,nz,p,tx,ty,tz,q,Ux,Uy,Uz,T" << nl;
    const scalar As = DIM == 2 ? s.L : sqr(s.L);
    Info<< nl << "patches: force of the gas" << (DIM == 2 ? " per unit depth" : "") << ", heat and mass out of the gas" << nl;
    forAll(map.patchOf, k)
    {
        const label pi = map.patchOf[k];
        scalar area = 0, heat = 0, mass = 0;
        vector F(Zero);
        forAll(pbm[pi], i)
        {
            const label b = map.start[k] + i;
            const St a = Var::state(&X[size_t(N + b)*NV]);
            const double* n = md.bn[b].data();
            double t[3];
            for (int d = 0; d < 3; ++d)
                t[d] = a.r*a.th*n[d] + a.s[r13::SY[d][0]]*n[0] + a.s[r13::SY[d][1]]*n[1] + a.s[r13::SY[d][2]]*n[2];
            const vector tr = map.out(t)*s.p, nn = map.out(n), x = pbm[pi].faceCentres()[i];
            // what the wall receives as heat: q_n and the work of the shear stress on the slip
            const r13::PatchData& pd = P.patch[md.bpatch[b]];
            scalar e = r13::dot(a.q, n);
            if (pd.type == r13::WALL)
            {
                const r13::Vec& xb = md.bx[b];
                const double r[3] = {xb[0] - pd.origin[0], xb[1] - pd.origin[1], xb[2] - pd.origin[2]};
                for (int d = 0; d < 3; ++d)
                {
                    const int f = (d + 1) % 3, g = (d + 2) % 3;
                    e += t[d]*(a.u[d] - pd.U[d] - pd.omega[f]*r[g] + pd.omega[g]*r[f]);
                }
            }
            const scalar A = md.bA[b]*As, qn = e*s.q;
            area += A; F += A*tr; heat += A*qn;
            mass += sv.last().bMass[b]*s.rho*s.a*As;
            const vector u = map.out(a.u)*s.a;
            sf << pbm[pi].name() << ',' << x.x() << ',' << x.y() << ',' << x.z() << ',' << A << ',' << nn.x() << ',' << nn.y() << ',' << nn.z()
               << ',' << a.r*a.th*s.p << ',' << tr.x() << ',' << tr.y() << ',' << tr.z() << ',' << qn << ',' << u.x() << ',' << u.y() << ',' << u.z()
               << ',' << a.th*s.T << nl;
        }
        pf << pbm[pi].name() << ',' << area << ',' << F.x() << ',' << F.y() << ',' << F.z() << ',' << heat << ',' << mass << nl;
        Info<< "    " << pbm[pi].name() << ": area " << area << ", force " << F << ", heat " << heat << ", mass flow " << mass << nl;
    }
    Info<< nl << "fields and loads written to time " << runTime.timeName() << nl << "End" << nl << endl;
    return ok ? 0 : 1;
}

int main(int argc, char *argv[])
{
    // Threads that wait should sleep: where other programs run on the same cores, spinning costs several times the work.
    // The OpenMP library reads this before main, so the program starts itself again, once.
    if (!std::getenv("OMP_WAIT_POLICY")) { setenv("OMP_WAIT_POLICY", "passive", 1); execv("/proc/self/exe", argv); }
    argList::addNote("Steady nonlinear R" + std::string(MODEL ? "26" : "13") + " moment equations for rarefied gas flow on any OpenFOAM mesh, two or three dimensions.");
    argList::noParallel();
    argList::addOption("threads", "n", "number of OpenMP threads (default: OMP_NUM_THREADS or all cores)");
    #include "setRootCase.H"
    #include "createTime.H"
    #include "createMesh.H"

    IOdictionary props(IOobject("momentProperties", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE));
    IOdictionary sol(IOobject("momentSolution", runTime.system(), mesh, IOobject::READ_IF_PRESENT, IOobject::NO_WRITE));
    const word model(MODEL ? "R26" : "R13");
    if (props.getOrDefault<word>("model", model) != model) FatalIOErrorInFunction(props) << MF_NAME << " solves the model " << model << " only" << exit(FatalIOError);

    // ---- gas and scales
    const dictionary& gas = props.subDict("gas");
    const dictionary& ref = props.subOrEmptyDict("reference");
    Scales s;
    s.R = gas.getOrDefault<scalar>("gasConstant", 1);
    s.L = ref.getOrDefault<scalar>("length", 1);
    s.p = ref.getOrDefault<scalar>("pressure", 1);
    s.T = ref.getOrDefault<scalar>("temperature", 1);
    s.rho = s.p/(s.R*s.T);
    s.a = Foam::sqrt(s.R*s.T);
    s.q = s.p*s.a;
    r13::Problem P;
    P.omega = gas.getOrDefault<scalar>("viscosityExponent", 1);
    const scalar mu = gas.get<scalar>("viscosity")*Foam::pow(s.T/gas.getOrDefault<scalar>("referenceTemperature", s.T), P.omega);
    P.mu0 = mu/(s.rho*s.a*s.L);
    const vector acc = props.getOrDefault<vector>("acceleration", vector::zero);

    // ---- conditions
    const dictionary& bd = props.subOrEmptyDict("boundary");
    const polyBoundaryMesh& pbm = mesh.boundaryMesh();
    labelList typeOf(pbm.size(), -1);
    HashTable<const dictionary*> dictOf;
    forAll(pbm, pi)
    {
        const dictionary* d = bd.findDict(pbm[pi].name());
        if (polyPatch::constraintType(pbm[pi].type())) continue;
        if (!d) FatalIOErrorInFunction(props) << "no condition for patch " << pbm[pi].name() << " in the sub-dictionary boundary" << exit(FatalIOError);
        const word t(d->get<word>("type"));
        if (t == "wall") typeOf[pi] = r13::WALL;
        else if (t == "pressureInlet") typeOf[pi] = r13::PRESSURE_INLET;
        else if (t == "pressureOutlet") typeOf[pi] = r13::PRESSURE_OUTLET;
        else if (t == "freeStream") typeOf[pi] = r13::FREE_STREAM;
        else FatalIOErrorInFunction(*d) << "type " << t << " of patch " << pbm[pi].name() << ": wall, freeStream, pressureInlet or pressureOutlet" << exit(FatalIOError);
        dictOf.insert(pbm[pi].name(), d);
    }
    MeshMap map;
    r13::Mesh md = convertMesh(mesh, typeOf, s.L, map, props.getOrDefault<scalar>("portSecondCellRatio", 2.5), props.getOrDefault<scalar>("wallSecondCellRatio", 1.5));
    md.finish(props.found("rhieChowArea") ? 1 + props.get<scalar>("rhieChowArea") : props.getOrDefault<word>("rhieChowLength", "faces") == "volume" ? 1 : 0);
    forAll(map.patchOf, k)
    {
        const label pi = map.patchOf[k];
        const dictionary& d = *dictOf[pbm[pi].name()];
        r13::PatchData x;
        x.type = typeOf[pi];
        x.p = d.getOrDefault<scalar>("p", s.p)/s.p;
        x.T = d.getOrDefault<scalar>("T", s.T)/s.T;
        x.chi = d.getOrDefault<scalar>("accommodation", 1);
        const r13::Vec u = map.in(d.getOrDefault<vector>("U", vector::zero)), w = map.in(d.getOrDefault<vector>("omega", vector::zero)), o = map.point(d.getOrDefault<vector>("origin", vector::zero));
        for (int i = 0; i < 3; ++i) { x.U[i] = u[i]/s.a; x.omega[i] = w[i]*s.L/s.a; x.origin[i] = o[i]; }
        if ((map.ax[1] - map.ax[0] + 3) % 3 != 1) for (int i = 0; i < 3; ++i) x.omega[i] = -x.omega[i];     // left-handed axes
        x.relaxed = d.getOrDefault<word>("velocity", "relaxed") == "relaxed";
        P.patch.push_back(x);
        Info<< "patch " << pbm[pi].name() << ": " << d.get<word>("type") << ", " << pbm[pi].size() << " faces" << nl;
    }
    {
        const r13::Vec g = map.in(acc);
        for (int i = 0; i < 3; ++i) P.force[i] = g[i]*s.L/sqr(s.a);
    }
    const word pe = props.getOrDefault<word>("wallPressure", "normal");
    P.tangentialPe = pe == "tangential";
    P.outgoing = props.getOrDefault<word>("wallExtrapolation", "waves") == "waves";
    const word wc = props.getOrDefault<word>("wallConditions", "Maxwell");
    if (wc == "Onsager") P.wall = r13::WallCoefficients::onsager();
    else if (wc != "Maxwell") FatalIOErrorInFunction(props) << "wallConditions " << wc << ": Maxwell or Onsager" << exit(FatalIOError);
    bool supersonic = false;                            // a stream faster than sound: closure, dissipation and start for shocks
    for (const r13::PatchData& d : P.patch)
        if (d.type == r13::FREE_STREAM && sqr(d.U[0]) + sqr(d.U[1]) + sqr(d.U[2]) > 5.0/3.0*d.T) supersonic = true;
    P.rcV = props.getOrDefault<scalar>("rhieChowViscous", 1);
    P.eps4 = sol.getOrDefault<scalar>("dissipation", supersonic ? 1 : 0);
    P.epsS = sol.getOrDefault<scalar>("shockDissipation", 0);
    P.rcK = props.getOrDefault<scalar>("rhieChowKinetic", P.eps4 > 0 ? 0 : 16.0/15.0);
    const word closureName = props.getOrDefault<word>("closure", supersonic ? "R13-2003" : "R13-2013");
    if (!r13::Variant::find(closureName, P.variant))
        FatalIOErrorInFunction(props) << "closure " << closureName << ": R13-2003, R13-2003restricted, R13-2005, R13-2008NSF, R13-2008, R13-2013 or R13-linear" << exit(FatalIOError);
    // products with derivatives of u and theta ask for more conditions at walls than there are: near walls another closure
    const word wallName = props.getOrDefault<word>("wallClosure", P.variant.nsf ? word("R13-linear") : closureName);
    if (!r13::Variant::find(wallName, P.wallVariant)) FatalIOErrorInFunction(props) << "wallClosure " << wallName << " is not known" << exit(FatalIOError);
    P.wallRange = props.getOrDefault<scalar>("wallClosureRange", 3);
    // collision term behind the closure: Maxwell molecules, or the relaxation model of Shakhov
    const word collisions = gas.getOrDefault<word>("collisions", "Maxwell");
    if (collisions == "Shakhov") { P.variant.shakhov(); P.wallVariant.shakhov(); }
    else if (collisions != "Maxwell") FatalIOErrorInFunction(props) << "collisions " << collisions << ": Maxwell or Shakhov" << exit(FatalIOError);
    // R26: the numbers of the closure that depend on the law of scattering, and the conditions for R_tt and R_nn at walls
    if (MODEL)
    {
        const word sc = gas.getOrDefault<word>("scattering", "GuEmerson");
        if (sc == "inversePower5") P.rates.scattering(0.631134);
        else if (sc == "VSS")
        {
            const scalar al = gas.getOrDefault<scalar>("alpha", 2.14);
            P.rates.scattering(8*(al + 1)/((al + 3)*(al + 4)));
        }
        else if (sc != "GuEmerson") FatalIOErrorInFunction(gas) << "scattering " << sc << ": GuEmerson, inversePower5 or VSS" << exit(FatalIOError);
        if (collisions == "Shakhov") P.rates.shakhov();
        P.rates.brackets = props.getOrDefault<label>("testBrackets", 0);
        const word wm = props.getOrDefault<word>("wallMoments", "fluxes");
        P.guEmersonWalls = wm == "GuEmerson";
        if (!P.guEmersonWalls && wm != "fluxes") FatalIOErrorInFunction(props) << "wallMoments " << wm << ": fluxes or GuEmerson" << exit(FatalIOError);
        if (P.guEmersonWalls && md.dim == 3) FatalIOErrorInFunction(props) << "wallMoments GuEmerson is for planar flow" << exit(FatalIOError);
        if (props.found("precursor")) FatalIOErrorInFunction(props) << "the kinetic precursor belongs to the closure of R13" << exit(FatalIOError);
    }
    // a normal shock: the molecules that come back through it, from the kinetic equation (precursor.H)
    if (props.found("precursor"))
    {
        const dictionary& d = props.subDict("precursor");
        for (size_t k = 0; k < P.patch.size(); ++k) if (P.patch[k].type == r13::FREE_STREAM) P.stream = int(k);
        P.kp = std::make_shared<r13::Precursor>();
        P.kp->nv = d.getOrDefault<label>("velocities", 16);
        P.kp->low = d.getOrDefault<scalar>("from", 0.1); P.kp->high = d.getOrDefault<scalar>("to", 0.3); P.kp->width = d.getOrDefault<scalar>("width", 0.5);
        if (P.stream < 0 || !P.kp->find(md, P.patch[P.stream].U))
            FatalIOErrorInFunction(d) << "the kinetic precursor is for a normal shock on one row of cells" << exit(FatalIOError);
        // the paper leaves theta sigma:du out of Delta for the model of Shakhov; for Maxwell molecules all terms are nearer to DSMC
        if (!d.getOrDefault<Switch>("allTerms", collisions == "Maxwell")) P.variant.sD = 0;
        Info<< "returning molecules from the kinetic equation at " << P.kp->nv << " velocities" << nl;
    }
    // walls that meet in a concave edge: p, u_t and theta extrapolated on the faces next to it (cornerFaces layers)
    const label layers = props.getOrDefault<label>("cornerFaces", 2);
    P.jumpFree.assign(md.NB, 0);
    if (layers > 0)
    {
        std::vector<char>& f = P.jumpFree;
        for (int b = 0; b < md.NB; ++b) if (md.corner[b] && P.patch[md.bpatch[b]].chi > 0) f[b] = 1;
        for (label l = 1; l < layers; ++l)
        {
            std::vector<char> g(f);
            for (int b = 0; b < md.NB; ++b) if (f[b]) for (int k = md.tStart[b]; k < md.tStart[b + 1]; ++k) g[md.tIdx[k]] = 1;
            f.swap(g);
        }
        label nc = 0;
        for (const char c : f) nc += c;
        if (nc) Info<< nc << " wall faces next to concave edges" << nl;
    }

    if (wallName != closureName)
    {
        labelHashSet walls;
        forAll(typeOf, pi) if (typeOf[pi] == r13::WALL) walls.insert(pi);
        if (returnReduce(walls.size(), sumOp<label>()))
        {
            const scalarField d(patchWave(mesh, walls).distance()/s.L);
            P.wallDistance.assign(d.begin(), d.end());
        }
    }
    if (MODEL)
        Info<< "R26 equations, phi and psi with C1 " << P.rates.C1 << ", C2 " << P.rates.C2 << ", Y1 " << P.rates.Y1 << ", Y2 " << P.rates.Y2 << ", Y3 " << P.rates.Y3
            << ", " << (P.guEmersonWalls ? "wall conditions of Gu and Emerson" : "wall conditions for the fluxes") << nl;
    else
    {
        Info<< "closure " << closureName;
        if (!P.wallDistance.empty()) Info<< ", at walls " << wallName << " (over " << P.wallRange << " mean free paths)";
        Info<< nl;
    }

    // ---- controls
    r13::Controls ctl;
    ctl.tol = sol.getOrDefault<scalar>("tolerance", 1e-9);
    ctl.maxIter = sol.getOrDefault<label>("maxIter", 400);
    ctl.krylov = sol.getOrDefault<label>("krylovSteps", 0);
    ctl.krylovTol = sol.getOrDefault<scalar>("krylovTolerance", 1e-3);
    ctl.linear = sol.getOrDefault<word>("preconditioner", "auto");
    ctl.phi = sol.getOrDefault<scalar>("phi", 0.5);
    ctl.phiRC = sol.getOrDefault<scalar>("phiRC", 1);
    ctl.compact = sol.getOrDefault<Switch>("compact", true);
    ctl.fill = sol.getOrDefault<label>("fill", -1);
    ctl.coarseCells = sol.getOrDefault<label>("coarseCells", -1);
    ctl.verbose = sol.getOrDefault<Switch>("verbose", true);
    ctl.threads = args.getOrDefault<label>("threads", omp_get_max_threads());

    const scalar lam = P.mu0*Foam::sqrt(constant::mathematical::pi/2);
    Info<< nl << MF_NAME ": " << md.dim << " dimensions, " << md.N << " cells, " << md.NF << " inner faces, " << md.NS << " faces on planes of symmetry, "
        << md.NB << " boundary faces" << nl << "    " << md.nNonOrth << " non-orthogonal faces (up to " << md.maxNonOrth << " degrees), " << md.nSkew
        << " skewed faces (up to " << md.maxSkew << "), " << md.nOffset << " boundary faces whose cells lie beside the normal" << nl
        << "    viscosity " << P.mu0 << " in units of rho0 sqrt(R T0) L: mean free path mu sqrt(pi R T0/2)/p0 = " << lam << " L" << nl << endl;
    return md.dim == 2 ? run<MODEL + 2>(runTime, mesh, md, map, P, ctl, s, props, sol) : run<MODEL + 3>(runTime, mesh, md, map, P, ctl, s, props, sol);
}
