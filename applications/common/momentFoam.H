/*---------------------------------------------------------------------------*\
  What momentFoamR13 and momentFoamR26 share: reading of the case, start state, stages on the way to the solution, fields
  and loads. The programs differ in the equations M (r13::Model, r26::Model); momentFoamR26 solves the R13 equations first
  and starts from their solution.
\*---------------------------------------------------------------------------*/
#ifndef MOMENT_FOAM_H
#define MOMENT_FOAM_H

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
#include "residual26.H"
#include "realizability.H"
#include "patchWave.H"
#include "convertMesh.H"

using namespace Foam;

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

// what the start state is. shockMach: of a normal shock, else 0; startMach, bodyMach: where the way of a shock and of a body begins
// (bodyMach: not above the speed asked for, unless exactly is set). stronger: the first stage has that many times the first-order
// dissipation of the next one, if it is above 1
struct Start { bool found; scalar shockMach, startMach, p0, th0, bodyMach; bool exactly; scalar stronger; };

// moments beyond stress and heat flux, for another speed: in proportion to p theta^(1/2) (m) and p theta (R, Delta)
inline void scaleHigher(r13::State<double>&, double, double) {}
inline void scaleHigher(r26::State<double>& a, double fm, double fr)
{
    for (int i = 0; i < 10; ++i) a.m[i] *= fm;
    for (int i = 0; i < 6; ++i) a.R[i] *= fr;
    a.D *= fr;
}

// Stages on the way to the equations as given: a larger viscosity, a slower stream, first-order dissipation. A body in a
// stream above startMach (2.5) is brought up to its speed by factors of 1.3, a normal shock above startMach (4) by steps
// of one Mach number; where a stage fails the step is halved. startMach may lie above the speed of the body: then the way
// goes down.
template<int DIM, class M> class Way
{
public:
    typedef typename M::template Vars<DIM> Var;
    enum { NV = Var::NV };
    struct Stage { scalar mu, eps, mach; };

    const r13::Mesh& md;
    r13::Solver<DIM, M> sv;
    r13::Controls ctl;
    Start st;
    const dictionary& sol;
    scalar mach, startMach;                             // of the stream; where it starts
    bool shock, inlet;                                  // inlet: a kinetic one
    Stage now;
    double mu1;
    std::vector<r13::PatchData> patch1;
    scalarList factors, eps, courant;
    bool stages;
    bool brief;                                         // give a stage up early where a smaller step can follow
    std::vector<double> slow;                           // solution of the first stage: at the speed startMach, with first-order dissipation
    scalar slowMean;

    Way(const r13::Mesh& mesh, const typename M::Problem& P, const r13::Controls& c, const Start& start, const dictionary& d)
    :
        md(mesh), sv(mesh, P, c), ctl(c), st(start), sol(d), mach(0), startMach(start.startMach), shock(start.shockMach > 0), inlet(false), mu1(P.mu0), patch1(P.patch),
        factors(d.getOrDefault<scalarList>("viscosityFactors", scalarList(1, 1.0))), eps(1, 0.0), courant(3), brief(false), slowMean(1)
    {
        sv.log = [](const std::string& t) { Info<< "   " << t.c_str() << endl; };
        if (mag(factors.last() - 1) > SMALL) factors.append(1.0);
        if (P.eps4 > 0 && !st.found) { eps.setSize(4); eps[0] = 1; eps[1] = 0.3; eps[2] = 0.1; eps[3] = 0; }
        for (const r13::PatchData& p : P.patch) if (p.type == r13::KINETIC_INLET) inlet = true;
        sol.readIfPresent("dissipationStages", eps);
        if (st.stronger > 1)
        {
            scalarList e(1, st.stronger*eps[0]);
            e.append(eps);
            eps = e;
        }
        for (const r13::PatchData& p : P.patch)
            if (p.type == r13::FREE_STREAM || p.type == r13::KINETIC_INLET) mach = max(mach, Foam::sqrt((sqr(p.U[0]) + sqr(p.U[1]) + sqr(p.U[2]))/(5.0/3.0*p.T)));
        if (!shock) startMach = st.found || P.eps4 <= 0 || inlet ? mach : st.exactly ? st.bodyMach : sol.found("startMach") ? sol.get<scalar>("startMach") : min(mach, st.bodyMach);
        if (mag(startMach - mach) < 1e-9*mach) startMach = mach;        // equal but for rounding: then this is the last stage
        // first pseudo-time steps to try: nearly Newton's method, then shorter ones
        courant[0] = 1e4; courant[1] = 2; courant[2] = 0.05;
        if (inlet && !st.found) { courant[0] = 2; courant[1] = 0.2; courant[2] = 0.02; }     // gas that is far from the solution at the start
        if (sol.found("courant0")) { courant[0] = sol.get<scalar>("courant0"); courant[1] = 0.1*courant[0]; courant[2] = 0.01*courant[0]; }
        now = Stage{factors[0], eps[0], startMach};
        stages = factors.size() + eps.size() > 2 || startMach != mach;
    }

    static scalar rhoRatio(scalar Ma) { return 4*sqr(Ma)/(sqr(Ma) + 3); }           // Rankine and Hugoniot
    static scalar pRatio(scalar Ma) { return (5*sqr(Ma) - 1)/4; }

    void set(const Stage& g)
    {
        sv.P.mu0 = mu1*g.mu;
        sv.P.eps2 = g.eps;
        const scalar f = mach > 0 ? g.mach/mach : 1;
        for (size_t k = 0; k < patch1.size(); ++k)
        {
            if (patch1[k].type == r13::FREE_STREAM) for (int i = 0; i < 3; ++i) sv.P.patch[k].U[i] = f*patch1[k].U[i];
            if (patch1[k].type == r13::PRESSURE_OUTLET && shock) sv.P.patch[k].p = patch1[k].p*pRatio(g.mach)/pRatio(st.shockMach);
        }
    }

    // the state for another speed. Shock: density and pressure in the same place between the values in front and behind
    void rescaleShock(std::vector<double>& X, scalar M1, scalar M2)
    {
        const scalar r1 = st.p0/st.th0, q1 = st.p0, fr = (rhoRatio(M2) - 1)/(rhoRatio(M1) - 1), fp = (pRatio(M2) - 1)/(pRatio(M1) - 1), fs = pRatio(M2)/pRatio(M1);
        scalar a = 0, v = 0;
        for (size_t e = 0; e < X.size(); e += NV)
        {
            auto b = Var::state(&X[e]);
            const scalar r = r1 + (b.r - r1)*fr, pp = q1 + (b.r*b.th - q1)*fp, fu = M2/M1*b.r/r;
            b.r = r; b.th = pp/r;
            for (int i = 0; i < 3; ++i) { b.u[i] *= fu; b.q[i] *= fs*M2/M1; }
            for (int i = 0; i < 6; ++i) b.s[i] *= fs;
            scaleHigher(b, fs*M2/M1, fs*sqr(M2/M1));
            Var::put(b, &X[e]);
            const size_t c = e/NV;
            if (c < size_t(md.N)) { a += md.V[c]*r; v += md.V[c]; }
        }
        if (sv.P.pinCell >= 0) sv.P.meanRho = a/v;
    }
    // body: velocity in proportion to the speed, temperature rise to its square
    void rescaleBody(std::vector<double>& X, scalar f) const
    {
        for (size_t e = 0; e < X.size(); e += NV)
        {
            auto a = Var::state(&X[e]);
            for (int i = 0; i < 3; ++i) { a.u[i] *= f; a.q[i] *= f*f*f; }
            for (int i = 0; i < 6; ++i) a.s[i] *= f*f;
            scaleHigher(a, f*f*f, pow4(f));
            a.th = max(st.th0 + (a.th - st.th0)*f*f, 0.2*a.th);
            Var::put(a, &X[e]);
        }
    }

    void say(const Stage& g) const
    {
        Info<< (shock ? "shock at Mach " : "Mach ") << g.mach << ", viscosity times " << g.mu << ", first-order dissipation times " << g.eps;
    }

    // from the state of the stage "now" to the stage g; if it fails the state stays that of "now"
    bool stage(std::vector<double>& X, const Stage& g, bool first, label tries)
    {
        const std::vector<double> X0(X);
        const scalar mean = sv.P.meanRho;
        const bool end = g.mu == 1 && g.eps == eps.last() && g.mach == mach;
        const double tol = end ? ctl.tol : max(ctl.tol, sol.getOrDefault<scalar>("stageTolerance", g.mach != mach ? 1e-2 : 1e-3));
        if (stages) { Info<< nl << M::name() << " stage: "; say(g); Info<< endl; }
        set(g);
        // of the stages of R26 that converged none took more than 41 iterations or a Courant number below 14
        sv.ctl.maxIter = brief && tries == 1 ? min(ctl.maxIter, 45) : ctl.maxIter;
        sv.ctl.leastStep = brief && tries == 1 ? 3 : 1e-5;
        bool ok = false;
        do
        {
            for (label i = 0; i < tries && !ok; ++i)
            {
                sv.fitWalls = i != 1 || sv.unfitted == 0;               // the second try without the fit, if that has left faces out
                if (i > 0) Info<< "   again from a Courant number of " << courant[i] << (sv.fitWalls ? "" : ", boundary values as they were") << endl;
                X = X0;
                sv.P.meanRho = mean;
                if (!first && g.mach != now.mach) { if (shock) rescaleShock(X, now.mach, g.mach); else rescaleBody(X, g.mach/now.mach); }
                ok = sv.solve(X, tol, courant[i]);
            }
        } while (!ok && tries > 1 && sv.switchToDirect());
        if (ok) now = g;
        else if (!first) { X = X0; sv.P.meanRho = mean; set(now); }
        return ok;
    }

    bool climb(std::vector<double>& X, scalar e)
    {
        scalar h = 1;                                   // 1: a step of one Mach number (shock) or a factor of 1.3 (body)
        while (now.mach != mach)
        {
            const scalar d = now.mach < mach ? h : -h;
            scalar Ma = shock ? now.mach + d : now.mach*Foam::pow(1.3, d);
            if (d > 0 ? Ma > mach - 1e-6 : Ma < mach + 1e-6) Ma = mach;
            if (stage(X, Stage{1, e, Ma}, false, 1)) h = min(2*h, scalar(1));
            else if ((h /= 2) < 0.06) return false;
        }
        return true;
    }

    // from the first stage on: less dissipation, where a step fails by smaller steps, then up to the speed asked for
    bool rest(std::vector<double>& X)
    {
        for (label i = 1; i < eps.size(); ++i)
        {
            scalar e = eps[i];
            label cuts = 0;
            while (now.eps != eps[i])
            {
                if (stage(X, Stage{1, e, now.mach}, false, 1)) e = eps[i];
                else if (++cuts > 6) return false;
                else e = 0.5*(now.eps + e);
            }
        }
        return climb(X, eps.last());
    }

    // the first stage: at the speed startMach, with first-order dissipation where there are stages of it
    bool begin(std::vector<double>& X, label tries = 3)
    {
        if (!shock && startMach != mach) rescaleBody(X, startMach/mach);
        bool ok = stage(X, now, true, tries);
        for (label i = 1; ok && i < factors.size(); ++i) ok = stage(X, Stage{factors[i], eps[0], now.mach}, false, 3);
        if (ok && (eps.size() > 1 || startMach != mach)) { slow = X; slowMean = sv.P.meanRho; }
        return ok;
    }

    bool go(std::vector<double>& X, label tries = 3)
    {
        const bool begun = begin(X, tries), ok = begun && rest(X);
        if (!ok && begun) { Info<< nl << "the next stage did not converge: the results are those of the stage "; say(now); Info<< endl; }
        return ok;
    }
};

// ---- fields of the moments
template<class Type>
autoPtr<GeometricField<Type, fvPatchField, volMesh>> newField(const fvMesh& mesh, const word& name, const dimensionSet& dims, const wordList& types)
{
    typedef GeometricField<Type, fvPatchField, volMesh> F;
    return autoPtr<F>::New(IOobject(name, mesh.time().timeName(), mesh, IOobject::NO_READ, IOobject::NO_WRITE, false), mesh, dimensioned<Type>("0", dims, Zero), types);
}
template<class Type>
void finish(GeometricField<Type, fvPatchField, volMesh>& f, const polyBoundaryMesh& pbm)
{
    forAll(pbm, pi) if (polyPatch::constraintType(pbm[pi].type())) f.boundaryFieldRef()[pi].evaluate();
    f.write();
}

// The moments beyond stress and heat flux: R, Delta, and m as three symmetric tensors, mx = m_xjk, my = m_yjk, mz = m_zjk
template<int DIM> struct Higher
{
    const MeshMap& map;
    const Scales& s;
    autoPtr<volSymmTensorField> R, m[3];
    autoPtr<volScalarField> D;

    Higher(const fvMesh& mesh, const MeshMap& mm, const Scales& sc, const wordList& types, bool on) : map(mm), s(sc)
    {
        if (!on) return;
        const dimensionSet d4(dimPressure*sqr(dimVelocity)), d3(dimPressure*dimVelocity);
        R = newField<symmTensor>(mesh, "R", d4, types);
        D = newField<scalar>(mesh, "Delta", d4, types);
        m[0] = newField<symmTensor>(mesh, "mx", d3, types); m[1] = newField<symmTensor>(mesh, "my", d3, types); m[2] = newField<symmTensor>(mesh, "mz", d3, types);
    }
    static symmTensor sym(const tensor& t) { return symmTensor(t.xx(), t.xy(), t.xz(), t.yy(), t.yz(), t.zz()); }
    void out(const r26::State<double>& a, symmTensor& r, scalar& d, symmTensor* mm) const
    {
        const scalar f4 = s.p*sqr(s.a), f3 = s.p*s.a;
        r = map.outS(a.R)*f4;
        d = a.D*f4;
        for (int i = 0; i < 3; ++i)
        {
            tensor t(Zero);
            for (int j = 0; j < 3; ++j) for (int k = 0; k < 3; ++k) t[3*map.ax[j] + map.ax[k]] = a.m[r13::SY3[i][j][k]]*f3;
            mm[map.ax[i]] = sym(t);
        }
    }
    void put(const r13::State<double>&, label) {}
    void put(const r13::State<double>&, label, label) {}
    void put(const r26::State<double>& a, label c)
    {
        symmTensor mm[3];
        out(a, R->primitiveFieldRef()[c], D->primitiveFieldRef()[c], mm);
        for (int i = 0; i < 3; ++i) m[i]->primitiveFieldRef()[c] = mm[i];
    }
    void put(const r26::State<double>& a, label pi, label i)
    {
        symmTensor mm[3];
        out(a, R->boundaryFieldRef()[pi][i], D->boundaryFieldRef()[pi][i], mm);
        for (int k = 0; k < 3; ++k) m[k]->boundaryFieldRef()[pi][i] = mm[k];
    }
    void write(const polyBoundaryMesh& pbm)
    {
        if (!R.valid()) return;
        finish(*R, pbm); finish(*D, pbm);
        for (int i = 0; i < 3; ++i) finish(*m[i], pbm);
    }
};

// states of 26 moments from those of 13 with R, m and Delta of the R13 closure
template<int DIM> std::vector<double> lift(const r13::Mesh& md, r13::Solver<DIM, r13::Model>& sv, const std::vector<double>& X)
{
    enum { N13 = r13::Vars<DIM>::NV, N26 = r26::Vars<DIM>::NV };
    std::vector<double> r, Y(X.size()/N13*N26);
    sv.residual(X, r);
    for (size_t e = 0; e < X.size()/N13; ++e)
    {
        const r13::State<double> a = r13::Vars<DIM>::state(&X[e*N13]);
        const r13::Closure<double>& c = e < size_t(md.N) ? sv.last().cc[e] : sv.last().cb[e - md.N];
        r26::State<double> b;
        b.r = a.r; b.th = a.th; b.D = c.D;
        for (int i = 0; i < 3; ++i) { b.u[i] = a.u[i]; b.q[i] = a.q[i]; }
        for (int i = 0; i < 6; ++i) { b.s[i] = a.s[i]; b.R[i] = c.R[i]; }
        for (int i = 0; i < 10; ++i) b.m[i] = c.m[i];
        r26::Vars<DIM>::put(b, &Y[e*N26]);
    }
    return Y;
}

// the same with R, m and Delta from the fields of the start time
template<int DIM> std::vector<double> readHigher(const fvMesh& mesh, const r13::Mesh& md, const MeshMap& map, const std::vector<double>& X, const Scales& s, const wordList& types)
{
    enum { N13 = r13::Vars<DIM>::NV, N26 = r26::Vars<DIM>::NV };
    bool found = false;
    const dimensionSet d4(dimPressure*sqr(dimVelocity)), d3(dimPressure*dimVelocity);
    autoPtr<volSymmTensorField> R = field<symmTensor>(mesh, "R", d4, Zero, types, found), m[3];
    autoPtr<volScalarField> D = field<scalar>(mesh, "Delta", d4, 0, types, found);
    m[0] = field<symmTensor>(mesh, "mx", d3, Zero, types, found);
    m[1] = field<symmTensor>(mesh, "my", d3, Zero, types, found);
    m[2] = field<symmTensor>(mesh, "mz", d3, Zero, types, found);
    std::vector<double> Y(X.size()/N13*N26);
    auto get = [&](size_t e, const symmTensor& r, scalar d, const symmTensor& mx, const symmTensor& my, const symmTensor& mz)
    {
        const r13::State<double> a = r13::Vars<DIM>::state(&X[e*N13]);
        const scalar f4 = s.p*sqr(s.a), f3 = s.p*s.a;
        const tensor tr(r), tm[3] = {tensor(mx), tensor(my), tensor(mz)};
        r26::State<double> b;
        b.r = a.r; b.th = a.th; b.D = d/f4;
        for (int i = 0; i < 3; ++i) { b.u[i] = a.u[i]; b.q[i] = a.q[i]; }
        for (int i = 0; i < 6; ++i) b.s[i] = a.s[i];
        for (int i = 0; i < 3; ++i) for (int j = i; j < 3; ++j) b.R[r13::SY[i][j]] = tr[3*map.ax[i] + map.ax[j]]/f4;
        for (int n = 0; n < 10; ++n) b.m[n] = tm[map.ax[r13::S3I[n]]][3*map.ax[r13::S3J[n]] + map.ax[r13::S3K[n]]]/f3;
        r26::Vars<DIM>::put(b, &Y[e*N26]);
    };
    for (label c = 0; c < md.N; ++c) get(c, (*R)[c], (*D)[c], (*m[0])[c], (*m[1])[c], (*m[2])[c]);
    forAll(map.patchOf, k)
    {
        const label pi = map.patchOf[k];
        forAll(mesh.boundaryMesh()[pi], i)
            get(md.N + map.start[k] + i, R->boundaryField()[pi][i], D->boundaryField()[pi][i], m[0]->boundaryField()[pi][i], m[1]->boundaryField()[pi][i], m[2]->boundaryField()[pi][i]);
    }
    return Y;
}

// R and Delta of a state: unknowns of the R26 equations, closure of the R13 equations
template<class S> void fourth(const r26::State<double>& a, const S&, size_t, double* R, double& D) { std::copy(a.R, a.R + 6, R); D = a.D; }
template<class S> void fourth(const r13::State<double>&, const S& sv, size_t e, double* R, double& D)
{
    const auto& l = sv.last();
    const r13::Closure<double>& c = e < l.cc.size() ? l.cc[e] : l.cb[e - l.cc.size()];
    std::copy(c.R, c.R + 6, R); D = c.D;
}

template<int DIM, class M>
int results(Time& runTime, fvMesh& mesh, const r13::Mesh& md, const MeshMap& map, r13::Solver<DIM, M>& sv, const std::vector<double>& X, bool ok, double t0,
            const Scales& s, const wordList& types)
{
    typedef typename M::template Vars<DIM> Var;
    enum { NV = Var::NV };
    const bool r26 = std::is_same<M, r26::Model>::value;
    const polyBoundaryMesh& pbm = mesh.boundaryMesh();
    const label N = md.N;
    std::vector<double> r;
    sv.residual(X, r);
    // Does the solution belong to the condition at a kinetic inlet (ports.H)? Not if the gas takes more molecules than the stream brings, and not if the
    // gas behind the inlet is far from uniform: then much of the energy that comes in goes on as heat, in the first cells or through the patch
    std::vector<double> back(map.patchOf.size(), 0.0), heat(map.patchOf.size(), 0.0);
    bool belongs = true;
    forAll(map.patchOf, k)
    {
        const r13::PatchData& pd = sv.P.patch[k];
        if (pd.type != r13::KINETIC_INLET) continue;
        scalar in = 0, net = 0, energy = 0, q1 = 0, q2 = 0;
        forAll(pbm[map.patchOf[k]], i)
        {
            const label b = map.start[k] + i;
            const r13::KineticInlet stream(pd, md.bn[b]);
            in += stream.J*md.bA[b]; energy += stream.E*md.bA[b]; net -= sv.last().bMass[b];
            q1 += mag(r13::dot(Var::state(&X[size_t(N + b)*NV]).q, md.bn[b].data()))*md.bA[b];
            q2 += mag(r13::dot(Var::state(&X[size_t(md.bown[b])*NV]).q, md.bn[b].data()))*md.bA[b];
        }
        back[k] = 1 - net/in; heat[k] = max(q1, q2)/energy;
        if (back[k] < -1e-3 || heat[k] > 0.05) belongs = false;
    }
    const bool solved = ok;
    ok = ok && belongs;
    Info<< nl << "momentFoam" << M::name() << (ok ? " converged: " : solved ? " NOT converged to a flow that belongs to the inlet, see below: " : " NOT converged: ") << r13::wallTime() - t0 << " s, max|r| " << sv.peak(r)
        << ", " << sv.nJac << " Jacobians (" << sv.tJac << " s), factorisations " << sv.tFac << " s, " << sv.nLin << " linear iterations ("
        << sv.tPre << " s in the preconditioner), " << sv.nRes << " residuals (" << sv.tRes << " s)" << endl;

    // ---- fields
    const label time = label(std::lround(runTime.value())) + 1;
    runTime.setTime(scalar(time), time);
    auto vols = [&](const word& name, const dimensionSet& d) { return newField<scalar>(mesh, name, d, types); };
    auto volv = [&](const word& name, const dimensionSet& d) { return newField<vector>(mesh, name, d, types); };
    auto volt = [&](const word& name, const dimensionSet& d) { return newField<symmTensor>(mesh, name, d, types); };
    autoPtr<volScalarField> rho = vols("rho", dimDensity), T = vols("T", dimTemperature), p = vols("p", dimPressure);
    autoPtr<volVectorField> U = volv("U", dimVelocity), q = volv("q", dimMass/pow3(dimTime));
    autoPtr<volSymmTensorField> S = volt("sigma", dimPressure);
    Higher<DIM> higher(mesh, map, s, types, r26);
    auto put = [&](const double* x, scalar& r_, scalar& t_, vector& u_, vector& q_, symmTensor& s_, scalar& p_)
    {
        const auto a = Var::state(x);
        r_ = a.r*s.rho; t_ = a.th*s.T; p_ = a.r*a.th*s.p;
        u_ = map.out(a.u)*s.a; q_ = map.out(a.q)*s.q; s_ = map.outS(a.s)*s.p;
    };
    for (label c = 0; c < N; ++c)
    {
        put(&X[size_t(c)*NV], rho->primitiveFieldRef()[c], T->primitiveFieldRef()[c], U->primitiveFieldRef()[c], q->primitiveFieldRef()[c], S->primitiveFieldRef()[c], p->primitiveFieldRef()[c]);
        higher.put(Var::state(&X[size_t(c)*NV]), c);
    }
    forAll(map.patchOf, k)
    {
        const label pi = map.patchOf[k];
        forAll(pbm[pi], i)
        {
            const double* x = &X[size_t(N + map.start[k] + i)*NV];
            put(x, rho->boundaryFieldRef()[pi][i], T->boundaryFieldRef()[pi][i], U->boundaryFieldRef()[pi][i],
                q->boundaryFieldRef()[pi][i], S->boundaryFieldRef()[pi][i], p->boundaryFieldRef()[pi][i]);
            higher.put(Var::state(x), pi, i);
        }
    }
    finish(*rho, pbm); finish(*T, pbm); finish(*U, pbm); finish(*q, pbm); finish(*S, pbm); finish(*p, pbm);
    higher.write(pbm);

    // ---- moments that no distribution function has (realizability.H)
    autoPtr<volScalarField> Z = vols("realizability", dimless);
    auto possible = [&](size_t e)
    {
        const auto a = Var::state(&X[e*NV]);
        double R[6], D;
        fourth(a, sv, e, R, D);
        return r13::realizability(a.r, a.th, a.s, a.q, R, D);
    };
    label below = 0;
    std::vector<label> belowAt(map.patchOf.size(), 0);
    scalar least = GREAT;
    vector leastAt(Zero);
    auto seen = [&](scalar z, const vector& x) { if (z < least) { least = z; leastAt = x; } return z < 0; };
    for (label c = 0; c < N; ++c) { const scalar z = Z->primitiveFieldRef()[c] = possible(c); below += seen(z, mesh.C()[c]); }
    forAll(map.patchOf, k)
    {
        const label pi = map.patchOf[k];
        forAll(pbm[pi], i) { const scalar z = Z->boundaryFieldRef()[pi][i] = possible(size_t(N + map.start[k] + i)); belowAt[k] += seen(z, pbm[pi].faceCentres()[i]); }
    }
    finish(*Z, pbm);

    // ---- loads
    const fileName dir(runTime.path()/"postProcessing"/word(word("momentFoam") + M::name())/runTime.timeName());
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
            const auto a = Var::state(&X[size_t(N + b)*NV]);
            const double* n = md.bn[b].data();
            double t[3];
            for (int d = 0; d < 3; ++d)
                t[d] = a.r*a.th*n[d] + a.s[r13::SY[d][0]]*n[0] + a.s[r13::SY[d][1]]*n[1] + a.s[r13::SY[d][2]]*n[2];
            const vector tr = map.out(t)*s.p, nn = map.out(n), x = pbm[pi].faceCentres()[i];
            // what the wall receives as heat: q_n and the work of the shear stress on the slip
            const r13::PatchData& pd = sv.P.patch[md.bpatch[b]];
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
    forAll(map.patchOf, k)
    {
        if (sv.P.patch[k].type != r13::KINETIC_INLET) continue;
        Info<< nl << "    " << pbm[map.patchOf[k]].name() << ": ";
        if (back[k] < -1e-3) Info<< "the gas takes " << 1 - back[k] << " times the molecules that the stream brings. It is faster than behind a normal shock: no shock would stay" << nl
            << "    at this inlet, it would run into the domain with the stream behind it. These results are wrong: use freeStream for this patch" << nl;
        else Info<< 100*back[k] << " % of the molecules that enter leave again" << nl;
        if (heat[k] > 0.05) Info<< "    " << 100*heat[k] << " % of the energy that the stream brings goes on as heat behind the inlet. The condition kineticInlet stands for uniform gas there:" << nl
            << "    these results are wrong. Start from another state, or from the solution of a flow nearby" << nl;
    }
    Info<< nl << "realizability: least value " << least << " at " << leastAt << " (1 in equilibrium, below 0 for moments that no distribution function has)" << nl;
    if (least < 0)
    {
        Info<< "    below 0 in " << below << " of " << N << " cells";
        forAll(map.patchOf, k) if (belowAt[k] > 0) Info<< ", on " << belowAt[k] << " of " << pbm[map.patchOf[k]].size() << " faces of " << pbm[map.patchOf[k]].name();
        Info<< ": the equations are used beyond their range there" << nl;
    }
    Info<< nl << "fields and loads written to time " << runTime.timeName() << nl << "End" << nl << endl;
    return ok ? 0 : 1;
}

// r26: go on to the R26 equations
template<int DIM, bool r26>
int run(Time& runTime, fvMesh& mesh, const r13::Mesh& md, const MeshMap& map, r13::Problem P, r13::Controls ctl, const Scales& s,
        const dictionary& props, const dictionary& sol)
{
    typedef r13::Vars<DIM> Var;
    enum { NV = Var::NV };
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
    // A kinetic inlet: the gas behind it is slower than sound. The start is the gas behind a normal shock of the stream, slowed down without losses to
    // half of its velocity there. A start state of the user that is faster than sound goes through a shock too: otherwise one would have to run
    // up to the inlet, against the stream and past the front edges of the walls, through cells much larger than its thickness
    bool inlet = false;
    auto behind = [&]()
    {
        const scalar M2 = magSqr(U0)/(5.0/3.0*s.R*T0), f = 0.5;
        if (!inlet || M2 <= 1) return false;
        const scalar rise = (5*M2 - 1)*(M2 + 3)/(16*M2), stop = 1 + (1 - sqr(f))*(M2 + 3)/(5*M2 - 1)/3;             // of T, by the shock and behind it
        U0 *= f*(M2 + 3)/(4*M2);
        T0 *= rise*stop;
        p0 *= (5*M2 - 1)/4*Foam::pow(stop, 2.5);
        return true;
    };
    for (const r13::PatchData& d : P.patch)
        if (d.type == r13::KINETIC_INLET && !inlet) { inlet = true; p0 = d.p*s.p; T0 = d.T*s.T; U0 = map.out(d.U)*s.a; }
    behind();
    const scalar p1 = p0, T1 = T0;                      // the start state that is taken where nothing else is said
    const vector U1 = U0;
    p0 = ini.getOrDefault<scalar>("p", p0);
    T0 = ini.getOrDefault<scalar>("T", T0);
    U0 = ini.getOrDefault<vector>("U", U0);
    if (behind()) Info<< "start state faster than sound: the gas behind a normal shock of it instead" << nl;

    bool found = false;
    autoPtr<volScalarField> rho = field<scalar>(mesh, "rho", dimDensity, p0/(s.R*T0), types, found);
    autoPtr<volScalarField> T = field<scalar>(mesh, "T", dimTemperature, T0, types, found);
    autoPtr<volVectorField> U = field<vector>(mesh, "U", dimVelocity, U0, types, found);
    autoPtr<volVectorField> q = field<vector>(mesh, "q", dimMass/pow3(dimTime), Zero, types, found);
    autoPtr<volSymmTensorField> S = field<symmTensor>(mesh, "sigma", dimPressure, Zero, types, found);

    std::vector<double> X(size_t(N + NB)*NV);
    auto get = [&](double* x, scalar r, scalar t, const vector& u, const vector& qq, const symmTensor& sg)
    {
        r13::State<double> a;
        const r13::Vec v = map.in(u), w = map.in(qq);
        const tensor g(sg);
        a.r = r/s.rho; a.th = t/s.T;
        for (int i = 0; i < 3; ++i) { a.u[i] = v[i]/s.a; a.q[i] = w[i]/s.q; }
        static const int I[6] = {0, 0, 0, 1, 1, 2}, J[6] = {0, 1, 2, 1, 2, 2};
        for (int k = 0; k < 6; ++k) a.s[k] = g[3*map.ax[I[k]] + map.ax[J[k]]]/s.p;
        Var::put(a, x);
    };
    for (label c = 0; c < N; ++c) get(&X[size_t(c)*NV], (*rho)[c], (*T)[c], (*U)[c], (*q)[c], (*S)[c]);
    forAll(map.patchOf, k)
    {
        const label pi = map.patchOf[k];
        forAll(pbm[pi], i)
            get(&X[size_t(N + map.start[k] + i)*NV], rho->boundaryField()[pi][i], T->boundaryField()[pi][i], U->boundaryField()[pi][i],
                q->boundaryField()[pi][i], S->boundaryField()[pi][i]);
    }
    const bool foundHigher = r26 && found && Foam::isFile(runTime.timePath()/"Delta");
    const double t0 = r13::wallTime();
    Info<< (found ? "start from the fields of time " : "start from a uniform gas, time ") << runTime.timeName() << nl;
    if (!found && inlet) Info<< "    p " << p0 << ", T " << T0 << ", U " << U0 << nl;

    // a normal shock as the start state: the stream in front of the plane, the Rankine-Hugoniot state behind it. Above
    // startMach the shock of this Mach number comes first (below)
    scalar shockMach = 0, startMach = 0;
    if (!found && ini.found("shock"))
    {
        const dictionary& d = ini.subDict("shock");
        const scalar M = mag(U0)/Foam::sqrt(5.0/3.0*s.R*T0), w = d.getOrDefault<scalar>("thickness", 0)/s.L;
        if (M <= 1) FatalIOErrorInFunction(d) << "the stream is not faster than sound" << exit(FatalIOError);
        shockMach = M; startMach = min(M, sol.getOrDefault<scalar>("startMach", 4));
        const scalar rr = Way<DIM, r13::Model>::rhoRatio(startMach), pr = Way<DIM, r13::Model>::pRatio(startMach);
        const r13::Vec n = map.in(U0/mag(U0)), x0 = map.point(d.getOrDefault<vector>("position", vector::zero)), u = map.in(startMach/M*U0/s.a);
        auto start = [&](double* x, const r13::Vec& c)
        {
            const scalar y = (c[0] - x0[0])*n[0] + (c[1] - x0[1])*n[1] + (c[2] - x0[2])*n[2];
            const scalar f = w > 0 ? 0.5*(1 + Foam::tanh(2*y/w)) : (y > 0 ? 1.0 : 0.0);
            const scalar r = 1 + f*(rr - 1), pp = 1 + f*(pr - 1);        // mass flux kept
            r13::State<double> a = Var::state(x);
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
    // a stream faster than sound, or hot gas behind an inlet: gas at rest with the temperature of the walls on them at the start, over a layer
    // of the thickness startLayer
    auto atWalls = [&]()
    {
        scalar w0 = mag(U0) > 0.7*Foam::sqrt(5.0/3.0*s.R*T0) ? 1 : 0;
        if (inlet && !P.wallDistance.empty()) w0 = 0.1*(*std::max_element(P.wallDistance.begin(), P.wallDistance.end()));
        const scalar w = ini.getOrDefault<scalar>("startLayer", w0*s.L)/s.L;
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
                r13::State<double> a = Var::state(x);
                const scalar f = Foam::tanh(d/w), pp = a.r*a.th;
                for (int i = 0; i < 3; ++i) a.u[i] = f*a.u[i];
                a.th = f*a.th + (1 - f)*pd.wallT(md.bx[near]);
                a.r = pp/a.th;
                Var::put(a, x);
            };
            for (label c = 0; c < N; ++c) start(&X[size_t(c)*NV], md.C[c]);
            for (label b = 0; b < NB; ++b) start(&X[size_t(N + b)*NV], md.bx[b]);
            Info<< "    gas at rest on the walls, layer of " << w*s.L << nl;
        }
    };
    if (!found && !ini.found("shock")) atWalls();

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

    // the way to the solution
    typedef Way<DIM, r13::Model> Way13;
    typedef Way<DIM, r26::Model> Way26;
    const Start st{found, shockMach, startMach, p0/s.p, T0/s.T, 2.5, false, 1};
    r13::Problem P13(P);
    if (!P.wallClosure) P13.wallDistance.clear();
    std::unique_ptr<Way13> first(new Way13(md, P13, ctl, st, sol));
    // R26 for a body in a fast stream goes through the stages itself and needs R13 for the first one only
    const bool byStages = r26 && !found && shockMach <= 0 && !first->inlet && (first->eps.size() > 1 || first->startMach != first->mach) && !sol.getOrDefault<Switch>("atFullSpeed", false);
    const std::vector<double> X0(byStages ? X : std::vector<double>());
    bool ok = foundHigher || (byStages ? first->begin(X) : first->go(X));
    if (!ok && inlet && !found && (p0 != p1 || T0 != T1 || U0 != U1))
    {
        Info<< nl << "no solution from this start state: once more from the gas behind a normal shock of the stream, p " << p1 << ", T " << T1 << ", U " << U1 << endl;
        for (size_t e = 0; e < X.size(); e += NV) get(&X[e], p1/(s.R*T1), T1, U1, Zero, Zero);
        atWalls();
        ok = first->go(X);
    }
    if (!r26 || (!ok && first->slow.empty())) return results<DIM, r13::Model>(runTime, mesh, md, map, first->sv, X, ok, t0, s, types) || r26;

    // ---- the R26 equations, from the solution of the R13 equations
    r26::Problem P26(P);
    P26.kp.reset();
    const word collisions = props.subDict("gas").getOrDefault<word>("collisions", "Maxwell");
    if (collisions == "Shakhov") P26.coef.shakhov();
    else if (collisions == "BGK") P26.coef.bgk();
    const dictionary& cd = props.subOrEmptyDict("closureCoefficients");
    cd.readIfPresent("C1", P26.coef.C1); cd.readIfPresent("C2", P26.coef.C2);
    cd.readIfPresent("Y1", P26.coef.Y1); cd.readIfPresent("Y2", P26.coef.Y2); cd.readIfPresent("Y3", P26.coef.Y3); cd.readIfPresent("divm", P26.coef.divm);
    // products in phi, psi and Omega: as Gu & Emerson have them; in streams faster than sound not next to walls, where with them
    // the equations soon have no solution. Behind the shock of such a stream at a kineticInlet they have one, but on fine cells at the
    // edge of a cold wall the way from the R13 solution does not lead to it
    bool fast = P.eps4 > 0;
    for (const r13::PatchData& d : P.patch) if (d.type == r13::KINETIC_INLET && d.fast()) fast = true;
    P26.products = props.getOrDefault<scalar>("closureProducts", 1);
    P26.wallProducts = props.getOrDefault<scalar>("wallClosureProducts", fast ? 0 : P26.products);
    if (P26.products == P26.wallProducts) P26.wallDistance.clear();
    P26.published = props.getOrDefault<Switch>("publishedWallWeights", false);
    P26.onsager = props.getOrDefault<word>("wallConditions", "Maxwell") == "Onsager";
    std::vector<double> Y, Yslow;                       // at full speed, and at the speed of the first stages
    if (foundHigher) Y = readHigher<DIM>(mesh, md, map, X, s, types);
    else if (ok && !byStages) Y = lift<DIM>(md, first->sv, X);
    P26.meanRho = first->sv.P.meanRho;
    scalar meanSlow = 1;
    auto slowState = [&]()
    {
        if (first->slow.empty()) return;
        first->set(typename Way13::Stage{1, first->eps[0], first->startMach});
        Yslow = lift<DIM>(md, first->sv, first->slow);
        meanSlow = first->slowMean;
    };
    std::unique_ptr<Way26> way;
    auto stages = [&](const Start& from, label tries)
    {
        way.reset(new Way26(md, P26, ctl, from, sol));
        way->brief = true;
        way->now.mu = 1;
        way->sv.P.meanRho = meanSlow;
        Y.swap(Yslow);
        const bool begun = way->stage(Y, way->now, true, tries);
        ok = begun && way->rest(Y);
        return begun;
    };
    slowState();
    const scalar speed = first->startMach;
    first.reset();
    std::vector<double>().swap(X);
    bool begun = true;
    if (byStages)
    {
        // Where this way does not lead to the speed asked for it is tried again from slower streams, then from a faster one. A first
        // stage that finds no solution, as on fine meshes, is tried with more first-order dissipation before that.
        scalarList speeds(1, speed);
        if (!sol.found("startMach"))
        {
            for (const scalar v : {2.0, 1.8, 1.5}) if (v < 0.95*speeds.last()) speeds.append(v);
            if (speed > 1.5 && speed < 2.4) speeds.append(2.5);
        }
        std::vector<double> best, damped;               // the solution without first-order dissipation that came nearest to the speed; that
        typename Way26::Stage at{1, 0, 0}, dampedAt{1, 0, 0};       // at the speed itself with the least dissipation, for want of the other one
        const bool dissipative = sol.getOrDefault<scalarList>("dissipationStages", scalarList(2, 1.0)).size() > 1;
        for (label k = 0, more = 0; k < speeds.size(); )
        {
            if (!best.empty() && speeds[k] < at.mach) { ++k; more = 0; continue; }          // from below the way would end where it ended before
            Start from(st);
            from.bodyMach = speeds[k];
            from.exactly = true;
            from.stronger = more == 0 ? 1 : more == 1 ? 2 : 4;
            if (k > 0 || more > 0)
            {
                way.reset();
                X = X0;
                first.reset(new Way13(md, P13, ctl, from, sol));
                if (!first->begin(X)) { ++k; more = 0; continue; }
                slowState();
                first.reset();
            }
            Info<< nl << "R26 equations by stages, from Mach " << speeds[k] << endl;
            begun = stages(from, speeds.size() == 1 ? 3 : 1);
            if (ok) break;
            if (!begun && dissipative && more < 2) { ++more; continue; }
            ++k;
            more = 0;
            if (begun && way->now.eps == way->eps.last() && (best.empty() || mag(Foam::log(way->now.mach/way->mach)) < mag(Foam::log(at.mach/way->mach))))
            {
                best = Y;
                at = way->now;
            }
            if (begun && way->now.eps > way->eps.last() && way->now.mach == way->mach && (damped.empty() || way->now.eps < dampedAt.eps))
            {
                damped = Y;
                dampedAt = way->now;
            }
        }
        if (!ok && best.empty() && !damped.empty())
        {
            best.swap(damped);
            at = dampedAt;
        }
        if (!ok && !best.empty())
        {
            if (!way) { first.reset(); way.reset(new Way26(md, P26, ctl, st, sol)); }
            Y.swap(best);
            way->now = at;
            way->set(at);
            begun = true;
        }
        if (!way) return results<DIM, r13::Model>(runTime, mesh, md, map, first->sv, X, false, t0, s, types);
    }
    else
    {
        if (ok)
        {
            Info<< nl << "R26 equations" << (foundHigher ? "" : " from the solution of the R13 equations") << endl;
            Start full(st);
            full.found = true;                          // no stages
            full.startMach = shockMach;
            way.reset(new Way26(md, P26, ctl, full, sol));
            ok = way->go(Y, Yslow.empty() ? 3 : 1);
        }
        if (!ok && !Yslow.empty())
        {
            Info<< nl << "R26 equations by stages" << endl;
            begun = stages(st, 3);
        }
    }
    if (!ok && begun && way->stages) { Info<< nl << "the next stage did not converge: the results are those of the stage "; way->say(way->now); Info<< endl; }
    return results<DIM, r26::Model>(runTime, mesh, md, map, way->sv, Y, ok, t0, s, types);
}

// the gas behind a kinetic inlet by the kinetic equation, for the velocities of the stream normal to its faces (layer.H)
std::shared_ptr<const r13::InletLayer> inletLayer(r13::PatchData pd, const r13::Mesh& md, label start, label size)
{
    pd.layer.reset();
    const r13::NoTrap quiet(1);                         // a step of Newton's method there may be too long too
    scalar low = GREAT, high = -GREAT;
    for (label i = 0; i < size; ++i) { const scalar un = r13::KineticInlet(pd, md.bn[start + i]).speed; low = min(low, un); high = max(high, un); }
    const label n = size == 0 ? 0 : high - low < 1e-6 ? 1 : 5;          // a curved inlet: five velocities and what lies between
    auto o = std::make_shared<r13::InletLayer>();
    const double t0 = r13::wallTime();
    for (label k = 0; k < n; ++k)
    {
        r13::PatchData s;                               // the stream normal to the face, of pressure and temperature 1
        const scalar un = n == 1 ? low : low + k*(high - low)/(n - 1);
        s.U[0] = un;
        const r13::KineticInlet closed(s, r13::Vec{{-1, 0, 0}});
        if (o->add(un, [&](double m, double& p, double& th) { closed.gas(m, p, th); })) continue;
        Info<< "    no solution of the kinetic equation for the layer behind the inlet: closed relations instead" << nl;
        return nullptr;
    }
    Info<< "    layer behind the inlet from the kinetic equation, " << r13::wallTime() - t0 << " s" << nl;
    return o;
}

template<bool r26> int momentFoamMain(int argc, char *argv[])
{
    const word program(r26 ? "momentFoamR26" : "momentFoamR13");
    // Threads that wait should sleep: where other programs run on the same cores, spinning costs several times the work.
    // The OpenMP library reads this before main, so the program starts itself again, once.
    if (!std::getenv("OMP_WAIT_POLICY")) { setenv("OMP_WAIT_POLICY", "passive", 1); execv("/proc/self/exe", argv); }
    argList::addNote("Steady nonlinear " + string(r26 ? "R26" : "R13") + " moment equations for rarefied gas flow on any OpenFOAM mesh, two or three dimensions.");
    argList::noParallel();
    argList::addOption("threads", "n", "number of OpenMP threads (default: OMP_NUM_THREADS or all cores)");
    #include "setRootCase.H"
    #include "createTime.H"
    #include "createMesh.H"

    IOdictionary props(IOobject("momentProperties", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE));
    IOdictionary sol(IOobject("momentSolution", runTime.system(), mesh, IOobject::READ_IF_PRESENT, IOobject::NO_WRITE));
    if (!r26 && props.getOrDefault<word>("model", "R13") != "R13") FatalIOErrorInFunction(props) << "momentFoamR13 solves the model R13 only" << exit(FatalIOError);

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
    const scalar Tmu = gas.getOrDefault<scalar>("referenceTemperature", s.T);
    P.suth = gas.getOrDefault<scalar>("Sutherland", 0)/s.T;
    const scalar mu = gas.get<scalar>("viscosity")*(P.suth > 0 ? r13::sutherland(1.0, P.suth*s.T/Tmu, s.T/Tmu) : Foam::pow(s.T/Tmu, P.omega));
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
        else if (t == "kineticInlet") typeOf[pi] = r13::KINETIC_INLET;
        else if (t == "vacuum") typeOf[pi] = r13::VACUUM;
        else FatalIOErrorInFunction(*d) << "type " << t << " of patch " << pbm[pi].name() << ": wall, freeStream, pressureInlet, pressureOutlet, kineticInlet or vacuum" << exit(FatalIOError);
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
        const r13::Vec gT = map.in(d.getOrDefault<vector>("gradT", vector::zero));
        for (int i = 0; i < 3; ++i) x.gradT[i] = gT[i]*s.L/s.T;
        x.relaxed = d.getOrDefault<word>("velocity", "relaxed") == "relaxed";
        Info<< "patch " << pbm[pi].name() << ": " << d.get<word>("type") << ", " << pbm[pi].size() << " faces" << nl;
        if (x.type == r13::KINETIC_INLET)
        {
            const word model = d.getOrDefault<word>("layer", "Shakhov");
            if (model != "Shakhov" && model != "Ytrehus") FatalIOErrorInFunction(d) << "layer " << model << ": Shakhov or Ytrehus" << exit(FatalIOError);
            if (model == "Shakhov") x.layer = inletLayer(x, md, map.start[k], pbm[pi].size());
        }
        P.patch.push_back(x);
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
    bool shocked = false;                               // or behind its shock at a kineticInlet: gas much hotter than the walls
    for (const r13::PatchData& d : P.patch)
    {
        if (d.type == r13::FREE_STREAM && d.fast()) supersonic = true;
        if (d.type == r13::KINETIC_INLET && d.fast()) shocked = true;
    }
    const word far = props.getOrDefault<word>("farField", "waves");
    P.farWaves = far == "waves";
    if (!P.farWaves && far != "fixed") FatalIOErrorInFunction(props) << "farField " << far << ": waves or fixed" << exit(FatalIOError);
    P.rcV = props.getOrDefault<scalar>("rhieChowViscous", 1);
    P.eps4 = sol.getOrDefault<scalar>("dissipation", supersonic ? 1 : 0);
    P.epsS = sol.getOrDefault<scalar>("shockDissipation", 0);
    P.rcK = props.getOrDefault<scalar>("rhieChowKinetic", P.eps4 > 0 ? 0 : 16.0/15.0);
    // R26 takes the R13 solution as a start only; where hot gas meets the edge of a cold wall the products of the closure of 2013 keep
    // R13 from converging on fine cells, the linear closure does not
    const word closureName = props.getOrDefault<word>("closure", supersonic ? "R13-2003" : r26 && shocked ? "R13-linear" : "R13-2013");
    if (!r13::Variant::find(closureName, P.variant))
        FatalIOErrorInFunction(props) << "closure " << closureName << ": R13-2003, R13-2003restricted, R13-2005, R13-2008NSF, R13-2008, R13-2013 or R13-linear" << exit(FatalIOError);
    // products with derivatives of u and theta ask for more conditions at walls than there are: near walls another closure
    const word wallName = props.getOrDefault<word>("wallClosure", P.variant.nsf ? word("R13-linear") : closureName);
    if (!r13::Variant::find(wallName, P.wallVariant)) FatalIOErrorInFunction(props) << "wallClosure " << wallName << " is not known" << exit(FatalIOError);
    P.wallRange = props.getOrDefault<scalar>("wallClosureRange", 3);
    // collision term behind the closure: Maxwell molecules, or the relaxation model of Shakhov
    const word collisions = gas.getOrDefault<word>("collisions", "Maxwell");
    if (collisions == "Shakhov") { P.variant.shakhov(); P.wallVariant.shakhov(); }
    else if (collisions == "BGK") { P.variant.bgk(); P.wallVariant.bgk(); }
    else if (collisions != "Maxwell") FatalIOErrorInFunction(props) << "collisions " << collisions << ": Maxwell, Shakhov or BGK" << exit(FatalIOError);
    // a normal shock: the molecules that come back through it, from the kinetic equation (precursor.H)
    if (props.found("precursor"))
    {
        const dictionary& d = props.subDict("precursor");
        for (size_t k = 0; k < P.patch.size(); ++k) if (P.patch[k].type == r13::FREE_STREAM) P.stream = int(k);
        P.kp = std::make_shared<r13::Precursor>();
        P.kp->nv = d.getOrDefault<label>("velocities", 16);
        P.kp->low = d.getOrDefault<scalar>("from", 0.1); P.kp->high = d.getOrDefault<scalar>("to", 0.3); P.kp->width = d.getOrDefault<scalar>("width", 0.5);
        if (P.suth > 0 || collisions == "BGK") FatalIOErrorInFunction(d) << "the kinetic precursor takes a viscosity with an exponent and the collisions Maxwell or Shakhov" << exit(FatalIOError);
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

    P.wallClosure = wallName != closureName;
    bool inlet = false;                                 // the start needs the distance from the walls then
    for (const r13::PatchData& d : P.patch) if (d.type == r13::KINETIC_INLET) inlet = true;
    if (r26 || P.wallClosure || inlet)
    {
        labelHashSet walls;
        forAll(typeOf, pi) if (typeOf[pi] == r13::WALL) walls.insert(pi);
        if (returnReduce(walls.size(), sumOp<label>()))
        {
            const scalarField d(patchWave(mesh, walls).distance()/s.L);
            P.wallDistance.assign(d.begin(), d.end());
        }
    }
    Info<< "closure " << closureName;
    if (P.wallClosure && !P.wallDistance.empty()) Info<< ", at walls " << wallName << " (over " << P.wallRange << " mean free paths)";
    Info<< nl;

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
    Info<< nl << program.c_str() << ": " << md.dim << " dimensions, " << md.N << " cells, " << md.NF << " inner faces, " << md.NS << " faces on planes of symmetry, "
        << md.NB << " boundary faces" << nl << "    " << md.nNonOrth << " non-orthogonal faces (up to " << md.maxNonOrth << " degrees), " << md.nSkew
        << " skewed faces (up to " << md.maxSkew << "), " << md.nOffset << " boundary faces whose cells lie beside the normal" << nl
        << "    viscosity " << P.mu0 << " in units of rho0 sqrt(R T0) L: mean free path mu sqrt(pi R T0/2)/p0 = " << lam << " L" << nl << endl;
    return md.dim == 2 ? run<2, r26>(runTime, mesh, md, map, P, ctl, s, props, sol) : run<3, r26>(runTime, mesh, md, map, P, ctl, s, props, sol);
}

#endif
