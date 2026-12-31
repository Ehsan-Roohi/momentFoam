/*---------------------------------------------------------------------------*\
Application
    momentFoamKinetic

Description
    Steady rarefied gas flow by particles on the cases of momentFoamR13 and
    momentFoamR26: Fokker-Planck models (linearFP, ESFP, cubicFP, quadraticEFP),
    BGK models (BGK, ESBGK, SBGK) and DSMC of variable hard spheres.

    Input:  constant/momentProperties with the sub-dictionary kinetic, whose
            entries model and production the options of the same names replace;
            fields rho U T q sigma of the start time (optional).
    Output: rho p T U q sigma, R Delta mx my mz, forces and heat of every patch
            with standard errors, and
            postProcessing/momentFoamKinetic/<time>/{patches,surface}.csv.
\*---------------------------------------------------------------------------*/

#include "argList.H"
#include "Time.H"
#include "fvMesh.H"
#include "volFields.H"
#include "columnFvMesh.H"
#include "IOdictionary.H"
#include "OFstream.H"
#include "OSspecific.H"
#include "Switch.H"

#include "fields.H"
#include "convertMesh.H"
#include "convertParticles.H"

using namespace Foam;

namespace
{

struct Case
{
    Scales s;
    kin::Gas gas;
    std::vector<r13::PatchData> patch;
    double force[3];
};

// type of every patch, or -1 where the mesh itself says what it is
labelList patchTypes(const fvMesh& mesh, const dictionary& bd, HashTable<const dictionary*>& dictOf)
{
    const polyBoundaryMesh& pbm = mesh.boundaryMesh();
    labelList t(pbm.size(), -1);
    static const char* names[] = {"wall", "pressureInlet", "pressureOutlet", "freeStream", "kineticInlet", "vacuum"};           // as r13::PatchType
    forAll(pbm, pi)
    {
        if (polyPatch::constraintType(pbm[pi].type())) continue;
        const dictionary* d = bd.findDict(pbm[pi].name());
        if (!d) FatalIOErrorInFunction(bd) << "no condition for patch " << pbm[pi].name() << " in the sub-dictionary boundary" << exit(FatalIOError);
        const word n(d->get<word>("type"));
        for (int i = 0; i < 6; ++i) if (n == names[i]) t[pi] = i;
        if (t[pi] < 0) FatalIOErrorInFunction(*d) << "type " << n << " of patch " << pbm[pi].name() << ": wall, freeStream, pressureInlet, pressureOutlet, kineticInlet or vacuum" << exit(FatalIOError);
        dictOf.insert(pbm[pi].name(), d);
    }
    return t;
}

void readGas(const dictionary& props, Case& k)
{
    const dictionary &gas = props.subDict("gas"), ref(props.subOrEmptyDict("reference"));
    Scales& s = k.s;
    s.R = gas.getOrDefault<scalar>("gasConstant", 1);
    s.L = ref.getOrDefault<scalar>("length", 1);
    s.p = ref.getOrDefault<scalar>("pressure", 1);
    s.T = ref.getOrDefault<scalar>("temperature", 1);
    s.rho = s.p/(s.R*s.T); s.a = Foam::sqrt(s.R*s.T); s.q = s.p*s.a;
    k.gas.omega = gas.getOrDefault<scalar>("viscosityExponent", 1);
    const scalar Tmu = gas.getOrDefault<scalar>("referenceTemperature", s.T), S = gas.getOrDefault<scalar>("Sutherland", 0), t = s.T/Tmu;
    k.gas.sutherland = S/s.T;
    const scalar mu = gas.get<scalar>("viscosity")*(S > 0 ? t*Foam::sqrt(t)*(1 + S/Tmu)/(t + S/Tmu) : Foam::pow(t, k.gas.omega));
    k.gas.mu0 = mu/(s.rho*s.a*s.L);
}

void readPatches(const dictionary& props, const polyBoundaryMesh& pbm, const HashTable<const dictionary*>& dictOf, const labelList& typeOf, const MeshMap& map, Case& k)
{
    const Scales& s = k.s;
    forAll(map.patchOf, i)
    {
        const label pi = map.patchOf[i];
        const dictionary& d = *dictOf[pbm[pi].name()];
        r13::PatchData x;
        x.type = typeOf[pi];
        x.p = d.getOrDefault<scalar>("p", s.p)/s.p;
        x.T = d.getOrDefault<scalar>("T", s.T)/s.T;
        x.chi = d.getOrDefault<scalar>("accommodation", 1);
        if (x.type == r13::WALL && (x.chi > 1 || x.chi < 0)) FatalIOErrorInFunction(d) << "accommodation " << x.chi << " of patch " << pbm[pi].name() << ": particles need a number between 0 and 1" << exit(FatalIOError);
        const r13::Vec u = map.in(d.getOrDefault<vector>("U", vector::zero)), w = map.in(d.getOrDefault<vector>("omega", vector::zero)), o = map.point(d.getOrDefault<vector>("origin", vector::zero));
        const r13::Vec gT = map.in(d.getOrDefault<vector>("gradT", vector::zero));
        const bool left = (map.ax[1] - map.ax[0] + 3) % 3 != 1;                    // left-handed axes
        for (int j = 0; j < 3; ++j) { x.U[j] = u[j]/s.a; x.omega[j] = (left ? -1 : 1)*w[j]*s.L/s.a; x.origin[j] = o[j]; x.gradT[j] = gT[j]*s.L/s.T; }
        Info<< "patch " << pbm[pi].name() << ": " << d.get<word>("type") << ", " << pbm[pi].size() << " faces" << nl;
        k.patch.push_back(x);
    }
    const r13::Vec f = map.in(props.getOrDefault<vector>("acceleration", vector::zero));
    for (int j = 0; j < 3; ++j) k.force[j] = f[j]*s.L/sqr(s.a);
}

double rhoRatio(double Ma) { return 4*Ma*Ma/(Ma*Ma + 3); }                         // Rankine and Hugoniot
double pRatio(double Ma) { return (5*Ma*Ma - 1)/4; }

// the state of the gas at the start, cell by cell
std::function<kin::GasState(int)> startState(const fvMesh& mesh, const r13::Mesh& md, const MeshMap& map, const Case& k, const dictionary& props, const wordList& types, bool& found)
{
    const Scales& s = k.s;
    auto a = std::make_shared<std::vector<kin::GasState>>(md.N);
    const dictionary ini(props.subOrEmptyDict("initial"));
    scalar p0 = s.p, T0 = s.T;
    vector U0(Zero);
    bool inlet = false;
    for (const r13::PatchData& d : k.patch) if (d.type == r13::FREE_STREAM || d.type == r13::KINETIC_INLET) { p0 = d.p*s.p; T0 = d.T*s.T; U0 = map.out(d.U)*s.a; inlet = d.type == r13::KINETIC_INLET; break; }
    p0 = ini.getOrDefault<scalar>("p", p0); T0 = ini.getOrDefault<scalar>("T", T0); U0 = ini.getOrDefault<vector>("U", U0);
    const scalar M2 = magSqr(U0)/(5.0/3.0*s.R*T0);
    if (inlet && M2 > 1)                                // behind a normal shock of the stream, slowed down without losses to half of its velocity there
    {
        const scalar rise = (5*M2 - 1)*(M2 + 3)/(16*M2), stop = 1 + 0.75*(M2 + 3)/(5*M2 - 1)/3;
        U0 *= 0.5*(M2 + 3)/(4*M2); T0 *= rise*stop; p0 *= (5*M2 - 1)/4*Foam::pow(stop, 2.5);
    }
    found = false;
    autoPtr<volScalarField> rho = field<scalar>(mesh, "rho", dimDensity, p0/(s.R*T0), types, found), T = field<scalar>(mesh, "T", dimTemperature, T0, types, found);
    autoPtr<volVectorField> U = field<vector>(mesh, "U", dimVelocity, U0, types, found), q = field<vector>(mesh, "q", dimMass/pow3(dimTime), Zero, types, found);
    autoPtr<volSymmTensorField> S = field<symmTensor>(mesh, "sigma", dimPressure, Zero, types, found);
    for (label c = 0; c < md.N; ++c)
    {
        kin::GasState& x = (*a)[c];
        const r13::Vec u = map.in((*U)[c]), w = map.in((*q)[c]);
        const tensor g((*S)[c]);
        x.r = (*rho)[c]/s.rho; x.th = (*T)[c]/s.T;
        for (int i = 0; i < 3; ++i) { x.u[i] = u[i]/s.a; x.q[i] = w[i]/s.q; }
        for (int i = 0; i < 6; ++i) x.s[i] = g[3*map.ax[kin::I2[i]] + map.ax[kin::J2[i]]]/s.p;
    }
    Info<< (found ? "start from the fields of time " : "start from a uniform gas, time ") << mesh.time().timeName() << nl;
    if (!found && ini.found("shock"))
    {
        const dictionary& d = ini.subDict("shock");
        const scalar M = mag(U0)/Foam::sqrt(5.0/3.0*s.R*T0), w = d.getOrDefault<scalar>("thickness", 0)/s.L;
        if (M <= 1) FatalIOErrorInFunction(d) << "the stream is not faster than sound" << exit(FatalIOError);
        const r13::Vec n = map.in(U0/mag(U0)), x0 = map.point(d.getOrDefault<vector>("position", vector::zero)), u = map.in(U0/s.a);
        for (label c = 0; c < md.N; ++c)
        {
            kin::GasState& x = (*a)[c];
            const scalar y = (md.C[c][0] - x0[0])*n[0] + (md.C[c][1] - x0[1])*n[1] + (md.C[c][2] - x0[2])*n[2];
            const scalar f = w > 0 ? 0.5*(1 + Foam::tanh(2*y/w)) : (y > 0 ? 1.0 : 0.0), r = 1 + f*(rhoRatio(M) - 1), p = 1 + f*(pRatio(M) - 1);
            x.r = p0/(s.R*T0)/s.rho*r; x.th = T0/s.T*p/r;
            for (int i = 0; i < 3; ++i) x.u[i] = u[i]/r;
        }
        Info<< "    shock at Mach " << M << nl;
    }
    bool closed = true;
    for (const r13::PatchData& d : k.patch) if (d.type != r13::WALL) closed = false;
    if (closed)
    {
        double m = 0, v = 0;
        for (label c = 0; c < md.N; ++c) { m += md.V[c]*(*a)[c].r; v += md.V[c]; }
        const double mean = props.getOrDefault<scalar>("meanDensity", found ? m/v*s.rho : p0/(s.R*T0))/s.rho;
        for (label c = 0; c < md.N; ++c) (*a)[c].r *= mean*v/m;
        Info<< "closed domain: mean density " << mean*s.rho << nl;
    }
    return [a](int c) { return (*a)[c]; };
}

// what a boundary face receives from the gas in a unit of time and per area, and the state of the gas there, from its sums
struct FaceLoad
{
    double J = 0, t[3] = {0, 0, 0}, heat = 0;           // mass out of the gas; pressure, stress; heat
    kin::GasState a;                                    // with stress and heat flux; density, velocity and temperature by the sums over 1/|v_n|
    FaceLoad(const double* L, double f, const r13::Vec& n, const r13::PatchData& pd, const r13::Vec& x)      // f: 1/(time times area)
    {
        J = f*L[0];
        const double r = f*L[5];
        if (!(r > 0)) return;
        double S[6], W[3], E = 0;
        for (int d = 0; d < 3; ++d) { a.u[d] = L[6 + d]/L[5]; W[d] = L[15 + d]/L[5]; }
        for (int k = 0; k < 6; ++k) S[k] = L[9 + k]/L[5] - a.u[kin::I2[k]]*a.u[kin::J2[k]];
        a.r = r; a.th = std::max((S[0] + S[3] + S[5])/3, 1e-9);
        const double u2 = a.u[0]*a.u[0] + a.u[1]*a.u[1] + a.u[2]*a.u[2];
        E = 3*a.th + u2;
        for (int k = 0; k < 6; ++k) a.s[k] = r*(S[k] - (kin::I2[k] == kin::J2[k] ? a.th : 0));
        for (int d = 0; d < 3; ++d)
        {
            a.q[d] = 0.5*r*(W[d] - E*a.u[d]);
            for (int k = 0; k < 3; ++k) a.q[d] -= r*S[kin::S2[d][k]]*a.u[k];
        }
        for (int d = 0; d < 3; ++d) t[d] = f*L[1 + d] - J*a.u[d];
        heat = f*L[4];                                  // wall: energy in its frame. Opening: without the enthalpy, the kinetic energy and the work
        if (pd.type != r13::WALL) heat -= J*(1.5*a.th + 0.5*u2) + t[0]*a.u[0] + t[1]*a.u[1] + t[2]*a.u[2];
        if (pd.type != r13::WALL) return;
        // the parts of stress and heat flux normal to a wall from what it receives, which is less noisy
        double b[3], bn = 0, qn = heat;
        const double y[3] = {x[0] - pd.origin[0], x[1] - pd.origin[1], x[2] - pd.origin[2]};
        for (int d = 0; d < 3; ++d)
        {
            const int e = (d + 1) % 3, g = (d + 2) % 3;
            b[d] = t[d] - a.r*a.th*n[d] - (a.s[kin::S2[d][0]]*n[0] + a.s[kin::S2[d][1]]*n[1] + a.s[kin::S2[d][2]]*n[2]);
            bn += b[d]*n[d];
            qn -= t[d]*(a.u[d] - pd.U[d] - pd.omega[e]*y[g] + pd.omega[g]*y[e]) + a.q[d]*n[d];
        }
        for (int k = 0; k < 6; ++k) { const int i = kin::I2[k], j = kin::J2[k]; a.s[k] += b[i]*n[j] + b[j]*n[i] - bn*n[i]*n[j]; }
        for (int d = 0; d < 3; ++d) a.q[d] += qn*n[d];
    }
};

struct Total { double J = 0, F[3] = {0, 0, 0}, heat = 0; };

std::vector<Total> totals(const kin::Cloud& cloud, size_t patches)
{
    std::vector<Total> t(patches);
    const double f = cloud.sampled > 0 ? 1/(cloud.sampled*cloud.dt) : 0;
    for (int b = 0; b < cloud.g.NB; ++b)
    {
        const int k = cloud.g.bPatch[b];
        const double A = cloud.g.bA[b];
        const FaceLoad l(&cloud.load[size_t(b)*kin::Cloud::NL], f/A, cloud.g.bn[b], cloud.patch[k], cloud.g.bx[b]);
        t[k].J += A*l.J; t[k].heat += A*l.heat;
        for (int d = 0; d < 3; ++d) t[k].F[d] += A*l.t[d];
    }
    return t;
}

} // namespace

int main(int argc, char *argv[])
{
    argList::addNote("Steady rarefied gas flow by particles: Fokker-Planck and BGK models and DSMC, on the cases of momentFoamR13 and momentFoamR26.");
    argList::noParallel();
    argList::addOption("threads", "n", "number of OpenMP threads (default: OMP_NUM_THREADS or all cores)");
    argList::addOption("model", "name", "DSMC, BGK, ESBGK, SBGK, linearFP, ESFP, cubicFP or quadraticEFP, in place of the entry kinetic { model; }");
    argList::addOption("production", "name", "Maxwell, G13 or G26, in place of the entry kinetic { production; }");
    #include "setRootCase.H"
    #include "createTime.H"
    #include "createMesh.H"
    if (args.found("threads")) omp_set_num_threads(args.get<label>("threads"));

    IOdictionary props(IOobject("momentProperties", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE));
    dictionary kd(props.subOrEmptyDict("kinetic"));
    for (const word o : {"model", "production"}) if (args.found(o)) kd.set(o, args.get<word>(o));
    const polyBoundaryMesh& pbm = mesh.boundaryMesh();
    Case k;
    readGas(props, k);
    const Scales& s = k.s;
    if (props.subDict("gas").found("collisions")) Info<< "gas { collisions; } is for the moment equations and not read here: the model says how particles collide" << nl;
    HashTable<const dictionary*> dictOf;
    const dictionary boundary(props.subOrEmptyDict("boundary"));
    const labelList typeOf(patchTypes(mesh, boundary, dictOf));
    MeshMap map;
    const r13::Mesh md = convertMesh(mesh, typeOf, s.L, map, 2.5, 1.5);
    readPatches(props, pbm, dictOf, typeOf, map, k);
    const kin::Geometry geo = convertParticles(mesh, map, md);
    wordList types(pbm.size(), "calculated");
    forAll(pbm, pi) if (polyPatch::constraintType(pbm[pi].type())) types[pi] = pbm[pi].type();

    // ---- model and numbers
    if (!kd.found("model")) FatalIOErrorInFunction(props) << "no model: give kinetic { model ESFP; } or the option -model ESFP" << exit(FatalIOError);
    const word model(kd.get<word>("model")), production(kd.getOrDefault<word>("production", "Maxwell"));
    const label order = kd.getOrDefault<label>("order", 1), degree = kd.getOrDefault<label>("degree", 2);
    const word interpolation(kd.getOrDefault<word>("interpolation", "random"));
    const scalar perCell = kd.getOrDefault<scalar>("particlesPerCell", 100);
    const label startSteps = kd.getOrDefault<label>("startSteps", 2000), steps = kd.getOrDefault<label>("steps", 10000), blocks = max(kd.getOrDefault<label>("blocks", 10), label(2)),
        every = max(kd.getOrDefault<label>("sampleEvery", 5), label(1));
    std::unique_ptr<kin::Cloud> own;
    try { own.reset(new kin::Cloud(geo, kin::Collisions(kin::modelOf(model), kin::productionOf(production), k.gas, order), perCell)); own->interpolate(interpolation, degree); }
    catch (const std::runtime_error& e) { FatalIOErrorInFunction(kd) << e.what() << exit(FatalIOError); }
    kin::Cloud& cloud = *own;
    cloud.patch = k.patch;
    for (int d = 0; d < 3; ++d) cloud.force[d] = k.force[d];
    cloud.seed = kd.getOrDefault<label>("seed", 1);
    cloud.fixedMass = props.getOrDefault<Switch>("fixedMass", false);
    cloud.coefficientMean = kd.getOrDefault<label>("coefficientMean", 50);

    bool found = false;
    const auto start = startState(mesh, md, map, k, props, types, found);
    const word weights(kd.getOrDefault<word>("weights", "volume"));
    if (weights == "mass") cloud.byMass(start, perCell);
    else if (weights != "volume") FatalIOErrorInFunction(kd) << "weights " << weights << ": volume or mass" << exit(FatalIOError);
    cloud.fill(start);
    const scalar unit = s.L/s.a, ofRelaxation = kd.getOrDefault<scalar>("relaxationShare", 0.2), ofCell = kd.getOrDefault<scalar>("cellShare", 0.3);
    scalar given = 0;
    if (kd.found("timeStep") && !kd.readIfPresent("timeStep", given)) given = 0;
    {
        const entry* e = kd.findEntry("timeStep");
        if (e && e->stream().size() == 1 && e->stream()[0].isWord()) given = 0;    // auto
    }
    cloud.dt = given > 0 ? given/unit : cloud.longestStep(ofRelaxation, ofCell);
    const int threads = omp_get_max_threads();
    Info<< nl << "momentFoamKinetic: model " << model << (order == 2 ? " of second order" : "") << (interpolation == "random" ? "" : interpolation == "polynomial" ? (", polynomials of degree " + Foam::name(degree)).c_str() : interpolation == "gradient" ? ", gradients of the cells" : ", means of the cells") << (model == "quadraticEFP" ? (", production " + production).c_str() : "") << ", " << geo.N << " cells, " << label(cloud.p.size()) << " particles, "
        << perCell << " per cell" << (weights == "mass" ? "" : " of medium volume at the density of reference") << ", time step " << cloud.dt*unit << ", " << threads << " threads" << nl << endl;

    const double t0 = omp_get_wtime();
    auto check = [&](const std::vector<Total>& t, label n, const char* what)
    {
        Info<< what << ' ' << n << "  steps " << label(cloud.step) << "  dt " << cloud.dt*unit << "  particles " << label(cloud.p.size()) << "  mass " << cloud.mass() << "  energy " << cloud.energy();
        forAll(map.patchOf, i) if (k.patch[i].type == r13::WALL) Info<< "  " << pbm[map.patchOf[i]].name() << ": F " << map.out(t[i].F)*s.p*(md.dim == 2 ? s.L : sqr(s.L)) << " heat " << t[i].heat*s.q*(md.dim == 2 ? s.L : sqr(s.L));
        Info<< "  " << omp_get_wtime() - t0 << " s" << endl;
    };

    // ---- on the way to the steady state: the time step follows the gas
    for (label i = 0, part = max(startSteps/5, label(1)); i < startSteps; ++i)
    {
        cloud.advance(true, false);
        if (given <= 0 && i % 50 == 49) cloud.dt = cloud.longestStep(ofRelaxation, ofCell);
        if ((i + 1) % part == 0) { check(totals(cloud, map.patchOf.size()), (i + 1)/part, "start"); cloud.clear(); }
    }

    // ---- mean values in blocks
    enum { NM = kin::Cloud::NM, NL = kin::Cloud::NL, NF = 14 };
    const size_t nc = geo.N, nb = geo.NB, np = map.patchOf.size();
    std::vector<double> sum(nc*NM, 0.0), load(nb*NL, 0.0), f1(nc*NF, 0.0), f2(nc*NF, 0.0);
    std::vector<std::vector<Total>> byBlock;
    long samples = 0, sampled = 0;
    cloud.count = kin::Counters();
    cloud.work = cloud.tFly = cloud.tSort = cloud.tCollide = 0;
    const label perBlock = max(steps/blocks, label(1));
    const double t1 = omp_get_wtime();
    for (label n = 0; n < blocks; ++n)
    {
        cloud.clear();
        for (label i = 0; i < perBlock; ++i) cloud.advance(true, i % every == every/2);
        if (cloud.samples == 0) cloud.advance(true, true);
        samples += cloud.samples; sampled += cloud.sampled;
        #pragma omp parallel for
        for (long c = 0; c < long(nc); ++c)
        {
            double a[NM];
            for (int j = 0; j < NM; ++j) { sum[c*NM + j] += cloud.sum[c*NM + j]; a[j] = cloud.sum[c*NM + j]/cloud.samples; }
            const kin::Moments26 m = kin::moments26(a);
            const double v[NF] = {m.r, m.th, m.u[0], m.u[1], m.u[2], m.s[0], m.s[1], m.s[2], m.s[3], m.s[4], m.s[5], m.q[0], m.q[1], m.q[2]};
            for (int j = 0; j < NF; ++j) { f1[c*NF + j] += v[j]; f2[c*NF + j] += v[j]*v[j]; }
        }
        for (size_t i = 0; i < load.size(); ++i) load[i] += cloud.load[i];
        byBlock.push_back(totals(cloud, np));
        check(byBlock.back(), n + 1, "block");
    }
    const double t2 = omp_get_wtime();

    // ---- fields
    const label time = label(std::lround(runTime.value())) + 1;
    runTime.setTime(scalar(time), time);
    autoPtr<volScalarField> rho = newField<scalar>(mesh, "rho", dimDensity, types), T = newField<scalar>(mesh, "T", dimTemperature, types), p = newField<scalar>(mesh, "p", dimPressure, types),
        D = newField<scalar>(mesh, "Delta", dimPressure*sqr(dimVelocity), types), eR = newField<scalar>(mesh, "rhoError", dimDensity, types), eT = newField<scalar>(mesh, "TError", dimTemperature, types);
    autoPtr<volVectorField> U = newField<vector>(mesh, "U", dimVelocity, types), q = newField<vector>(mesh, "q", dimMass/pow3(dimTime), types), eU = newField<vector>(mesh, "UError", dimVelocity, types),
        eQ = newField<vector>(mesh, "qError", dimMass/pow3(dimTime), types);
    autoPtr<volSymmTensorField> S = newField<symmTensor>(mesh, "sigma", dimPressure, types), eS = newField<symmTensor>(mesh, "sigmaError", dimPressure, types), R = newField<symmTensor>(mesh, "R", dimPressure*sqr(dimVelocity), types), M[3];
    const word mm[3] = {"mx", "my", "mz"};
    for (int i = 0; i < 3; ++i) M[i] = newField<symmTensor>(mesh, mm[i], dimPressure*dimVelocity, types);
    for (size_t c = 0; c < nc; ++c)
    {
        double a[NM], e[NF];
        for (int j = 0; j < NM; ++j) a[j] = sum[c*NM + j]/samples;
        for (int j = 0; j < NF; ++j) { const double m = f1[c*NF + j]/blocks; e[j] = Foam::sqrt(max(f2[c*NF + j]/blocks - m*m, 0.0)/(blocks - 1)); }
        const kin::Moments26 m = kin::moments26(a);
        const scalar f4 = s.p*sqr(s.a), f3 = s.p*s.a;
        rho->primitiveFieldRef()[c] = m.r*s.rho; T->primitiveFieldRef()[c] = m.th*s.T; p->primitiveFieldRef()[c] = m.p*s.p; D->primitiveFieldRef()[c] = m.D*f4;
        U->primitiveFieldRef()[c] = map.out(m.u)*s.a; q->primitiveFieldRef()[c] = map.out(m.q)*s.q; S->primitiveFieldRef()[c] = map.outS(m.s)*s.p; R->primitiveFieldRef()[c] = map.outS(m.R)*f4;
        eR->primitiveFieldRef()[c] = e[0]*s.rho; eT->primitiveFieldRef()[c] = e[1]*s.T; eU->primitiveFieldRef()[c] = map.out(e + 2)*s.a; eS->primitiveFieldRef()[c] = map.outS(e + 5)*s.p; eQ->primitiveFieldRef()[c] = map.out(e + 11)*s.q;
        for (int i = 0; i < 3; ++i)
        {
            tensor t(Zero);
            for (int j = 0; j < 3; ++j) for (int l = 0; l < 3; ++l) t[3*map.ax[j] + map.ax[l]] = m.m[kin::S3[i][j][l]]*f3;
            M[map.ax[i]]->primitiveFieldRef()[c] = symmTensor(t.xx(), t.xy(), t.xz(), t.yy(), t.yz(), t.zz());
        }
    }

    // ---- loads
    const fileName dir(runTime.path()/"postProcessing"/"momentFoamKinetic"/runTime.timeName());
    mkDir(dir);
    OFstream pf(dir/"patches.csv"), sf(dir/"surface.csv");
    pf.precision(12); sf.precision(9);
    pf << "patch,area,Fx,Fy,Fz,heat,massFlow,FxError,FyError,FzError,heatError,massFlowError" << nl;
    sf << "patch,x,y,z,area,nx,ny,nz,p,tx,ty,tz,q,Ux,Uy,Uz,T" << nl;
    const scalar As = md.dim == 2 ? s.L : sqr(s.L);
    Info<< nl << "patches: force of the gas" << (md.dim == 2 ? " per unit depth" : "") << ", heat and mass out of the gas, with standard errors" << nl;
    scalar worst = 0;
    forAll(map.patchOf, i)
    {
        const label pi = map.patchOf[i];
        scalar area = 0;
        Total t;
        forAll(pbm[pi], j)
        {
            const label b = map.start[i] + j;
            const scalar A = md.bA[b];
            const FaceLoad l(&load[size_t(b)*NL], 1/(sampled*cloud.dt*A), md.bn[b], k.patch[i], md.bx[b]);
            const vector u = map.out(l.a.u)*s.a, tr = map.out(l.t)*s.p, n = map.out(md.bn[b].data()), x = pbm[pi].faceCentres()[j];
            rho->boundaryFieldRef()[pi][j] = l.a.r*s.rho; T->boundaryFieldRef()[pi][j] = l.a.th*s.T; p->boundaryFieldRef()[pi][j] = l.a.r*l.a.th*s.p;
            U->boundaryFieldRef()[pi][j] = u; q->boundaryFieldRef()[pi][j] = map.out(l.a.q)*s.q; S->boundaryFieldRef()[pi][j] = map.outS(l.a.s)*s.p;
            area += A*As; t.J += A*l.J; t.heat += A*l.heat;
            for (int d = 0; d < 3; ++d) t.F[d] += A*l.t[d];
            sf << pbm[pi].name() << ',' << x.x() << ',' << x.y() << ',' << x.z() << ',' << A*As << ',' << n.x() << ',' << n.y() << ',' << n.z() << ',' << l.a.r*l.a.th*s.p << ','
               << tr.x() << ',' << tr.y() << ',' << tr.z() << ',' << l.heat*s.q << ',' << u.x() << ',' << u.y() << ',' << u.z() << ',' << l.a.th*s.T << nl;
        }
        double m[5] = {0, 0, 0, 0, 0}, v[5] = {0, 0, 0, 0, 0}, e[5];
        for (const auto& B : byBlock) { const double y[5] = {B[i].F[0], B[i].F[1], B[i].F[2], B[i].heat, B[i].J}; for (int d = 0; d < 5; ++d) { m[d] += y[d]/blocks; v[d] += y[d]*y[d]/blocks; } }
        for (int d = 0; d < 5; ++d) e[d] = Foam::sqrt(max(v[d] - m[d]*m[d], 0.0)/(blocks - 1));
        const vector F = map.out(t.F)*s.p*As, eF = map.out(e)*s.p*As;
        const scalar h = t.heat*s.q*As, eh = e[3]*s.q*As, J = t.J*s.rho*s.a*As, eJ = e[4]*s.rho*s.a*As;
        if (k.patch[i].type == r13::WALL) worst = max(worst, mag(eF)/(mag(F) + SMALL));
        pf << pbm[pi].name() << ',' << area << ',' << F.x() << ',' << F.y() << ',' << F.z() << ',' << h << ',' << J << ',' << eF.x() << ',' << eF.y() << ',' << eF.z() << ',' << eh << ',' << eJ << nl;
        Info<< "    " << pbm[pi].name() << ": area " << area << ", force " << F << " +- " << eF << ", heat " << h << " +- " << eh << ", mass flow " << J << " +- " << eJ << nl;
    }
    finish(*rho, pbm); finish(*T, pbm); finish(*p, pbm); finish(*U, pbm); finish(*q, pbm); finish(*S, pbm); finish(*R, pbm); finish(*D, pbm);
    finish(*eR, pbm); finish(*eT, pbm); finish(*eU, pbm); finish(*eQ, pbm); finish(*eS, pbm);
    for (int i = 0; i < 3; ++i) finish(*M[i], pbm);

    const kin::Counters& n = cloud.count;
    Info<< nl << "collisions: " << 100.0*n.limited/max(n.cells, 1L) << " % of the cells at the limit of their target or noise, " << 100.0*n.few/max(n.cells, 1L) << " % by ESFP in place of the nine coefficients" << nl;
    if (cloud.lost > 0) Info<< "    " << label(cloud.lost) << " particles lost on their way through the cells" << nl;
    Info<< "one particle and step: " << 1e9*(t2 - t1)*threads/cloud.work << " ns times threads (flight " << 1e9*cloud.tFly*threads/cloud.work << ", sorting " << 1e9*cloud.tSort*threads/cloud.work
        << ", collisions and moments " << 1e9*cloud.tCollide*threads/cloud.work << ")" << nl;
    Info<< nl << "momentFoamKinetic converged: " << omp_get_wtime() - t0 << " s, max|r| " << worst << " (largest standard error of the force on a wall over that force)" << nl
        << "fields and loads written to time " << runTime.timeName() << nl << "End" << nl << endl;
    return 0;
}
