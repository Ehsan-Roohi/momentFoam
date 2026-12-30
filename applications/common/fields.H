/*---------------------------------------------------------------------------*\
  What the programs of momentFoam share: scales, reading and writing of fields.
\*---------------------------------------------------------------------------*/
#ifndef MOMENT_FIELDS_H
#define MOMENT_FIELDS_H

#include "Time.H"
#include "fvMesh.H"
#include "volFields.H"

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

#endif
