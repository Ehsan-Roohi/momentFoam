/*---------------------------------------------------------------------------*\
Application
    momentFoamR13

Description
    Steady rarefied gas flow by the nonlinear regularized 13-moment (R13)
    equations on any OpenFOAM mesh in two or three dimensions: walls of any
    shape with slip and temperature jump, free stream, pressure inlets and
    outlets, openings for single molecules, planes of symmetry, wedges and
    cyclic patches.

    Input:  constant/momentProperties, system/momentSolution (optional),
            fields rho U T q sigma of the start time (optional).
    Output: rho p T U q sigma, forces and heat of every patch, and
            postProcessing/momentFoamR13/<time>/{patches,surface}.csv.
\*---------------------------------------------------------------------------*/

#include "momentFoam.H"

int main(int argc, char *argv[]) { return momentFoamMain<false>(argc, argv); }
