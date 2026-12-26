/*---------------------------------------------------------------------------*\
Application
    momentFoamR26

Description
    Steady rarefied gas flow by the nonlinear regularized 26-moment (R26)
    equations of Gu & Emerson (J. Fluid Mech. 636 (2009) 177) on any OpenFOAM
    mesh in two or three dimensions. Reads the same cases as momentFoamR13,
    solves the R13 equations first and starts from their solution.

    Input:  constant/momentProperties, system/momentSolution (optional),
            fields rho U T q sigma (R Delta mx my mz) of the start time
            (optional).
    Output: rho p T U q sigma R Delta, m as mx = m_xjk, my = m_yjk and
            mz = m_zjk, forces and heat of every patch, and
            postProcessing/momentFoamR26/<time>/{patches,surface}.csv.
\*---------------------------------------------------------------------------*/

#include "momentFoam.H"

int main(int argc, char *argv[]) { return momentFoamMain<true>(argc, argv); }
