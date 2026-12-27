# momentFoam

Steady rarefied gas flow by the nonlinear regularized 13-moment (R13) and 26-moment (R26) equations on any OpenFOAM mesh, in two or three
dimensions. You give a geometry, a mesh and the conditions on its patches, as for any OpenFOAM solver; the programs `momentFoamR13` and `momentFoamR26` give density,
velocity, temperature, pressure, stress and heat flux, and the force and the heat on every wall. Both take the same case; see [R26](#r26) for what is different.

It takes meshes of blockMesh, snappyHexMesh or a converter (gmshToFoam, fluentMeshToFoam), with cells of any shape. Slow
flow, flow driven by pressure or by moving walls, bodies in subsonic and supersonic streams, and normal shocks are solved by the same program.

Results, an interactive view of the shocks and first steps are on the [web page of momentFoam](https://ehsan-roohi.github.io/Boltzmann-SI/momentFoam/).

**This is the branch `r26-validation`**, December 2026: version 0.1 with a second R26 program, written independently of the one in version 0.2, and with checks against DSMC of the geometries that 0.1 had not
checked (step, duct, cube, heated cavity, grain). The released version is 0.2 on the branch `main`. Its programs have the same names: to keep both, build this branch with another `FOAM_USER_APPBIN`. Developed by Ehsan Roohi, University of Massachusetts Amherst, with the AI assistant Claude.
"What it does not do" below names the limits that were found. Beyond the reach of R13, at larger Knudsen numbers,
[boltzmannFoam](https://github.com/Ehsan-Roohi/boltzmannFoam) solves the Boltzmann equation itself on the same kind of mesh.

## Build

    git clone -b r26-validation https://github.com/Ehsan-Roohi/momentFoam.git
    cd momentFoam
    source <OpenFOAM>/etc/bashrc          # openfoam.com; tried with v1912 and v2412
    applications/momentFoamR13/Allwmake
    applications/momentFoamR26/Allwmake

The headers of Eigen 3 are needed (package `libeigen3-dev`, or `EIGEN_INC=<folder>`). Intel's MKL (`MKL_DIR` or `MKLROOT`) is used if it is found, for the direct factorisation
in wedges and in one dimension; without it Eigen does this more slowly, with the same results to 14 digits. On Unity (UMass) the script loads the modules
`openmpi/4.1.6 openfoam/2512` by itself; the build with v2512 has not been tried yet.

    tests/Alltest                         # eleven cases of momentFoamR13 against reference loads, one to two minutes on two cores
    tests/Alltest -r26                    # six cases of momentFoamR26, one to two minutes
    python3 validation/run.py             # both programs on nine flows against exact solutions, DVM and DSMC, about seven minutes

On a cluster run the tests as a job, for example `srun -c 4 --mem=8G -t 30 tests/Alltest`.

## Run

    cd tutorials/particle && ./Allrun

| tutorial | flow | cells | time |
|---|---|---|---|
| `particle` | a grain given as STL surface, snappyHexMesh, slow stream, Kn 0.1 | 9 988 | 7 s |
| `sphereMach2` | sphere at Mach 2, Kn 0.1, snappyHexMesh, compared with DSMC | 10 464 | 24 s |
| `cylinderMach5` | cylinder at Mach 5, Kn 0.1, compared with DSMC | 3 072 | 5 s |
| `cylinderMach2` | cylinder at Mach 2, Kn 0.1, compared with DSMC | 2 048 | 1 s |
| `normalShock` | shock at Mach 4, compared with DSMC | 260 | 0.2 s |
| `normalShockPrecursor` | shock at Mach 8 with the kinetic-precursor closure, compared with DSMC | 560 | 2 s |
| `ring` | gas between two rotating cylinders of different temperature, compared with the exact solution of the linear R13 equations | 2 048 | 2 s |
| `channel` | channel driven by a body force, cyclic patches, compared with a published R13 code | 64 | 0.1 s |
| `cavity3D` | lid-driven flow in a cube, Kn 0.1 | 4 000 | 4 s |
| `backwardStep` | step between two pressures | 4 352 | 2 s |
| `ductSI` | argon through a square duct, SI units | 1 536 | 1 s |

Times on two cores of a cloud machine. Start from the tutorial that is closest to your flow. A sphere in 78 214 cells (a million unknowns) takes 95 s and 3.4 GB of memory on
the same two cores.

**Your own geometry.** Make the mesh, look at the names of its patches in `constant/polyMesh/boundary`, and give each of them a
condition in `constant/momentProperties`:

    gas { viscosity 0.0797885; }                    // mu/(rho sqrt(RT) L) = Kn/sqrt(pi/2)
    boundary
    {
        body   { type wall; T 1; }
        stream { type freeStream; p 1; T 1; U (0.2 0 0); }
    }

Then run `momentFoamR13` (option `-threads n`). If nothing else is said, all numbers are in units of a reference length, pressure
and temperature with R = 1; with `reference` and `gasConstant` they are SI (see `ductSI`).

A mesh for planar flow is one cell thick with `empty` patches; `cyclic`, `symmetryPlane` and `symmetry` patches need no entry. For
flow with axial symmetry use a `wedge` of 10 degrees in all (half angle 5): on thinner wedges a false mode can grow. Where it does not, 5 degrees in all
are more accurate: the drag of a sphere in a slow stream was then within 0.15 % of the exact R13 value, with 10 degrees within 0.6 %.

**Mesh size.** Four cells per mean free path are enough for a shock with `R13-2003` (with eight and sixteen the numbers change by less than 1 %).
In slow flow the first cell at a wall may be as thick as a mean free path (1.4 for the sphere at Kn 0.01 below). In a fast stream the gas at the front of a body is dense and
its mean free path short: at Mach 5, Kn 0.1 it is 0.8 % of the diameter, and the first cell has to be about as thin, or the run stops at a lower Mach number.
`checkMesh` tells about bad cells; the solver prints how many faces are non-orthogonal or skewed.

## constant/momentProperties

| entry | meaning | default |
|---|---|---|
| `gas { gasConstant; viscosity; referenceTemperature; viscosityExponent; }` | mu = viscosity (T/referenceTemperature)^viscosityExponent | 1; -; reference temperature; 1 |
| `gas { collisions; }` | `Maxwell` molecules, or `Shakhov` for the relaxation model: the coefficients in the closures of m, R and Delta are then 3/2, 7/6 and 2/3 times those of Maxwell molecules | `Maxwell` |
| `reference { length; pressure; temperature; }` | scales of the equations | 1 |
| `initial { p; T; U; startLayer; }` | uniform start state; startLayer: thickness of the layer of slow gas at walls at the start | those of the free stream |
| `initial { shock { position; thickness; } }` | start from a normal shock in the stream | |
| `fixedMass on` | keep the mass of the start state: holds a normal shock in its place | off |
| `precursor { velocities; from; to; width; allTerms; }` | normal shock on one row of cells: molecules that come back through the shock from the kinetic equation, see "Kinetic precursor" | not used; 16; 0.1; 0.3; 0.5; on for Maxwell molecules, off for `Shakhov` |
| `meanDensity` | of a closed domain | p/(RT) of the start |
| `acceleration (x y z)` | body force per mass | 0 |
| `closure` | see below | `R13-2013`; `R13-2003` if a stream is faster than sound |
| `wallClosure`, `wallClosureRange` | closure next to walls, and over how many mean free paths it passes into the other | `R13-linear` if the closure of the gas has Navier-Stokes products, else the same; 3 |
| `wallConditions` | `Maxwell` or `Onsager` | `Maxwell` |
| `wallPressure` | `normal`: the effective pressure of Maxwell's conditions, p + sigma_nn/2 - Delta/(120 RT) - R_nn/(28 RT); `tangential`: with sigma_tt, planar only | `normal` |
| `wallExtrapolation` | what is extrapolated from the gas to a wall: `waves` (p and the waves that run to the wall) or `flux` (p, shear stress, heat flux) | `waves` |
| `cornerFaces` | layers of wall faces next to concave edges that get p, tangential velocity and temperature from the gas | 2 |
| `rhieChowLength`, `rhieChowViscous`, `rhieChowKinetic` | pressure-velocity coupling | `faces`; 1; 16/15 |
| `portSecondCellRatio`, `wallSecondCellRatio` | choice of the second cell behind a boundary face | 2.5; 1.5 |

Conditions in `boundary`, one per patch:

    { type wall; T; U (0 0 0); omega (0 0 0); origin (0 0 0); accommodation 1; }
    { type freeStream; p; T; U; }                         // everywhere on the outer boundary: it finds by itself where the stream enters
    { type pressureInlet; p; T; }
    { type pressureOutlet; p; velocity relaxed; }         // or fixed

If the folder of the start time holds the fields `rho U T q sigma`, the run starts from them (restart).

## system/momentSolution (optional)

`tolerance 1e-9` (largest residual), `courant0` (first pseudo-time step; without it 1e4, nearly Newton's method, and if that fails 2 and 0.05), `maxIter 400`,
`krylovTolerance 1e-3`, `krylovSteps`, `verbose`, `preconditioner auto|lu|ilu` (auto: incomplete factorisation with `fill 2` levels; above 15 000 cells with a correction over groups of
`coarseCells 50` cells, and in three dimensions `fill 1`; direct factorisation for wedges and one dimension, and for planar flow if the other fails).

For streams faster than sound the program goes to the solution by stages, and the log names them. You can change: `dissipation 1` (third order, in place of the
kinetic part of the flux of Rhie and Chow), `dissipationStages (1 0.3 0.1 0)` (first-order dissipation on the way), `startMach` (2.5 for bodies, 4 for a normal
shock: faster streams are reached from there by steps, halved where one fails), `stageTolerance`. `viscosityFactors (3 1)` starts from a larger
viscosity. If a stage fails, the results are those of the stage before it, and the log says which one that was.

## Results

- `<time>/`: `rho p T U q sigma`, in the cells and on the patches (paraFoam, foamToVTK).
- `postProcessing/momentFoamR13/<time>/patches.csv`: area, force of the gas, heat and mass flow of every patch. For planar flow per unit depth. The heat
  of a wall is q_n plus the work of the shear stress on the slip, as DSMC counts it.
- `postProcessing/momentFoamR13/<time>/surface.csv`: position, normal, pressure, traction, heat, velocity and temperature on every face.

## Equations

Balances of mass, momentum, energy, stress and heat flux for Maxwell molecules, closed by algebraic expressions for m_ijk, R_ij and Delta.
The names of the closures are those of Timokhin, Struchtrup, Kokhanchik and Bondar (2017), who compared them for shocks:

| `closure` | equations there | |
|---|---|---|
| `R13-2003` | (11)-(13) | Struchtrup and Torrilhon 2003, with all terms |
| `R13-2003restricted` | (14)-(16) without the products of stress with stress | without the terms of fourth order |
| `R13-2005` | (14)-(16) | Struchtrup 2005 |
| `R13-2008NSF` | (17)-(19) | products with the derivatives of velocity and temperature |
| `R13-2008` | (17)-(19) | products of stress and heat flux in their place |
| `R13-2013` | (20)-(22) | Rana, Torrilhon and Struchtrup 2013 |
| `R13-linear` | (10) | derivatives of stress and heat flux alone |

Walls: nine conditions (planar: six) from Maxwell's accommodation model (Torrilhon and Struchtrup 2008). `wallConditions Onsager` changes the coefficients
to those of Rana and Struchtrup (2016), in the form of Theisen and Torrilhon (2021); the comparisons with their code below use them.

Method: finite volumes with one unknown vector (13 numbers, planar 9) per cell and per boundary face; least-squares gradients; the split of
Gu and Emerson (2007) for stress, heat flux and closure terms; fully coupled Newton method with pseudo-time, GMRES and a preconditioner from the Jacobian.

## R26

`momentFoamR26` solves the 26-moment equations of Gu and Emerson (J. Fluid Mech. 636 (2009) 177): the unknowns m_ijk, R_ij and Delta, which R13 takes from algebraic
expressions, have balances of their own (26 numbers per cell, planar 17), and the closure is one order higher (phi_ijkl, psi_ijk, Omega_i). It reads the same case as
`momentFoamR13`: replace the name of the program in `Allrun`. It first solves the R13 equations roughly and starts from them. Besides the fields of R13 it writes `mx my mz`
(m_xij, m_yij, m_zij), `R` and `Delta`.

| entry (R26 only) | meaning | default |
|---|---|---|
| `gas { scattering; alpha; }` | rates of phi and psi: `GuEmerson`, the five numbers of the paper; `inversePower5`, molecules that repel with r^-5; `VSS` with `alpha`, the molecules of a DSMC with omega = 1 | `GuEmerson` |
| `gas { collisions Shakhov; }` | rates of the relaxation model | `Maxwell` |
| `wallMoments` | last two conditions at a wall: `fluxes`, for psi_nnn and psi_nab; `GuEmerson`, their C6 and C7, planar flow only | `fluxes` |
| `startFrom` in `system/momentSolution` | `R13`, or `uniform` gas | `R13` |

`closure`, `wallClosure` and `wallConditions` belong to R13 and here only shape the start.

**The equations were derived again, not copied.** `tests/r26/bulk_check.py` takes random distributions with exact moments and finds the balances of all 26 moments and the closure
of the program right to 2e-14 or better, and the rates by doing the scattering integral. `tests/r26/wall_check.py` does the same for the 17 conditions at a wall (planar 11), 4e-15.
Three things came out of it:

- Where the paper writes angular brackets over three or four indices together with d_k u_l (the terms 6/7 R_<ij d_k u_k> and 8 m_<ijk d_l u_l>, and one in Omega), the bracket goes
  over all of them. Read as a product with the divergence, three terms come out wrong; in the lid-driven cavity at Kn 0.2 this changes the force and the heat of the lid by less than 0.05 %.
- C1, C2, Y1, Y2 and Y3 depend on the law of scattering through one number r = int sin^4 / int sin^2. The numbers of the paper, 2.097, 0.291, 1.698 and 1.203, belong to one r = 0.324, but
  the fifth, 0.854, does not: that r gives 0.342. For a force r^-5 (r = 0.631) they are 1.873, -0.381, 1.570, 1.394, -1.040. In the cavity at Kn 0.2 the choice
  changes the force by 0.4 to 0.7 % and the heat by 0.7 to 1.1 %, and the numbers of the paper are nearest to DSMC. They stay the default.
- The conditions C6 and C7 of the paper contain a moment of rank five that the 26 moments do not have. The fluxes used here do not, and they exist in three dimensions too.

## Checks

### Against published solutions of the R13 equations

These show whether the program solves the R13 equations, apart from how good these equations are. The first five flows are linear: the program is
nonlinear and runs them with amplitudes of 1e-4. Kn is mu/(rho sqrt(RT) L); the factor chi~ = 1 of these papers is `accommodation 1.1124`.

| flow | published solution | mesh | difference |
|---|---|---|---|
| ring between rotating cylinders of different temperature, Kn 0.1 | exact solution, Theisen and Torrilhon 2021 | 32 x 64 | temperature 0.06 %, velocity 0.08 %, heat flux 0.3 %, stress 0.4 %, pressure 2.9 % of its small variation; three to four times less on 64 x 128 |
| eccentric cylinders at rest, Kn 0.05, 0.1, 0.2, 0.4 | heat flow, table 1 of Himanshi et al. 2026 | 32 x 64 | +0.04, +0.02, 0.00, -0.04 % |
| lid-driven cavity, Kn 0.08 and 0.2 | the code fenicsR13 of Theisen and Torrilhon | 64 x 64 | force on the lid +0.06, +0.13 %; away from the walls velocity 0.4, 0.9 %, heat flux 0.4, 0.2 %, stress 0.3, 0.2 %, temperature 1.1, 1.9 % of its small variation |
| channel with a body force, Kn 0.0625, 0.125, 0.25, 0.5, 1 | fenicsR13, middle of a channel of length 8 | 64 across | flow rate +0.01, 0.00, -0.01, 0.00, +0.16 % |
| sphere in a slow stream, Kn 0.03, 0.1, 0.3 (with the radius) | closed form, Torrilhon 2010, Padrino et al. 2019 | wedge of 5 degrees, 80 x 32 | drag +0.14, +0.07, +0.13 % |
| normal shocks, Mach 2, 4, 8, `R13-2003` | the author's solver for arXiv:2612.01790 | 1 600 cells | all profiles 0.06 to 0.21 % |
| the same shocks | Timokhin et al. 2017, points read from the figure | | 0.5 to 1.6 % at Mach 2 and 4, 1 to 5 % at Mach 8 |

Differences are roots of the mean square over the flow, in shares of that of the solution (shocks: of the range of the quantity). "Away from the walls" leaves out
one sixteenth of the cavity at every wall: at the corners of the lid the solution is singular. In a channel of finite length the pressure is not constant; the flow
rate of fenicsR13 is divided by the force that is left in the middle (0.96 to 1.01 of the body force).
What is not resolved: the slow flow that the temperatures drive between the eccentric cylinders (1e-4 of the scale of the heat flow) differs by 14 % at Kn 0.4 and by more
at smaller Kn on this mesh.

### The geometries that version 0.1 had not checked

Version 0.1 compared the backward step, the duct, the cube and the grain (an uneven body from an STL file) only with earlier runs of the program itself, and the lid-driven cavity only in the linear limit. `validation/run.py`
runs the checks below; its cases, the references and the SPARTA decks are in `validation/`.

**Does `momentFoamR13` solve the R13 equations?** Against fenicsR13 (linear, viscosity 0.1; differences as above, one sixteenth at the walls left out):

| flow | cells per length | difference |
|---|---|---|
| cavity heated from below | 64, 128 | heat from the hot wall +0.10, +0.06 %; temperature 0.2, 0.1 %, heat flux 0.2, 0.1 %, stress 0.6, 0.2 %, pressure 0.6, 0.1 %, velocity 2.4, 1.0 % |
| backward step | 64, 128 | pressure gradient over the mass flow in both channels within 0.1 %; around the step velocity 1.2, 0.9 %, pressure 2.3, 1.9 %, stress 6.1, 4.8 % |

The edge of the step is a singular point, and the difference there falls only like the cell size to the power 0.4: make the mesh fine at sharp edges. Two checks within the program: the mass flow of the
tutorial `ductSI` (pressure ports, SI units) is 0.25 % below that of a long duct with a body force at the same Knudsen number, and the three-dimensional equations give a planar cavity back with a median
difference of 3e-5 in the velocity (2e-3 in the corner cells, where the derivative along the wall is formed in another way).

**How good are R13 and R26?** Against DSMC (SPARTA) of the same Maxwell molecules, diffuse walls. Root of the mean square difference in % of the range of the quantity; for the cavities with a lid on both centre
lines, otherwise over the whole flow:

| flow | quantity | R13 | R26 | scatter of DSMC |
|---|---|---|---|---|
| lid-driven cavity, lid 100 m/s in argon, Kn 0.05 | density, velocity, temperature, shear stress, heat flux x, y | 2.0, 0.3, 5.6, 0.7, 4.0, 2.6 | 0.5, 0.2, 1.0, 0.3, 3.5, 1.7 | |
| the same, Kn 0.2 | | 6.8, 2.1, 19.3, 5.9, 14.2, 16.0 | 2.4, 0.9, 3.0, 1.1, 10.4, 10.2 | |
| cavity heated from below, 400 and 300 K, Kn 0.1 | density, temperature, heat flux x, y, normal stress | 3.2, 2.3, 1.3, 4.9, 17 | 0.8, 0.9, 0.9, 1.7, 9 | 0.4, 0.3, 0.3, 0.7, 4 |
| | heat from the hot wall | +4.9 | +3.7 | |
| square duct, body force 0.3 RT/L, Kn 0.1 | velocity, temperature, axial heat flux, shear stress | 3.4, 18.6, 11.7, 1.0 | 1.0, 6.3, 11.3, 0.8 | 0.2, 3.0, 2.5, 0.2 |
| | mass flow | -3.8 | -1.1 | |
| backward step, pressure 1 to 0.5, Kn 0.05 | pressure, velocity x, y, shear stress, temperature, heat flux x, y | 0.5, 1.8, 2.1, 1.2, 9.5, 6.8, 3.7 | 0.3, 1.0, 1.4, 1.0, 9.1, 6.5, 3.7 | 0.3, 0.7, 1.2, 0.7, 7.3, 5.4, 3.7 |
| | mass flow | -2.4 | -1.3 | |
| lid-driven cube, lid 100 m/s, Kn 0.1 | density, velocity x, y, temperature, shear stress, heat flux x, y | 0.9, 1.6, 1.9, 6.0, 5.1, 6.9, 8.4 | 0.5, 1.0, 0.9, 4.1, 1.4, 5.8, 10.7 | 0.3, 0.4, 0.6, 2.7, 0.7, 2.2, 4.6 |
| grain of `tutorials/particle` at 400 K, held in a square tube of 300 K whose walls slide along it at 100 m/s, Kn 0.1 | drag | -0.5 | +1.0 | 0.2 |
| | heat from the grain | +5.4 | +1.6 | 0.2 |
| | density, velocity x, temperature, shear stress, heat flux x, y | 2.2, 1.5, 2.2, 3.7, 3.5, 3.2 | 1.9, 1.1, 2.0, 3.7, 3.4, 3.1 | 1.6, 1.0, 1.6, 3.5, 3.3, 2.9 |
| channel, force 0.02 RT/L, Kn 0.1, 0.5, 1, against a discrete-velocity solution | velocity, % of that in the middle | 3.2, 5.5, 9.5 | 1.2, 5.2, 6.7 | |
| Couette flow, Kn 0.1 to 1 | heat flux along the wall next to it | 24 to 42 too high | 40 to 65 too low | |

![R13 and R26 against DSMC and a discrete-velocity solution in seven flows](validation/r13_r26_dsmc.png)

Cells per length: cavities and step 64, duct 32, cube 32, channel and Couette flow 128. The grain is cut out of 24 x 24 x 24 cells by snappyHexMesh, with cells of half the size at its surface, 16 584 in all
(R13 19 s, R26 59 s); with 32 x 32 x 32 the drag and the heat change by 0.2 to 0.4 %. All numbers of the last run are in `validation/results.csv`; `validation/figure.py` draws the figure.
The DSMC data of the lid-driven cavity belong to an article in preparation and are not in the repository; without them `run.py` solves these two flows and compares nothing.

R26 is the better one nearly everywhere, most of all for the temperature of the driven cavity. It is not better for the heat flux along a wall in shear flow, for the axial heat flux in the duct, for the drag of the grain and for q_y in the
cube, where it is too large at the downstream edge of the lid (13.3, 11.7, 10.7 % on 16, 24 and 32 cells). Where the difference is not much larger than the scatter (temperature and heat flux behind the step, the fields around the grain) the comparison says little.
The cells of these DSMC runs are 0.25 mean free paths wide, for the step 0.4 at the inlet and 0.2 at the outlet (for the grain 0.44, with near partners for the collisions). That makes the gas of DSMC more viscous by about 0.7 %, for the step by 1.8 to 0.5 % (Alexander, Garcia and Alder 1998), and its mass flow smaller by about as much.

A pressure port is not the same thing in DSMC and here within a mean free path or two. For the step the pressures of the ports were therefore corrected once, so that the mean pressures at x/L = 0.3 and 4.7 agree; with
the pressures of the first and last cells of DSMC the mass flow is 5.3 % (R13) and 4.0 % (R26) too small.

### R26

- **Two programs, one answer.** The R26 program of version 0.2 on `main` was written separately from this one. `validation/run.py` runs with the programs of version 0.2 as they are, on the same meshes: the
  loads of the two R26 programs differ by less than 0.01 %, density, velocity, temperature, stress and heat flux by 0.03 % of their range or less (root of the mean square over the flow; cavities, duct, step and cube),
  R_ij, Delta and m_ijk by 0.13 % or less; in single cells by up to 0.7 and 2.8 %. The results of R13 are the same. So the numbers of the table above hold for version 0.2 too.
- Channel and Couette flow at small amplitude: with 128 cells the velocity and the heat flux along the wall are within 0.4 % of exact solutions of the linear R26 equations, derived independently
  (E. Roohi, November 2026) and found again by a second method (`tests/r26/slab.py`, all digits of eight cases).
- The new unknowns in the lid-driven cavity against moments sampled in DSMC, on the centre lines, Kn 0.05 and 0.2: m_ijk 2 to 3 and 4 to 6 % of the range, R_ij 4 and 8 to 11 %, Delta 12 and 10 %.
- Normal shocks: at Mach 2 the shock is 10 % too thin, the stress 3 % too small and the heat flux 8 % too large, at Mach 4 28, 4 and 15 %. At Mach 6 and 8 there was no solution. Use R13 for shocks.
- Of the tutorials, `channel`, `ring`, `backwardStep`, `ductSI`, `cavity3D` and `particle` converge (0.1, 2, 5, 4, 17 and 31 s on two cores), and `normalShock`; `cylinderMach2` does not.

### Normal shocks against DSMC

**R13 alone** against DSMC (SPARTA, VHS molecules with viscosity ~ T; the data are in `results/dsmc`), eight cells per mean free path. The three numbers are the thickness from the
largest slope of the density, the largest stress and the largest heat flux, in units of lambda_1, p_2 and p_2 sqrt(R T_2):

| Mach | DSMC | R13-2003 | R13-2005 | R13-2013 |
|---|---|---|---|---|
| 2 | 5.35, 0.111, 0.187 | 5.40, 0.113, 0.187 | (4.94), 0.116, 0.182 | 5.18, 0.116, 0.181 |
| 4 | 5.39, 0.176, 0.372 | 5.77, 0.175, 0.372 | (4.94), 0.184, 0.360 | 5.12, 0.211, 0.306 |
| 6 | 7.07, 0.190, 0.424 | 7.63, 0.188, 0.423 | (6.25), 0.198, 0.409 | 6.52, 0.241, 0.322 |
| 8 | 8.82, 0.194, 0.445 | 9.70, 0.192, 0.443 | (7.71), 0.203, 0.428 | 8.15, 0.254, 0.325 |

With R13-2003 stress and heat flux agree within 2 % at all four Mach numbers, while the shock becomes too thick (10 % at Mach 8). With R13-2013, the closure for slow flow, the stress
is 31 % too large and the heat flux 27 % too small at Mach 8. The thickness of R13-2005 stands in brackets: its density has a short steep piece that becomes steeper on
every finer mesh. Ahead of the shock the temperature of R13-2003 and R13-2005 falls to that of the stream too early, that of R13-2013 too
late: at Mach 8, sixteen mean free paths in front, DSMC has 7 % of the temperature rise, the first two less than 0.1 %, the third 14 %.
All seven closures converge at Mach 2, 4, 6, 8 and 20, within seconds.

![Normal shocks at Mach 2 to 8: R13 against DSMC](results/shocks.png)

**Kinetic precursor.** In front of a strong shock the few molecules that run upstream carry most of the stress, the heat flux and the higher moments, and
no expression in local gradients gives them. The closure of E. Roohi (arXiv:2612.01790) integrates the relaxation model of Shakhov for these molecules, from the gas
behind the shock to the stream, takes a distribution of Grad for the others, and closes m, R and Delta with both where the density has risen by less than about a
fifth of the jump. Add `precursor { velocities 16; }` to `momentProperties` (tutorial `normalShockPrecursor`).

With `collisions Shakhov`, the gas of that paper, the largest stress and heat flux and the profiles of both in its figure 4 are met within 0.2 % at Mach 3, 8 and 20, and
the slope of the density at the midpoint within 0.3 % at Mach 8 and 20. Where the precursor closure ends the slope has a small false maximum: in the paper 8 and 13 %
above the value at the midpoint at Mach 8 and 20, here 2 and 3 %.

For Maxwell molecules, which the paper does not treat, against the DSMC of the table above (root of the mean square over the profile, in % of the range of the quantity):

| Mach | temperature: R13-2003, with precursor | stress | heat flux | thickness |
|---|---|---|---|---|
| 2 | 0.6, 1.0 | 1.0, 1.9 | 1.8, 2.6 | +0.9, 0.0 |
| 4 | 2.2, 0.9 | 3.5, 1.2 | 4.0, 2.0 | +7.3, +6.2 |
| 6 | 3.1, 1.2 | 4.6, 1.6 | 5.3, 2.3 | +7.9, +6.7 |
| 8 | 3.8, 1.4 | 5.7, 2.0 | 6.4, 2.7 | +10.0, +8.7 |

It helps from Mach 4 on and not at Mach 2, and does little for the thickness. Far ahead of the shock the temperature now rises somewhat too early, because the returning
molecules are those of the relaxation model and not of the DSMC gas. The paper leaves out one part of Delta for the Shakhov gas (`allTerms off`); for Maxwell molecules
keeping it is closer to DSMC.

![R13 shocks against published R13, and with the kinetic precursor against DSMC](results/shocks_published_precursor.png)

### Bodies

**Bodies in supersonic streams**, Kn 0.1, diffuse wall at the temperature of the stream, against DSMC (SPARTA; units p D and p sqrt(RT) D per depth, for the sphere p D^2 and
p sqrt(RT) D^2):

| body | mesh, first cell | drag: DSMC, R13 | heat: DSMC, R13 |
|---|---|---|---|
| cylinder, Mach 2 | 32 x 64, 3.9 % of D | 6.077, 6.004 (-1.2 %) | 3.072, 3.017 (-1.8 %) |
| cylinder, Mach 5 | 48 x 64, 0.7 % | 34.40, 34.06 (-1.0 %) | 57.70, 59.37 (+2.9 %) |
| cylinder, Mach 10 (12 s) | 64 x 64, 0.4 % | 141.5, 137.2 (-3.1 %) | 570.3, 571.6 (+0.2 %) |
| sphere, Mach 2, snappyHexMesh | 10 464 cells, 4.2 % | 4.767, 4.663 (-2.2 %) | 3.343, 3.262 (-2.4 %) |

![Cylinder at Mach 2, 5 and 10: R13 against DSMC](results/cylinder.png)

Pressure, friction and heat follow DSMC up to about 110 degrees from the front. Behind the body R13 is not good: at Mach 10 the gas there is much too hot, and beyond 120 degrees the heat
flux has the wrong sign, at less than 1 % of its value at the front.

The closure `R13-linear` next to walls, over three local mean free paths, is a choice made here and not one from the literature. With the products of `R13-2008` in its place the heat at Mach 2 is 5.5 % low
instead of 1.8 %, and the cylinder converges up to Mach 3.8 only.

**Sphere in a slow stream** against Millikan's drag, that is, against experiments (fit of Allen and Raabe, corrected for the finite distance of the outer boundary), wedge of 10 degrees, 1 280 cells, 3 s each. Kn = lambda/D:

| Kn | 0.01 | 0.02 | 0.05 | 0.1 | 0.2 | 0.4 |
|---|---|---|---|---|---|---|
| drag / Millikan | 0.999 | 1.001 | 1.005 | 1.003 | 0.965 | 0.83 |

Up to Kn 0.1 within 0.5 %. Beyond Kn 0.2 the R13 equations themselves are at their end.

**Another program**: with `wallExtrapolation flux; wallPressure tangential; rhieChowLength volume;` cavities and the backward step equal those of an earlier planar R13 solver
of the author to 14 digits. A cube turned in space gives the same fields to 15 digits.

## What it does not do

- Bodies in fast streams have been tried at Kn 0.01 to 0.1 at Mach 2, and up to Mach 10 at Kn 0.1. At Mach 10 with Kn 0.25 and at Mach 5 with Kn 0.5 the run did not get to its Mach number within minutes; R13 is not meant for these.
- **A gap between slow and fast streams.** Around a cylinder at Kn 0.1 (32 x 64 cells) `momentFoamR13` converges at Mach 0.3 and from Mach 2 on, but not at Mach 0.6, 0.8 and 1.2, whatever the closure. `momentFoamR26`
  converges at Mach 0.3 only.
- The grain has been compared with DSMC in a closed tube at Kn 0.1, not in the open stream of the tutorial `particle`: there the boundary of the stream is not the same thing in DSMC and here.
- The kinetic precursor is for a normal shock on one row of cells, not for the bow shock of a body.
- Steady flow only; one monatomic gas.
- Threads on one machine, no MPI. Memory in three dimensions: about 45 kB per cell for R13 and 120 kB for R26, so that a million cells need 45 and 120 GB.
- R13 is a theory for small Knudsen numbers: trust it up to 0.1 or 0.2 (lambda over the size of the body), less for strong shocks close to a body.

## Licence

GNU General Public License, version 3 or later, as OpenFOAM: see [LICENSE](LICENSE). To cite the program, see [CITATION.cff](CITATION.cff).

OpenFOAM is a registered trade mark of OpenCFD Limited, producer and distributor of the OpenFOAM software via www.openfoam.com. momentFoam is neither approved nor
endorsed by OpenCFD Limited.

## References

1. H. Struchtrup, M. Torrilhon, Regularization of Grad's 13 moment equations: derivation and linear analysis, Phys. Fluids 15 (2003) 2668.
2. H. Struchtrup, Derivation of 13 moment equations for rarefied gas flow to second order accuracy for arbitrary interaction potentials, Multiscale Model. Simul. 3 (2005) 221.
3. X. J. Gu, D. R. Emerson, A computational strategy for the regularized 13 moment equations with enhanced wall-boundary conditions, J. Comput. Phys. 225 (2007) 263.
4. M. Torrilhon, H. Struchtrup, Boundary conditions for regularized 13-moment-equations for micro-channel-flows, J. Comput. Phys. 227 (2008) 1982.
5. A. Rana, M. Torrilhon, H. Struchtrup, A robust numerical method for the R13 equations of rarefied gas dynamics: application to lid driven cavity, J. Comput. Phys. 236 (2013) 169.
6. A. S. Rana, H. Struchtrup, Thermodynamically admissible boundary conditions for the regularized 13 moment equations, Phys. Fluids 28 (2016) 027105.
7. M. Yu. Timokhin, H. Struchtrup, A. A. Kokhanchik, Ye. A. Bondar, Different variants of R13 moment equations applied to the shock-wave structure, Phys. Fluids 29 (2017) 037105.
8. L. Theisen, M. Torrilhon, fenicsR13: a tensorial mixed finite element solver for the linear R13 equations using the FEniCS computing platform, ACM Trans. Math. Softw. 47 (2021) 17; code https://github.com/lamBOOO/fenicsR13.
9. Himanshi, L. Theisen, A. S. Rana, M. Torrilhon, V. K. Gupta, A generalized fundamental solution technique for the regularized 13-moment system in rarefied gas flows, J. Comput. Phys. (2026), doi:10.1016/j.jcp.2025.114591; arXiv:2504.18261.
10. M. Torrilhon, Slow gas microflow past a sphere: analytical solution based on moment equations, Phys. Fluids 22 (2010) 072001.
11. J. C. Padrino, J. E. Sprittles, D. A. Lockerby, Thermophoresis of a spherical particle: modelling through moment-based, macroscopic transport equations, J. Fluid Mech. 862 (2019) 312.
12. E. Roohi, Regularised moment equations in strong shock waves: a kinetic-precursor closure and the origin of kinks, arXiv:2612.01790 (2026).
13. X. J. Gu, D. R. Emerson, A high-order moment approach for capturing non-equilibrium phenomena in the transition regime, J. Fluid Mech. 636 (2009) 177.
14. W. Yang, S. Tang, H. Yang, Analysis of the moment method and the discrete velocity method in modeling non-equilibrium rarefied gas flows: a comparative study, Appl. Sci. 9 (2019) 2733.
15. F. J. Alexander, A. L. Garcia, B. J. Alder, Cell size dependence of transport coefficients in stochastic particle algorithms, Phys. Fluids 10 (1998) 1540.
