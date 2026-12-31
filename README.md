# momentFoam

Steady rarefied gas flow by the nonlinear regularized moment equations, with 13 moments (R13) and with 26 (R26), on any OpenFOAM mesh, in two or three
dimensions. You give a geometry, a mesh and the conditions on its patches, as for any OpenFOAM solver; the programs `momentFoamR13` and `momentFoamR26` give
density, velocity, temperature, pressure, stress and heat flux, and the force and the heat on every wall. Both read the same case. A third program, `momentFoamKinetic`, solves it with particles, by Fokker-Planck
and BGK models or DSMC.

They take meshes of blockMesh, snappyHexMesh or a converter (gmshToFoam, fluentMeshToFoam), with cells of any shape. Slow
flow, flow driven by pressure or by moving walls, bodies in subsonic and supersonic streams, and normal shocks are solved by the same programs.

Results, an interactive view of the shocks and first steps are on the [web page of momentFoam](https://ehsan-roohi.github.io/Boltzmann-SI/momentFoam/).

Version 0.3.0, December 2026: a third program, `momentFoamKinetic`, solves the same cases with particles. It has four Fokker-Planck models (linear, ES-FP, cubic, quadratic entropic with the production terms of Maxwell molecules or of Grad's 13 or 26 moments), BGK, ES-BGK and Shakhov's model, and DSMC as a control.
ES-FP also has a step of second order for cells wider than the mean free path. The models are compared with DSMC, with the DSMC25 short course of E. Jun and with solutions of the same equations without particles; see "Particles on the same cases". The two moment programs give the same results as version 0.2.4.
Version 0.2.4: the programs write a field `realizability` and say where their solution holds moments that no gas can have; a map shows from which Knudsen and Mach numbers on that happens around a cylinder.
Corrected: with a `freeStream` slower than sound, a run that started from the solution at another speed could end in a wrong flow, with cold gas that enters faster than sound and a shock just behind the boundary, and report it as converged. The loads of the bodies
of the 93 cases of the validation that have such a boundary change by at most 0.03 % in the drag and 0.25 % in the heat, but for one R26 solution with 0.2 and 0.5 %. Of 48 runs of R13 from the solution at one speed to another (Kn 0.05 to 1, Mach 0.25 to 2) 46 now end where the run from the uniform stream ends, and two do not converge. R26: the solution published before for a cylinder at Mach 2 and Kn 0.4 belonged to a branch that finer meshes do not have, and DSMC at Kn 0.25 was run again with finer cells, which give 1.1 % less heat; see "Cylinder at Mach 2 and 5". Single wall faces behind bodies in fast streams no longer become cold.
Version 0.2.3: the direct factorisation for planar flow works by blocks. With it (`preconditioner lu`) and Intel's MKL a cavity of 4 096 cells takes R26 4 s and not 21 s, with half of the memory, and it holds for larger domains: the cylinder of Gu, Barber, John and Emerson (2019) with its outer boundary at 240 diameters. The R26 equations start from fitted wall values. New are Sutherland's law, the BGK model, walls with a temperature gradient, openings for single molecules (`kineticInlet`, `vacuum`), and a comparison with the flows of Yang, Gu and coworkers.
Version 0.2.2: planar flow at larger Knudsen numbers goes over to that factorisation in time, a cavity at Kn 0.7 with R13 in 3 s and not 95 s.
Version 0.2.1: bodies in streams near the speed of sound, by a free stream that lets waves out (`farField`). Version 0.2 brought the R26 equations. Developed by Ehsan Roohi, University of Massachusetts Amherst, with the AI assistant Claude.
"What it does not do" below names the limits that were found. Beyond the reach of both sets of equations, at larger Knudsen numbers,
[boltzmannFoam](https://github.com/Ehsan-Roohi/boltzmannFoam) solves the Boltzmann equation itself on the same kind of mesh.

**R13 or R26?** Take R26 at Knudsen numbers from about 0.1 to 0.4, along walls up to 1: the flow rate of a channel is within 5.3 % of the kinetic solution up to Kn 1.5
(R13: 55 % too large there), the drag of a sphere within 7 % of experiments at Kn 0.4 (R13: 17 % too small), and for a cylinder at Mach 2 and Kn 0.4 the drag within 1 % of DSMC and the heat within 6 % (R13: 6 and 11 %). Take R13 for shocks: those of R26 are 10 % too thin at Mach 2
and 28 % at Mach 4. R26 costs two to ten times the time and three to four times the memory. The numbers are under "Checks".

## Build

    git clone https://github.com/Ehsan-Roohi/momentFoam.git
    cd momentFoam
    source <OpenFOAM>/etc/bashrc          # openfoam.com; tried with v2412 and v2512, the two moment programs with v1912 too
    applications/Allwmake                 # all three programs, two to three minutes; one: applications/Allwmake momentFoamR26

The headers of Eigen 3 are needed (package `libeigen3-dev`, or `EIGEN_INC=<folder>`). Install Intel's MKL as well, before `Allwmake`: `pip install mkl mkl-include`. The build looks for it where pip, conda, oneAPI and Ubuntu put it,
and in `MKL_DIR` and `MKLROOT`. It does the direct factorisation of planar flow, wedges and flow in one dimension. Without it Eigen does this with the same results, but it takes about 20 times as long, and the default settings use it on small meshes only.
On two cores `sphereSlow` with R26 takes 3 s with MKL and 34 s without, `rampMach3.2` 11 s and 2 minutes; the other tutorials take at most 40 % longer without. The programs go to `$FOAM_USER_APPBIN`,
or to `bin` in this folder if that cannot be written to.

    tests/Alltest                         # thirteen cases with R13 and twelve with R26 against reference loads, two to seven minutes on two cores
    tests/kinetic/Alltest                 # the particles of momentFoamKinetic against exact answers, three minutes (g++)
    python3 tests/equations/equations.py  # the R26 equations against integration over the molecular velocity (g++, numpy)
    python3 validation/run.py             # both programs in cavities, channels, over a step, around cylinders and a grain, against DSMC and other solutions, about an hour and a half (numpy, scipy)

On a cluster build and test in a job. On Unity (UMass), with v2512:

    module load openmpi/4.1.6 openfoam/2512
    export FOAM_USER_APPBIN=$PWD/bin PATH=$PWD/bin:$PATH
    srun -p cpu -C x86_64_v3 -c 4 --mem=8G -t 60 bash -c "applications/Allwmake && tests/Alltest"

In a batch job there (version 0.2, December 2026, four cores of a Xeon Gold 6148) the build took 1 min 40 s and its 21 tests 2 min 30 s, and all of them were ok.

## Run

    cd tutorials/particle && ./Allrun     # the R13 equations
    ./Allrun R26                          # the R26 equations (on the same mesh; the fields of time 1 are written anew)

| tutorial | flow | cells | R13 | R26 |
|---|---|---|---|---|
| `particle` | a grain given as STL surface, snappyHexMesh, slow stream, Kn 0.1 | 9 988 | 8 s | 30 s |
| `sphereMach2` | sphere at Mach 2, Kn 0.1, snappyHexMesh, compared with DSMC | 10 464 | 34 s | 3 min |
| `cylinderMach0.8` | cylinder at Mach 0.8, Kn 0.1, compared with DSMC | 3 072 | 5 s | 17 s |
| `cylinderMach1.8` | cylinder at Mach 1.8, Kn 0.1, compared with DSMC | 3 072 | 4 s | 13 s |
| `cylinderMach2` | cylinder at Mach 2, Kn 0.1, compared with DSMC | 2 048 | 1 s | ends at Mach 1.8 |
| `cylinderMach5` | cylinder at Mach 5, Kn 0.1, compared with DSMC | 3 072 | 6 s | - |
| `sphereSlow` | sphere in a slow stream, Kn 0.4, a wedge, compared with experiments | 1 280 | 0.6 s | 3 s |
| `normalShock` | shock at Mach 4, compared with DSMC | 260 | 0.1 s | 0.2 s |
| `normalShockPrecursor` | shock at Mach 8 with the kinetic-precursor closure, compared with DSMC | 560 | 0.6 s | - |
| `ring` | gas between two rotating cylinders of different temperature, compared with the exact solution of the linear R13 equations | 2 048 | 1 s | 3 s |
| `channel` | channel driven by a body force, cyclic patches, compared with a published R13 code | 64 | 0.01 s | 0.02 s |
| `channelShakhov` | the same with the relaxation model, Kn 0.4, compared with the kinetic equation | 160 | 0.1 s | 0.3 s |
| `couette` | Couette flow of Gu and Emerson (2009), Kn 0.1 | 160 | 0.02 s | 0.1 s |
| `cavity3D` | lid-driven flow in a cube, Kn 0.1 | 4 000 | 4 s | 16 s |
| `backwardStep` | step between two pressures | 4 352 | 2 s | 6 s |
| `ductSI` | argon through a square duct, SI units | 1 536 | 0.5 s | 3 s |
| `rampMach3.2` | channel with a ramp that chokes a stream at Mach 3.2, molecules leave through the inlet too, SI units, compared with the Boltzmann equation and DSMC | 4 320 | 5 s | 11 s |

Solver times on two cores of a cloud machine with MKL, all in one morning; at other hours the same machine was up to twice as slow. Start from the tutorial that is closest to your flow. A sphere in 78 214 cells
(a million unknowns) took R13 95 s and 3.4 GB of memory.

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
its mean free path short: at Mach 5, Kn 0.1 it is 0.8 % of the diameter, and the first cell has to be about as thin, or the run stops at a lower Mach number. R26 needs thin cells at the wall of a body from Mach 2 on (0.7 % of the diameter at Kn 0.1, see "Checks").
`checkMesh` tells about bad cells; the solver prints how many faces are non-orthogonal or skewed.

**Outer boundary.** Put `freeStream` on all of it. Where the stream is supersonic towards the boundary everything is that of the stream (where it enters) or of the gas (where it leaves). Elsewhere
no wave comes in: at Mach numbers up to 1.1 p' = rho a u'.n, from Mach 1.4 on the pressure and the velocity behind an oblique shock, in between a mean of both. A stream that enters brings its total enthalpy, and a wake may leave at the
pressure of the stream. Where the stream enters slower than sound, the gas does not enter faster than sound, and the heat flux through the boundary is that of the gas in front of it while it is small, at most 5 % of p sqrt(R T), and zero where the gas enters with the speed of sound. Without these limits energy can leave there against the stream, and a shock can stand just behind the boundary. How far away the boundary has to be, for a cylinder at Kn 0.1 with R13: difference of the drag from that with the boundary at 80 diameters from the axis, in %:

| Mach | 0.3 | 0.6 | 0.8 | 0.9 | 1 | 1.1 | 1.2 | 1.5 | 2 |
|---|---|---|---|---|---|---|---|---|---|
| 4 diameters | +15 | +0.4 | -8.6 | -14 | -13 | -5.5 | -1.3 | -0.3 | 0.0 |
| 10 diameters | +4.5 | -0.5 | -4.3 | -6.9 | -3.5 | +0.6 | +1.5 | -0.2 | 0.0 |
| 20 diameters | +1.7 | -0.3 | -2.1 | -3.4 | -0.1 | +0.5 | +0.9 | -0.1 | 0.0 |
| 40 diameters | +0.5 | -0.1 | -0.7 | -1.2 | +0.1 | +0.1 | +0.2 | 0.0 | 0.0 |

From Mach 1.5 on 4 diameters are enough. Below Mach 0.5 and between Mach 0.7 and 1.1 take 40; with cells that grow outwards by 8 % from one to the next that is 79 layers of cells in place of 61 for 10 diameters.
The wake needs more than the drag: at Mach 0.87 and Kn 0.05 the vortices behind the cylinder are 0.31 diameters long with the boundary at 30 diameters, 0.23 at 60, 0.20 at 120 and 0.17 at 240. The drag of very slow flow does too: at Reynolds number 0.5
it is 9 % too large with the boundary at 30 diameters, 2 % at 100 and 0.7 % at 200, against 400.
With `farField fixed`, the condition of version 0.2 (velocity and temperature of the stream where it enters, its pressure where it leaves), and the boundary at 4 diameters the same cylinder has 66 % too much drag at Mach 0.45 and
did not converge within a minute from Mach 0.6 to 1.5. At 20 diameters a stream of Mach 0.8 could choke: the run converged, but to a gas that in front has 1.76 times the density of the stream. Use `fixed` where a patch `freeStream` stands for an
inlet with a given velocity.

**Openings for single molecules.** `kineticInlet` and `vacuum` are the inlet and the outlet of DSMC and of boltzmannFoam. At a `kineticInlet` the molecules of a stream (p, T, U) come in and those of the gas leave;
through `vacuum` they leave and none come back. Take them in place of `freeStream` where

- a channel or a body so blunt that it fills the domain chokes a stream faster than sound. The shock then runs up to the inlet and stays there, the gas behind the inlet is slower than sound, and a part of the molecules leaves against
  the stream (14 % in `rampMach3.2`). `freeStream` would hold the whole state of the stream at the inlet, and a shock in the domain has no place where it could stand;
- gas flows out into a vacuum, slower or faster than sound, with boundary layers that are slower. `pressureOutlet` asks for a pressure that nobody knows there.

`freeStream` stays right for a body in an open stream, and for a channel that the stream passes faster than sound. The log tells how many molecules leave through a `kineticInlet`. The condition stands for gas that is uniform behind the inlet, over some mean free paths, and slower than behind a normal shock. The program looks at both after a run. If the gas takes more molecules than the stream brings,
or if more than 5 % of the energy that comes in goes on as heat behind the inlet, it does not call the run converged and says why. In the first case no shock stays at the inlet: use `freeStream`.
Between the inlet and the gas lies a layer of some mean free paths in which the molecules of the stream collide. The moment equations do not see it, and the mesh need not resolve it: the condition holds at its inner edge. Pressure and temperature there depend on the velocity of the gas and on the Mach number of the stream alone;
the program computes them at the start, in about a second, from the kinetic equation with the model of Shakhov (`src/layer.H`). `layer Ytrehus` takes closed relations in its place (`src/ports.H`), see "A choked channel with a ramp" under "Checks".

## constant/momentProperties

| entry | meaning | default |
|---|---|---|
| `gas { gasConstant; viscosity; referenceTemperature; viscosityExponent; }` | mu = viscosity (T/referenceTemperature)^viscosityExponent | 1; -; reference temperature; 1 |
| `gas { Sutherland; }` | Sutherland's constant S, a temperature (argon: 144 K). Then mu = viscosity (T/Tr)^1.5 (Tr + S)/(T + S) with Tr = referenceTemperature, and the exponent is not used | not used |
| `gas { collisions; }` | `Maxwell` molecules, or `Shakhov` or `BGK` for these relaxation models. R13: the coefficients in the closures of m, R and Delta are then 3/2, 7/6 and 2/3 times those of Maxwell molecules. R26: all moments but the heat flux decay at the rate p/mu. With `BGK` the heat flux decays at this rate too, so that the Prandtl number is 1 | `Maxwell` |
| `reference { length; pressure; temperature; }` | scales of the equations | 1 |
| `initial { p; T; U; startLayer; }` | uniform start state; startLayer: thickness of the layer of slow gas at walls at the start | those of the free stream; with a `kineticInlet` the gas behind a normal shock of the stream, slowed down without losses to half of its velocity there, and a layer of a tenth of the largest distance from a wall. A start state faster than sound is taken through a normal shock in the same way |
| `initial { shock { position; thickness; } }` | start from a normal shock in the stream | |
| `fixedMass on` | keep the mass of the start state: holds a normal shock in its place | off |
| `precursor { velocities; from; to; width; allTerms; }` | normal shock on one row of cells: molecules that come back through the shock from the kinetic equation, see "Kinetic precursor" | not used; 16; 0.1; 0.3; 0.5; on for Maxwell molecules, off for `Shakhov` |
| `meanDensity` | of a closed domain | p/(RT) of the start |
| `acceleration (x y z)` | body force per mass | 0 |
| `closure` | of the R13 equations, see below | `R13-2013`; `R13-2003` if a stream is faster than sound; `R13-linear` for the start of `momentFoamR26` behind a `kineticInlet` |
| `wallClosure`, `wallClosureRange` | closure next to walls, and over how many mean free paths it passes into the other | `R13-linear` if the closure of the gas has Navier-Stokes products, else the same; 3 |
| `wallConditions` | `Maxwell` or `Onsager`, see "Equations" | `Maxwell` |
| `wallPressure` | `normal`: the effective pressure of Maxwell's conditions, p + sigma_nn/2 - Delta/(120 RT) - R_nn/(28 RT); `tangential`: with sigma_tt, planar only | `normal` |
| `wallExtrapolation` | what is extrapolated from the gas to a wall: `waves` (p and the waves that run to the wall) or `flux` (p, shear stress, heat flux) | `waves` |
| `farField` | of patches `freeStream`: `waves` or `fixed`, see "Outer boundary" | `waves` |
| `cornerFaces` | layers of wall faces next to concave edges that get p, tangential velocity and temperature from the gas | 2 |
| `rhieChowLength`, `rhieChowViscous`, `rhieChowKinetic` | pressure-velocity coupling | `faces`; 1; 16/15 |
| `portSecondCellRatio`, `wallSecondCellRatio` | choice of the second cell behind a boundary face | 2.5; 1.5 |

For `momentFoamR26` besides:

| entry | meaning | default |
|---|---|---|
| `closureProducts` | weight of the products of moments and gradients in the closures of phi, psi and Omega; 0: only the gradients of m, R and Delta | 1 |
| `wallClosureProducts` | the same next to walls (passes into the other over `wallClosureRange`), and weight of the terms of second and higher order in slip and temperature jump in the conditions for these moments | 0 if a stream is faster than sound, also where its shock stands at a `kineticInlet`; else as `closureProducts` |
| `closureCoefficients { C1; C2; Y1; Y2; Y3; }` | of the closures | 2.097; 0.291; 1.698; 1.203; 0.854 (Maxwell molecules) |
| `wallExtrapolation` | `waves`, or `moments`: p and the moments that are odd in the normal velocity | `waves` |
| `publishedWallWeights` | planar flow: two of the wall conditions, those for psi_nnn and psi_ntt, with the weights c_n^5 and c_n c_t^4 of Gu and Emerson; the program takes c^2 c_n^3 and c^2 c_n c_t^2, which exist in three dimensions too | off |

Conditions in `boundary`, one per patch:

    { type wall; T; gradT (0 0 0); U (0 0 0); omega (0 0 0); origin (0 0 0); accommodation 1; }
                                                          // temperature T + gradT.(x - origin), velocity U + omega x (x - origin)
    { type freeStream; p; T; U; }                         // everywhere on the outer boundary: it finds by itself where the stream enters and lets waves out
    { type pressureInlet; p; T; }
    { type pressureOutlet; p; velocity relaxed; }         // or fixed
    { type kineticInlet; p; T; U; layer Shakhov; }        // molecules of the stream come in, those of the gas leave: where a shock has run up to the inlet; layer: or Ytrehus
    { type vacuum; }                                      // molecules leave, none come back

If the folder of the start time holds the fields `rho U T q sigma`, the run starts from them (restart).

## system/momentSolution (optional)

`tolerance 1e-9` (largest residual), `courant0` (first pseudo-time step; without it 1e4, nearly Newton's method, and if that fails 2 and 0.05; with a `kineticInlet` 2, 0.2 and 0.02), `maxIter 400`,
`krylovTolerance 1e-3`, `krylovSteps`, `verbose`, `preconditioner auto|lu|ilu` (auto: incomplete factorisation with `fill 2` levels; above 15 000 cells with a correction over groups of
`coarseCells 50` cells, and in three dimensions `fill 1`; direct factorisation for wedges and one dimension, for planar flow with a `kineticInlet` or `vacuum`, and for other planar flow from where 100 iterations have been too few three times in a row, as they are at
Kn above 0.2. That change is made up to 80 000 cells and boundary faces with R13 and 22 000 with R26, without MKL up to 6 000 and 1 700. If a planar case does not converge on a finer mesh, set `lu`. In a large domain or at Kn above 0.2 `lu` from the start saves time).

For streams faster than sound the program goes to the solution by stages, and the log names them. You can change: `dissipation 1` (third order, in place of the
kinetic part of the flux of Rhie and Chow), `dissipationStages (1 0.3 0.1 0)` (first-order dissipation on the way; a last entry of 0.05 leaves 5 % of it in the solution, which R26 needed for the grain at Mach 2), `startMach` (2.5 for bodies, 4 for a normal
shock: faster streams are reached from there by steps, halved where one fails), `stageTolerance`. `viscosityFactors (3 1)` starts from a larger
viscosity. If a stage fails, the results are those of the stage before it, and the log says which one that was.
With a `kineticInlet` there are no stages. If no solution is found from the start state of the entry `initial`, the program begins once more from the one that it takes without this entry.

`momentFoamR26` solves the R13 equations first and starts from their solution. Before its first step it fits the moments on the walls to that solution, with the cells held still and every wall face by
steps of its own; where faces are left over, the second try begins without this fit. For a body in a stream faster than sound it leaves R13 after the first stage and goes through the others itself. If the first of them finds no solution, it is tried with two and then four times
the first-order dissipation, which finer meshes need. Where the stages do not lead to the speed asked for, the program begins again at Mach 2, 1.8, 1.5 and 2.5, and what came nearest to that speed is written,
or, if no solution without first-order dissipation was found at any speed, the one at the speed asked for with the least of it.
A `startMach` of your own, which may lie above the speed, replaces this search; `atFullSpeed on` starts it from the R13 solution at full speed instead. If the folder of the start time holds `R Delta mx my mz` too, it starts from these fields without R13.

## Results

- `<time>/`: `rho p T U q sigma`, in the cells and on the patches (paraFoam, foamToVTK). R26 besides: `R` (R_ij), `Delta`, and m_ijk as three symmetric tensors, `mx` = m_xjk, `my` = m_yjk, `mz` = m_zjk.
- `<time>/realizability`: 1 in equilibrium, smaller the farther the gas is from it. Below 0 no distribution function has the moments of the cell: the equations are used beyond their range there, and the log says in how many cells and on how many faces of
  which patch. It is the least eigenvalue of two matrices of moments that are positive for every gas (`src/realizability.H`). A value above 0 does not mean that the solution is accurate: in the square cavity with a slow lid it stays above 0.45 up to Kn 5.
- `postProcessing/momentFoamR13/<time>/patches.csv` (or `momentFoamR26`): area, force of the gas, heat and mass flow of every patch. For planar flow per unit depth. The heat
  of a wall is q_n plus the work of the shear stress on the slip, as DSMC counts it.
- `postProcessing/momentFoamR13/<time>/surface.csv`: position, normal, pressure, traction, heat, velocity and temperature on every face.

## Particles on the same cases: momentFoamKinetic

`momentFoamKinetic` solves the same cases with particles: the Fokker-Planck models, the relaxation models (BGK and its two extensions with the right Prandtl number) and, as a control, DSMC of variable
hard spheres. It reads the same mesh and the same `constant/momentProperties`. The model comes from the sub-dictionary `kinetic` or from the command line:

    kinetic { model ESFP; particlesPerCell 100; startSteps 4000; steps 10000; }

    momentFoamKinetic -model SBGK            # the same case with another model

| `model` | what a time step does to the particles of a cell | Prandtl number |
|---|---|---|
| `linearFP` | friction in proportion to the velocity, noise equal in all directions (Jenny, Torrilhon and Heinz 2010) | 3/2 |
| `ESFP` | the same friction, noise along the stress (Mathiaud and Mieussens 2016) | 2/3 |
| `cubicFP` | friction with quadratic and cubic terms (Gorji, Torrilhon and Jenny 2011) | 2/3 |
| `quadraticEFP` | quadratic friction, diffusion from the entropy law (Gorji and Torrilhon 2021); `production Maxwell`, `G13` or `G26`: decay of stress and heat flux as in Maxwell molecules, or as in variable hard spheres with the distribution of Grad's 13 or 26 moments (Kim and Jun 2022) | 2/3 |
| `BGK` | a part of the particles is drawn anew from a Maxwellian | 1 |
| `ESBGK` | from a Gaussian stretched along the stress | 2/3 |
| `SBGK` | from Shakhov's distribution, whose negative part is cut and whose heat flux is raised by what the cut takes away | 2/3 |
| `DSMC` | pairs of variable hard spheres (no-time-counter method) | 2/3 |

BGK is no Fokker-Planck model: there a molecule loses its velocity at once, here little by little. With `viscosityExponent 1` (Maxwell molecules) the three productions are the same.

| entry of `kinetic` | meaning | default |
|---|---|---|
| `particlesPerCell` | in a cell of medium volume at the density of `reference`. The mass of a particle follows the volume of its cell in steps of two | 100 |
| `weights` | `mass`: the mass of a particle follows the mass of the gas in its cell in the fields that the run begins from. All cells then hold about `particlesPerCell`, also where the gas is much denser than elsewhere, as in front of a body in a fast stream | `volume` |
| `order` | 2, with `ESFP`: the step of second order for cells and time steps longer than the mean free path and the collision time (below) | 1 |
| `interpolation`, `degree` | with `order 2`: the gas that a particle meets, `random`, `gradient`, `polynomial` of the degree 1 to 4, or `constant` (below) | `random`; 2 |
| `startSteps`, `steps` | time steps before the means, and for them | 2000, 10000 |
| `blocks` | parts of `steps`, whose scatter gives the standard errors | 10 |
| `timeStep` | fixed time step; without it `relaxationShare` of the shortest mu/p and `cellShare` of the shortest time through a cell or a third of a mean free path, whichever of these two is longer; at most 3 % of the way through the domain | 0.2; 0.3 |
| `coefficientMean` | steps in the running means of stress, heat flux and higher moments that the models use; 1: those of the particles at that moment | 50 |
| `sampleEvery`, `seed` | steps from one sample of the cells to the next; start of the random numbers. The particles do not depend on the number of threads | 5; 1 |

Boundary conditions are those of the moment programs. `freeStream` and `kineticInlet` send in the molecules of the stream, `vacuum` none. `pressureInlet` takes its velocity from the gas, `pressureOutlet` its density and velocity from the waves that arrive there.
With `fixedMass on` the outlet holds the mass. Results: `rho p T U q sigma R Delta mx my mz`, the standard errors `rhoError TError UError qError sigmaError`, and `patches.csv` and `surface.csv` in `postProcessing/momentFoamKinetic/<time>`, the former with the standard errors of the loads.
Cells may have any shape. Those with warped faces or a re-entrant corner, as snappyHexMesh makes them, are followed triangle by triangle.

**Against DSMC**, stored in this repository, Maxwell molecules, differences in %. The first line is DSMC inside `momentFoamKinetic`: flight, walls and means are the same in all lines, only the collisions differ.

| model | cavity, lid at Mach 1: force on the lid, heat into it, heat into the other walls | cylinder, Mach 2, Kn 0.25: drag, heat | cylinder, Mach 5, Kn 0.25: drag, heat | cavity heated from below: heat | square duct: mass flow | shock, Mach 4: thickness, stress, heat flux | shock, Mach 8 |
|---|---|---|---|---|---|---|---|
| `DSMC` | +0.6, +0.5, +0.7 | -0.1, +0.2 | -0.4, -1.0 | 0.0 | -0.4 | -0.5, +0.9, +0.4 | -0.3, +1.0, +0.4 |
| `ESFP` | -1.9, -3.5, +1.1 | -0.2, -1.4 | +0.3, -1.4 | -0.5 | +2.5 | +2.5, -2.4, +0.7 | +2.2, -2.1, -1.2 |
| `cubicFP` | -1.3, -1.9, -0.2 | +1.2, +1.5 | -1.9, -3.2 | -0.6 | +0.8 | -21.1, -3.1, +4.7 | -28.8, -1.6, +4.0 |
| `quadraticEFP` | -1.7, -2.8, +0.5 | -0.4, -0.3 | -1.7, -1.1 | +0.4 | +1.9 | -5.7, -3.3, +6.4 | -9.2, -1.8, +5.9 |
| `linearFP` | +0.3, +7.4, -13.2 | +0.5, -11.5 |  | -30.1 |  | -25.1, +32.8, -28.8 | -27.4, +35.3, -26.2 |
| `SBGK` | +0.1, -0.4, +1.1 | +0.6, +0.6 | +0.6, +1.0 | +0.1 | -0.1 | -4.1, -0.6, +1.1 | -6.4, +1.9, -1.6 |
| `ESBGK` | -1.0, -1.5, -0.1 | -0.1, -0.5 | -0.6, -1.4 | 0.0 | +0.6 | -14.7, +3.6, -3.6 | -16.7, +5.5, -4.0 |
| `BGK` | +0.4, +4.2, -6.8 | +0.5, -5.0 |  | -15.3 |  | -22.6, +20.3, -18.6 | -23.8, +23.5, -18.0 |

- Loads: every model with the right Prandtl number is within 4 %. `BGK` and `linearFP` miss the heat by up to 30 %, because their Prandtl number is wrong.
- Shocks: take `ESFP` or `SBGK`. The shock of `cubicFP` is 29 % too thin at Mach 8.
- A step of one particle takes 34 ns with `DSMC`, 50 to 70 with the BGK models and 55 to 90 with the Fokker-Planck models, times threads, in the cavity on the cloud machine named above.

`G26` differs from `Maxwell` only where the viscosity is not proportional to the temperature. Shock of hard spheres at Mach 8 (`spheres8`), differences from DSMC of this program in %; temperature: root mean square, in % of its range:

| model | thickness | largest stress | largest heat flux | temperature |
|---|---|---|---|---|
| `quadraticEFP` | -19.1 | -4.6 | +8.2 | 5.0 |
| `quadraticEFP`, `production G26` | -17.7 | -4.7 | +11.2 | 3.1 |
| `ESFP` | -10.5 | -4.1 | +1.6 | 3.0 |

**Against the same model solved without particles.** The BGK shock at Mach 8 agrees with the discrete-velocity solution of the same equation within 0.5 % in thickness, largest stress and largest heat flux, and within 0.5 % of the range in density, velocity and temperature.
`SBGK` differs from the solution of Shakhov's equation there by 3.6 % in thickness and stress and 2.3 % in heat flux: ahead of the shock Shakhov's target is negative for 8 % of the molecules, and particles cannot be negative.
In slow flow along a channel (body force 0.1 RT/L) the flow rate agrees with the linearised equation of the same model: `BGK` at the viscosity 0.7071: 1.0855 against 1.0882 (-0.2 %); `SBGK` at the viscosity 0.1: 1.6199 against 1.6398 (-1.2 %); `SBGK` at the viscosity 0.4: 1.1192 against 1.1241 (-0.4 %).

Without collisions (`cylinderFree`) drag and heat of the cylinder at Mach 2 are 0.2 % above the exact values.

**Against the short course of E. Jun** (KAIST; "Kinetic modeling", DSMC25, Santa Fe 2025 [28]): argon at Kn 0.01 across a cylinder of 0.3048 m at Mach 2, 10 and 25 and along a flat plate at Mach 5, and in a cavity whose lid moves, at Reynolds number 1000. The slides show loads, lines and pictures from [27, 30, 31, 33, 34, 35]; the numbers and the points read from the pictures are in
`validation/reference/jun_*.csv`, the flows in `validation/jun_flows.py`. The slides do not name pressure, temperatures and molecules. For the cylinder they are taken from Lofthouse, Boyd and Wright [29], whose case it is: 200 K, 2.818e-5 kg/m^3, wall at 500 K (at Mach 25 1500 K, at Mach 2 300 K after
the colours), variable hard spheres of 3.595e-10 m at 1000 K with omega 0.734. For the plate, 300 K for stream and plate and the argon of SPARTA's file `ar.vhs` give the loads that the slide has for DSMC within 0.2 %; with the molecules of the cylinder both are 7 % lower.

Cylinder at Mach 10 on 22 400 cells with 30 particles in each, loads per metre with both halves; slide 98 has 39.42 N/m and 37.88 kW/m^2 for DSMC. Last columns: how far ahead of DSMC the temperature on the line in front of the cylinder passes a value, in mm, here and on the slides (122 for the BGK models, 68 for the others, 74 for G26):

| model | drag, % | heat flux in front, % | heat, % | 440 K | 1000 K | 3000 K |
|---|---|---|---|---|---|---|
| `DSMC` | 40.0 N/m | 38.2 kW/m^2 | 11.59 kW/m | | | |
| `ESFP` | +0.2 | +5.2 | +1.2 | -1.2 (-2.2) | -0.9 (0.0) | -0.6 (0.0) |
| `cubicFP` | +0.9 | -0.6 | -3.7 | +3.2 (+55.6) | +8.9 (+14.8) | -2.0 (-2.2) |
| `quadraticEFP` | -0.1 | +1.0 | +1.2 | +8.8 (+9.1) | +4.3 (+4.5) | +0.2 (0.0) |
| `quadraticEFP`, `production G26` | -0.4 | +5.4 | +0.6 | -6.2 (-2.6) | -1.1 (+0.7) | +0.2 (+0.8) |
| `linearFP` | +1.3 | -30.5 | -27.9 | -4.8 | -1.4 | +1.9 |
| `SBGK` | +1.0 | -2.1 | -0.6 | +2.1 (+2.4) | +1.5 (+0.9) | +0.9 (-0.1) |
| `ESBGK` | +0.1 | +0.6 | +0.9 | +6.5 (+14.5) | +4.0 (+6.0) | -0.6 (-1.5) |
| `BGK` | +1.1 | -18.6 | -17.0 | -0.7 (+5.8) | +0.5 (+2.2) | +0.5 (+0.7) |

- DSMC has the drag of the slide within 1.5 %, the heat flux in front within 1 %, and shear stress and heat flux along the surface within 3.2 and 1.3 % of their largest values. The temperature passes 1000 K 116 mm in front of the cylinder; for the same case the slides have 114 mm (slide 74), 119 (122), 120 and 125 (68). The models are therefore compared with the DSMC of the same picture.
- The Fokker-Planck models stand as on the slides: `ESFP` lies on DSMC, `quadraticEFP` warms up too early by the same length as on slide 68 (on slide 74, which has it too, it is 15.6, 6.1 and 0.8 mm ahead), and `production G26` takes that away. The 5 % too much heat flux in front with `ESFP` come from the cells at the wall: with `order 2` it is within 1 % even on cells of 4 mm (below). Of the BGK models `ESBGK` warms up first, and `BGK` has a boundary layer 300 K too hot, here as there.
- `cubicFP` has a band of warm gas ahead of the shock that ends abruptly, on slide 68 0.60 diameters in front of the cylinder at Mach 10 and 25. Here it ends as abruptly, but at 0.42 diameters at Mach 10 and 0.45 at Mach 25: its length grows with the number of particles in a cell (below).
- With the BGK models and `cubicFP` the warm gas ahead of the shock depends on the number of particles in a cell, which the slides do not name. Plane shock at Mach 10 in the same gas (`jun10plane30`, `jun10plane200`, `jun10plane800`), distance from 440 K to 3000 K in mm:

| model | 30 in a cell | 200 | 800 | slides 68 and 122 |
|---|---|---|---|---|
| `DSMC` | 18 | 18 |  | 18 |
| `ESFP` | 18 | 20 |  | 15 |
| `quadraticEFP` | 25 | 28 |  | 29 |
| `SBGK` | 19 | 28 |  | 21 |
| `BGK` | 17 | 31 | 35 | 23 |
| `ESBGK` | 26 | 48 | 54 | 34 |
| `cubicFP` | 24 | 49 | 58 | 75 |

For the BGK models the slides lie between 30 and 200 particles, and with 200 the models stand in the order of slide 122; for `cubicFP` the slide lies beyond 800. A step of the BGK models keeps the energy of a cell by scaling its velocities; a fast molecule among few others thereby slows down 1.4 times too fast, with 30 or 200 particles. With 800 the rate is right. Ahead of strong shocks take several hundred. DSMC, `ESFP` and `quadraticEFP` do not need that.

Cylinder at Mach 25, 30 particles in a cell, against slide 68: loads relative to DSMC (253 N/m, 776 kW/m^2 in front, 226 kW/m), and how far ahead of DSMC the temperature on the line in front of the cylinder passes two values, in diameters, here and on the slide, where one pixel is 0.007:

| model | drag, % | heat flux in front, % | heat, % | 2667 K | 10667 K |
|---|---|---|---|---|---|
| `ESFP` | -0.3 | -2.0 | -0.7 | -0.004 (-0.007) | +0.002 (-0.007) |
| `cubicFP` | -0.8 | -5.8 | -5.2 | +0.030 (+0.175) | +0.025 (+0.007) |
| `quadraticEFP` | -1.2 | -4.7 | -1.7 | +0.042 (+0.037) | +0.018 (+0.015) |

At Mach 2 the temperature of all three models passes 240 to 380 K within 0.01 diameters of DSMC, on the slide within one pixel. The slide shows pictures only; those of Cubic-FP and ES-FP at Mach 10 and 25 stand in each other's place, as the scales of the temperature tell.

Flat plate at Mach 5, both sides, against slide 61:

| model | drag, N/m | slide 61 | heat, W/m | slide 61 |
|---|---|---|---|---|
| `DSMC` | 1.453 | 1.452 | 1171 | 1169 |
| `ESBGK` | 1.487 | 1.497 | 1196 | 1204 |
| `ESFP` | 1.458 | 1.472 | 1168 | 1175 |

The slide prints 1.4 % as the difference between ES-BGK and DSMC in the heat; from its own numbers it is 3.0 %.

Slide 98 also has a coarse grid, cells of 4 mm and steps of 1e-6 s (`jun10coarse`). At the wall that is 50 mean free paths and 5 collision times:

| method | drag, N/m | on the slide | heat flux in front, kW/m^2 | on the slide |
|---|---|---|---|---|
| `ESFP` with `order 2` | 39.98 | 39.50 | 37.9 | 37.95 |
| the same, `interpolation gradient` | 39.87 | | 37.4 | |
| `ESFP` | 40.77 | 39.12 | 51.1 | 43.68 |
| `DSMC` | 41.67 | 39.80 | 53.5 | 40.87 |

The step of second order gives the loads of the fine grid within 1 %, with `gradient` within 2.1 %, and for the same time of flow it needs 4.8 times less computing time than `DSMC` there; slide 98 has 3.6 times. The two methods of first order put more heat into the cylinder here than on the slide, which does not say how its cells lie at the wall.

![Cylinder at Mach 10 against slides 98 and 122: temperature in front of it, shock of the BGK models, heat flux and shear stress](validation/jun_mach10.png)

![Temperature around the cylinder at Mach 2, 10 and 25 with three Fokker-Planck models below and DSMC above, as on slide 68](validation/jun_slide68.png)

**Cavity at Reynolds number 1000** (slide 105, after [35]; flow `juncavity`): argon at Kn 0.0004 on 50 x 50 cells, each of them 50 mean free paths wide. On such cells it matters which gas a particle meets in the step of second order (entry `interpolation`, below). The slide gives the normalized L2 norm of the
difference in velocity along the two centre lines from DSMC on 2000 x 2000 cells; here the same against the points of that DSMC on the slide, and against the Navier-Stokes equations. 400 particles in a cell; time step as part of a cell that a molecule with the speed sqrt(RT) flies through:

| method | step | U_x | on the slide | U_y | on the slide | U_x, U_y from Navier-Stokes | least U_x (Navier-Stokes -0.389) | core seconds |
|---|---|---|---|---|---|---|---|---|
| `DSMC` | 1/2 | 0.644 | 0.703 | 0.573 | 0.747 | 0.640, 0.588 | -0.187 | 1658 |
| `ESFP`, `order 2`, `interpolation constant` | 1/2 | 0.678 | 0.642 | 0.598 | 0.648 | 0.667, 0.611 | -0.200 | 1647 |
| `polynomial`, `degree 1` | 1/2 | 0.191 | 0.125 | 0.195 | 0.123 | 0.185, 0.197 | -0.394 | 2647 |
| `polynomial`, `degree 2` | 1/2 | 0.090 | 0.074 | 0.088 | 0.071 | 0.071, 0.087 | -0.372 | 3480 |
| `polynomial`, `degree 4` | 1/2 | 0.096 | 0.092 | 0.069 | 0.094 | 0.090, 0.069 | -0.383 | 3596 |
| `random` (default) | 1/4 | 0.146 |  | 0.126 |  | 0.138, 0.128 | -0.389 | 4413 |
| `gradient` | 1/4 | 0.070 |  | 0.074 |  | 0.071, 0.091 | -0.373 | 3338 |
| `momentFoamR13` |  | 0.074 |  | 0.068 |  | 0.040, 0.049 | -0.386 | 43 |
| `momentFoamR26` |  | 0.075 |  | 0.070 |  | 0.042, 0.051 | -0.386 | 47 |

- The scatter of the means along the centre lines is 0.004 to 0.008 of the lid velocity and makes 0.02 to 0.03 in the norms, so that those between 0.07 and 0.1 do not rank the methods. With `DSMC` it is 0.015 and 0.06.
- Polynomials behave as on the slide: degree 2 has half the difference of degree 1, and degree 4 brings no more. With the degrees 1 and 2 the largest and least velocities differ by 2 to 6 % from those on the slide. With degree 4 they are 12 to 14 % larger than there and within 3 % of the reference DSMC.
- `gradient` is as good as the best method of the slide, `random` lies between the degrees 1 and 2. Both need the shorter step: with half a cell per step `gradient` has 0.186 and 0.194.
- With the means of the cells and with `DSMC` the gas moves as at a Reynolds number of 30 or less: on cells like these a shear wave decays 50 times too fast with `constant` (below). On the slide the vortex is weaker still: the least U_x is -0.13 and -0.09 there, -0.20 and -0.19 here, and for the
Navier-Stokes equations at most -0.21, whether the Reynolds number is 1, 30, 100 or 1000. The slide names neither time step nor number of particles, and no step tried here gives its two curves.
- The DSMC of the slide on 2000 x 2000 cells of 1.25 mean free paths is itself 0.037 and 0.035 away from the Navier-Stokes equations.
- R13 and R26 solve this flow on the same cells in less than a minute on one core, without noise.

![Cavity at Reynolds number 1000 on 50 x 50 cells: velocity along the centre lines on slide 105 and from momentFoam](validation/jun_cavity.png)

Not compared: the slides on mixtures, diatomic gases and the hybrid of DSMC and Fokker-Planck (78 to 89, 106 to 115, 127, 128), for which the program has no models.

**Few particles.** Every step keeps momentum and energy of a cell to rounding. That is not enough: with the usual algorithms a gas at rest between walls of temperature 1 does not have the temperature 1. With 25 particles in a cell it was 1.024 with `ESFP`, 0.982 with `cubicFP`, 0.984 with `quadraticEFP` and 1.006 with `BGK`,
with 100 particles 1.007, 0.991, 0.995 and 1.003. In a cavity whose lid moves at Mach 0.3 the temperature varies by 2 % in all. Here the steps are built so that the equilibrium of any number of particles stays what it is (`src/collide.H` says how), and the temperature is 1 within 0.003 for all models with 25 particles. Small cells hold lighter particles: one that enters is doubled, and its copy goes on up to 50 steps later, since two side by side
with the same velocity change the temperature around them too.
The rates at which stress and heat flux decay are right within 1 % with 100 particles in a cell; with 25 the heat flux of the BGK models decays 5 to 8 % too fast, that of the others within 2 % of its rate.
The drift of `cubicFP` grows with the square and the cube of the velocity. In the usual step it throws molecules that are much faster than the others beyond their aim, and with 30 to 100 particles in a cell these warm the undisturbed stream ahead of a strong shock (230 to 270 K instead of 200 K in front of a cylinder at Mach 10). Here that drift is bounded.

**Large cells and long steps.** `kinetic { model ESFP; order 2; }` with a `timeStep` or a larger `relaxationShare` takes the scheme of Kim, Park and Jun [31]: stress and heat flux fall in a step x = p dt/mu by (2 - x)/(2 + x) and (2 - Pr x)/(2 + Pr x). The cells may then be much wider than the mean free path,
but a particle must not meet the mean of the gas in its cell. `interpolation` says what it meets:

- `random`: the gas of the cell in which a random point beside it lies [32]. Added here: next to a wall it also meets the gas at the wall, and velocity and temperature at the centre of mass of a cell are such that the mean over its particles is that of the cell.
- `gradient`: the gas at its own place, with the gradients of velocity and temperature that the particles of its cell have themselves. The step then keeps these gradients as well as the means. It asks for nothing from other cells, so that cells may have any shape and nothing is extrapolated to a wall.
- `polynomial`: the gas at its own place by polynomials through the means of the cells around, as on slides 99 to 105 [35]; on meshes of blocks. They have exactly the means of n + 1 cells in every direction, also where the widths of the cells change.
- `constant`: the mean of its cell, for comparison.

A shear wave over ten cells of 38 mean free paths, with steps of 12 mu/p, decays as with 50 times the viscosity of the gas with `constant`, 3.5 and 2.9 times with polynomials of degree 1 and 2, 1.4 times with `random`, 0.86 times with degree 4 and 1.01 times with `gradient`.
In a channel with a body force on ten cells of 5.6 mean free paths, with steps of 1.5 mu/p, the mean velocity is within 2 % of the solution on fine cells with the first three, and the heat between two plates within 3 %; first order has 43 % less velocity and 51 % more heat. For the cylinder at Mach 10 see `jun10coarse` above.
The thermal noise of few particles stirs the gas like an additional viscosity, which shows where the viscosity itself is small: a channel of 20 x 20 cells of 38 mean free paths lets 11 to 20 % less gas through with 100 particles in a cell, 9 % with 200 and 1 % with 400.

**Tests.** `tests/kinetic/Alltest` (no OpenFOAM, three minutes): decay of stress and heat flux with every model, gas at rest with every model, exact solutions without collisions (heat and friction between two plates, streams through openings, a vacuum), moments up to the fourth order,
the step of second order on large cells, the polynomials.
`python3 validation/run.py cavity0.1_Ma1 shock8 --models DSMC ESFP SBGK` compares with DSMC: `cavity0.1_Ma1`, `cylinder0.25`, `cylinder0.25_Ma5`, `heated`, `duct`, `shock4`, `shock8`, `spheres8`, `channelForce`, `cylinderFree`. The flows of the short course are `jun10`, `jun25` (run with `--effort 0.5`), `jun2` (`--effort 0.3`), `jun10coarse`, `junplate`, `juncavity` and the plane shocks;
`validation/jun_figures.py` draws the three figures. The numbers of all these runs are in `validation/kinetic.csv`.
The other flows of momentFoam are ready for a cluster with Slurm: `unity/` writes the cases of all models without running them (`--write`), submits them and compares what has converged (`--finished`), 266 cases and about 235 core hours; see `unity/START_HERE.md`.

**What it does not do.** Wedge meshes, more than one node, mixtures and molecules that rotate. The cells have to be smaller than the mean free path and the time step shorter than the collision time, as in DSMC, but for `ESFP` with `order 2`.
Flow much slower than the molecules is lost in noise; take R13 or R26 there.

## Equations

### R13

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

### R26

The equations of Gu and Emerson (2009): balances of m_ijk, R_ij and Delta are added to those of R13, and algebraic expressions close the moments phi_ijkl, psi_ijk and Omega_i of the
next orders. Walls: seventeen conditions (planar: eleven) from Maxwell's accommodation model, one for every moment that is odd in the normal velocity. They were derived anew for three
dimensions, are those of Gu and Emerson in planar flow but for two weights (`publishedWallWeights`), and in linear flow those of Rana et al. (2021), who published them for walls of any shape. `wallConditions Onsager` takes the
coefficients of phi, psi and Omega of that paper that keep Onsager's reciprocity. The conditions make the moments dimensionless with the temperature of the gas in front of the wall, taken from the two cells next to it; on fine meshes it is
that of the wall face. With the temperature of the face itself, an unknown of the same conditions, they had a second solution behind bodies in fast streams: single cold faces beside warm gas, one face wide on every mesh.

In streams faster than sound the products in the closures of phi, psi and Omega are left out within three mean free paths of walls. This is a choice made here: with them the equations soon
have no solution next to a wall. In the hot gas behind a shock that stands at a `kineticInlet` they are left out there too: the solution with them exists, but on fine cells at the edge of a cold wall it is not found
from that of R13. In the channel of `rampMach3.2` they change the loads of the walls by 0.1 % or less.

### Method

Finite volumes with one unknown vector (R13: 13 numbers, planar 9; R26: 26, planar 17) per cell and per boundary face; least-squares gradients; the split of
Gu and Emerson (2007) for stress, heat flux and closure terms; fully coupled Newton method with pseudo-time, GMRES and a preconditioner from the Jacobian.

## Checks

### Where R13 and R26 break down

![Differences of R13 and R26 from experiments, kinetic solutions and DSMC against the Knudsen number, for flows from slow (bottom) to fast (top)](validation/validity.png)

Every square is one flow, and the number in it is the difference in % from experiments (sphere in a slow stream), from the linear kinetic equation (channel) or from DSMC (all others). `*`: R26 with `closureProducts 0`;
a cross: no solution found (R26: without first-order dissipation). Kn is lambda over the diameter or the width, for a shock over its thickness. The numbers are in `validation/validity.csv` and `validation/results.csv`; `validation/figures.py` draws the map.

![Cylinder: least value of the field realizability for R13 and R26 over Knudsen and Mach number, the field of R26 at Mach 2, and the error of the temperature](validation/range.png)

The same question from the solutions themselves, for a cylinder. Every tile is one solution, its colour the least value of `realizability` in it; above the black line some cells hold moments that no gas can have. R13 passes the line at Mach 2.3, 1.7, 1.2 and
0.9 at Kn 0.05, 0.1, 0.3 and 0.5, R26 at Mach 3.4, 1.9, 1.0 and 0.9. At Kn 0.05 R26 fails first in the bow shock, at larger Kn on the rear side of the body, as R13 always does. Drag and heat can still be good there, for the thin gas behind a body carries little of them;
the temperature is not: behind the cylinder at Kn 0.5 and Mach 2 that of R26 is wrong by 53 % on average where the field is below 0, and by 5 % where it is above 0.6. (`validation/range.py`; numbers in `validation/range.csv`)

- Slow flow, and bodies up to Mach 2: R26, up to Kn about 0.4. The drag of a cylinder at Mach 2 is then within 1 % and its heat within 6 %, the temperature in a cavity within 3 %, the drag of a sphere in a slow stream within 7 %.
  For a cylinder at Mach 2 and Kn 0.5 or 1 it has a solution only with some first-order dissipation left in the equations; with 15 % of it the drag is within 2.2 % and the heat 6 and 10 % too large.
- Forces and flow rates of R13 are within 5 % up to Kn about 0.2, but its temperature in a cavity is off by 10 % at 0.1 already. A cylinder at Mach 2 is 3 % off at Kn 0.25, 16 % at 0.5 and 39 % at 1.
- Shocks and faster streams: R13, at Kn about 0.1. Drag and heat of a cylinder are within 3 % up to Mach 10 there, the thickness of shocks within 10 % up to Mach 8. R26 makes shocks 10 % too thin at Mach 2 and 28 % at Mach 4.

### R26 against other solutions, DSMC and experiments

**The equations in the program.** `tests/equations/equations.py` integrates the distribution function that belongs to the 26 moments, phi, psi and Omega over the molecular velocity, with random
numbers for all of them and for their gradients, and compares the balances, the closures and the conditions at walls with those of the program: the largest difference is 2e-13. The matrices behind the field `realizability` are checked in the same way. The closures are compared
for the relaxation model, whose collision term is simple; the coefficients for Maxwell molecules are those of Gu and Emerson. A cube turned in space gives the same fields to 14 digits.

**Couette flow of Gu and Emerson (2009)**, their figure 3: argon between walls that move at 50 m/s in opposite directions, |q_x|/|q_y| at the wall. Kn = lambda/L:

| Kn | 0.1 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|
| `momentFoamR26` | 0.755 | 0.840 | 0.753 | 0.656 | 0.588 |
| another R26 solver, arXiv:2609.27892, table 11 | 0.755 | 0.840 | 0.753 | 0.657 | 0.590 |
| `momentFoamR26` with `closureCoefficients { divm -2; }` | 1.050 | 1.270 | 1.454 | 1.544 | 1.594 |
| the R26 curve of Gu and Emerson | 1.070 | 1.277 | 1.461 | 1.551 | 1.601 |
| their DSMC | 1.249 | 1.443 | 1.603 | 1.663 | 1.698 |
| `momentFoamR13` | 1.603 | 1.969 | 2.254 | 2.357 | 2.399 |

The published R26 curve comes out only with the wrong sign of the term 2 theta d_k m_ijk in the balance of R_ij, as arXiv:2609.27892 found. The program has the right sign; the
ratio is then 40 to 65 % below DSMC.

**Channel driven by a weak force, relaxation model of Shakhov**, against the solution of the linear kinetic equation (`results/kinetic`). Kn = mu/(rho sqrt(RT) L); differences in %:

| Kn | 0.05 | 0.1 | 0.2 | 0.4 | 0.7 | 1 | 1.5 |
|---|---|---|---|---|---|---|---|
| flow rate: R26 | -1.0 | -2.1 | -3.8 | -5.1 | -3.8 | -0.9 | +5.3 |
| R26, `wallConditions Onsager` | -0.6 | -1.1 | -1.6 | -0.5 | +3.5 | +8.6 | +18 |
| R13 | -2.7 | -3.2 | -1.3 | +5.9 | +19 | +32 | +55 |
| R13, `wallConditions Onsager` | -1.0 | +1.7 | +12 | +36 | +75 | +113 | +173 |
| heat flow along the channel: R26 | -2 | -3 | 0 | +18 | +53 | +89 | +145 |
| R26, `wallConditions Onsager` | +4 | +7 | +19 | +57 | +119 | +179 | +272 |
| R13 | -7 | -11 | -27 | -69 | wrong sign | wrong sign | wrong sign |
| R13, `wallConditions Onsager` | -2 | 0 | 0 | -7 | -15 | -21 | -28 |

For the flow rate R26 is the better model, for the heat flow it is R13 with Onsager's conditions.

**Sphere in a slow stream**, wedge of 10 degrees, 1 280 cells (tutorial `sphereSlow`). Rana et al. (2021) solved the linear R26 equations around a sphere in closed form. Drag over that of Stokes, with
`wallConditions Onsager`, the conditions of that solution; Kn = lambda/D:

| Kn | 0.05 | 0.1 | 0.2 | 0.4 | 0.7 | 1 |
|---|---|---|---|---|---|---|
| Rana et al., read from the curve in their figure 10 (to about 0.005) | 0.903 | 0.819 | 0.689 | 0.520 | 0.389 | 0.318 |
| `momentFoamR26` | 0.895 | 0.815 | 0.686 | 0.518 | 0.386 | 0.314 |

Drag over the measured one (Allen and Raabe 1985, as for R13 below):

| Kn | 0.05 | 0.1 | 0.2 | 0.4 | 0.7 | 1 |
|---|---|---|---|---|---|---|
| R26 | 1.000 | 1.006 | 1.018 | 1.070 | 1.17 | 1.26 |
| R13 | 1.005 | 1.003 | 0.965 | 0.83 | 0.64 | 0.51 |

`wallConditions Onsager` changes the numbers of R26 by less than 0.5 % and makes those of R13 worse (0.72 at Kn 0.4). 2 880 cells in place of 1 280 give 1.074 at Kn 0.4.

**Cylinder at Kn 0.1**, against DSMC, 48 x 64 cells. Mach 1.2: boundary at 10 diameters, first cell of 1.8 % of the diameter at the wall (tutorial `cylinderMach0.8`); the others: 4 diameters, 0.7 % (tutorial `cylinderMach1.8`):

| Mach | drag: DSMC, R26, R13 | heat: DSMC, R26, R13 |
|---|---|---|
| 1.2 | 2.622, -0.2 %, -1.6 % | 0.646, -0.7 %, -1.0 % |
| 1.8 | 5.047, -0.4 %, -1.1 % | 2.204, -1.5 %, +1.0 % |
| 2 | 6.077, -0.7 %, -1.4 % | 3.072, -2.3 %, +0.6 % |

On the sides, 90 to 120 degrees from the front, the normal stress of R26 at Mach 1.8 is within 3 % of DSMC, that of R13 11 to 24 % too small. At the rear both are wrong: 0.16 in DSMC, 0.06 with R26,
0.25 with R13 (units of p). R26 needs thin cells at the wall: with a first cell of 3.9 % of the diameter (32 x 64 cells, tutorial `cylinderMach2`) the heat at Mach 1.8 is 4.0 % low, and the run ends there.
With 0.7 % it reaches Mach 2 and Mach 3 in 80 s each. With the boundary at 10 diameters and a first cell of 0.9 % it reaches them in 72 and 145 s: drag 6.037 and heat 2.988 at Mach 2 (-0.7 and -2.8 % against
DSMC), 12.62 and 10.74 at Mach 3; the last speed with a solution on that mesh is Mach 4.0. At Kn 0.05 version 0.2 reached at least Mach 4.2; Mach 3 at Kn 0.03 and 0.05 takes 11 s on 32 x 64 cells.

At Mach 0.8 the drag depends on how far away the outer boundary is, in DSMC as well. In units p D, for boundaries at 5 to 80 diameters:

| boundary | 5 | 10 | 20 | 40 | 80 | straight on in 1/distance |
|---|---|---|---|---|---|---|
| DSMC in a box, molecules of the stream from its sides | 1.447 | 1.396 | 1.373 | | | 1.35 |
| R26 | | 1.297 | 1.331 | 1.351 | 1.362 | 1.373 |
| R13 | | 1.282 | 1.312 | 1.331 | 1.340 | 1.350 |

DSMC comes from above and the moment equations from below. In the last column, a straight line through the last two values, the three are within 2 %; with the boundary at 10 diameters R26 is 7 % below DSMC. The statistical errors of DSMC are 0.002, at
20 diameters 0.006. Its cells are half a mean free path wide, at 20 diameters a whole one: such cells give 2.5 % more drag with the boundary at 10 diameters, and that much is taken off here. At Mach 1.2 they give 1.4 % more. If this error goes with the square
of the width, 0.8 % is left in the DSMC values at Mach 0.8 and 0.5 % in that at Mach 1.2.

![Cylinder at Mach 0.8, 1.2 and 1.8, and its drag and heat from Mach 0.3 to 2](results/mach.png)

Above the axis R26, below it DSMC (black: local Mach number 1; R26 at Mach 0.8 with the boundary at 40 diameters). The curves are for 61 x 64 cells with the boundary at 10 diameters; their numbers are in `results/cylinder_mach.csv`. At Mach 1 the
defaults for closure and dissipation change, and the heat steps up by 3 % with R13.

**Sphere at Mach 2, Kn 0.1**, in three dimensions on a mesh of snappyHexMesh, against DSMC (tutorial `sphereMach2`): drag 4.767 in DSMC, R26 +0.3 %, R13 -2.2 %; heat 3.343, R26 -2.3 %, R13 -2.4 %.
On the sides, 80 to 100 degrees from the front, the normal stress of R26 is 1 to 6 % below DSMC, that of R13 11 %. At the rear both are wrong: the normal stress at 172 degrees is 0.06 in DSMC, -0.07 with
R26 and 0.32 with R13 (at the front 7.0), and beyond 140 degrees the heat flux of R26 has the wrong sign, up to 5 % of its value at the front.

**Normal shocks** (Maxwell molecules, same DSMC and same units as in the table for R13 below: thickness, largest stress, largest heat flux):

| Mach | DSMC | R26 | R13-2003 |
|---|---|---|---|
| 2 | 5.35, 0.111, 0.187 | 4.82, 0.108, 0.201 | 5.40, 0.113, 0.187 |
| 3 | | 3.84, 0.150, 0.351 | |
| 4 | 5.39, 0.176, 0.372 | 3.89, 0.168, 0.427 | 5.77, 0.175, 0.372 |

R26 shocks are too steep, and the more so the stronger they are; at Mach 6 a front forms that becomes steeper on every finer mesh, at Mach 8 the equations with their products did not converge.
With `collisions Shakhov` the thickness at Mach 3 is 4.00, 3.90 and 3.84 on 1 600, 3 200 and 6 400 cells, against 3.83 in arXiv:2612.01790. For shocks take R13, with the kinetic precursor if they are strong.

![R26 and R13: sphere, channel, cylinder and shocks](results/r26.png)

### Step, duct, cavities, cube and grain against DSMC

`validation/run.py` runs both programs on these flows and compares them with DSMC (SPARTA) and with a discrete-velocity solution; its references, the decks and the numbers of the last run are in `validation/`. The gas is
the same in all of them, Maxwell molecules between diffuse walls; Kn = lambda/L. Root of the mean square difference in % of the range of the quantity, for the cavity with a lid on both centre lines, otherwise over the
whole flow; numbers with a sign are the difference of a load in %:

| flow | quantity | R13 | R26 | scatter of DSMC |
|---|---|---|---|---|
| lid-driven cavity, lid 100 m/s in argon, Kn 0.05 | density, velocity, temperature, shear stress, heat flux x, y | 2.0, 0.3, 5.6, 0.7, 4.0, 2.6 | 0.5, 0.2, 1.0, 0.3, 3.5, 1.7 | |
| the same, Kn 0.1 | | 3.6, 0.8, 9.8, 2.1, 9.3, 7.2 | 1.5, 0.5, 2.2, 1.2, 6.0, 4.4 | |
| the same, Kn 0.2 | | 6.8, 2.1, 19.3, 5.9, 14.2, 16.0 | 2.4, 0.9, 3.0, 1.1, 10.4, 10.2 | |
| the same, Kn 0.4 | | 11.4, 3.9, 32.5, 13.3, 25.6, 39.4 | 2.5, 2.1, 2.7, 3.2, 22.2, 31.1 | |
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
| channel, force 0.02 RT/L, Kn 0.1, 0.5, 1, against the discrete-velocity solution of Yang et al. (2019) | velocity, % of that in the middle | 3.2, 5.5, 9.5 | 1.2, 5.2, 6.7 | |

![R13 and R26 against DSMC and a discrete-velocity solution in seven flows](validation/r13_r26_dsmc.png)

![Square cavity with a moving lid: temperature and heat flow from DSMC, R26 and R13 at Kn 0.1 and 0.4](validation/cavity.png)

R26 is the better one nearly everywhere, most of all for the temperature of the driven cavity. At Kn 0.4 the gas of R13 is much too hot below the lid and its heat flows there the wrong way, while R26 keeps the pattern of DSMC, but
with upper corners that are too cold and too hot: in the whole cavity its temperature is off by 12 % (R13: 22 %). R26 makes the force on the lid too large. It is not better for the axial heat flux in the duct, for the drag of the grain and for q_y in the cube, which is too large at
the downstream edge of the lid (13.3, 11.7, 10.7 % on 16, 24 and 32 cells). Where the difference is not much larger than the scatter (temperature and heat flux behind the step, the fields around the grain) the comparison
says little.

Cells per length: cavities and step 64, duct and cube 32, channel 128; the grain is cut out of 24 x 24 x 24 cells by snappyHexMesh, 16 584 in all, and with 32 x 32 x 32 its drag and heat change by 0.2 to 0.4 %. The cells of
these DSMC runs are 0.25 mean free paths wide, for the step 0.4 at the inlet and 0.2 at the outlet (for the grain 0.44, with near partners for the collisions). That makes the gas of DSMC more viscous by about 0.7 %, for the
step by 1.8 to 0.5 % (Alexander, Garcia and Alder 1998), and its mass flow smaller by about as much. A pressure port is not the same thing in DSMC and here within a mean free path or two: the pressures of the ports of the step
were corrected once, so that the mean pressures at x/L = 0.3 and 4.7 agree. The grain was compared in a closed tube and not in the open stream of the tutorial for the same reason.
The DSMC of the lid-driven cavity at Kn 0.05 and 0.2 is that of the author's study of this cavity ([R13-R26-Cavity](https://github.com/Ehsan-Roohi/R13-R26-Cavity)); at the other Knudsen numbers and at Mach 1 it was made for this comparison, with 640 000 particles in 80 x 80 cells. At Kn 0.2 the two agree within the scatter (velocity 0.3 %, temperature 3 % of the range).

**Square cavity with a moving lid from Kn 0.05 to 5, and with a lid at Mach 1.** Differences from DSMC in %, in the order R13, R26, R26 with `closureProducts 0`; velocity and temperature over both centre lines, loads with their sign:

| lid | Kn | velocity along the lid | temperature | force on the lid | heat into the lid | heat into the other walls |
|---|---|---|---|---|---|---|
| Mach 0.31 | 0.05 | 0.3, 0.2, 0.2 | 5.6, 1.0, 1.2 | -, -, - | -, -, - | -, -, - |
| Mach 0.31 | 0.1 | 0.8, 0.5, 0.4 | 9.8, 2.2, 2.6 | +0.8, +4.7, +4.7 | +14, +3.1, +1.5 | -25, +7.8, +11 |
| Mach 0.31 | 0.2 | 2.1, 0.9, 0.9 | 19, 3.0, 3.3 | -1.6, +6.6, +6.5 | +19, +4.4, +1.2 | -38, +11, +16 |
| Mach 0.31 | 0.4 | 3.9, 2.1, 2.0 | 33, 2.7, 3.8 | -4.9, +10, +9.7 | +24, +8.1, +3.1 | -52, +13, +20 |
| Mach 0.31 | 0.7 | 4.7, -, 3.2 | 54, -, 6.6 | -8.2, -, +13 | +30, -, +6.8 | -67, -, +22 |
| Mach 0.31 | 1 | 5.0, -, 4.0 | 72, -, 10 | -10, -, +15 | +35, -, +11 | -79, -, +21 |
| Mach 0.31 | 2 | 5.0, -, 5.2 | 112, -, 20 | -13, -, +20 | +48, -, +20 | -103, -, +19 |
| Mach 0.31 | 5 | 4.5, -, 10 | 104, -, 26 | -15, -, +27 | +58, -, +38 | -122, -, +12 |
| Mach 1 | 0.1 | 1.3, -, 0.2 | 16, -, 1.5 | +0.3, -, +7.3 | +12, -, +4.2 | -22, -, +13 |
| Mach 1 | 0.4 | 5.9, -, 3.0 | 36, -, 3.5 | -5.2, -, +12 | +14, -, +5.1 | -35, -, +22 |
| Mach 1 | 1 | 7.4, -, 7.0 | 64, -, 9.5 | -15, -, +17 | +11, -, +15 | -52, -, +21 |

![Square cavity with a moving lid from Kn 0.05 to 5: differences in velocity and temperature, force on the lid and heat into it](validation/breakdown.png)

With the products of moments and gradients in its last closures R26 has a solution here up to Kn 0.5; at 0.54 and above none was found, also when it was started from that at 0.5, and none at Kn 0.1 with a lid at Mach 0.6 or more.
With `closureProducts 0` there is one at every Kn, and up to Kn 0.4 it is nearly as close to DSMC. With R13 solutions were found at Kn 0.1 up to a lid at Mach 1.9, with R26 and `closureProducts 0` up to Mach 1.75; the script goes to Mach 1 in
steps (0.6, 0.8, 1). The error follows the Knudsen number more than the speed of the lid.

![Square cavity with the lid at Mach 1: temperature and heat flow from DSMC, R26 and R13 at Kn 0.1 and 0.4](validation/fastlid.png)

**Cylinder at Mach 2 and 5 at larger Knudsen numbers.** Drag and heat, differences from DSMC in % (DSMC in units of p D and p sqrt(RT) D):

| Mach | Kn | DSMC: drag, heat | R13: drag, heat | R26: drag, heat |
|---|---|---|---|---|
| 2 | 0.25 | 6.691, 4.387 | -2.8, -2.1 | +0.1, +3.5 |
| 2 | 0.4 | 7.151, 5.272 | -6.3, -11 | -0.7, +5.0 on 12 288 cells |
| 2 | 0.5 | 7.376, 5.690 | -8.5, -16 | -0.3, +6.1 with 15 % of the first-order dissipation |
| 2 | 1 | 8.132, 6.982 | -20, -39 | -2.2, +9.5 with 15 % of the first-order dissipation |
| 5 | 0.25 | 37.773, 79.279 | -5.5, -7.6 | no solution |

DSMC for the first row was run again for version 0.2.4, with cells half as wide near the cylinder, twice the molecules and longer means (`refine 1` in `validation/dsmc/in.cylinder`); before, it had 6.715 and 4.436. The other rows still have the wider cells, which made the heat
1.1 % too large at Kn 0.25. This error falls with the Knudsen number; how large it is at Mach 5 has not been tested.

R26 reaches Kn 0.4 in steps from the solution at Kn 0.25 (`startMach 100; dissipationStages (0);` and the fields of that solution in the folder 0), at Kn 0.35 in small steps over to a mesh with twice the cells along the radius. On 15 552 and 19 200 cells
the differences are -0.7, +5.4 and -0.7, +5.6 %. Up to version 0.2.3 this table had -2.7, -1.4 % for Kn 0.4, on 3 072 cells: that solution belongs to a second branch. On 3 072 cells the first branch ends at Kn 0.355 and the second one begins at 0.333; at Kn 0.35 their
drags are 6.973 and 6.875, their heats 5.150 and 4.960. With a few more cells the second branch is gone (at Kn 0.35 it is there on 3 468 cells, not on 3 888), the first one stays: 6.989 and 5.265 on 12 288. The second has gas at four times the temperature of the
stream right behind the cylinder, where DSMC has 1.1 to 1.2. On 19 200 cells R26 was followed to Kn 0.42; at 0.45 no solution without first-order dissipation was found.
The numbers at Kn 0.25 are 6.703 and 4.552 on 6 912 cells. Towards smaller Knudsen numbers this branch ends at 0.21 on 3 072 and at 0.225 on 6 912 cells, with hot gas right behind the cylinder (2.4 times the temperature of the stream). From Kn 0.1 another one goes up,
to 0.14 and 0.19 on the same meshes, and ends with cold gas there (0.56). In the gap between them, around Kn 0.2, none was found without first-order dissipation, though drag and heat go on smoothly from one branch to the other. On the way down (`dissipationStages (8 4 1 0.3 0.1 0)`) on 3 072 cells
the last solutions have 7 % of it at Kn 0.45, 9 % at 0.5 and 10 % at 1. The numbers for Kn 0.5 and 1 are for `dissipationStages (8 4 1 0.3 0.15)`. Where R26 has a solution without it, 15 % of the first-order dissipation change the drag by +1.2 % at Kn 0.25 and
0.4 and the heat by +3.3 and +2.2 %. At Mach 5 and Kn 0.25 the run got to Mach 4.2 with 15 % and to Mach 3.4 without. The script takes `preconditioner lu` for all of these cases. The outer
boundary is at five diameters, at Kn 1, at Mach 5 and for R26 from Kn 0.4 on at ten: at Kn 0.5 R13 does not converge with it at four diameters, at Kn 1 not at five. At Mach 10 with Kn 0.25 the run got to Mach 8, at Mach 5 with Kn 0.5 to Mach 4.

**Cylinder in a subsonic stream, Gu, Barber, John and Emerson (2019)**, with the wall at the temperature of the stream. At one Kn the Mach number rises with the Reynolds number (it is 0.62 Re Kn), and the vortices behind the cylinder grow first
and then shrink again. At Kn 0.05 and 0.07 their length from `momentFoamR26` is within 0.025 diameters of the R26 solution in that article (0.012 in the mean), from `momentFoamR13` within 0.029 of its R13 solution; from the DSMC of the article
they differ by 0.034 and 0.042 in the mean. The angle where the flow separates is within a degree of theirs for R26, but for 2.5 and 3.2 degrees where the vortices are about to vanish; R13 is 3 to 6 degrees above theirs there. Drag at Reynolds number 0.5:

| Kn | 0.2 | 0.4 | 0.6 | 0.8 | 1 |
|---|---|---|---|---|---|
| DSMC of the article | 14.79 | 13.57 | 11.73 | 10.47 | 9.33 |
| `momentFoamR26` | 14.87 (+0.5 %) | 13.23 (-2.5 %) | 11.87 (+1.2 %) | 10.77 (+2.8 %) | 9.87 (+5.8 %) |
| `momentFoamR13` | 14.72 (-0.5 %) | 12.35 (-9 %) | 9.98 (-15 %) | 7.94 (-24 %) | 6.32 (-32 %) |

Up to Kn 0.4 the drag is within 2 % of the R26 and R13 solutions of the article; at Kn 0.8 theirs are 7 and 11 % lower. For R13 the conditions at the wall make differences of this size: with `wallConditions Onsager` its drag at Kn 0.8 is 7.04, theirs 7.05,
though at Kn 0.3 to 0.6 it is then 3 to 4 % below theirs. For R26 no choice of the wall conditions or closures that has a solution changes the drag by more than 0.3 %. With the sign that Gu and Emerson (2009)
published for the term 2 theta d_k m_ijk (`closureCoefficients { divm -2; }`, see Couette flow above) the drag is that of the article at Kn 0.3 and 0.4, 13.88 and 13.03 against 13.90 and 13.02, but still 4 % higher at Kn 0.8, and in five of
six flows at Kn 0.05 and 0.07 the angle of separation is then 1 to 2 degrees above that of the article, from which it differs by less than 0.5 with the right sign. So the cause of the 7 % is not known; around a sphere the program agrees with the closed solution of the linear R26 equations (above). Half of the flow is solved, viscosity ~ T^0.83, on 80 x 134 cells with the outer boundary at 240 diameters, for the drag on 48 x 87 with
400 diameters (`validation/run.py subsonic0.05 subsonic0.07 slow`). The values of the article were read off its figures 9 and 4b.

![Cylinder in a subsonic stream: length of the wake, angle of separation, drag at Reynolds number 0.5, and the speed around the cylinder at Reynolds numbers 14, 22 and 28](validation/gu2019.png)

**The grain of `tutorials/particle` in a stream**, Kn 0.1 with its length, its wall at the temperature of the stream, against DSMC. In a slow stream, Mach 0.31, the outer boundary of momentFoam is 32 lengths away (24 744 cells of snappyHexMesh, R13 37 s, R26
3 min). The box of DSMC ends 2 to 3 lengths from the grain. That is too near for the molecules of the undisturbed stream to come in there: the drag is then 9 % larger. They come in with the density, velocity and temperature that the R26 solution has at the same place
(`validation/dsmc/inflow.py`), so that both flows are those of an unbounded stream. Fields: velocity along and across the stream, density and pressure in the plane through the grain, root of the mean square difference in % of the range, at Mach 0.31 of means over squares of 0.2 lengths:

| Mach | quantity | DSMC | R13 | R26 |
|---|---|---|---|---|
| 0.31 | drag, p L^2 | 0.3716 +- 0.0011 | 0.3674 (-1.1 %) | 0.3733 (+0.5 %) |
| | fields | scatter 1.2, 1.6, 2.5, 1.9 | 1.6, 1.7, 2.7, 2.1 | 1.3, 1.7, 2.7, 2.1 |
| 2 | drag, p L^2 | 5.584 +- 0.0055 | 5.388 (-3.5 %) | 5.605 (+0.4 %) |
| | heat, p sqrt(RT) L^2 | 3.420 +- 0.0057 | 3.261 (-4.7 %) | 3.511 (+2.7 %) |
| | fields | scatter 0.7, 0.9, 0.4, 0.3 | 2.2, 2.0, 0.9, 0.7 | 3.5, 2.9, 0.8, 1.0 |
| | temperature in the plane | scatter 1.1 | 7.9 | 3.9 |

![The grain in the slow stream, momentFoam with R26 above and DSMC below: speed and streamlines in the plane through the grain, pressure on the grain](validation/grain_slow.jpg)

The differences in the fields of the slow stream are hardly larger than the scatter of DSMC. The heat that the slow stream brings to the grain is small: 0.0377 p sqrt(RT) L^2 with R26, 0.0345 +- 0.0013 in DSMC.
At Mach 2 the mesh follows the surface (`validation/grain_mesh.py`, 31 752 cells, the first of 0.012 lengths). In front of the grain R13 has the shock of DSMC, with a temperature that differs by 1.9 % of the range there. Behind it the gas is much too hot, on the middle line up to 2.34 times the temperature of the
stream in place of 1.50. On 11 400 cells the drag and the heat are 5.369 and 3.207, which points to 5.41 and 3.32 on very fine cells (-3.2 and -3.0 %).

R26 did not converge here without first-order dissipation. On 11 400 cells it keeps 5 % of it (`dissipationStages (1 0.3 0.1 0.05)`, 5 minutes), with a drag of 5.551 and a heat of 3.392, on 31 752 cells 7 %, which is as much per length
(`dissipationStages (2 1 0.3 0.1 0.07); fill 2; krylovSteps 200;`, 33 minutes). With 10 % on 11 400 cells the drag and the heat are 5.633 and 3.574. Taken as linear in the dissipation and quadratic in the size of the cells, this points to 5.58 and 3.45
on very fine cells without dissipation (-0.1 and +1.0 %). From 0.4 lengths behind the grain on the temperature of R26 is within 8 % of that of DSMC (R13: 34 %). Nearer to the wall R26 is wrong: the density there goes down to 0.02 of that of the
stream, where DSMC has 0.15 to 0.25, and on the middle line the temperature falls to 1.18, where DSMC has 1.48.

R26 has more than one solution in this place. Started from the solution on the coarser mesh, the program finds a second one on the same mesh with the same dissipation, and as well converged. Its drag and heat are the same to 0.02 and 0.04 %, but behind the grain
the temperature falls to 0.84 on the middle line. The table and the pictures show the solution that the program finds from nothing.

![The grain at Mach 2, R13, R26 and DSMC side by side: temperature in the plane through the grain, heat flux into the grain](validation/grain_Ma2.jpg)

![Velocity, pressure, temperature and density on lines through the grain at Mach 0.31 and 2](validation/grain_line.png)

**The channel and the cavity of Yang, Tang and Yang (2019)**, who solved R13, R26 and the BGK model with discrete velocities (DVM). In the channel momentFoam has the velocity of their R13 within 0.2 and 0.4 % at Kn 0.1 and 0.5, that of
their R26 within 0.1 %; at Kn 1 their curves are 9.4 and 3.5 % away from momentFoam, which is within 0.3 % of the exact solution of the linear equations there. In the cavity with a lid at 10 m/s the velocity of R26 is within 0.7 % of
the range of their DVM at Kn 0.1 and 0.9 % at Kn 0.01, that of R13 within 2.1 and 0.9 %. The heat flux of R26 is within 3.4 % of that of their R26 where the walls are more than a tenth of the width away. Next to the walls it is not:
the heat flux along the wall, which their DVM and their R26 have, is about half as large at Kn 0.01; at Kn 0.1 it is small on the lid and has the wrong sign on the other three walls. The separate R26 solver of the author's study of the cavity
(R13-R26-Cavity, `r26-validation-20261128`), extrapolated to fine cells, has the same values as momentFoam within 3 % at Kn 0.01. R13 has the right signs, with values 1.4 to 3 times those of their DVM at Kn 0.1.

![Channel and cavity of Yang, Tang and Yang (2019) against their DVM, R26 and R13](validation/yang2019.png)

**More flows of this group.** Yang, Gu, Wu, Emerson, Zhang and Tang (2020), Yang, Gu, Emerson, Zhang and Tang (2019) and Yang, Tang and Yang (2019) solved the flows of this table by discrete velocities (DVM), and the channel
and the cavities with R26 too. The book of Yang, Men and Li (2026) has them in chapters 7 to 9. momentFoam takes the relaxation model of the article (Shakhov; BGK for the cavity with two hotter walls and for the square cylinder)
and Sutherland's law for argon; `validation/yang_flows.py` runs them. Differences from their DVM in % of its range (root of the mean square over its points), in the last two rows of one number:

| flow | quantity | R13 | R26 | R26 of the articles |
|---|---|---|---|---|
| channel with 1.01 to 1 times the pressure p0 at its ends, 20 heights long, Kn 0.1, 0.3, 0.5, 1 | velocity | 3.6, 9.7, 22.3, 71.0 | 1.6, 6.5, 11.1, 18.1 | 2.1, 6.8, 11.2, 16.9 |
| cavity, lid at 10 m/s, Kn 0.1, 0.3, 0.5, 1 | velocity along the lid | 2.1, 7.6, 7.7, 8.4 | 0.9, 5.0, 6.2, 9.1 | 1.2, 2.9, 4.9, no solution |
|  | velocity across it | 3.1, 12.8, 15.8, 17.1 | 0.8, 4.3, 5.5, 6.9 | 2.0, 4.1, 4.2, no solution |
| the same at Kn 0.1 | heat flux along the lid, across it | 18.8, 20.1 | 14.5, 15.6 | 7.6, 9.3 |
| cavity, upper and lower wall 20 K hotter in their middle than in the corners, Kn 0.01, 0.1, 0.5 | temperature between the middles of these walls | 0.4, 1.9, 11.6 | 0.4, 2.1, 5.4 | 0.1, 0.6, 2.2 |
| hot beam in a cold chamber, 500 K and 300 K, Kn 0.1 | shear stress and normal stress on the beam | 5.3, 14.2 | 9.6, 21.4 |  |
| plate with sides at 419 K and 384 K in a chamber at 300 K, Kn 0.1 | mean difference of the normal stress between the sides | +8 % | +27 % |  |
| square cylinder in a stream, Reynolds number 5, Kn 0.1 | drag | -3.8 % | -1.4 % |  |

![momentFoam R13 and R26 against the DVM and the R26 of Yang et al.: channel, cavities, hot beam and plate](validation/yang2020.png)

In the channel and in the cavity with a lid the two R26 solutions are about equally far from the DVM. In the cavity with two hotter walls that of the article is closer. At Kn 1 the article has no R26 solution of the cavity with a lid.

At hot convex edges both models fail early. On the beam and on the plate R26 has peaks of the stress within 0.1 L of the edges that the DVM does not have, and finer meshes keep them. At Kn 0.5 and 1 the difference between the
two sides of the plate, which is the force on a radiometer, is 43 and 73 % too small with R13; with R26 it is 2.2 and 3.4 times that of the DVM.

![Hot beam, cavity with two hotter walls, square cylinder and plate: momentFoam R26 beside boltzmannFoam](validation/yang_fields.png)

**Square cylinder from Mach 0.25 to 2.2**, the flow of chapter 10 of that book, against solutions of the Shakhov model made for this comparison with [boltzmannFoam](https://github.com/Ehsan-Roohi/boltzmannFoam) on the same mesh
of 16 128 cells, with the outer boundary 60 lengths in front and 90 behind and above:

| Kn | Reynolds number | Mach number | drag coefficient, boltzmannFoam | R13 | R26 | length of the vortices / side, boltzmannFoam | R13 | R26 |
|---|---|---|---|---|---|---|---|---|
| 0.02 | 20 | 0.25 | 2.194 | -0.6 % | -0.3 % | 1.198 | -0.5 % | +1.0 % |
| 0.02 | 40 | 0.49 | 1.762 | -1.0 % | -0.3 % | 2.825 | -1.5 % | +0.9 % |
| 0.04 | 10 | 0.25 | 2.962 | -0.9 % | -0.2 % | 0.540 | -5.1 % | +1.5 % |
| 0.04 | 20 | 0.49 | 2.264 | -1.3 % | -0.2 % | 1.101 | -3.8 % | +1.9 % |
| 0.04 | 40 | 0.99 | 2.474 | -1.4 % | +0.1 % | 0.489 | +3.4 % | -1.0 % |
| 0.06 | 10 | 0.37 | 2.952 | -1.5 % | -0.1 % | 0.516 | -8.9 % | +2.3 % |
| 0.06 | 20 | 0.74 | 2.481 | -2.5 % | +0.1 % | 0.869 | -9.5 % | +3.5 % |
| 0.06 | 40 | 1.48 | 2.129 | -1.2 % | +0.1 % | 0.347 | +20.1 % | +10.4 % |
| 0.09 | 10 | 0.56 | 2.977 | -2.9 % | +0.2 % | 0.484 | -15.0 % | +2.8 % |
| 0.09 | 20 | 1.11 | 2.545 | -2.6 % | +0.3 % | 0.298 | +46.8 % | +1.7 % |
| 0.09 | 40 | 2.22 | 2.038 | -1.6 % |  | 0.191 | +115.5 % |  |

Up to Mach 1.5 the drag of R26 is within 0.3 % of that of boltzmannFoam. That of R13 is within 2.9 % at all of these speeds. Above the speed of sound the vortices of R13 are far too long; those of R26 are 2 % too long at Mach 1.11 and 10 % at Mach 1.48.
At Mach 2.2 R26 has a solution on this mesh only while a third of the first-order dissipation or more is left in the equations. These runs use the default `farField waves`. With `farField fixed` and the boundary at 20 to 30 lengths the stream is choked near Mach 0.75: at Kn 0.06 and Reynolds number 20 the drag is then
20 % larger with R13 and 22 % with R26.

![Square cylinder at the Reynolds number 40 from Mach 0.49 to 2.2: speed and streamlines, boltzmannFoam above and momentFoam below](validation/square.png)

**Another R26 program.** The branch `r26-validation` has a second program for the R26 equations, written independently of the one here. On the same meshes the loads of the two differ by less than 0.01 %, density, velocity,
temperature, stress and heat flux by 0.03 % of their range or less (root of the mean square over the flow; cavities, duct, step and cube), R_ij, Delta and m_ijk by 0.13 % or less.

**fenicsR13 in two more flows.** The script also compares `momentFoamR13` with the linear R13 solutions of fenicsR13 (viscosity 0.1, on 64 and 128 cells per length, one sixteenth at the walls left out). Cavity heated from
below: heat from the hot wall +0.10, +0.06 %; temperature 0.2, 0.1 %, heat flux 0.2, 0.1 %, stress 0.6, 0.2 %, pressure 0.6, 0.1 %, velocity 2.4, 1.0 %. Backward step: pressure gradient over the mass flow in both channels
within 0.1 %; around the step velocity 1.2, 0.9 %, pressure 2.3, 1.9 %, stress 6.1, 4.8 %. The edge of the step is a singular point, and the difference there falls only like the cell size to the power 0.4: make the
mesh fine at sharp edges.

### A choked channel with a ramp against the Boltzmann equation and DSMC

`tutorials/rampMach3.2`: argon at 0.5 Pa and 150 K runs at Mach 3.228 into a channel that a ramp narrows from 1 m to 0.59 m. The mean free path of the stream is 4.3 mm, all walls are diffuse at 150 K. The stream cannot pass: the shock
has run up to the inlet and stands there, the gas behind it is at Mach 0.36, reaches Mach 1 near x = 3.1 m and leaves at x = 3.5 m into a vacuum. The inlet is a `kineticInlet`, the outlet `vacuum`. R13 on 49 410 cells
against [boltzmannFoam](https://github.com/Ehsan-Roohi/boltzmannFoam) with the full collision integral and a DSMC with resolved cells, both with variable hard spheres:

| per metre of depth | R13 | boltzmannFoam | DSMC |
|---|---|---|---|
| lower walls: drag, N | 3.406 | 3.408 (-0.1 %) | 3.381 (+0.7 %) |
| lower walls: normal force, N | 21.21 | 21.22 (0.0 %) | 21.07 (+0.6 %) |
| lower walls: heat, W | 363.8 | 366.0 (-0.6 %) | 364.8 (-0.3 %) |
| upper wall: drag, N | 0.384 | 0.385 (-0.4 %) | 0.378 (+1.5 %) |
| upper wall: normal force, N | 21.28 | 21.28 (0.0 %) | 21.14 (+0.6 %) |
| upper wall: heat, W | 356.9 | 359.0 (-0.6 %) | 359.0 (-0.6 %) |

In brackets: how far R13 is from it. Mean differences of the fields from boltzmannFoam: Mach number 0.3 %, density 0.6 %, temperature 0.6 %, pressure 0.2 %; from DSMC 0.9, 0.8, 0.7 and 0.5 %. boltzmannFoam and DSMC themselves differ by up to 2 % in the loads and 0.7 % in the Mach number.

| mesh along x, across | cells | first cell at the walls (x = 0.2 m) | processor time | drag, normal force and heat of the lower walls | Mach number, density, temperature: mean difference from boltzmannFoam |
|---|---|---|---|---|---|
| 108, 40 | 4 320 | 3.8 mm | 8 s | 3.410 N, 21.27 N, 362.3 W | 0.8, 0.9, 0.6 % |
| 162, 60 | 9 720 | 2.6 mm | 22 s | 3.407 N, 21.22 N, 363.2 W | 0.4, 0.7, 0.6 % |
| 242, 90 | 21 780 | 1.7 mm | 58 s | 3.406 N, 21.21 N, 363.6 W | 0.3, 0.7, 0.6 % |
| 366, 135 | 49 410 | 1.2 mm | 124 s | 3.406 N, 21.21 N, 363.8 W | 0.3, 0.6, 0.6 % |

The last one starts from the solution on the third. One thread, on a machine where other programs ran too.

**R26** gives the same flow: on 21 944 cells 3.405 N, 21.21 N and 363.2 W for the lower walls and 0.383 N, 21.28 N and 356.4 W for the upper one, with mean differences from boltzmannFoam of 0.3 % in the Mach number, 0.6 % in density,
0.6 % in temperature and 0.2 % in pressure, in 236 s on one thread and with `preconditioner lu`. Between x = 0.1 and 3.4 m it is within 0.1 % of R13 on the same mesh: the mean free path at the walls is only 0.3 to 0.5 mm there, and the closure matters little. In the last 0.1 m, where the gas runs out into the vacuum, R26 is nearer to
boltzmannFoam (Mach number 0.3 and temperature 0.5 % off in the mean, R13 0.7 and 1.0 %).

The coarse mesh is that of the tutorial. With the cells at the walls 2.9 times thinner on the second mesh drag, normal force and heat of the lower walls change by -0.01, +0.03 and -0.05 %. The closures `R13-2003` and `R13-linear` in the place of `R13-2013`
change the heat by +0.2 and +0.2 % and the two forces by less than 0.02 % (coarse mesh). `wallConditions Onsager` with `R13-linear` changes the heat by -0.1 %; with `R13-2013` no solution was found.

**The inlet** sets what is left. Between the stream and the gas lies a layer of some mean free paths, and `kineticInlet` gives the state behind it. Here it is against a DSMC of this layer alone, in one dimension (`validation/dsmc/inlet_layer.C`, variable hard spheres with the exponent 0.81);
pressure, density and temperature over those of the stream, for gas at Mach 0.36:

| stream at Mach | DSMC of the layer | closed relations, `layer Ytrehus` | kinetic equation, `layer Shakhov` (default) |
|---|---|---|---|
| 2 | 7.03, 2.97, 2.36 | -0.4, -1.5, +1.1 % | -0.2, +0.4, -0.5 % |
| 3.228 | 16.32, 3.68, 4.44 | -0.4, -1.9, +1.6 % | -0.1, +0.5, -0.6 % |
| 5 | 37.65, 4.10, 9.17 | -0.3, -2.2, +1.9 % | -0.2, -0.1, -0.2 % |

In the channel, between x = 0.1 and 0.2 m, density and temperature of R13 are +0.7 and -0.7 % off those of boltzmannFoam, with the closed relations -1.9 and +1.4 %; 13.9 % of the molecules that enter leave again. With the closed relations the heat of the lower walls is +2.4 % off and not -0.8 % (second mesh).
In a straight duct with a given pressure at the outlet the gas has to be uniform: 36 runs at Mach 1.5, 3.228 and 6, with both programs, from gas at rest, gave the temperature of the relation to 13 digits.
The heat follows the temperature of the gas. The model of Shakhov is a model too: with the ellipsoidal model in its place the temperature behind the layer would be 0.2 to 0.6 % above that of DSMC, not 0.2 to 0.6 % below.

**The outlet.** In the last 0.1 m the Mach number of R13 is -0.1 % and the pressure +0.2 % off boltzmannFoam, on the coarse mesh the Mach number is -2.2 % off between x = 3.4 and 3.47 m and +3.6 % behind. The gas is faster than sound there but for the layers at the walls. On the coarse mesh the Mach number on the middle line is more than 0.5 % off from 1.0 m in front of the outlet on, on the finest one from 0.03 m on.

**Start.** Without an entry `initial` the coarse mesh takes 8 s. From gas at rest at 16 times the pressure and 4.4 times the temperature of the stream, from half and twice this pressure with a velocity of 171 m/s, and from the stream itself (which it takes through a normal shock first) the program comes to the same solution, in 10, 10, 13 and 8 s.

### R13 against published solutions of the R13 equations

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

### R13: normal shocks against DSMC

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

### R13: bodies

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

**Sphere in a slow stream** against the drag that Allen and Raabe (1985) measured on solid spheres in an improved Millikan apparatus (their fit, corrected for the finite distance of the outer boundary),
wedge of 10 degrees, 1 280 cells, 3 s each. Kn = lambda/D:

| Kn | 0.01 | 0.02 | 0.05 | 0.1 | 0.2 | 0.4 |
|---|---|---|---|---|---|---|
| drag / measured | 0.999 | 1.001 | 1.005 | 1.003 | 0.965 | 0.83 |

Up to Kn 0.1 within 0.5 %. Beyond Kn 0.2 the R13 equations themselves are at their end.

**Another program**: with `wallExtrapolation flux; wallPressure tangential; rhieChowLength volume;` cavities and the backward step equal those of an earlier planar R13 solver
of the author to 14 digits. A cube turned in space gives the same fields to 15 digits.

## What it does not do

- A cylinder at Kn 0.1 converges at every Mach number that was tried between 0.3 and 2 with both models, in steps of 0.1 with the boundary at 10 diameters.
- R26 needs a rest of the first-order dissipation (`dissipationStages`) where the gas behind a body is nearly gone: 5 to 7 % for the grain of `tutorials/particle` at Mach 2, 7 to 10 % for a cylinder at Mach 2 from Kn 0.45 on, a third for a square
  cylinder at Mach 2.2. It makes the drag and the heat too large, see the cylinder at Mach 2 above.
- R26 can have more than one steady solution in such a wake: for a cylinder at Mach 2 the two branches above, for the grain at Mach 2 two on the same mesh with the same dissipation, both converged to 1e-10, with drag and heat that differ by less than
  0.05 % and other temperatures right behind it. Which one the program finds depends on where it starts. A solution in which many cells have `realizability` below 0 needs a finer mesh as a check.
- The temperature of the gas right behind a body at Mach 2 is not converged in R26, though drag and heat are. At the rear of a cylinder at Kn 0.4 it is 2.7, 2.8 and 2.9 times that of the stream on 12 288, 15 552 and 19 200 cells, while the drag changes by 0.07 % and
  the heat by 0.5 %. DSMC has 1.1 to 1.2 there at Kn 0.5.
- Bodies in fast streams have been tried with R13 at Mach 2 from Kn 0.01 to 1, at Mach 5 up to Kn 0.25 and at Mach 10 at Kn 0.1. At Mach 10 with Kn 0.25 and at Mach 5 with Kn 0.5 the run ended at Mach 8 and 4; R13 is not meant for these.
- The kinetic precursor is for a normal shock on one row of cells, not for the bow shock of a body.
- R26: the equations with their nonlinear closure do not have a steady solution for every flow. Heat conduction between two plates, followed in small steps on fine
  meshes, ends at a ratio of the temperatures of 6.1, 3.9 and 2.7 at Kn 0.05, 0.1 and 0.3. For a cylinder it was followed up to Mach 4.0 at Kn 0.1 and 3.4 at Kn 0.25, with thin cells at the wall, and at Mach 2 up to Kn 0.42. In a
  square cavity with a moving lid (Mach 0.31) solutions end at Kn 0.5. With `closureProducts 0` they go further, but these are other equations.
- R26: heat flux along walls is poor. In the cavity of Yang et al. (2019) at Kn 0.1 the heat flux along the middle of the lid is less than a tenth of that of the kinetic equation, and on the other three walls it has the wrong
  sign. The heat that goes into the walls is right to 3 to 13 % between Kn 0.1 and 0.4.
- `kineticInlet` is for a shock that stands at the inlet, or a stream slower than sound: the gas behind it is slower than sound. A stream that passes needs `freeStream`.
- Hot convex edges: next to them R26 makes peaks of the stress, and from Kn 0.5 on the forces on such bodies are wrong with both models.
- Steady flow only; one monatomic gas.
- Threads on one machine, no MPI. Memory: about 45 kB per cell in three dimensions, so that a million cells need 45 GB; with R26 120 kB. Wedges need more: R26 on 1 280 cells 1.3 to 1.5 GB.
- Both are theories for small and moderate Knudsen numbers: trust R13 up to 0.1 or 0.2 (lambda over the size of the body), less for strong shocks close to a body, and R26 up to about 0.4, in channels up to 1. The map at the top of the checks shows the errors.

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
12. X. J. Gu, D. R. Emerson, A high-order moment approach for capturing non-equilibrium phenomena in the transition regime, J. Fluid Mech. 636 (2009) 177.
13. A. S. Rana, V. K. Gupta, J. E. Sprittles, M. Torrilhon, H-theorem and boundary conditions for the linear R26 equations: application to flow past an evaporating droplet, J. Fluid Mech. 924 (2021) A16; arXiv:2106.14873.
14. E. Roohi, Competing contributions of stress and fourth-order moments to anti-Fourier heat flow in a rarefied cavity, arXiv:2609.27892 (2026).
15. W. Yang, S. Tang, H. Yang, Analysis of the moment method and the discrete velocity method in modeling non-equilibrium rarefied gas flows: a comparative study, Appl. Sci. 9 (2019) 2733.
16. M. D. Allen, O. G. Raabe, Slip correction measurements of spherical solid aerosol particles in an improved Millikan apparatus, Aerosol Sci. Technol. 4 (1985) 269.
17. E. Roohi, Regularised moment equations in strong shock waves: a kinetic-precursor closure and the origin of kinks, arXiv:2612.01790 (2026).
18. F. J. Alexander, A. L. Garcia, B. J. Alder, Cell size dependence of transport coefficients in stochastic particle algorithms, Phys. Fluids 10 (1998) 1540.
19. X. J. Gu, R. W. Barber, B. John, D. R. Emerson, Non-equilibrium effects on flow past a circular cylinder in the slip and early transition regime, J. Fluid Mech. 860 (2019) 654.
20. W. Yang, X.-J. Gu, L. Wu, D. R. Emerson, Y. Zhang, S. Tang, A hybrid approach to couple the discrete velocity method and Method of Moments for rarefied gas flows, J. Comput. Phys. 410 (2020) 109397.
21. W. Yang, X.-J. Gu, D. R. Emerson, Y. Zhang, S. Tang, Modelling thermally induced non-equilibrium gas flows by coupling kinetic and extended thermodynamic methods, Entropy 21 (2019) 816.
22. W. Yang, J. Men, J. Li, Rarefied Gas Flows, Springer, Singapore (2026).
23. P. Jenny, M. Torrilhon, S. Heinz, A solution algorithm for the fluid dynamic equations based on a stochastic model for molecular motion, J. Comput. Phys. 229 (2010) 1077.
24. M. H. Gorji, M. Torrilhon, P. Jenny, Fokker-Planck model for computational studies of monatomic rarefied gas flows, J. Fluid Mech. 680 (2011) 574.
25. J. Mathiaud, L. Mieussens, A Fokker-Planck model of the Boltzmann equation with correct Prandtl number, J. Stat. Phys. 162 (2016) 397.
26. M. H. Gorji, M. Torrilhon, Entropic Fokker-Planck kinetic model, J. Comput. Phys. 430 (2021) 110034.
27. S. Kim, E. Jun, A stochastic particle Fokker-Planck method with nonlinear production terms for a variable hard-sphere gas, Phys. Fluids 34 (2022) 086111.
28. E. Jun, Kinetic modeling, short course at DSMC25, Santa Fe 2025.
29. A. J. Lofthouse, I. D. Boyd, M. J. Wright, Effects of continuum breakdown on hypersonic aerothermodynamics, Phys. Fluids 19 (2007) 027105.
30. S. Kim, M. H. Gorji, E. Jun, Critical assessment of various particle Fokker-Planck models for monatomic rarefied gas flows, Phys. Fluids 35 (2023) 046117.
31. S. Kim, W. Park, E. Jun, A second-order particle Fokker-Planck model for rarefied gas flows, Comput. Phys. Commun. 304 (2024) 109323.
32. F. Fei, Y. Ma, J. Wu, J. Zhang, An efficient algorithm of the unified stochastic particle Bhatnagar-Gross-Krook method for the simulation of multi-scale gas flows, Adv. Aerodyn. 3 (2021) 18.
33. W. Park, S. Kim, M. Pfeiffer, E. Jun, Evaluation of stochastic particle Bhatnagar-Gross-Krook methods with a focus on velocity distribution function, Phys. Fluids 36 (2024) 027113.
34. S. Kim, W. Park, E. Jun, A comparative study of CFD and kinetic models for rarefied gas flows, J. Korean Soc. Aeronaut. Space Sci. 51 (2023) 849.
35. J. Kim, S. Kim, E. Jun, A spatial interpolation for a stochastic particle Fokker-Planck model using a polynomial reconstruction, Phys. Fluids 36 (2024) 127171.
