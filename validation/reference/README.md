# References of `validation/run.py`

Units everywhere: length L, density rho0 = mean density (step: density of the nominal inlet state), T0 = 300 K, velocity sqrt(R T0), stress p0, heat flux p0 sqrt(R T0).
The gas of all DSMC runs made here is argon as VSS molecules with omega = 1 and alpha = 2.14 (Maxwell molecules: viscosity ~ T), full accommodation, so the
moment equations and the particles describe the same gas. Code: SPARTA, version of 27 August 2026. Decks: `../dsmc/`.

| file | flow | origin |
|---|---|---|
| `channel_dvm_Kn*.csv` | channel, force 0.02 RT/L | discrete-velocity solution, Yang, Tang and Yang, Appl. Sci. 9 (2019) 2733, figure 1 |
| `couette_dsmc_Kn*_q*.csv` | Couette flow, plates at -+0.21 sqrt(RT), heat fluxes | DSMC, Gu and Emerson, J. Fluid Mech. 636 (2009) 177, figure 3 |
| `duct.npz` | square duct, Kn 0.1, body force 0.3 RT/L, 40 x 40 cells; mean over the eight symmetries of the square | DSMC made for this validation: 320 000 particles, 14 000 steps after 5 656 |
| `heated.npz` | square cavity, Kn 0.1, bottom at 400 K, other walls at 300 K, 40 x 40 cells; mean with the mirror image | DSMC made for this validation: 320 000 particles, 24 000 steps after 5 656 |
| `step.npz` | backward step of the tutorial, Kn 0.05 at the inlet, pressure 1 to 0.5, 250 x 50 cells | DSMC made for this validation: 620 000 particles, 9 000 steps after 9 428 |
| `cube.npz` | lid-driven cube, Kn 0.1, lid 100 m/s, half of it with 40 x 40 x 20 cells; means over 2 x 2 x 2 cells | DSMC made for this validation: 960 000 particles, 27 000 steps after 7 071 |
| `grain.npz` | grain of `tutorials/particle` at 4/3 of the temperature of a square tube of width 2.4 and period 2.4 that slides along it at 0.40019 sqrt(RT), Kn 0.1, 54 x 54 x 54 cells; force, torque and heat with standard errors from ten blocks; fields as means over 2 x 2 x 2 cells, none nearer to the grain than 0.05 | DSMC made for this validation: 1 575 000 particles, 4 000 steps after 2 000 |
| `fenicsR13_heated.npz`, `fenicsR13_step.npz` | cavity heated from below and backward step, linear R13 equations, viscosity 0.1, 64 squares of four triangles per length | fenicsR13 of L. Theisen and M. Torrilhon, made with `../fenicsR13/make_references.py` |

In `step.npz` the entries `p_in`, `T_in`, `p_out` are the pressure and temperature that the gas has in the first and last column of cells. A pressure port of SPARTA
(`fix emit/face ... subsonic`) does not hold its nominal values exactly, and the moment equations get the values that were there.

Not in the repository: `cavity_lines.csv`, the lid-driven cavity at Kn 0.05 and 0.2 on both centre lines, DSMC of E. Roohi, data of an article in preparation. The differences in the README and in `../results.csv` were
computed with it.

The deck of the grain needs the surface: `python3 stl_to_surf.py ../../tutorials/particle/constant/triSurface/particle.stl grain.surf`. The deck of the cube asks for 36 000 steps; the run was ended at 27 000, and the last average written is the reference.

The exact solutions of the linear equations in `run.py` (channel and Couette flow): E. Roohi, 28 November 2026, repository R13-R26-Cavity,
`r26-validation-20261128/figures/NUMBERS_1D.md`, model A; found again by a second method in `tests/r26/slab.py` of the branch `r26-validation`.
