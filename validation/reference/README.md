# References of `validation/run.py`

Units everywhere: length L, density rho0 = mean density (step: density of the nominal inlet state), T0 = 300 K, velocity sqrt(R T0), stress p0, heat flux p0 sqrt(R T0).
The gas of all DSMC runs made here is argon as VSS molecules with omega = 1 and alpha = 2.14 (Maxwell molecules: viscosity ~ T), full accommodation, so the
moment equations and the particles describe the same gas. Code: SPARTA, version of 27 August 2026. Decks: `../dsmc/`.

| file | flow | origin |
|---|---|---|
| `channel_dvm_Kn*.csv` | channel, force 0.02 RT/L | discrete-velocity solution, Yang, Tang and Yang, Appl. Sci. 9 (2019) 2733, figure 1 |
| `couette_dsmc_Kn*_q*.csv` | Couette flow, plates at -+0.21 sqrt(RT), heat fluxes | DSMC, Gu and Emerson, J. Fluid Mech. 636 (2009) 177, figure 3 |
| `cavity_lines.csv` | square cavity with a moving lid, Kn 0.05 and 0.2, both center lines | DSMC of E. Roohi, repository R13-R26-Cavity, commit a78d3b6: `centerline_data.csv` and `latest_centerlines.csv` of the folder `r13-r26-refinement-20261104/figures`, in the units of this folder |
| `cavity_Kn*.npz`, `cavity_Kn*_Ma1.npz` | the same cavity at Kn 0.1 to 5, and at Kn 0.1, 0.4 and 1 with the lid at Mach 1, in all 40 x 40 cells, with the force on the lid and the heat into it and into the other walls; `...Error`: standard error from the scatter of the blocks | DSMC made for this validation (`../dsmc/in.cavity`, `../dsmc/blocks.py`): 640 000 particles, 80 x 80 cells; blocks x steps: Kn 0.1 10 x 10 000, 0.2 2 x 5 000, 0.4 9 x 10 000, 0.7 3 x 10 000, 1 4 x 10 000, 2 and 5 3 x 10 000, Mach 1 3 x 4 000. On the center lines at Kn 0.2 it agrees with `cavity_lines.csv` within 0.3 % of the range for the velocity and 3 % for the temperature, which is the scatter |
| `cylinder.csv` | drag and heat of a cylinder across a stream at Mach 2, Kn 0.25 to 1, and at Mach 5, Kn 0.25 | DSMC made for this validation (`../dsmc/in.cylinder`, `../dsmc/loads.py`): 410 000 particles, 275 x 125 cells of 0.04 diameters, three blocks of 2 500 steps (Mach 5: four) |
| `yang2019_channel.csv`, `yang2019_cavity.csv` | channel at Kn 0.1, 0.5 and 1; cavity at Kn 0.01 and 0.1, argon at 273 K, lid 10 m/s | Yang, Tang and Yang 2019, figures 1, 5 and 7: R13, R26 and DVM (BGK model), points of the vector artwork as read by E. Roohi for the appendix of his article on the cavity (R13-R26-Cavity, `r26-validation-20261128`); curve `DSMC`: his SPARTA run of the same cavity |
| `gu2019_cylinder.csv` | cylinder in a subsonic stream: length of the wake and angle of separation at Kn 0.05 and 0.07, drag at Reynolds number 0.5 | X. J. Gu, R. W. Barber, B. John and D. R. Emerson, J. Fluid Mech. 860 (2019) 654, open access under CC BY 4.0: DSMC, R26 and R13, read off figures 9 and 4b |
| `duct.npz` | square duct, Kn 0.1, body force 0.3 RT/L, 40 x 40 cells; mean over the eight symmetries of the square | DSMC made for this validation: 320 000 particles, 14 000 steps after 5 656 |
| `heated.npz` | square cavity, Kn 0.1, bottom at 400 K, other walls at 300 K, 40 x 40 cells; mean with the mirror image | DSMC made for this validation: 320 000 particles, 24 000 steps after 5 656 |
| `step.npz` | backward step of the tutorial, Kn 0.05 at the inlet, pressure 1 to 0.5, 250 x 50 cells | DSMC made for this validation: 620 000 particles, 9 000 steps after 9 428 |
| `cube.npz` | lid-driven cube, Kn 0.1, lid 100 m/s, half of it with 40 x 40 x 20 cells; means over 2 x 2 x 2 cells | DSMC made for this validation: 960 000 particles, 27 000 steps after 7 071 |
| `grain.npz` | grain of `tutorials/particle` at 4/3 of the temperature of a square tube of width 2.4 and period 2.4 that slides along it at 0.40019 sqrt(RT), Kn 0.1, 54 x 54 x 54 cells; force, torque and heat with standard errors from ten blocks; fields as means over 2 x 2 x 2 cells, none nearer to the grain than 0.05 | DSMC made for this validation: 1 575 000 particles, 4 000 steps after 2 000 |
| `grain_slow.npz` | the same grain at the temperature of an unbounded stream of speed 0.4 sqrt(RT) (Mach 0.31), Kn 0.1; force and heat with standard errors, density, velocity, temperature and pressure in the plane y = 0 and on the line y = z = 0 as means over the cells beside it, with the scatter of one cell and of means over 4 x 4 cells, pressure and heat flux on the grain | DSMC made for this validation (`../dsmc/in.grain_stream`, `../dsmc/stream.py`) in a box -2 < x < 3, -2.4 < y, z < 2.4; molecules come in through its sides with the density, velocity and temperature of the R26 solution there (`../dsmc/inflow.py`, `../dsmc/grain_slow.inflow`). 6.6 million particles, 100 x 96 x 96 cells of half a mean free path, 0.01 L/sqrt(RT) per step; 3 600 steps after 6 200 |
| `fenicsR13_heated.npz`, `fenicsR13_step.npz` | cavity heated from below and backward step, linear R13 equations, viscosity 0.1, 64 squares of four triangles per length | fenicsR13 of L. Theisen and M. Torrilhon, made with `../fenicsR13/make_references.py` |

In `step.npz` the entries `p_in`, `T_in`, `p_out` are the pressure and temperature that the gas has in the first and last column of cells. A pressure port of SPARTA
(`fix emit/face ... subsonic`) does not hold its nominal values exactly, and the moment equations get the values that were there.

The deck of the grain needs the surface: `python3 stl_to_surf.py ../../tutorials/particle/constant/triSurface/particle.stl grain.surf`. The deck of the cube asks for 36 000 steps; the run was ended at 27 000, and the last average written is the reference.

The exact solutions of the linear equations in `run.py` (channel and Couette flow): E. Roohi, 28 November 2026, repository R13-R26-Cavity,
`r26-validation-20261128/figures/NUMBERS_1D.md`, model A; found again by a second method in `tests/r26/slab.py` of the branch `r26-validation`.
