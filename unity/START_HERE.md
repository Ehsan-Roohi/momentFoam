# momentFoamKinetic on Unity: all collision models on the remaining flows of momentFoam

This package runs 266 cases as Slurm jobs on Unity (UMass) and compares them with stored references. Everything is prepared: the cases are written, the scripts submit them, and the comparison runs by itself at the end. The person who gave you this package is Ehsan Roohi, the author of momentFoam.

momentFoamKinetic solves the cases of momentFoam with particles. It has eight collision models: `DSMC`, `BGK`, `ESBGK` (ellipsoidal), `SBGK` (Shakhov), and the Fokker-Planck models `linearFP`, `ESFP`, `cubicFP` and `quadraticEFP`. `DSMC` is the control: the same program with the collisions of the reference.

## Rules

1. Work in a new folder of its own on Unity. Do not touch `~/claude_runs_20261118/momentFoam`, any other folder or any other job.
2. Heavy work goes through Slurm only. On the login node do nothing but copy, unpack and `./submit.sh`. Run nothing on Ehsan's own computer.
3. No case runs twice. The scripts skip what has converged; keep it that way.
4. Do not change models, particles, steps or meshes to bring a result closer to its reference. If something has to be changed so that it runs at all, write down what and why.
5. Report only numbers that are in `results.csv` or `results.txt`. A case that failed or is missing is reported as such.

## Steps

On Ehsan's computer, with the alias he uses for Unity (`unity` below), then on the login node:

    scp momentFoamKinetic_unity.zip unity:
    ssh unity
    mkdir momentFoamKinetic_runs && cd momentFoamKinetic_runs && unzip -q ../momentFoamKinetic_unity.zip && cd momentFoamKinetic_unity
    ./submit.sh

`submit.sh` puts three jobs into the queue. Each waits for the one before it:

| job | what it does | size |
|---|---|---|
| `mfk-build` | builds the program into `bin/` of this folder with the modules `openmpi/4.1.6 openfoam/2512`, tests it against exact answers, runs one small case for a few steps | 4 cores, about 10 minutes |
| `mfk` | array of 266 cases, one for each line of `cases.csv`, at most 40 at a time | 4 cores and 8 GB each; about 235 core hours in all, the longest case about an hour and a half |
| `mfk-compare` | writes `results.csv`, `results.txt`, `missing.txt` and `results.tar.gz` | 1 core, minutes |

With 40 cases at a time the whole takes about two to three hours after the build, plus the time in the queue. `AT_ONCE=20 ./submit.sh` asks for fewer at a time.

Look at the state with

    squeue -u $USER -n mfk-build,mfk,mfk-compare
    cat logs/build_*.txt
    grep -l FAILED logs/run_*.txt

When all jobs have ended, give Ehsan the file `results.tar.gz` and the text of `results.txt`. The fields stay in `cases/<case>/1` on Unity, about 3 GB; do not delete them.

## If something fails

- **The job is refused** (partition, constraint, account): change only the `#SBATCH` lines. The account of the group is `pi_roohie_umass_edu`.
- **The build fails**: the whole log is `logs/build_<job>.txt`. The programs of version 0.2 were built with these modules; momentFoamKinetic was built with OpenFOAM v2412 and, with g++ 13.3 on Ubuntu 24.04, with v2512: all tests passed there and one case of every flow started. It was not built on Unity yet. If Unity asks for a change in the code, make the smallest one, and give Ehsan the difference.
- **A test fails** (`logs/tests.txt`): stop there and report it. The cases then do not start.
- **numpy is missing** in `mfk-compare`: `python3 -m venv venv && venv/bin/pip install numpy` in this folder on the login node, then `sbatch compare.sbatch`.
- **The array is refused** because the account may not have so many jobs in the queue: submit it in parts, `sbatch --array=1-100%40 run.sbatch`, then `101-200%40` and `201-266%40`, and at the end `sbatch compare.sbatch`.
- **Cases are missing** (`missing.txt`): look at `cases/<case>/log.momentFoamKinetic`, then `./submit.sh again`. It runs only these. A case has no intermediate results, so one that ran into its time limit starts anew; raise `--time` in `run.sbatch` for it.

## How to read the results

Look at the rows of `DSMC` first. They show how well flight, walls, mesh and time step hold in a flow. Drag, force, heat and mass flow should be within 1 to 2 % of the reference. Where they are not, compare the other models of that flow with the row of `DSMC` and not with the reference, and tell Ehsan first.

This is to be expected for the heat of `cylinder0.1_Ma0.8` to `cylinder0.1_Ma2` and of `sphere0.1_Ma2`: their stored DSMC has cells of 0.04 to 0.05 diameters, about a mean free path of the dense gas at the front. Short trials of the control with thin cells at the wall gave 1.4 % less drag and 3.8 % less heat at Mach 2 (standard errors 0.4 and 0.5 %), and at Mach 10, where the stored DSMC has finer cells, its drag and heat within 0.1 % (standard errors 0.5 and 0.6 %).

The difference of any other model is then the error of its collisions. `BGK` and `linearFP` have a wrong Prandtl number, so their heat is wrong by 5 to 30 %; that is expected. Numbers after "standard error of the particles" or in brackets are the scatter: a difference that is not larger means nothing.

| flow | what it is | reference |
|---|---|---|
| `shock2`, `shock6` | normal shock at Mach 2 and 6 | DSMC |
| `couetteDSMC*` | Couette flow, Kn 0.1 to 1, heat along the plates | DSMC of Gu and Emerson (2009) |
| `cavity*` | square cavity, lid at Mach 0.31, Kn 0.05 to 5; lid at Mach 1, Kn 0.4 and 1 | DSMC |
| `cylinder0.4`, `cylinder0.5`, `cylinder1` | cylinder at Mach 2, Kn 0.4 to 1 | DSMC |
| `cylinder0.1_Ma*`, `sphere0.1_Ma2` | cylinder at Mach 0.8 to 10 and sphere at Mach 2, Kn 0.1 | DSMC, with the loads along the surface |
| `step` | backward step between two pressures, Kn 0.05 | DSMC |
| `cube` | lid-driven cube, Kn 0.1 | DSMC |
| `grain`, `grain_Ma2` | grain from an STL surface in a tube, and in a stream at Mach 2, Kn 0.1 | DSMC |
| `ramp` | channel with a ramp that chokes a stream at Mach 3.2, cells 8 to 60 mean free paths wide: for `ESFP-2*`, the step of second order. `DSMC` and `ESFP` are there to show what such cells do to them, and are not a control | DSMC with fine cells, boltzmannFoam |
| `juncavity1600` | cavity at Reynolds number 1000 of the short course of E. Jun (slide 105) with four times as many particles as before | DSMC of the slide, Navier-Stokes |
| `gradient*`, `beam*` | cavity with temperature gradients, hot beam in a chamber | the same model (BGK, Shakhov) solved by discrete velocities |
| `duct`, `cylinder0.25_Ma5` | the two models that were missing there | DSMC |

The flows that were run before are in `momentFoam/validation/kinetic.csv` and are not repeated. Left out, because particles cannot do them well: `subsonic*`, `slow`, `grain_slow`, `square*` (slow streams whose outer boundary is 20 to 400 lengths away, with cells much wider than the mean free path there), and `lid*`, `yang*`, `pressure`, `radiometer*` (velocities or differences too small for means over particles).

The code is the branch `kinetic-models` of https://github.com/Ehsan-Roohi/momentFoam, folder `momentFoam/` here. Please push nothing to `main`.
