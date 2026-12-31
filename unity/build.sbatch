#!/bin/bash -l
#SBATCH --job-name=mfk-build
#SBATCH --partition=cpu
#SBATCH --constraint=x86_64_v3
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/build_%j.txt
# builds momentFoamKinetic into bin/ of this package, tests its particles against exact answers and runs one small case
cd "$SLURM_SUBMIT_DIR" && . ./env.sh || exit 1
bash momentFoam/applications/Allwmake momentFoamKinetic || exit 1
[ -x bin/momentFoamKinetic ] || { echo "bin/momentFoamKinetic is not there"; exit 1; }
bash momentFoam/tests/kinetic/Alltest > logs/tests.txt 2>&1 && echo "tests passed" || { echo "a test failed, see logs/tests.txt"; exit 1; }
rm -rf trial && cp -r cases/cavity1_Ma1_ESFP trial && sed -i -E 's/startSteps [0-9]+; steps [0-9]+/startSteps 200; steps 200/' trial/constant/momentProperties && bash trial/Allrun 4
grep -q "momentFoamKinetic converged" trial/log.momentFoamKinetic && echo "trial case ran" || { echo "the trial case failed"; tail -n 30 trial/log.*; exit 1; }
