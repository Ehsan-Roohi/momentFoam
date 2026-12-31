#!/bin/bash
# ./submit.sh          on the login node, in the folder of the package: three Slurm jobs that wait for one another: build and test, all cases as an array, comparison
# ./submit.sh again    the same without the build, for cases that are missing: what has converged is not run again
# AT_ONCE=20 ./submit.sh    at most 20 cases at a time (default 40, that is 160 cores)
cd "$(dirname "$0")" || exit 1; mkdir -p logs
if [ -s logs/submitted.txt ] && [ "$1" != again ]; then echo "submitted before:"; cat logs/submitted.txt; echo "for the cases that are missing: ./submit.sh again"; exit 1; fi
if squeue -h -u "$USER" -n mfk-build,mfk,mfk-compare 2>/dev/null | grep -q .; then echo "jobs of this package are still in the queue:"; squeue -u "$USER" -n mfk-build,mfk,mfk-compare; exit 1; fi
if ! python3 -c 'import numpy' 2>/dev/null && [ ! -x venv/bin/python ] && [ ! -d pylib ]; then                  # for the comparison
    { python3 -m venv venv && venv/bin/pip -q install numpy; } || { rm -rf venv; python3 -m pip -q install --target pylib numpy; } || { rm -rf pylib; echo "numpy could not be installed: the cases can run, the comparison cannot"; }
fi
n=$(($(wc -l < cases.csv) - 1)); wait=""
if [ "$1" != again ] || [ ! -x bin/momentFoamKinetic ]; then b=$(sbatch --parsable build.sbatch) || exit 1; wait="--dependency=afterok:$b"; fi
r=$(sbatch --parsable $wait --kill-on-invalid-dep=yes --array="1-$n%${AT_ONCE:-40}" run.sbatch) || exit 1
c=$(sbatch --parsable --dependency="afterany:$r" compare.sbatch) || exit 1
echo "$(date): build ${b:--}, cases $r (1-$n), comparison $c" | tee -a logs/submitted.txt
