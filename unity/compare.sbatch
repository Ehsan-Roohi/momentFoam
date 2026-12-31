#!/bin/bash -l
#SBATCH --job-name=mfk-compare
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/compare_%j.txt
# compares what has converged with the references and packs the numbers: results.csv, results.txt, missing.txt, results.tar.gz
cd "$SLURM_SUBMIT_DIR" && . ./env.sh || exit 1
bash compare.sh
