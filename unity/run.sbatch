#!/bin/bash -l
#SBATCH --job-name=mfk
#SBATCH --partition=cpu
#SBATCH --constraint=x86_64_v3
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=logs/run_%A_%a.txt
# one line of cases.csv, that of the array index. What has converged is not run again
cd "$SLURM_SUBMIT_DIR" && . ./env.sh || exit 1
name=$(awk -F, -v n="$SLURM_ARRAY_TASK_ID" 'NR == n + 1 {print $1}' cases.csv); log=cases/$name/log.momentFoamKinetic
[ -n "$name" ] && [ -d "cases/$name" ] || { echo "no case number $SLURM_ARRAY_TASK_ID"; exit 1; }
if grep -qs "momentFoamKinetic converged" "$log"; then echo "$name: done before"; exit 0; fi
echo "$name on $(hostname), $(date)"
bash "cases/$name/Allrun" "$SLURM_CPUS_PER_TASK"
if grep -qs "momentFoamKinetic converged" "$log"; then echo "$name: done, $(date)"; else echo "$name: FAILED, $(date)"; tail -n 30 "cases/$name"/log.*; exit 1; fi
