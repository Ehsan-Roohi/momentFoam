#!/bin/bash
# ./write_cases.sh <folder>: writes the cases of flows.txt there without running them. Needs numpy and, for the two flows that begin with a solution of R13, momentFoamR13 and blockMesh in PATH
here=$(cd "$(dirname "$0")" && pwd); to=${1:?folder for the cases}
grep -v '^#' "$here/flows.txt" | while IFS=: read -r flows models; do
    python3 "$here/../validation/run.py" $flows --models $models --write --keep "$to" --csv /dev/null || exit 1
done
