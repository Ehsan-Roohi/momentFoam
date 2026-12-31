#!/bin/bash
# compares the converged cases with DSMC and the other references: results.csv (all numbers), results.txt (a line for every run), missing.txt, and results.tar.gz with these and the ends of the logs
[ -n "$PY" ] || . ./env.sh
$PY -c 'import numpy' || { echo "numpy is missing: see START_HERE.md"; exit 1; }
rm -f results.csv results.txt missing.txt; t=$(mktemp -d)
while IFS=: read -r flows models; do
    case $flows in \#*|"") continue;; esac
    PYTHONDONTWRITEBYTECODE=1 $PY momentFoam/validation/run.py $flows --models $models --finished --keep cases --csv "$t/part.csv" 2>&1 | grep -v "^cases in\|numbers in" >> results.txt
    if [ -s results.csv ]; then tail -n +2 "$t/part.csv" >> results.csv; else cp "$t/part.csv" results.csv; fi
done < flows.txt
tail -n +2 cases.csv | cut -d, -f1 | while read -r c; do grep -qs "momentFoamKinetic converged" "cases/$c/log.momentFoamKinetic" || echo "$c"; done > missing.txt
mkdir -p "$t/results/ends"; for d in cases/*/; do c=$(basename "$d"); [ -f "$d/log.momentFoamKinetic" ] || continue; { head -n 60 "$d/log.momentFoamKinetic" | grep "^momentFoamKinetic: model"; tail -n 25 "$d/log.momentFoamKinetic"; } > "$t/results/ends/$c.txt" 2>/dev/null; done
cp results.csv results.txt missing.txt "$t/results/"; tar czf results.tar.gz -C "$t" results; rm -rf "$t"
echo "$(($(wc -l < cases.csv) - 1 - $(wc -l < missing.txt))) of $(($(wc -l < cases.csv) - 1)) cases have converged; the numbers are in results.csv, results.txt and results.tar.gz, the names of the others in missing.txt"
