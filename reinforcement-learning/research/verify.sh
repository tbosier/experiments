#!/usr/bin/env bash
# Audit the new records without training, network access or third-party assets.
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d "${TMPDIR:-/tmp}/transfer-audit.XXXXXX")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 summarize.py --out "$work"
for study in transfer memory; do
    cmp "$study/REPORT.md" "$work/$study/REPORT.md"
done
python3 driving/gates/report.py --out "$work/gates"
for file in candidates.csv REPORT.md tournament.html; do
    cmp "driving/gates/$file" "$work/gates/$file"
done
python3 driving/report.py --output "$work/driving"
for file in paired.csv summary.csv REPORT.md; do
    cmp "driving/$file" "$work/driving/$file"
done
(
    cd stretch
    python3 report.py --out "$work/trials.csv"
    python3 chart.py --out "$work/reaching.svg"
    cmp trials.csv "$work/trials.csv"
    cmp reaching.svg "$work/reaching.svg"
)
(
    cd ../quadruped/unscheduled
    python3 summarize.py --out "$work/knees"
    for file in RESULTS.md summary.csv by_actor.csv by_onset.csv; do
        cmp "$file" "$work/knees/$file"
    done
)
(
    cd controller
    python3 report.py --out "$work/controller"
    python3 plot.py --dir "$work/controller"
    python3 rescue.py --audit
    python3 checks.py
    for file in costs.csv outcomes.csv paired.csv pilots.csv comparison.svg; do
        cmp "$file" "$work/controller/$file"
    done
)
echo "Verified saved reports against independent rebuilds in $work."
