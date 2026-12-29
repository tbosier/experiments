#!/usr/bin/env bash
# Run from a checkout with a new output path. No uploads or external services.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
work="$1"
mkdir "$work"
cd "$work"
for part in cup playoffs ablate; do
  clang++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -pthread "$src/$part.cpp" -o "$part"
done
nice -n 12 ./cup "${2:-4}" | tee gates.log
nice -n 12 ./playoffs "${2:-4}" | tee playoffs.log
nice -n 12 ./ablate | tee ablate.log
python3 "$src/report.py" --root . --out .
