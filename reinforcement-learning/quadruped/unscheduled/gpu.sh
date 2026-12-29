#!/usr/bin/env bash
# Use an activated CUDA environment or set PYTHON and EXTRA_LIBS explicitly.
set -euo pipefail
cd "$(dirname "$0")"
runner=${PYTHON:-python3}
extras=${EXTRA_LIBS:-}
export PYTHONPATH="${extras:+$extras:}$PWD/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case "$1" in
  develop|measure) script="$1.py"; shift ;;
  *) echo 'Use develop or measure' >&2; exit 2 ;;
esac
exec flock /tmp/rl-5090-research.lock nice -n 16 taskset -c "${CORE:-5}" "$runner" -B "$script" "$@"
