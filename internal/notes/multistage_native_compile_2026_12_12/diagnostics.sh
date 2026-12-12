#!/usr/bin/env bash
# Profiled single builds: GCC -ftime-report of the first solve, at a given revision, optionally rewritten.
# usage: diagnostics.sh <checkout> <out> [--rewrite noinline|outline_all|outline_all_inline]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
checkout="$(cd "$1" && pwd)"
export SCALY_CC=gcc SCALY_VECTOR_LIBM=glibc OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$checkout"
PYTHONPATH="$checkout/src:$checkout" taskset -c 3 uv run --no-sync "$here/measure.py" mpc_arrow "$2" --profile "${@:3}"
