#!/usr/bin/env bash
set -euo pipefail

root=$(git rev-parse --show-toplevel)
out="$root/benchmarks/results/issue71_fatrop_hessian_2026_12"
ref=$1
label=$2
shift 2
sha=$(git rev-parse "$ref")
archive="$out/src/${sha:0:8}"
if [[ ! -d "$archive" ]]; then
  mkdir -p "$archive"
  git archive "$sha" src/scaly | tar -x -C "$archive"
fi

cd "$root"
PYTHONPATH="$archive/src" PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --no-sync internal/notes/issue71_fatrop_hessian_2026_12/measure.py "$out/$label" "$@"
