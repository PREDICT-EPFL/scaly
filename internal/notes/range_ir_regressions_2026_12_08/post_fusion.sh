#!/usr/bin/env bash
set -euo pipefail

notes=$(cd -- "$(dirname -- "$0")" && pwd)
output=${1:?usage: post_fusion.sh OUTPUT_DIR}
mkdir -p "$output"
output=$(cd -- "$output" && pwd)
test "$(hostname)" = la015
test "$(git rev-parse --short=8 HEAD)" = 577b3a1b
test -z "$(git status --porcelain)"

export SCALY_AVX512=0 SCALY_VECTOR_LIBM=glibc SCALY_CC=clang-20 CXX=clang++-20
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
unset SCALY_LANES
export PYTHONPATH="$PWD/internal/notes/range_ir_schedule_2026_12:$PWD:$PWD/src"

bash "$notes/locked.sh" uv run --no-sync benchmarks/run.py smoke
for size in 3 9; do
  pair="$output/chain/$size"
  for route in 0 1; do
    dest="$pair/$route"
    SCALY_STUDY_RANGE_IR="$route" SCALY_CACHE_DIR="$dest/jit" \
      bash "$notes/locked.sh" taskset -c 3 uv run --no-sync benchmarks/run.py sweep \
        --workloads chain --sizes "$size" --backends scaly --repetitions 1 \
        --order-seed 0 --benchmark-min-time 0.5s --headline --boost off --out "$dest/sweep.csv"
  done
  bash "$notes/locked.sh" taskset -c 3 uv run --no-sync "$notes/repeat.py" reference "$pair" 0 1
  for route in 0 1; do
    bash "$notes/locked.sh" taskset -c 3 uv run --no-sync "$notes/profile.py" \
      "$pair/$route/repeat_1/chain/scaly_M$size" "$pair/$route/profile" --duration 8s
  done
done
