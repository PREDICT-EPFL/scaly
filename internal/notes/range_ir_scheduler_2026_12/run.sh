#!/usr/bin/env bash
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
test "$(hostname)" = la015
driver="$PWD/internal/notes/range_ir_schedule_2026_12"
out=$(realpath -m "${1:?Pass an empty output directory}")
mode=${2:-all}
test "$mode" = all || test "$mode" = hessian
mkdir -p "$out"
export SCALY_STUDY_BRANCH="$PWD" SCALY_AVX512=0 SCALY_VECTOR_LIBM=glibc SCALY_CC=gcc-13 CXX=clang++
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
export PYTHONPATH="$driver:$PWD:$PWD/src"
unset SCALY_LANES

run() {
  while [[ -e ~/.scaly-measuring ]]; do
    sleep 10
  done
  date -Is
  cat /proc/loadavg
  taskset -c 3 uv run --no-sync "$@"
  cat /proc/loadavg
}

for route in main branch; do
  export SCALY_STUDY_RANGE_IR=0
  if [[ "$route" == branch ]]; then
    export SCALY_STUDY_RANGE_IR=1
  fi
  export SCALY_CACHE_DIR="$out/$route/jit"
  if [[ "$mode" == all ]]; then
    for compiler in gcc-13 clang-20; do
      for product in mapped explicit_product; do
        run "$driver/measure.py" "$product" "$out/$route/$compiler/$product" --compiler "$compiler" --lanes 4 --repetitions 5
      done
    done
  fi
  run benchmarks/run.py sweep --workloads unbumpercars --sizes 8 --backends scaly --repetitions 5 --headline --boost off \
    --out "$out/$route/sweep/unbumpercars/unbumpercars.csv"
done
