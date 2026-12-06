#!/usr/bin/env bash
# Final measurements for issue #571 under the measurement lock: the four-lane matrix-vector products and
# the eight-car Unbumpercars Hessian (both lowerings), then the multistage PIQP lowering time and C size.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
test "$(hostname)" = la015
out=$(realpath -m "${1:?Pass an empty output directory}")
(set -o noclobber; echo "range-ir-final pid:$$ out:$out" > ~/.scaly-measuring)
trap 'rm ~/.scaly-measuring' EXIT
mkdir -p "$out"
git rev-parse HEAD > "$out/revision"

driver="$PWD/internal/notes/range_ir_schedule_2026_12"
export SCALY_AVX512=0 SCALY_VECTOR_LIBM=glibc SCALY_CC=gcc-13 CXX=clang++
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
unset SCALY_LANES

run() {
  date -Is
  cat /proc/loadavg
  taskset -c 3 uv run --no-sync "$@"
  cat /proc/loadavg
}

for route in main branch; do
  export SCALY_STUDY_BRANCH="$PWD" PYTHONPATH="$driver:$PWD:$PWD/src" SCALY_CACHE_DIR="$out/$route/jit"
  export SCALY_STUDY_RANGE_IR=$([[ $route == branch ]] && echo 1 || echo 0)
  for product in mapped explicit_product; do
    run "$driver/measure.py" "$product" "$out/$route/gcc-13/$product" --compiler gcc-13 --lanes 4 --repetitions 5
  done
  run benchmarks/run.py sweep --workloads unbumpercars --sizes 8 --backends scaly --repetitions 5 --headline --boost off \
    --out "$out/$route/sweep/unbumpercars/unbumpercars.csv"
done
unset SCALY_STUDY_BRANCH PYTHONPATH SCALY_STUDY_RANGE_IR SCALY_CACHE_DIR
# The PIQP script takes the lock itself.
trap - EXIT
rm ~/.scaly-measuring
run internal/notes/range_ir_piqp_2026_12/lowering_time.py > "$out/piqp_lowering_time.json"
