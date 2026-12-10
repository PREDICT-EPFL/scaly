#!/usr/bin/env bash
# Pre-cutover gate for #562: the default lowering against Range IR (routed by the --range-ir shadow switch)
# on one clean main checkout, under the measurement lock, four lanes without AVX-512.
#   1. The 27 #481 kernel cells, scaly only, REPEATS fresh processes each.
#   2. The Fatrop paper-chain M = 6 Hessian (gate: under 912 us).
#   3. PIQP sparse YAO and CVXQP1_M: generation, compile and solve times.
# Usage: run.sh MAIN_WORKTREE OUT_DIR [REPEATS]
set -euo pipefail

main=$(realpath "$1")
out=$(realpath -m "$2")
repeats=${3:-3}
here=$(cd "$(dirname "$0")" && pwd)
branch=$(git -C "$here" rev-parse --show-toplevel)
route_driver="$branch/internal/notes/range_ir_schedule_2026_12"
test "$(hostname)" = la015
test -z "$(git -C "$main" status --porcelain)"

until (set -o noclobber; echo "range-ir-cutover-562 pid:$$ out:$out" > ~/.scaly-measuring) 2>/dev/null; do sleep 60; done
trap 'rm ~/.scaly-measuring' EXIT
until awk -v load="$(cut -d' ' -f1 /proc/loadavg)" 'BEGIN { exit !(load <= 2) }'; do sleep 30; done
mkdir -p "$out"
exec > >(tee -a "$out/run.log") 2>&1
git -C "$main" rev-parse HEAD > "$out/main.revision"
git -C "$branch" rev-parse HEAD > "$out/driver.revision"
export SCALY_AVX512=0 SCALY_VECTOR_LIBM=glibc CXX=clang++ OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
export SCALY_STUDY_BRANCH="$branch"
unset SCALY_LANES
start=$SECONDS
date -Is
cat /proc/loadavg
gcc --version | head -1
clang --version | head -1

in_route() (
  local route=$1
  shift
  cd "$main"
  export SCALY_STUDY_RANGE_IR=$([[ $route == range ]] && echo 1 || echo 0)
  export PYTHONPATH="$route_driver:$main:$main/src"
  export SCALY_CACHE_DIR="$out/$route/jit"
  date -Is
  cat /proc/loadavg
  set -x
  "$@"
)

cells=(chain:3,5,9 chain_jac:3,5,9 race_cars:5,50,400 race_cars_jac:5,50,400 npmpc:6,12,200 npmpc_jac:6,12,200
  npmpc_decoder:16,64,256 npmpc_decoder_jac:16,64,256 unbumpercars:2,8,32)
if [[ -z ${SKIP_SWEEP:-} ]]; then
  for i in "${!cells[@]}"; do
    cell=${cells[i]} workload=${cells[i]%:*} sizes=${cells[i]#*:}
    routes=(default range)
    ((i % 2)) && routes=(range default)
    for route in "${routes[@]}"; do
      in_route "$route" taskset -c 3 uv run --no-sync benchmarks/run.py sweep --workloads "$workload" --sizes "$sizes" \
        --backends scaly --repetitions "$repeats" --compile-timeout 900 --headline --boost off --out "$out/$route/sweep/$workload.csv"
    done
  done
fi
for route in default range; do
  in_route "$route" taskset -c 3 uv run --project "$main" --no-sync "$route_driver/measure.py" fatrop "$out/$route/fatrop" --repetitions 5
done
for route in default range; do
  in_route "$route" uv run --no-sync examples/case_studies/maros_meszaros/benchmark.py --core 3 \
    --work "$out/$route/piqp" --out "$out/$route/piqp/results.md" YAO CVXQP1_M
done
cat /proc/loadavg
date -Is
printf 'Wall time: %ss\n' "$((SECONDS - start))"
