#!/usr/bin/env bash
# The #596 gate under the measurement lock: race_cars_jac through the default lowering and Range IR on this
# branch, and through Range IR on main, with the other benchmark kernels whose Range IR C the change
# also touches.
# Usage: run.sh MAIN_WORKTREE OUT_DIR [REPETITIONS [WORKLOAD:SIZES ...]]
# HEADLINE=0 skips the governor and boost checks, for a provisional run when the CPU policy cannot be set.
set -euo pipefail

main=$(realpath "$1")
out=$(realpath -m "$2")
repeats=${3:-5}
cells=("${@:4}")
[[ ${#cells[@]} -gt 0 ]] || cells=(race_cars_jac:5,50,400 race_cars:5 unbumpercars:2,8 npmpc_jac:6,200 npmpc_decoder_jac:64)
branch=$(git rev-parse --show-toplevel)
driver="$branch/internal/notes/range_ir_schedule_2026_12"
test "$(hostname)" = la015
test -z "$(git -C "$main" status --porcelain)"
test -z "$(git -C "$branch" status --porcelain)"

# Wait for the lock and a quiet machine, since other threads measure on la015 too.
until (set -o noclobber; echo "range-shared-values-596 pid:$$ out:$out" > ~/.scaly-measuring) 2>/dev/null; do sleep 60; done
trap 'rm ~/.scaly-measuring' EXIT
until awk -v load="$(cut -d' ' -f1 /proc/loadavg)" 'BEGIN { exit !(load <= 2) }'; do sleep 30; done
mkdir -p "$out"
exec > >(tee "$out/run.log") 2>&1
git -C "$main" rev-parse HEAD > "$out/main.revision"
git -C "$branch" rev-parse HEAD > "$out/branch.revision"
export SCALY_AVX512=0 SCALY_VECTOR_LIBM=glibc CXX=clang++ OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
unset SCALY_LANES

for cell in "${cells[@]}"; do
  workload=${cell%:*} sizes=${cell#*:}
  for route in default range main-range; do
    tree=$([[ $route == main-range ]] && echo "$main" || echo "$branch")
    date -Is
    cat /proc/loadavg
    (cd "$tree" && SCALY_STUDY_RANGE_IR=$([[ $route == default ]] && echo 0 || echo 1) \
      PYTHONPATH="$driver:$tree:$tree/src" SCALY_CACHE_DIR="$out/$route/jit" \
      taskset -c 3 uv run --no-sync benchmarks/run.py sweep --workloads "$workload" --sizes "$sizes" --backends scaly \
      --repetitions "$repeats" $([[ ${HEADLINE:-1} == 1 ]] && echo --headline --boost off) --out "$out/$route/$workload.csv")
  done
done
date -Is
