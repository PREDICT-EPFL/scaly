#!/usr/bin/env bash
# Kernel timings for #588 under the measurement lock: the Range IR Hessians whose C the staging change
# moved (Unbumpercars C=8 and C=2, chain M=3, race cars N=5, NP-MPC N=6), main and this branch,
# alternating per cell. Both sides lower through Range IR.
# Usage: run.sh MAIN_WORKTREE OUT_DIR [REPETITIONS]
set -euo pipefail

main=$(realpath "$1")
out=$(realpath -m "$2")
repeats=${3:-5}
branch=$(git rev-parse --show-toplevel)
driver="$branch/internal/notes/range_ir_schedule_2026_12"
test "$(hostname)" = la015
test -z "$(git -C "$main" status --porcelain)"
test -z "$(git -C "$branch" status --porcelain)"
read -r load1 _ </proc/loadavg
awk -v load="$load1" 'BEGIN { exit !(load <= 2) }'

(set -o noclobber; echo "range-ir-dedup pid:$$ out:$out" > ~/.scaly-measuring)
trap 'rm ~/.scaly-measuring' EXIT
mkdir -p "$out"
exec > >(tee "$out/run.log") 2>&1
git -C "$main" rev-parse HEAD > "$out/main.revision"
git -C "$branch" rev-parse HEAD > "$out/branch.revision"
export SCALY_AVX512=0 SCALY_VECTOR_LIBM=glibc CXX=clang++ OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
export SCALY_STUDY_RANGE_IR=1
unset SCALY_LANES

for cell in unbumpercars:8 unbumpercars:2 chain:3 race_cars:5 npmpc:6; do
  workload=${cell%:*} size=${cell#*:}
  for route in main branch; do
    tree=$([[ $route == main ]] && echo "$main" || echo "$branch")
    date -Is
    cat /proc/loadavg
    (cd "$tree" && SCALY_STUDY_BRANCH="$tree" PYTHONPATH="$driver:$tree:$tree/src" SCALY_CACHE_DIR="$out/$route/jit" \
      taskset -c 3 uv run --no-sync benchmarks/run.py sweep --workloads "$workload" --sizes "$size" --backends scaly \
      --repetitions "$repeats" --headline --boost off --out "$out/$route/$workload-$size.csv")
  done
done
