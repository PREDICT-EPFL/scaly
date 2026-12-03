#!/usr/bin/env bash
set -euo pipefail

mode=$1
main=$(realpath "$2")
out=$(realpath -m "$3")
here=$(cd "$(dirname "$0")" && pwd)
branch=$(git rev-parse --show-toplevel)
export SCALY_STUDY_BRANCH="$branch"
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CXX=clang++
export SCALY_AVX512=0
unset SCALY_LANES

case "$mode" in
  smoke) repeats=1; size=2 ;;
  full) repeats=5; size=8 ;;
  *) exit 2 ;;
esac
test "$(hostname)" = la015
read -r load1 _ </proc/loadavg
awk -v load="$load1" 'BEGIN { exit !(load <= 2) }'
test -z "$(git -C "$main" status --porcelain)"
test -z "$(git -C "$branch" status --porcelain)"
test "$(git -C "$main" rev-parse HEAD)" = "$(git -C "$main" rev-parse "${SCALY_STUDY_EXPECTED_MAIN:-origin/main}")"
test "$(git -C "$branch" rev-parse HEAD)" = "$(git -C "$branch" rev-parse "${SCALY_STUDY_EXPECTED_HEAD:?Set the approved branch revision}")"

lock=~/.scaly-measuring
( set -o noclobber; printf 'range-ir-560 %s pid:%s out:%s\n' "$mode" "$$" "$out" > "$lock" )
trap 'rm "$lock"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'printf "Failed at line %s: %s\n" "$LINENO" "$BASH_COMMAND" >&2' ERR

mkdir -p "$out"
exec > >(tee "$out/run.log") 2>&1
start=$SECONDS
date -Is
cat /proc/loadavg
taskset -pc "$$"
gcc --version | head -1
clang --version | head -1
clang++ --version | head -1

run_cell() (
  local revision=$1 kernel=$2
  shift 2
  if [[ "$revision" == branch ]]; then
    cd "$branch"
    export SCALY_STUDY_RANGE_IR=1
  else
    cd "$main"
    export SCALY_STUDY_RANGE_IR=0
  fi
  export PYTHONPATH="$here:$PWD:$PWD/src"
  export SCALY_CACHE_DIR="$out/$revision/jit"
  export SCALY_CC=gcc-13 SCALY_VECTOR_LIBM=glibc
  set -x
  if [[ "$kernel" == unbumpercars ]]; then
    local dest="$out/$revision/sweep/unbumpercars/unbumpercars.csv"
    taskset -c 3 uv run --no-sync benchmarks/run.py sweep --workloads unbumpercars --sizes "$size" \
      --backends scaly --repetitions "$repeats" --headline --boost off --out "$dest"
    taskset -c 3 uv run --no-sync python -c '
import csv, sys
with open(sys.argv[1]) as stream:
  rows = list(csv.DictReader(stream))
assert len(rows) == int(sys.argv[2]) and all(r["runtime_status"] == "ok" for r in rows), rows
' "$dest" "$repeats"
  else
    local name=$1
    shift
    taskset -c 3 uv run --project "$PWD" --no-sync "$here/measure.py" "$kernel" "$out/$revision/$name" --repetitions "$repeats" "$@"
  fi
)

for revision in main branch; do
  run_cell "$revision" fatrop fatrop
done
for compiler in gcc-13 clang-20; do
  for kernel in mapped explicit_product; do
    for revision in main branch; do
      run_cell "$revision" "$kernel" "matvec/$compiler/$kernel" --compiler "$compiler"
    done
  done
  for lanes in 4 8 auto; do
    for revision in main branch; do
      run_cell "$revision" gram "gram/$compiler/$lanes" --compiler "$compiler" --lanes "$lanes"
    done
  done
done
for revision in main branch; do
  run_cell "$revision" unbumpercars
done
cat /proc/loadavg
date -Is
printf 'Wall time: %ss\n' "$((SECONDS - start))"
