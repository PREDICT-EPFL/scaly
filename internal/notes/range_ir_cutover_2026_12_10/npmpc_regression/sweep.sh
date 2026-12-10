#!/usr/bin/env bash
# Usage: bash sweep.sh REVISION OUT_DIR WORKLOAD SIZES [REPETITIONS]
# Use `working` for REVISION to measure the current worktree including its edits.
set -euo pipefail

root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
revision=$1
out=$(realpath -m "$2")
workload=$3
sizes=$4
repetitions=${5:-3}
test "$(hostname)" = la015
test ! -e "$out"

checkout=$root
if [[ $revision != working ]]; then
  commit=$(git -C "$root" rev-parse "$revision^{commit}")
  checkout="$root/benchmarks/results/npmpc-$commit"
  if [[ ! -d "$checkout" ]]; then
    mkdir -p "$root/benchmarks/results"
    git -C "$root" worktree add --detach "$checkout" "$commit"
  fi
  test "$(git -C "$checkout" rev-parse HEAD)" = "$commit"
  test -z "$(git -C "$checkout" status --porcelain)"
fi

until (set -o noclobber; echo "npmpc-bisect pid:$$" > ~/.scaly-measuring) 2>/dev/null; do sleep 60; done
trap 'rm ~/.scaly-measuring' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
until awk '{ exit !($1 <= 2) }' /proc/loadavg; do sleep 30; done

cd "$checkout"
mkdir -p "$out"
export PYTHONPATH="$checkout/src" SCALY_CACHE_DIR="$out/jit"
export SCALY_AVX512=0 SCALY_VECTOR_LIBM=glibc CXX=clang++ OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
unset SCALY_LANES SCALY_VECTOR_WIDTH SCALY_STUDY_RANGE_IR VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
date -Is
cat /proc/loadavg
uv run --project "$root" --no-sync python -c 'import pathlib, scaly, sys; actual = pathlib.Path(scaly.__file__).resolve(); print(actual); assert actual == pathlib.Path(sys.argv[1]) / "src/scaly/__init__.py"' "$checkout"
taskset -c 3 uv run --project "$root" --no-sync "$checkout/benchmarks/run.py" sweep \
  --workloads "$workload" --sizes "$sizes" --backends scaly --repetitions "$repetitions" \
  --compile-timeout 900 --headline --boost off --out "$out/sweep.csv"
