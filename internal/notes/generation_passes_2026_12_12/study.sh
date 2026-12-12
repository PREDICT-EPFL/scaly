#!/usr/bin/env bash
# Run from the repository root. `study.sh counts` records traversal counts and C hashes without
# the measurement lock; `study.sh` alone runs the controlled timing study. CASES="cvx first" limits
# or resumes it.
set -euo pipefail
root=$PWD
notes="$root/internal/notes/generation_passes_2026_12_12"
mode=${1:-timing}
out="$root/benchmarks/results/issue-598/$mode"
python="$root/.venv/bin/python"
before=$(git merge-base HEAD origin/main)
after=$(git rev-parse HEAD)
core=3
export SCALY_CC=gcc SCALY_VECTOR_LIBM=glibc OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 CXX=clang++-20
unset SCALY_CC_OPT SCALY_AVX512
policy() {
  test "$(sort -u /sys/devices/system/cpu/cpufreq/policy*/scaling_governor)" = performance
  test "$(cat /sys/devices/system/cpu/cpufreq/boost)" = 0
}
if [ "$mode" = timing ]; then
  measure="$HOME/.scaly-measuring"
  if ! (set -o noclobber; printf 'issue-598 pid:%s out:%s\n' "$$" "$out" > "$measure"); then
    cat "$measure"
    exit 1
  fi
  trap 'unlink "$measure"' EXIT
  policy
  run=(taskset -c "$core")
else
  run=(nice -n 19)
fi
mkdir -p "$out"
printf '%s\n' "$(date -Iseconds)" "$before" "$after" "$(taskset -pc $$)"
gcc --version | head -1
clang --version | head -1
"$python" -V
for variant in before after; do
  [ -d "$out/$variant" ] && continue  # a resumed study keeps its trees
  mkdir "$out/$variant"
  git archive "${!variant}" src tests benchmarks examples | tar -x -C "$out/$variant"
done
run_one() {
  local tree="$out/$1"
  local result="$out/raw/$1/$3/$2"
  mkdir -p "$(dirname "$result")"
  (
    cd "$tree"
    export PYTHONPATH="$tree/src:$tree:$tree/examples"
    export SCALY_CACHE_DIR="$result-cache"
    printf '%s %s %s %s\n' "$(date -Iseconds)" "$1" "$2" "$3"
    "${run[@]}" "$python" "$notes/measure.py" "$2" "$result" "${@:4}"
  )
}
for case in ${CASES:-chain multi15 multi40 cvx first}; do
  if [ "$mode" = counts ]; then
    run_one before "$case" counts --counts
    run_one after "$case" counts --counts
    continue
  fi
  for rep in 1 2 3; do
    if ((rep % 2)); then
      run_one before "$case" "$rep"
      run_one after "$case" "$rep"
    else
      run_one after "$case" "$rep"
      run_one before "$case" "$rep"
    fi
  done
done
[ "$mode" = counts ] || policy
date -Iseconds
