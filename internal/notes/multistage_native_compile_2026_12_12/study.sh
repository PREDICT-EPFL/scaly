#!/usr/bin/env bash
set -euo pipefail
study="$(cd "$(dirname "$0")" && pwd)"
baseline="${BASELINE:?a checkout of the cutover, 95cbe399}"
out="$study/study"
main="$(git -C "$study" rev-parse --show-toplevel)"
mkdir "$out"
export SCALY_CC=gcc SCALY_VECTOR_LIBM=glibc OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset SCALY_CC_OPT SCALY_AVX512
check_machine() {
  test "$(hostname)" = la015
  test "$(sort -u /sys/devices/system/cpu/cpufreq/policy*/scaling_governor)" = performance
  test "$(cat /sys/devices/system/cpu/cpufreq/boost)" = 0
}
check_machine
{
  date -Iseconds
  hostname
  uname -sr
  gcc --version
  ldd --version | head -1
  lscpu
  taskset -pc "$$"
  uv run --no-sync python -c 'import importlib.metadata as m; import sys; print(sys.version); print({p: m.version(p) for p in ("numpy", "scipy", "scaly-piqp")})'
  for worktree in "$baseline" "$main"; do
    git -C "$worktree" status --porcelain --untracked-files=no
    git -C "$worktree" rev-parse HEAD
    test -z "$(git -C "$worktree" status --porcelain --untracked-files=no)"
  done
} > "$out/provenance.txt"
for shape in mpc_arrow banded_no_equalities; do
  for trial in 1 2 3; do
    revisions=(baseline patch)
    if (( trial % 2 == 0 )); then revisions=(patch baseline); fi
    for revision in "${revisions[@]}"; do
      source="$main"
      if [[ "$revision" == baseline ]]; then source="$baseline"; fi
      mkdir -p "$out/$shape/$revision"
      check_machine
      echo "$shape $trial $revision"
      PYTHONPATH="$source/src:$source" timeout 180s uv run --no-sync "$study/measure.py" "$shape" "$out/$shape/$revision/run-$trial"
      check_machine
    done
  done
done
