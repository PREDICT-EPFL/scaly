#!/usr/bin/env bash
set -euo pipefail

mode=$1
repeats=$2
samples=$3
shift 3
cells=("$@")
test "$(hostname)" = la015
read -r load1 _ </proc/loadavg
awk -v load="$load1" 'BEGIN { exit !(load <= 2) }' || { echo "la015 load is $load1" >&2; exit 1; }
taskset -c 3 uv run --no-sync python -c '
from benchmarks.harness.provenance import require_headline_settings
assert require_headline_settings(False)["affinity"] == [3]
'
lock=~/.scaly-measuring
( set -o noclobber; echo "issue-71 fatrop investigation $(date -Is)" > "$lock" )
trap 'rm "$lock"' EXIT
echo "Starting $mode at load $load1"

for cell in "${cells[@]}"; do
  (
    cd "$cell"
    taskset -c 3 ./time_kernel ./kernel.so "$(<entry)" inputs.bin 1 check.bin > /dev/null
    OPENBLAS_NUM_THREADS=1 uv run --no-sync python -c '
import numpy as np
got, want = [np.fromfile(p) for p in ("check.bin", "reference.bin")]
np.testing.assert_allclose(got, want, rtol=2e-8, atol=2e-8)
print("normalized max error", np.max(np.abs(got-want)) / max(1, np.max(np.abs(want))))
'
  )
done

for ((r=1; r<=repeats; r++)); do
  for ((i=0; i<${#cells[@]}; i++)); do
    index=$i
    if (( r % 2 == 0 )); then index=$((${#cells[@]} - 1 - i)); fi
    cell=${cells[index]}
    (
      cd "$cell"
      case "$mode" in
        timing)
          taskset -c 3 ./time_kernel ./kernel.so "$(<entry)" inputs.bin "$samples" timed.bin > "time-$r.txt"
          awk -v cell="$cell" -v r="$r" -v n="$samples" 'NR == int(n/2)+1 { print cell, r, $1/1000, "us" }' "time-$r.txt"
          ;;
        profile)
          taskset -c 3 perf record -e cycles:u -F 997 -o perf.data -- \
            ./time_kernel ./kernel.so "$(<entry)" inputs.bin "$samples" profiled.bin > perf-times.txt
          ;;
        *) exit 2 ;;
      esac
    )
  done
done
cat /proc/loadavg
taskset -c 3 uv run --no-sync python -c '
from benchmarks.harness.provenance import require_headline_settings
assert require_headline_settings(False)["affinity"] == [3]
'
