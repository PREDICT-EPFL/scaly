#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")"

test "$(hostname)" = la015 || { echo "Run on la015." >&2; exit 1; }
test -s "$HOME/.scaly-measuring" || { echo "Wave 2 must hold ~/.scaly-measuring." >&2; exit 1; }
test -x build/bench_chain_north_star || { echo "Run ./build.sh first." >&2; exit 1; }
for governor in /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; do
  test "$(cat "$governor")" = performance || { echo "Expected the performance governor in $governor." >&2; exit 1; }
done
test "$(cat /sys/devices/system/cpu/cpufreq/boost)" = 0 || { echo "Disable CPU boost before the run." >&2; exit 1; }

sample="${SWEEP_DIR:-../../../../benchmarks/results/monday-2026-12-06/perf-study/sweep}/default/chain/repeat_1/chain/scaly_M9"
taskset -c 3 build/bench_chain_north_star "$sample" | tee timing.csv
