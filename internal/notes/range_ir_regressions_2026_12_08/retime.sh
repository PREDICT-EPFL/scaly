#!/usr/bin/env bash
set -euo pipefail

root=$(git rev-parse --show-toplevel)
cd "$root"
study="$root/benchmarks/results/range-ir-611"
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
lock=~/.scaly-measuring
test "$(hostname)" = la015
test "$(git rev-parse HEAD)" = 00471d12e06957c612f4a42775d77fea286ca188
export PYTHONPATH="$root:$root/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
uv run --no-sync python -c 'from benchmarks.harness.provenance import require_headline_settings; require_headline_settings(False)'
mkdir -p "$study/reference"
exec > >(tee -a "$study/reference/run.log") 2>&1

retime() (
  local source=$1 dest=$2 first=$3
  until (set -o noclobber; printf 'range-ir-611 reference out:%s\n' "$dest" > "$lock") 2>/dev/null
  do
    sleep 5
  done
  trap 'rm "$lock"' EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  local deadline=$((SECONDS + 180))
  until awk 'NR == 1 { exit !($1 <= 2) }' /proc/loadavg; do
    if (( SECONDS >= deadline )); then
      printf 'Machine is still busy after three minutes. Resume to retry %s.\n' "$dest" >&2
      return 1
    fi
    sleep 5
  done
  date -Is
  cat /proc/loadavg
  for route in 0 1; do
    mkdir -p "$dest/$route"
    if [[ ! -L "$dest/$route/repeat_1" ]]; then
      ln -sr "$source/$route/repeat_1" "$dest/$route/repeat_1"
    fi
  done
  taskset -c 3 uv run --no-sync "$here/repeat.py" reference "$dest" "$first" "$((1 - first))"
)

cells=("$@")
if [[ ${#cells[@]} == 0 ]]; then
  cells=(race_cars:5 race_cars:50 race_cars:400 chain_jac:3 npmpc:200 unbumpercars:2 unbumpercars:32 chain:3 chain:5 chain:9)
fi
for i in "${!cells[@]}"; do
  cell=${cells[i]}
  key="${cell%:*}/${cell#*:}"
  test ! -e "$study/reference/$key/timing.json" || continue
  test -d "$study/diagnostic/$key/0/repeat_1"
  test -d "$study/diagnostic/$key/1/repeat_1"
  retime "$study/diagnostic/$key" "$study/reference/$key" "$((1 - i % 2))"
done
