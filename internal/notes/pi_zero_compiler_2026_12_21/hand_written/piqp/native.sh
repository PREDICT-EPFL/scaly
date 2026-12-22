#!/bin/sh
# native.sh BASE-NATIVE-BUILD NAME...: compile natively, run a two-pair local batch against the baseline and check it
root=$(cd "$(dirname "$0")/../../../../.." && pwd); cd "$root"; B="uv run benchmarks/board/board.py"; base=$1; shift
for n in "$@"; do p=${n%%-*}; b=$p-native-${n#*-}
  [ -d benchmarks/results/pi_zero_2026-12-21/builds/$b ] || $B compile $b $n --native > /dev/null || exit 1
  $B plan $b $base $b --pairs 2 --seed 1 --warmup-ms 50 --calls 8 --timeout 60 >/dev/null 2>&1; $B run-local $b >/dev/null 2>&1; echo "== $n"; $B check $b --local 2>&1 | tail -4; done
