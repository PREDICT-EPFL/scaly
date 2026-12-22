#!/bin/sh
# build NAME for the A53 and compare its outputs under Unicorn with quad-base on the three samples; print model cycles
set -e
here=$(cd "$(dirname "$0")" && pwd); study=$here/../..; root=$study/../../..
name=$1; rm -r "$study/builds/$name" 2>/dev/null || true; rm -r "$here/sim/cache/$name" 2>/dev/null || true
(cd "$root" && uv run benchmarks/board/board.py compile "$name" "$name" >/dev/null) || { cat "$study"/builds/$name/*/*/*/*/compile.log | grep -E "error|warning" -A5 | head -40; exit 1; }
cd "$here/sim"; ref=${2:-quad-base}
for s in ${SAMPLES:-0 1 2}; do "$here/s" sim.py "$name" $s ; cmp cache/$ref/$ref-$s.out cache/$name/$name-$s.out && echo "  sample $s identical"; done
