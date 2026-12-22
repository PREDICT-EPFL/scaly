#!/bin/bash
# piqp_scaly's multistage solver from two source trees, M = 2 and 4, T = 10, 20, 76 and 116:
#   scaly.sh gen BEFORE_TREE   generate RESULTS/scaly/{after,before}/M<M>_T<T>, after from this checkout
#   scaly.sh run               run.py on the board (both trees of one size together), then profile.py and categories.py
set -e
source "$(dirname "$0")/env.sh"
S=$RESULTS/scaly
cd "$ROOT"
for M in 2 4; do for T in 10 20 76 116; do
  v=M${M}_T${T}
  if [ "$1" = gen ]; then
    for tree in after before; do
      out=$S/$tree/$v; [ -f "$out/gen.json" ] && continue; mkdir -p "$out"
      uv run "$METRIC/generate.py" "$out" --tree "$([ $tree = after ] && echo "$ROOT" || echo "$2")" --T $T --masses $M
    done
  else
    uv run "$METRIC/run.py" "$S" after/$v before/$v --rounds 1 --reps 100 | grep -v "^  "
    for tree in after before; do
      uv run "$METRIC/profile.py" "$S" $tree/$v --reps $(( T <= 10 ? 300 : T <= 20 ? 150 : 40 )) | head -1
      uv run "$METRIC/categories.py" "$S/$tree/$v" > "$S/$tree/$v/categories.txt"
    done
  fi
done; done
