#!/usr/bin/env bash
# Run the three PIQP update tests on a fresh JIT cache, then list each generated C source.
# Usage: count_builds.sh LABEL  (from the repository root; writes LABEL.txt next to this script)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cache="$(mktemp -d)"
out="$here/$1.txt"
{
  echo "# $1 at $(git rev-parse --short HEAD), helper diff vs HEAD: $(git diff --stat HEAD -- tests/integration/test_piqp_sparse.py | tail -1)"
  SCALY_CACHE_DIR="$cache" SCALY_REQUIRE_SOLVERS=piqp uv run pytest -q --durations=3 \
    tests/integration/test_piqp_{dense,sparse,multistage}.py::test_update_follows_piqp 2>&1 | tail -8
  echo "## generated sources"
  find "$cache" -name '*.c' -printf '%f\n' | sort
  echo "## solve sources: $(find "$cache" -name '*_solve.c' | wc -l)"
  for a in "$cache"/*/*_update_h_u_solve.c; do
    [ -e "$a" ] || continue
    sym="$(basename "$a" .c)"; base="${sym%_h_u_solve}_solve"
    b="$(find "$cache" -name "$base.c")"
    if sed "s/${sym%_solve}/${base%_solve}/g" "$a" | cmp -s - "$b"; then same=identical; else same=different; fi
    echo "## $sym vs $base after renaming: $same"
  done
} | tee "$out"
