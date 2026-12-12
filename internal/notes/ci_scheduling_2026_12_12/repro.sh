#!/usr/bin/env bash
# Usage: ./repro.sh CC [all|sparse_cholesky|sparse_ldl|solve_pos|solve_sym] [extra flags...]
# Compiles banded_natural.c with Scaly's JIT flags. A routine name drops the kernel's calls to the
# other three, so GCC discards their unused static inline definitions.
set -euo pipefail
cd "$(dirname "$0")"
cc=$1 keep=${2:-all}
shift $(($# < 2 ? $# : 2))
source=banded_natural.c
if [ "$keep" != all ]; then
  others=$(printf '%s\n' sparse_cholesky sparse_ldl solve_pos solve_sym | grep -vx "$keep" | paste -sd '|')
  source=$(mktemp --suffix=.c)
  grep -vE "^  ($others)_[a-z0-9_]+\(" banded_natural.c > "$source"
fi
/usr/bin/time -f "$cc $keep $*: %e s, %M KB" "$cc" -O2 -march=native -mno-avx512f -fno-math-errno -fPIC "$@" -c "$source" -o /dev/null
