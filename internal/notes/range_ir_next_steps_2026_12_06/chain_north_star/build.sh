#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")"

cc=clang-20
flags=(-O3 -march=native -mno-avx512f -fno-math-errno -fveclib=libmvec)
sweep="${SWEEP_DIR:-../../../../benchmarks/results/monday-2026-12-06/perf-study/sweep}"
cell=chain/repeat_1/chain/scaly_M9
stem=chain_M9_N40_hess_lower
mkdir -p build

# Reuse the exact sweep object code and rename the public entry points for linking.
for route in default range; do
  objcopy --redefine-sym "${stem}_abi=chain_m9_${route}_abi" \
          --redefine-sym "${stem}=chain_m9_${route}_typed" \
          "$sweep/$route/$cell/kernel.o" "build/$route.o"
  "$cc" "${flags[@]}" -Wall -Wextra -Werror -I "$sweep/$route/$cell" \
    "-DSWEEP_ABI=chain_m9_${route}_abi" "-DSWEEP_ADAPTER=bench_$route" \
    -c sweep_adapter.c -o "build/${route}_adapter.o"
done
workspace() {
  awk -v macro="${stem}_WORKSPACE_BYTES" '$2 == macro {print $3}' "$sweep/$1/$cell/$stem.h"
}
test "$(workspace default)" = 0
range_work=$(workspace range)
test "$range_work" -gt 0

for tier in 1 2; do
  "$cc" "${flags[@]}" -Wall -Wextra -Werror -fstack-usage \
    -c "chain_m9_tier$tier.c" -o "build/tier$tier.o"
done
objects=(build/tier1.o build/tier2.o build/default.o build/range.o)
"$cc" -shared "${objects[@]}" -lmvec -lm -o build/libchain_verify.so
"$cc" "${flags[@]}" -Wall -Wextra -Werror "-DRANGE_WORK_BYTES=$range_work" \
  bench_chain_north_star.c "${objects[@]}" build/{default,range}_adapter.o -lmvec -lm -o build/bench_chain_north_star
