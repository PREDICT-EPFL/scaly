#!/usr/bin/env bash
# The issue's examples on the simulated AVX10.1 host, with GCC and Clang as the default compiler:
# the native flags, the AVX-512 and AVX10 macros they leave under -Werror, and the native lanes,
# then the same with SCALY_AVX512=1. AVX10_GCC and AVX10_CLANG name the real compilers.
here=$(cd "$(dirname "$0")" && pwd)
export PATH=$here/bin:$PATH
for cc in gcc clang; do
  export SCALY_CC=$here/bin/$cc
  flags=$(uv run python -c 'from scaly.codegen import toolchain as t; print(*t.BuildRecipe(cpu="native").cpu_flags)')
  output=$($cc $flags -Werror -dM -E -x c - </dev/null)
  status=$?
  macros=$(grep -cE '__AVX512F__|__AVX10_1' <<<"$output")
  lanes=$(uv run python -c 'from scaly.codegen import toolchain as t; print(t.native_recipe(t.find_c_compiler().command).lanes)')
  avx512=$(SCALY_AVX512=1 uv run python -c 'from scaly.codegen import toolchain as t; print(*t.BuildRecipe(cpu="native").cpu_flags, t.native_recipe(t.find_c_compiler().command).lanes)')
  echo "$cc ($($cc --version | head -1)): flags '$flags', $macros macros, exit $status, $lanes lanes; SCALY_AVX512=1: flags and lanes '$avx512'"
done
