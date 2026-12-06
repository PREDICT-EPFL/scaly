#!/usr/bin/env bash
# Runs the toolchain and frame-budget tests as if this x86-64 host had AVX10.1, once with each compiler
# as the default one. AVX10_GCC and AVX10_CLANG name the real compilers; zig is the toolchain extra's.
# The toolchain-extra test is left out: it unsets SCALY_CC, so the real zig would probe this CPU.
here=$(cd "$(dirname "$0")" && pwd)
export PATH=$here/bin:$PATH AVX10_ZIG=${AVX10_ZIG:-$PWD/.venv/bin/zig}
for cc in "$here/bin/gcc" "$here/bin/clang" "$here/bin/zig cc"; do
  echo "== SCALY_CC=${cc#"$here"/bin/}; gcc: $("$AVX10_GCC" --version | head -1); clang: $("$AVX10_CLANG" --version | head -1)"
  SCALY_CC=$cc uv run --extra toolchain pytest -q -p no:cacheprovider -n0 -m '' tests/codegen/test_toolchain.py tests/codegen/test_frame_budget.py \
    --deselect tests/codegen/test_toolchain.py::test_toolchain_extra_compiles_a_jit_function 2>&1 | grep -E '^FAILED|passed|failed'
done
