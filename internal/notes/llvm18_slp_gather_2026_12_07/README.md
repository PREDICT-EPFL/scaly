# LLVM 17 and 18 SLP vectorizer miscompile

A minimal C reproducer for [#543](https://github.com/PREDICT-EPFL/scaly/issues/543), where
the multistage sparse PIQP solver returned `SOLVED` with a wrong solution under clang 18.

## The construct

The generated helper `lanes_16`, inlined into the Ruiz equilibration step of
`piqp_sparse_multistage_setup`, multiplies two gathered vectors lane by lane:
`P_2[78..97] = P * delta_iter_2[k30[j]] * delta_iter_2[k29[j]]`. Each factor is gathered
into a `double[8]` and read back as one 8-lane vector, and `k30` repeats index 70. LLVM's
SLP vectorizer builds the first gathered vector from shuffles and marks two live lanes as
poison:

```llvm
%118 = shufflevector <8 x double> %117, <8 x double> %116, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 poison, i32 poison, i32 9, i32 9>
```

`gather2.c` is the same construct on its own. `main.c` is built with gcc so that only
`gather2` goes through the compiler under test.

## Running it

```bash
./run.sh gcc -O2                                 # ok
./run.sh "$ZIG" cc -O2                           # WRONG under zig 0.12 or 0.13
./run.sh "$ZIG" cc -O2 -fno-slp-vectorize        # ok
```

`$ZIG` is the `zig` executable of the `ziglang` package from PyPI, installed into its own
virtual environment. Put the optimization level before `-fno-slp-vectorize`: with Ubuntu's
clang 18.1.3, `-fno-slp-vectorize -O2` still prints `WRONG`, because Clang's driver lets a later
`-O` turn SLP vectorization back on ([llvm/llvm-project#160633](https://github.com/llvm/llvm-project/issues/160633)).
zig's driver accepts either order. Scaly's own build commands put the flag after `-O`.

## Results

On la015 (x86-64, AVX-512), December 7, 2026:

| Compiler | `-O2` | `-O2 -fno-slp-vectorize` |
|---|---|---|
| zig 0.12.0 (clang 17.0.6) | wrong: `out[4] = 4485`, `out[5] = 4550` | ok |
| zig 0.13.0 (clang 18.1.6) | wrong: `out[4] = 4485`, `out[5] = 4550` | ok |
| zig 0.14.0 (clang 19.1.7) | ok | ok |
| Ubuntu clang 20.1.8 | ok | |
| gcc 13.3.0 | ok | |

The expected values are `out[4] = 4761` and `out[5] = 4900`. The diagnosis comment on #543
records the narrowing from the full kernel and the variants that compile correctly.

## The solver before and after

The reproduction from the issue, on la015 with zig 0.13.0 (clang 18.1.6). Since the issue was
filed, the zig CPU-feature string Scaly passes without AVX-512 names `avx10_1`, which zig 0.13
does not know, so these runs set `SCALY_AVX512=1` to keep the probe working:

```bash
SCALY_AVX512=1 SCALY_CC="$ZIG cc" SCALY_CACHE_DIR=$CACHE uv run pytest -p no:randomly \
  tests/integration/test_piqp_multistage.py -k "follows_piqp and sparse" -m "slow or not slow"
```

| Source | Result |
|---|---|
| main at `c574d94a` | 2 failed, 1 passed: `[2-15-sparse]` `assert 9 == 10`, `[2-40-sparse]` 178 of 204 entries of `x` off by more than `1e-8`, at most `1.06e-3` |
| this branch | 3 passed |

Both runs used the same `$CACHE`, so the second also shows that the changed compile flags give
new JIT cache keys instead of reusing the wrong build.

Scaly passes `-fno-slp-vectorize` when the compiler defines `__clang__` with
`__clang_major__` 17 or 18 and does not define `__apple_build_version__`
(`no_slp_flags` in `src/scaly/codegen/toolchain.py`).
