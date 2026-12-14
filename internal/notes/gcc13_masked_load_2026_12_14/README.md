# GCC 12 and 13 masked-load miscompile

A minimal C reproducer for the `platforms / linux-arm64` failure tracked in
[#621](https://github.com/PREDICT-EPFL/scaly/issues/621). After #628, the multistage PIQP block
tests (`test_blocks_follow_numpy[mpc_arrow]`, `[mpc_no_arrow]` and
`test_an_empty_row_of_G_is_an_empty_block`) returned wrong solutions on GitHub's arm64 runners,
which build with Ubuntu 24.04's GCC 13.3 and `-mcpu=native` on a Neoverse CPU with 128-bit SVE
(Scalable Vector Extension).

## The bug

`factor_kkt_0_support_raw`, the factorization of one multistage KKT system, scales a masked 6×2
block by a pair of values that repeats every row:
`s2[2i + j] = k_15[2i + j] ? GT_D2[2i + j] * s1[j + 6] : 0`. GCC if-converts the condition into a
masked load of `GT_D2`. When the vectorizer needs several vectors for that load, GCC 12 and 13
give all of them the first vector's mask: `vectorizable_load` in GCC 13.3 takes `vec_masks[0]`
once (`tree-vect-stmts.cc`, near line 9810), where GCC 14 indexes the mask of each vector. Lanes
of the later vectors then load zero, and the multiply, which uses the right masks, stores that
zero. In the generated code `s2[11]` becomes zero, the factorization is wrong, and so is every
entry of the solve.

The generated C is well defined. `s1` and `s2` are local arrays, every index is in range, and the
block tests pass under AddressSanitizer and UndefinedBehaviorSanitizer at `-O2` and `-O3`.

Which loops break depends on the vector length, the mask and the optimization level, so the bug is
not specific to 128-bit SVE or to `-O2`. It also affects x86-64 with AVX-512. GCC never vectorizes
these loads with masks for AVX2.

## Running it

`masked_load.c` holds three loops of the generated shape with different masks: `generated` is the
mask of the failing factorization, `sve_any` fails at every SVE vector length, and `checker16x8`
fails with AVX-512.

```bash
./run.sh gcc -O2 -mcpu=neoverse-n2                              # AArch64 Linux with qemu-user
./run.sh gcc -O3 -march=x86-64-v4                               # an x86-64 host with AVX-512
./run.sh gcc -O3 -march=x86-64-v4 -fno-tree-loop-if-convert     # ok
```

On AArch64, `run.sh` runs the binary under `qemu-aarch64 -cpu max,sve-default-vector-length=N` at
128, 256 and 512 bits, which works on a host without SVE, such as a Linux container on Apple
silicon.

## Results

Cases out of three that print `WRONG`, built with `-mcpu=neoverse-n2` in the `gcc:N` Docker images
and run under QEMU on an Apple M4, December 14, 2026:

| Compiler | `-O2`, SVE 128 / 256 / 512 bits | `-O3`, SVE 128 / 256 / 512 bits | with `-fno-tree-loop-if-convert` |
|---|---|---|---|
| gcc 11.5.0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 everywhere |
| gcc 12.5.0 | 2 / 1 / 1 | 2 / 1 / 1 | 0 everywhere |
| gcc 13.5.0 | 2 / 1 / 1 | 2 / 1 / 1 | 0 everywhere |
| gcc 14.4.0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 everywhere |
| gcc 15.3.0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 everywhere |

Ubuntu 24.04's gcc 13.3.0 gives the same results as 13.5.0.

On la015 (AMD Zen 4) with gcc 13.3.0, a sweep of the same loop over five block sizes and four
masks printed `WRONG` in 3 of 20 cases at `-O2` and 10 of 20 at `-O3` with `-march=x86-64-v4`,
`znver4` or `native`. It printed none with `-march=x86-64-v3` or with `-fno-tree-loop-if-convert`.
The largest error was 14.2. In the optimized GIMPLE of the 16×8 checkerboard case, the second
masked load of `g` reuses the first one's mask, and the multiply that consumes it uses the
complementary one:

```text
vect_patt_61.29_54 = .MASK_LOAD (g_22(D), 64B, { 0, -1, 0, -1, 0, -1, 0, -1 });
vect_patt_61.30_55 = .MASK_LOAD (vectp_g.27_117, 64B, { 0, -1, 0, -1, 0, -1, 0, -1 });
vect_patt_95.37_89 = .COND_MUL ({ -1, 0, -1, 0, -1, 0, -1, 0 }, vect_patt_61.30_55, ...);
```

The upstream fix is in GCC 14's `vectorizable_load`. No GCC bug report names this case.

## The fix

`no_if_convert_flags` in `src/scaly/codegen/toolchain.py` adds `-fno-tree-loop-if-convert` when
the native compiler is GCC 12 or 13 and the native target has SVE or AVX-512. Without loop
if-conversion, conditional loads stay branches and never become masked loads. The six block tests
of `test_piqp_multistage.py`, under QEMU with gcc 13.3.0 and `-mcpu=neoverse-n2`:

| Build | SVE 128 bits | SVE 256 bits | SVE 512 bits |
|---|---|---|---|
| main, `-O2` | 3 failed: x off by up to 0.22 | 2 failed | passed |
| main, `-O3` | failed: x off by up to 1.54 | failed: up to 1.53 | failed: up to 1.06 |
| parent of #628, `-O2` | passed | | |
| `-fno-tree-loop-if-convert`, `-O2` | passed | passed | passed |
| `-fno-tree-loop-if-convert`, `-O3` | passed | passed | passed |
