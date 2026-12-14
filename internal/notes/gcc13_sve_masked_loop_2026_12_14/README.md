# GCC 12 and 13 SVE masked-loop miscompile

A minimal C reproducer for the `platforms / linux-arm64` failure tracked in
[#621](https://github.com/PREDICT-EPFL/scaly/issues/621). After #628, the multistage PIQP block
tests (`test_blocks_follow_numpy[mpc_arrow]`, `[mpc_no_arrow]` and
`test_an_empty_row_of_G_is_an_empty_block`) returned wrong solutions on GitHub's arm64 runners,
which build with Ubuntu 24.04's GCC 13.3 and `-mcpu=native` on a Neoverse CPU with 128-bit SVE
(Scalable Vector Extension).

## The construct

`factor_kkt_0_support_raw`, the factorization of one multistage KKT system, scales a masked 6×2
block by a pair of values that repeats every row:
`s2[2i + j] = k_15[2i + j] ? GT_D2[2i + j] * s1[j + 6] : 0`. GCC 12 and 13 vectorize the loop
with SVE predicated (fully masked) vectors. With 128-bit vectors, the last element, `s2[11]`, is
never written and keeps what an earlier loop left in `s2`, so the factorization and every entry of
the solve are wrong. The generated C is well defined: `s1` and `s2` are local arrays and every
index is in range.

`masked_loop.c` is the loop on its own, with the same local arrays and index arithmetic.

## Running it

On an AArch64 Linux host, or a Linux container on Apple silicon, with `qemu-user` installed:

```bash
./run.sh gcc -O2 -mcpu=neoverse-n2                                         # WRONG at 128 bits
./run.sh gcc -O2 -mcpu=neoverse-n2 --param=vect-partial-vector-usage=0     # ok
```

`qemu-aarch64 -cpu max,sve-default-vector-length=16` runs the binary with 128-bit SVE on a host
without SVE. QEMU's default for `-cpu max` is 512 bits, where the bug does not show.

## Results

In `ubuntu:24.04` and the `gcc:N` Docker images on an Apple M4, December 14, 2026:

| Compiler | 128-bit SVE | 256-bit SVE | `--param=vect-partial-vector-usage=0` | `+nosve` |
|---|---|---|---|---|
| gcc 11.5.0 | ok | ok | ok | |
| gcc 12.5.0 | wrong | ok | ok | |
| gcc 13.3.0 (Ubuntu 24.04) | wrong | ok | ok | ok |
| gcc 13.5.0 | wrong | ok | ok | |
| gcc 14.2.0 (Ubuntu 24.04), 14.4.0 | ok | ok | ok | ok |
| gcc 15.3.0 | ok | ok | ok | |
| clang 18.1 (Ubuntu 24.04) | ok, on the full test | | | |

`-mcpu=neoverse-v1` gives the same results as `neoverse-n2`. No upstream report matches it exactly.
[Ubuntu bug 2101084](https://bugs.launchpad.net/bugs/2101084) (GCC PR 118976) has the same
symptom, a last element skipped on 128-bit SVE, but its fix is in constant folding and GCC 13.5
still fails here.

## The fix

`no_partial_vector_flags` in `src/scaly/codegen/toolchain.py` adds
`--param=vect-partial-vector-usage=0` when the native compiler is GCC 12 or 13 and the host has
SVE. GCC then vectorizes the loops without loop predicates and handles the remainder in a separate loop. Running the block
tests under QEMU with 128-bit SVE and GCC 13.3, `-mcpu=neoverse-n2`:

| Build | `test_piqp_multistage.py` |
|---|---|
| main | 3 failed: x off by up to 0.22 |
| main, vectorizing only this loop (`-fdbg-cnt=vect_loop:5-5`) | failed |
| main, `-fno-tree-loop-vectorize` on `factor_kkt_0_support_raw` only | passed |
| parent of #628 | passed |
| with the fix | passed |
