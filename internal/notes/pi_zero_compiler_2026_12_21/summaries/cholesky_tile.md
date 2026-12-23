# Cholesky column tiling on Cortex-A53

The experiment tiles independent outputs of a runtime-bounded scan whose body contains a
two-accumulator dot product. The frozen compiler and the candidate render the same Python
programs with the same precision and two-lane reduction schedule.

## Rule and legality

`SCALY_EXP_TILE_CHOLESKY_COLUMN=1` enables the bufferizer rewrite.
`SCALY_EXP_CHOLESKY_COLUMN_TILE_WIDTH` selects 1 through 8, with 4 as the default. Width 1
leaves lowering and the just-in-time compilation cache key as they are with the switch unset.
Enabled widths partition the cache key.

The matcher takes a forward indexed scalar scan with no carry or early-exit condition and
one contiguous private output. It expands the iteration-local integer index definitions,
which exposes the same term bounds for all entries of a tile. The two multiply operands
are reads, with one invariant across outputs. The destination backing buffer must be absent
from all reads, including the term bounds and the final subtraction. The matcher uses
the bufferized loop structure and resolved backing buffers.

Each output keeps its own even and odd partial sums, the original combine order, and
its scalar term tail. The original loop computes output remainders. Clang can commute a
multiply's operands in the tiled code, which can select a different not-a-number (NaN)
payload. If a tiled result is NaN, the original loop replays the column from entry zero
before any consumer can read it. The pivot order, test, first failing column, the returned
partial factor and the upper-triangle zeros stay at their existing program points.

## Reproducer and checks

The smallest dense factor found to fire with the ordinary scheduling budgets is 7 × 7.
Lower this function at `vector_width=2` and enable the switch at width 3.

```python
from typing import Annotated
import scaly as sc

@sc.function
def factor(a: Annotated[sc.MatrixXd, (7, 7)]):
  return sc.linalg.cholesky(a)
```

At zero-based column 3 the loop has four outputs, so it runs one tile and one original
output iteration. Replacing the fourth diagonal with `-1.0` in a positive definite test
matrix returned an identical partial factor and status 4 in both arms. Sizes 2 through 6
did not produce the tiled loop at width 3.

`test_tile_cholesky_column` in `tests/passes/range/test_tile_outputs.py` builds an ordinary
`sc.linalg.cholesky` of a 9 × 9 dense matrix with `vector_width=2`. It compares widths 2,
3 and 4 to the switch off. The odd output width leaves a scalar remainder. The failed-pivot
matrix uses a negative diagonal at zero-based index 3 and returns status 4. The NaN case uses
an identity matrix with two quiet payloads, `0xfff8000000000012` at zero-based (4, 1)
and `0x7ff8000000000034` at (8, 3). Before replay, widths 2 and 3 changed lower-triangle
bytes with that input. The test also checks the successful factor against NumPy.

The overlapping-read test builds the same shape directly in Program intermediate
representation and aliases one operand to the output. Deleting the backing-buffer check
makes the overlapping case fail and leaves its positive control passing
(`alias-mutation.log`). The cache key test checks the default and explicit widths.
Native replay preserved all bytes for 10,000 generated inputs at widths 2, 3, 4 and 8,
including infinities, signed zeros and multiple NaN payloads. Both Apple Clang and the
board compiler's Clang 21 Cortex-A53 code generator, with a macOS target, passed this
native test.

The three native quadcopter samples passed the benchmark's correctness check and matched
across both builds byte for byte.

With the switch unset, the generated C and headers match the original checkout byte for byte
for the TinyMPC safety filter at 20, oscillating masses with multistage PIQP at 10 and
quadcopter tracking with multistage PIQP at 10. The switch-on builds match the switch-off
C and loadable ELF sections for the 4 × 4 factor and masses at 3 and 10.

Ruff formatting, Ruff lint, and ty passed. All 13 tests in the tiling module passed.
The full suite passed with the switch unset and with it enabled at width 4, with 6,283
passed, 32 skipped and 13 expected failures in each run. The first switch-off run invalidated
the just-in-time compilation index because I edited compiler source during the run. I repeated
the entire switch-off suite from the committed tree (`pytest-off-final.log`).

## Board measurements and success criteria

The Pi queue owns board access. The three width pilots use 20 seeded balanced pairs per
quadcopter sample, one process per block on CPU 3, 500 ms warmup, and 64 calls per block.
The baseline is the frozen defaults. All 360 timed blocks passed `Sample.check` and the
harness hash checks. Every paired output matched byte for byte. Each batch had one
slow-call flag. All pairs contribute to the table.

The time ratio is candidate divided by frozen defaults. Each sample contributes its
median paired ratio with equal weight in the geometric mean. The 95% interval resamples
whole pairs within each sample. Worst sample is the largest of the three median ratios.
Text is allocated kernel-object text. Stack is the peak painted-stack measurement after
subtracting the idle thread's stack.

| Width | Time ratio | 95% paired interval | Worst sample | Kernel text change | Peak stack change |
| --- | ---: | ---: | --- | ---: | ---: |
| 2 | 1.0540 | [1.0489, 1.0597] | 1.0605 at sample 1 | +3,152 B | 0 B |
| 4 | 1.0294 | [1.0260, 1.0327] | 1.0305 at sample 0 | +1,472 B | 0 B |
| 8 | 1.0426 | [1.0390, 1.0479] | 1.0481 at sample 2 | +2,032 B | 0 B |

Frozen kernel text was 134,448 bytes and measured peak stack was 37,712 bytes.
Compile-time C frame accounting stayed at 64,292 bytes across all four builds.
Raw timings and checks are in `benchmarks/results/pi_zero_2026-12-21/batches/chol-col-pilot-w{2,4,8}`.
`board-timing.log` records the paired result and the cross-arm byte check.

The best width, 4, slowed the whole quadcopter solve by 2.94%. The required 5% gain
was missed at every width, so the conditional 60-pair confirmation, small-block timing and
direct comparison against devrush sparse were skipped. No held-out cells were timed.

The small-block counterexample is structural. All widths leave the 4 × 4 factor's 696
bytes of text unchanged because its dot products have already been scalarized. Both
masses cells also have identical loadable sections. The standalone 16 × 16 factor still
qualifies. Its kernel text grows from 2,916 bytes to 4,884 / 4,148 / 3,828 with widths
2 / 4 / 8. The local builds establish these code-shape effects. Timing them was conditional
on a quadcopter gain.

## Production implications

Carry reduction and output-axis facts through range scheduling so the matcher can prove
independence directly. The prototype matches the emitted two-partial loop and only tiles
into a private buffer distinct from every operand. A production scheduler could use proven
disjoint slices of one allocation, register budgets, trip counts and remainder cost to
choose a schedule. Measure the costs of the tiled body, scalar remainder and NaN replay
individually before choosing a width. A production version also needs an explicit policy
for exact NaN payloads across C toolchains. The prototype replays the scalar column when
NaNs appear, which preserved the observed bytes under the tested compiler flags.

## Commits

- Tile independent scan reductions by output
- Test exact Cholesky column tiling

Worktree `<worktrees>/ted-927caf95-41053d09f3933e00`.

## Follow-up with the factor clears removed

The original three pilot manifests pair `chol-pilot-off` with `chol-exact-w2`,
`chol-exact-w4` and `chol-exact-w8`. Those builds all include NaN replay. They
have 38 static calls to `memset` in the generated quadcopter kernel assembly.
Frozen and the earlier pre-replay builds each have 36. The extra calls clear the
16 × 16 factor (2,048 bytes) and the 28 × 28 factor (6,272 bytes) before the
first column. This amounts to 24,704 bytes per factorization across nine ordinary
blocks and the terminal block.

The original replay loop chooses its start with a select between zero and the
first index after the tile loop. In the coordinate analysis, the floating-point
NaN test is unknown, so the two different values of the select yield an unknown
start. The analysis treats the loop as opaque and marks all its operand reads,
including reads of the factor that are unreachable before those entries have
been written. It conservatively retains both factor fills.

The follow-up emits an explicit branch between the original scalar scan and
the scalar remainder. The existing analysis evaluates each branch with known
loop bounds and merges which fill elements may remain live. It can prove that
every read of the factor uses a previous column that was already written.
The change is in the rule's lowering and applies to all of its structurally
matched scans. This retains replay, removes both initial factor clears and
restores the static `memset` call count to 36. It also changes the generated
control flow, so the timing measures the rewritten replay with both fills
gone. Measuring the fills alone would require holding the control flow constant.

The native quadcopter checks passed and matched the frozen output bytes for all
three samples. The focused replay test proves that a private 9 × 9 factor drops
all 81 fill elements with tiling enabled. Restoring the conditional loop start
reproduces the failure of that proof. The NaN stress inputs still match with
the explicit branches.

Ruff formatting, Ruff lint and ty passed. The two full suites each finished with
6,284 passed, 32 skipped and 13 expected failures, with the switch unset and
enabled at width 4. The three switch-off pilot sources and headers still match
the frozen tip byte for byte.

The hand-written reference tiles across columns and writes the factor in place.
It uses a wider schedule than this prototype, which tiles entries within a column.

On the Pi, the follow-up used 20 seeded balanced pairs for each of the three
quadcopter samples, with 500 ms of warmup and 64 calls per block. All 120 blocks
passed `Sample.check` and the harness hash checks. Both arms of every pair
returned identical bytes. Two blocks flagged a swap change and one flagged
slow calls. The table includes all pairs.

| Quadcopter arm | Time / frozen | 95% paired interval | Worst sample | Kernel text | Peak stack | Static `memset` calls |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Frozen defaults | 1.0000 | | | 134,448 B | 37,712 B | 36 |
| Original width 4 | 1.0294 | [1.0260, 1.0327] | 1.0305 at sample 0 | 135,920 B | 37,712 B | 38 |
| Width 4 with explicit replay branches | 0.9444 | [0.9397, 0.9476] | 0.9489 at sample 1 | 137,392 B | 37,712 B | 36 |

The explicit replay branches cut whole-solve time by 5.56% against frozen.
This clears the 5% threshold in the bounded pilot with a general lowering
change. The prototype is parked here, with the switch still off by default.
The follow-up timed only the quadcopter pilot. The 60-pair confirmation,
small-block timings and direct devrush comparison are outside this follow-up.

See `board-branch-timing.log` and the collected
`benchmarks/results/pi_zero_2026-12-21/batches/chol-col-branch-replay-w4` batch.

Follow-up commit `Keep replay bounds visible to dead fill analysis`.

## Width choice and confirmation campaign

All three explicit-branch width pilots ran 20 balanced pairs per sample on
quadcopter multistage h10. All 360 blocks passed `Sample.check`, the recorded
hash checks and a direct cross-arm comparison of output bytes. Each arm has
36 static `memset` calls, including frozen. Frozen kernel text is 134,448 B.
Peak stack is 37,712 B for all four builds.

| Width | Time / frozen | 95% paired interval | Worst sample | Kernel text | Static `memset` calls |
| --- | ---: | ---: | --- | ---: | ---: |
| 2 | 0.96922 | [0.96656, 0.97421] | 0.97563 at sample 2 | 139,152 B | 36 |
| 4 | 0.94444 | [0.93969, 0.94760] | 0.94894 at sample 1 | 137,392 B | 36 |
| 8 | 0.95494 | [0.95224, 0.95879] | 0.95890 at sample 0 | 138,112 B | 36 |

Width 4 had the fastest solve and the smallest tiled kernel. It is the width
used for the rest of this check. The raw ratios and the byte checks are in
`board-clean-widths.log`.

### Where the rule fires

The three pilots and 23 calibration cells contain 25 distinct cases because
the oscillating masses' multistage h10 is in both sets. I also generated the
quadcopter sparse h10 using the same sparse adapter as the exit study.

Five cells emitted different C at width 4. Every header was byte-identical.

- Quadcopter tracking, multistage h10
- Oscillating masses, dense h3, h10 and h20
- Standalone Cholesky, 16 × 16

Generated C was byte-identical for the other 21 cells.

- Quadcopter tracking, sparse h10
- Oscillating masses, sparse and multistage, each at h3, h10 and h20
- TinyMPC safety filter, h10, h20 and h30
- Random TinyMPC, h6 and h10
- Neural process model predictive control Jacobians and Hessians, both at sizes 6 and 12
- Neural process decoder Jacobians and Hessians, both at sizes 16 and 32
- Standalone Cholesky, 4 × 4

The 4 × 4 factor is the identical-code counterexample. Its reductions have
already been scalarized when the tiler's matcher runs. The sparse quadcopter
uses the frozen split-setup adapter. The ordinary registry contains the
multistage quadcopter only. See `where-fires.tsv` for the exact selectors
and comparisons.

The native preflight passed all 26 numerical and hash checks. Both dense masses
runs at h10 and h20 returned different floating-point bytes in all four samples
each. The standalone 16 × 16 factor and dense masses h3 matched byte for byte.
I extracted the generated 64 × 64 and 124 × 124 Cholesky procedures from the
dense solvers as another check. On Apple Clang, each returned different bytes
on all 120 seeded positive definite inputs when contraction was enabled, and
identical bytes on all 120 when contraction was disabled. This reproduces a
contraction-dependent difference on positive definite inputs in the
factor itself. See `native-confirm-bytes.log` and
`native-large-factor.log`.

Host generation measures graph building and first render in a fresh process.
Cold compilation measures the actual board kernel source with both Zig caches
empty. Each table entry is the median of three interleaved repetitions on the
Mac. The separate processes can assign different numbering to helper symbols
than the multi-cell board generation. The generation and compile flags are
+25%. No changed cell reached either flag.

| Cell | Host generation, frozen → tiled | Cold kernel compile, frozen → tiled |
| --- | ---: | ---: |
| `quadcopter_tracking/solve/scaly_multistage:10` | 11,100.5 → 11,492.9 ms (+3.5%) | 2,116.3 → 2,142.9 ms (+1.3%) |
| `cholesky/factor/scaly:16` | 64.5 → 71.5 ms (+10.8%) | 99.0 → 115.6 ms (+16.8%) |
| `oscillating_masses/solve/scaly_dense:3` | 4,989.8 → 5,046.1 ms (+1.1%) | 1,825.9 → 1,852.1 ms (+1.4%) |
| `oscillating_masses/solve/scaly_dense:10` | 5,796.9 → 5,839.3 ms (+0.7%) | 2,117.5 → 2,135.5 ms (+0.9%) |
| `oscillating_masses/solve/scaly_dense:20` | 5,684.4 → 5,690.9 ms (+0.1%) | 3,120.5 → 3,127.9 ms (+0.2%) |

### Board calibration at width 4

The 20-pair quadcopter pilot and the four additional calibration cells cover
all five changed sources. All 520 calibration blocks passed `Sample.check`
and had stable within-arm output hashes. Both larger dense masses cells
returned different bytes in all four samples on the Pi and on native macOS.
The standalone factor, dense masses h3 and the quadcopter pilot matched
frozen byte for byte.

| Cell | Time / frozen | 95% paired interval | Worst sample | Kernel text, frozen → tiled | Peak stack, frozen → tiled | Shared workspace, frozen → tiled | Same output bytes |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| Quadcopter multistage h10 | 0.94444 | [0.93969, 0.94760] | 0.94894, sample 1 | 134,448 → 137,392 B | 37,712 → 37,712 B | 168,768 → 168,768 B | Yes |
| Cholesky 16 × 16 | 0.85659 | [0.85360, 0.85659] | 0.85659, sample 0 | 2,916 → 4,436 B | 304 → 400 B | 0 → 0 B | Yes |
| Dense masses h3 | 0.93411 | [0.93250, 0.93597] | 0.93619, sample 1 | 127,304 → 128,840 B | 51,888 → 51,888 B | 0 → 0 B | Yes |
| Dense masses h10 | 0.89955 | [0.88156, 0.91616] | 0.90433, sample 0 | 140,088 → 141,736 B | 40,400 → 40,448 B | 274,496 → 274,496 B | No |
| Dense masses h20 | 0.91029 | [0.90822, 0.91125] | 0.91154, sample 3 | 154,084 → 155,732 B | 43,536 → 43,600 B | 1,045,888 → 1,045,888 B | No |

Every measured cell sped up, so the 5% slowdown gate did not trigger. The
16 × 16 factor crossed both 10% cost flags. Its kernel text grew 52.1%
and peak stack 31.6%. Peak working memory (stack plus workspace) stayed
within 10% on the other cells. Persistent input sizes stayed the same in
every cell. The 25% host generation and compile flags were clear. The
26-cell inventory and these measurements exclude every held-out cell.

The Mac contraction experiment above isolates the discrepancy to the
large factor itself. The full solvers passed the numerical check.
The first 64 × 64 reproducer uses the first matrix from
`np.random.default_rng(26).normal(size=(64, 64))` as `X` in
`A = X @ X.T + np.eye(64)`. The extracted factor sources are under
`internal/scratch/cholesky-tile/native-large-factor/`. The solver timings
use the usual contraction settings throughout.

### Quadcopter confirmation

The independent confirmatory batch used seed 2764, with 60 pairs per sample,
the same frozen and tiled binaries as the width-4 pilot, and the same timing
boundary. All 360 timed blocks passed `Sample.check` and the hash checks.
All paired outputs matched byte for byte. One block flagged slow calls.

| Sample | Time / frozen |
| --- | ---: |
| 0 | 0.95223 |
| 1 | 0.95224 |
| 2 | 0.95801 |

The geometric mean was **0.95416** (95% paired interval
**[0.95186, 0.95748]**). The worst sample was **0.95801** at sample 2.
The time saving was **4.58%**, below the required 5%.
The kernel still grew from 134,448 to 137,392 B. Peak stack stayed at
37,712 B, and each binary had 36 static `memset` call sites.

The confirmation campaign stopped at this gate. `board-confirm60.log` records
the aggregate and the cross-arm byte comparisons. The coordinator subsequently
requested a separate direct comparison with devrush sparse for the exploratory
record.

### Default-on decision

Keep this tiling switch off by default. Width 4 is the preferred experimental
setting on the Cortex-A53. It won the clean width screen and used the least
kernel text of the three tile widths. A production scheduler would need a
profitability rule for output width, term count and remainder cost on the
target, especially where the 16 × 16 kernel's text and stack grow. The unchanged
4 × 4 factor is the structural counterexample because its reduction loops have
already been scalarized. Quadcopter sparse h10 and all three multistage masses
sizes are also identical-code counterexamples.

The legality proof needs one known term range for all outputs, a destination
disjoint from every operand and bound, and preservation of each lane's
accumulation, combine and tail order. It also needs stable contraction choices
and NaN payload behavior through code generation. The dense masses h10 and h20
counterexamples show that the current premises are insufficient for exact bytes
on the Pi or on Apple Clang. x86 is untested because the machine is offline.

Evidence that would reverse this decision includes byte equality on the two
large-factor reproducers, their solver samples, and the existing failed-pivot
and NaN cases under supported compiler settings. A new 60-pair quadcopter run
would also have to clear the 5% threshold. The calibration cells would need to
stay within the 5% slowdown limit, with the text and stack growth either brought
within the brief's limits or accepted explicitly for the target.

## Contraction diagnosis on large factors

The emitted C uses the same statement for each even or odd partial accumulator
in both arms, `acc = acc + x * y`. Apple Clang 21 loop-vectorizes the frozen
64 × 64 and 124 × 124 factor's main two-accumulator loop across reduction
terms. Its vector loop multiplies with `fmul`, then adds the rounded products
to the even and odd chains in order. The optimized intermediate representation
uses vector `fmul` and ordered `llvm.vector.reduce.fadd`. The tiled main loop
has eight independent recurrence chains sharing loads. Clang's cost model
keeps that loop scalar and emits `fmadd` for all eight updates. Cortex-A53
cross-compilation with the board flags emits the same distinction for both
extracts. The same vectorizer decisions appear when compiling the complete h10
and h20 board sources under those flags. Apple Clang's reported width and
interleave are 2 and 4 for the frozen loop, versus 2 and 2 for the Cortex-A53
target.

The first differences on one seeded positive definite matrix per size are at
zero-based column 16, where Apple Clang's frozen vector loop first has eight
two-term iterations. These entries are within full output tiles and their
even column has an empty term tail. The frozen scalar cleanup still contains
fused multiply-adds. The tested sizes 16, 22 and 28 have matching bytes on all
120 inputs per size. The compiler cost model declines to vectorize the main
two-accumulator loop in those frozen extracts on both targets. This is a
property of these loop shapes and compiler cost models. Matrix size alone
cannot establish the required equivalence.

| Factor size | First changed `(row, column)` | First changed term `k`, even accumulator | Frozen factor entry | Tiled factor entry |
| --- | --- | ---: | --- | --- |
| 64 | `(18, 16)` | 10 | `0x1.dd96ce4cf0a85p-1` | `0x1.dd96ce4cf0a83p-1` |
| 124 | `(24, 16)` | 2 | `-0x1.9f97f425dc799p-2` | `-0x1.9f97f425dc79ap-2` |

Each size starts with `X = np.random.default_rng(26).standard_normal((n, n))`
and `A = X @ X.T + np.eye(n)`. Recomputing each entry from the common preceding
columns with separately rounded products reproduces the frozen bits. Using
`math.fma` for those same products reproduces the tiled bits. The following
assertions isolate the arithmetic at `k = 2` in the 124-wide case.

```python
from math import fma

acc = float.fromhex('-0x1.bc2586184bb57p-1')
x = float.fromhex('0x1.cd462a02aa66fp-1')
y = float.fromhex('-0x1.2d28783041229p+0')
assert (acc + x * y).hex() == '-0x1.ed64f881ea58ap+0'
assert fma(x, y, acc).hex() == '-0x1.ed64f881ea58bp+0'
```

| Native compiler option | 64-wide inputs with changed bytes | 124-wide inputs with changed bytes |
| --- | ---: | ---: |
| `-O3` with default contraction | 120/120 | 120/120 |
| `-fno-slp-vectorize` | 120/120 | 120/120 |
| `-fno-vectorize`, contraction still at default | 0/120 | 0/120 |
| `-ffp-contract=off` | 0/120 | 0/120 |

Compiling the original h10 and h20 dense solver sources with `-fno-vectorize`
and the native harness also restored equality for all four samples per cell.
Both arms passed `Sample.check` for all eight sample pairs. These untimed
diagnostic builds leave the earlier default-contraction counterexample intact.
The checks are in `native-large-factor/solver-no-lv-check.log`.

The full factors, diagnostic runner, compiled assembly, compiler remarks and
rounding trace are in `native-large-factor/` next to this report. Reproduce
with `uv run internal/scratch/cholesky-tile/native-large-factor/diagnose.py`.
The mismatch comes from vectorization choosing different rounding, so retaining
the existing C statement shape already reaches the limit of that approach.
A general repair needs both schedules to encode the same rounding contract,
including vector iterations and scalar cleanup. Explicit fused or separate
rounding in both arms would require revisiting the frozen lowering and the
quadcopter code. Hard-coding the observed Clang crossover as a legality guard
would tie correctness to one optimizer's cost model. I kept the implementation
as measured, with the switch off by default. The quadcopter results in this
report describe that lowering.

## Direct width-4 comparison with devrush sparse

This separate batch measures a switch that remains off by default. The baseline
is the already-built devrush sparse executable from
`p3b-exit-e2-quad-multistage-devrush`. The candidate is the same width-4
executable used in `chol-col-confirm60-w4`. The direct batch reused the archived
exit run's eight-byte floating-point inputs, runner, sample checker and schedule.
It uses the same prepared quadratic program, CPU 3, 500 ms of warmup and 64
timed solves per process. Initial input-layout preparation stays outside the
timed solve. The three samples each have 60 seeded, balanced pairs.

The identical devrush executable has SHA-256
`dfe33b2c82fea5ba1bd53b7ef65c5e9166fe1f6b97c2cc52a409f4590694bac0`.
The collected Pi inventory reports that digest and all 81 input digests from
the archived exit batch. The tiled image's digest also matches the Pi
confirmation batch. Each arm reproduced all 180 corresponding earlier Pi
outputs byte for byte. All 360 new blocks passed `Sample.check` and hash
verification, with stable hashes within each sample and arm. The two backends
produce different output bytes in all 180 pairs. See `devrush-provenance.log`
and `board-devrush60-check.log`.

| Sample | Width 4 / devrush sparse | 95% paired interval |
| --- | ---: | ---: |
| 0 | 0.99019 | [0.98779, 0.99489] |
| 1 (worst) | 1.01369 | [1.01018, 1.01907] |
| 2 | 1.00022 | [0.99336, 1.00304] |
| **Geometric mean** | **1.00132** | **[0.99891, 1.00387]** |

The interval spans parity. One sample 0 pair had a slow-call flag. The table
includes it, and the sample 0 median over the other 59 pairs is 0.99044. Kernel
text was 80,704 B for devrush and 137,392 B for the tiled build. Measured peak
stack was 117,840 B and 37,712 B, respectively. The archived unmodified frozen
multistage ratio against this devrush image was 1.04363, with worst sample 1 at
1.05461. The direct width-4 comparison is exploratory. The earlier 4.58% saving
against frozen remains below the 5% adoption gate.

## Rule card

- Tile a carry-free forward scan with independent scalar outputs and a shared reduction term range. The experimental width is 4 by default.
- Require a private destination disjoint from all reads. Preserve each output's even and odd accumulations, combine order, scalar tail, pivot order and failure status. Replay NaN columns.
- Keep `SCALY_EXP_TILE_CHOLESKY_COLUMN` off by default. The confirmed quadcopter gain is 4.58%, and default-contraction builds can change finite factor bytes.
- Width 4 changed five of 26 inspected cells. It sped up the measured cases, with +52.1% text and +31.6% stack on the 16 × 16 factor. The 4 × 4 factor is identical code.
- Reconsider after both schedules encode the same rounding, the large-factor and solver outputs match on supported targets, and a fresh confirmation clears 5% with acceptable text and stack costs.

