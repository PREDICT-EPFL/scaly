# One architecture for the hand-made compiler rules

25 December 2026. A design note from an experiment, on the branch `ted/compiler-rebuild-experiment`. The branch set
out to answer a question. It is now being polished to merge, and the last section lists what is left.

## The question and the answer

A study for the Raspberry Pi Zero 2 W added seventeen special rules to the compiler (branch
`ted/pi-zero-compiler-experiment`, called *the prototype* here). They made some solvers up to three times faster, and
grew the source by 3,800 lines. Each rule recognised one shape in one kind of problem. The question was whether one simpler
architecture can hold what those rules taught us.

**Yes.** The rebuilt compiler has about as many lines as `main` (237 more than its 32,978), is faster than the prototype on both
machines measured (except on one solver, on one of them), and most of the seventeen rules are not rules any more. Taking `main` as 1, the solvers and derivatives used
during the work run in 0.73 of the time on the Radxa Zero 3W and 0.64 on the Mac, against 0.83 and 0.80 for the prototype. Those kept
aside until the end run in 0.78 and 0.69, against 0.87 and 0.84. Generating the C takes as long as on `main`, within 1% in total.

On x86 machines hosted by GitHub, 48 benchmark programs run in 0.62 to 0.76 of the time (see *Timed on x86*).

What is not known: nothing was measured on la015, which was off, nor on the Pi itself.

## The idea

> Decide everything on values, before anything has an address. Give values storage last.

In the range dialect a value never changes, and every read names the value it wants. So moving, skipping, splitting or merging
work needs no proof about memory. The prototype worked on finished loops and buffers, where each rule first had to prove that
two buffers do not overlap or that nothing writes in between. In a trial, the same rules took 1,150 lines on loops and 215 on
values.

The order is now: expressions become stores, stores are **split** where they do different things, cheap values are **inlined**,
work around a loop is **fused** into it, small ranges are written out, only entries that are **read** are written, loops are
**scheduled**, statements get the **test** under which they run, and then **storage** is assigned.

### Four examples

**Fusion.** An ADMM solver rolls out the dynamics, then clips every state, then updates every multiplier: three loops over
twenty stages. A store that reads a loop's results one step at a time becomes another result of the loop's body. A store that
the loop reads one slice at a time becomes a local value of the body. That one rule, applied until nothing moves, leaves one
loop. The prototype had a matcher for the clip and the multiplier update, one for the producer of a scan's input, and one that
shifted a consumer by a step.

**A loop that carries nothing is a store.** Once fusion or inlining has removed a scan's carry, the scan is an ordinary store
over one more range, and everything known about stores applies. The Cholesky column update becomes one triangular product this
way, and gets blocked like any other product.

**A condition on a statement.** `sc.where(ok, expensive(x), x)` should not run `expensive` when `ok` is false. A backward walk
finds, for each value, the condition under which someone reads it. Two readers combine with *or*. A statement that runs only
under a test gets one more range, of one step if the test holds and none otherwise, so no new operation is needed. A test such
as `norm_inf(r) < tol` is an *all* over the entries, which may stop at the first entry that fails.

**In place without a separate proof.** Every value gets one home: the output its copies end in if nothing interferes, a
register for a small carry, otherwise a scratch buffer. Values computed straight into outputs are placed first, then updates
that could overwrite what they start from, then private copies. The separate proof that a carry may be updated in place is
gone, about 190 lines: whether storage is shared answers the question.

### A maximum shows the pattern

The prototype vectorized a maximum where it could prove that the order of the comparisons does not matter. `main` splits one
into four accumulators, but tracks the position of each winner, so that of two equal zeros the later one is returned. Neither
is needed once we say that a maximum does not promise which of `0.0` and `-0.0` it returns, which NumPy and C do not promise
either. A maximum is then split like a sum, the bookkeeping disappears, and the renderer alone knows how to write a maximum on
each machine. This removed about 30 lines and, with the change to the renderer, took the interior-point solver from 0.81 to 0.45 of `main` on the Mac.

## What each of the seventeen rules became

| Rule of the prototype | What it became |
|---|---|
| B. Check two entries of each threshold test before the loops | The test is an *all* that stops early. The first entry of each is checked before any loop |
| C. Small scan carries in scalar variables | Storage: a carry read and written at known entries is copied back, and the C compiler keeps it in registers |
| D. Branch around a copy onto itself | Storage sharing (no copy) and the condition on the statement |
| E. One `if` around producers that only one branch reads | The condition under which a value is read |
| F. Fuse a clip with its dual update | Fusion |
| G. Share work across constant fills | Dropped. Worth nothing on any cell |
| H. Fuse stage-local work into scans | Fusion |
| I. Vector maxima and minima | A maximum is split like a sum. The second half of the rule, an unroll cap for short loops, showed nothing here and **needs the Pi** |
| J. Skip divisions in a guarded ratio minimum | Dropped. Worth 0 to 2% |
| K, S. Compute only entries that are read, also in vector loops | Only entries that are read are written, decided on values before there are lanes |
| L. Split loops over fixed index pieces | Splitting stores, once, in one file |
| M. Tell the C compiler that pointers do not overlap | One 28-line pass. The contract with callers is still to be decided |
| M, second part. Keep partial sums in registers | The schedule: a sum stays in a register unless its operands overflow the first-level cache |
| N. Test a condition once outside the loop | Splitting stores by the condition |
| O. Drop zero fills nobody reads | Entries that are read |
| R. Compute four independent outputs together | The schedule. Contiguous outputs run in lanes, 16 or 8 at a time |
| T. Shift a consumer by one step to fuse it | Fusion |
| Candidate: tiling the Cholesky column | Falls out of "a loop that carries nothing is a store" |

## What was deleted

- `passes/range/in_place.py`: the proof that a carry may be updated in place.
- `passes/program/fold_reorders.py` (314 lines), `pack_masks.py` (170), `coalesce_stores.py` (47), with their two operations.
  Together they changed nothing measurable except code size, which got smaller without them.
- The vector width cap. `main` narrows a loop when it estimates that too many values are alive. A scalar loop spills as often,
  so the cap only lost: it cost the chain Hessian a factor of two.
- The scatter-add operation: a store can combine with what its buffer holds.
- The "memory" reduction schedule, three special forms of the threshold test, three constructions of mapped loops, the merge of
  adjacent stores in the scheduler, and the position tracking of maxima.

`passes/program/` went from 1,705 to 1,226 lines and `passes/range/` from 6,814 to 7,417. Range operations went from 16 to 15,
and program operations from 63 to 61.

## Issues that fell out

- [#697](https://github.com/PREDICT-EPFL/scaly/issues/697): partly in the rebuild, where the interior-point solver went from 75 one-step loops to
  45. The follow-up writes the body of every loop known to take one step in its place.
- [#694](https://github.com/PREDICT-EPFL/scaly/issues/694): in the rebuild, a product of two sparse matrices follows `.scalar()`, and the small
  triple product runs 15 times faster. The follow-up warns with the operations that a hint left as loops.
- [#613](https://github.com/PREDICT-EPFL/scaly/issues/613): in the follow-up. Known zeros are stated only at sums, inputs and values stored outside
  the loop that reads them, there is no size threshold, and a statement that does not fold is dropped instead of tested at run time.
- [#692](https://github.com/PREDICT-EPFL/scaly/issues/692): the right-hand side of the example (2 masses, horizon 10) takes 824 multiply-adds
  instead of 2,816. The issue is still open.
- [#619](https://github.com/PREDICT-EPFL/scaly/issues/619): rows filled by several stores join a loop as one result.
- [#74](https://github.com/PREDICT-EPFL/scaly/issues/74): the buffers of a call no longer overlap, which it was waiting for. The 4x4 tile still
  loops over its rows.
- [#492](https://github.com/PREDICT-EPFL/scaly/issues/492): partly. Lanes are built last and the width cap is gone, but a target
  description is not there.

Not started: [#605](https://github.com/PREDICT-EPFL/scaly/issues/605),
[#695](https://github.com/PREDICT-EPFL/scaly/issues/695), [#696](https://github.com/PREDICT-EPFL/scaly/issues/696).

## Results

Run time divided by that of `main`, so smaller is faster. Each figure is the geometric mean over problem families, each family
weighted once. "Held out" cells were not run until the design was frozen.

| | cells | Radxa, prototype | Radxa, rebuild | Mac, prototype | Mac, rebuild |
|---|---|---|---|---|---|
| Used during the work, solvers and derivatives | 30 | 0.83 | **0.73** | 0.80 | **0.64** |
| Used during the work, with the six small kernels | 36 | 0.88 | **0.65** | 0.86 | **0.63** |
| Held out | 12 | 0.87 | **0.78** | 0.84 | **0.69** |

The first row is the fair summary. In the second, one kernel (`micro_triple/scalar`, 0.07 and 0.09) weighs a lot, because `main` ignores `.scalar()` on it.

Where the rebuild does not win:

- **The safety filter on the Radxa** runs in 0.54, 0.38 and 0.44 of `main` for the three sizes, and the prototype in 0.49, 0.34 and 0.40.
  It is the problem the prototype was tuned on. On the Mac the rebuild wins by 5 to 12%.
- **No gain over `main`** (within 3%): `npmpc_decoder/hess` on the Radxa, and the Hessians of `npmpc`, `race_cars` and `unbumpercars` on the
  Mac. `unbumpercars/hess/4` was measured at both 1.00 and 1.06 on the Mac with unchanged C.
- **Generating the C takes longer on some solvers.** Over the 49 problems the total is 1.01 of `main` and the geometric mean 1.06.
  The interior-point solver takes 1.4 times as long, and a Cholesky factorization of size 32 takes 0.17 s instead of 0.03 s,
  because it is written out as about 2,000 separate writes before unread entries are dropped.

| Divided by `main` | Prototype | Rebuild |
|---|---|---|
| Size of the generated C, 36 programs | 1.12 | 0.93 |
| Time of the C compiler | 0.99 | 0.95 to 0.99 |
| Size of the machine code for a Cortex-A53, 36 programs | 0.90 | 0.83 |
| Stack and workspace together | 1.00 | 0.92 |

| Source | `main` | Prototype | Rebuild |
|---|---|---|---|
| Lines in `src/scaly` | 32,948 | 36,753 | 32,993 |
| Passes on the program dialect | 8 | | 7 |
| Range and program operations | 16 and 63 | | 15 and 61 |
| Tuned constants | about 18 | | about 15 |

The count is even because what was deleted paid for what was added, not because little changed: about 2,650 lines came and as many went.

**Correctness.** The full suite passes (6,071 tests). Some tests pinned behaviour that was dropped on purpose, and were changed to check the new
one. More than 8,000 random programs agree with NumPy, most of them bit for bit, and 1,300 give the same bytes as on `main`. An independent final review found
two wrong results that the suite had missed, both in the conditions on statements. They had one cause: a test was recognised by the shape of a
store. Each statement now has exactly one test, and both cases are tests. Held-out `shot_nipm/21` is not counted above: its solve ends with an error status on all three compilers.

<details><summary>Every cell</summary>

| Cell | Radxa, prototype | Radxa, rebuild | Mac, prototype | Mac, rebuild |
|---|---|---|---|---|
| chain/hess/3 (held out) | 1.00 | 0.68 | 1.01 | 0.48 |
| chain/hess/5 | 1.00 | 0.59 | 1.00 | 0.50 |
| chain/hess/9 (held out) | 0.99 | 0.75 | 0.99 | 0.54 |
| chain/jac/3 (held out) | 1.00 | 0.95 | 1.00 | 0.86 |
| chain/jac/5 | 1.00 | 0.98 | 1.00 | 0.55 |
| chain/jac/9 (held out) | 1.00 | 0.66 | 1.00 | 0.55 |
| cholesky/factor/16 | 1.00 | 0.77 | 1.01 | 0.93 |
| cholesky/factor/32 | 1.00 | 0.62 | 1.01 | 0.55 |
| cholesky/factor/4 | 1.00 | 0.80 | 1.00 | 0.90 |
| micro_gram/product/24 | 1.00 | 0.51 | 1.00 | 0.81 |
| micro_outer/product/5 | 0.99 | 0.53 | 1.00 | 0.82 |
| micro_panel/factor/8 | 1.00 | 0.83 | 1.00 | 0.88 |
| micro_tile/product/32 | 1.00 | 0.64 | 0.98 | 0.61 |
| micro_triple/product/12 | 1.00 | 0.70 | 0.99 | 0.78 |
| micro_triple/scalar/12 | 1.00 | 0.07 | 0.99 | 0.09 |
| npmpc/hess/12 | 0.99 | 0.84 | 0.98 | 0.98 |
| npmpc/hess/6 | 1.00 | 0.86 | 0.99 | 0.99 |
| npmpc/jac/12 | 0.98 | 0.89 | 1.01 | 0.79 |
| npmpc/jac/6 | 1.00 | 0.89 | 0.99 | 0.78 |
| npmpc_decoder/hess/64 | 0.98 | 1.00 | 1.00 | 0.93 |
| npmpc_decoder/jac/64 | 1.00 | 0.89 | 1.00 | 0.84 |
| oscillating_masses/solve_dense/10 | 0.96 | 0.84 | 0.98 | 0.81 |
| oscillating_masses/solve_dense/20 | 0.95 | 0.90 | 0.94 | 0.85 |
| oscillating_masses/solve_dense/3 | 0.81 | 0.71 | 0.82 | 0.66 |
| oscillating_masses/solve_multistage/10 | 0.68 | 0.65 | 0.56 | 0.47 |
| oscillating_masses/solve_multistage/20 | 0.70 | 0.70 | 0.55 | 0.45 |
| oscillating_masses/solve_multistage/3 | 0.72 | 0.62 | 0.69 | 0.64 |
| oscillating_masses/solve_sparse/10 | 0.85 | 0.61 | 0.70 | 0.45 |
| oscillating_masses/solve_sparse/20 | 0.86 | 0.68 | 0.67 | 0.48 |
| oscillating_masses/solve_sparse/3 | 0.85 | 0.56 | 0.84 | 0.53 |
| piqp_random_mpc/solve_multistage/4 (held out) | 0.65 | 0.60 | 0.72 | 0.66 |
| quadcopter_tracking/solve_multistage/10 | 0.69 | 0.64 | 0.65 | 0.57 |
| race_cars/hess/10 | 1.00 | 0.93 | 1.01 | 0.99 |
| race_cars/hess/25 (held out) | 1.00 | 0.90 | 0.99 | 1.01 |
| race_cars/hess/5 (held out) | 1.00 | 0.91 | 1.01 | 1.00 |
| race_cars/jac/10 | 1.00 | 0.96 | 1.01 | 0.84 |
| race_cars/jac/25 (held out) | 1.00 | 0.96 | 1.00 | 0.88 |
| race_cars/jac/5 (held out) | 1.00 | 0.97 | 1.03 | 0.90 |
| shot_nipm/solve/20 | 0.91 | 0.71 | 0.79 | 0.46 |
| tinympc_random/solve/10 | 0.78 | 0.68 | 0.56 | 0.43 |
| tinympc_random/solve/15 (held out) | 0.86 | 0.77 | 0.58 | 0.42 |
| tinympc_random/solve/6 | 0.72 | 0.66 | 0.79 | 0.69 |
| tinympc_safety_filter/solve/10 | 0.49 | 0.54 | 0.50 | 0.45 |
| tinympc_safety_filter/solve/20 | 0.34 | 0.38 | 0.27 | 0.26 |
| tinympc_safety_filter/solve/30 | 0.40 | 0.44 | 0.31 | 0.27 |
| unbumpercars/hess/2 (held out) | 0.93 | 0.89 | 1.01 | 1.00 |
| unbumpercars/hess/3 | 0.87 | 0.83 | 1.00 | 1.00 |
| unbumpercars/hess/4 (held out) | 0.88 | 0.84 | 0.98 | 1.06 |

</details>

Medians of repeated runs, one core. Radxa Zero 3W: Cortex-A55 with the clock governor at `performance`, zig's clang. Mac: Apple's clang with `-mcpu=native`.

## Where the ideas came from

Three architectures were proposed by independent agents, each with a small working trial, and each criticised the others.

- **Demand on values, storage last** (Fable). The frame that was chosen. Its proposal to make scan bodies ranges of the parent
  graph was not: it needs a cyclic value. Extending the nested body gives the same result in 300 lines.
- **Specialize as one operation, and state legality once** (Astra). Kept. Astra also found that demand must join all results of
  a call: otherwise a call guarded for one result leaves another unwritten. Its general "place" operation with a model of memory
  traffic was withdrawn by its author.
- **Drop the range dialect and work on loops** (Neon). Rejected on its own evidence, and withdrawn. Kept from it: build lanes
  last, keep sums in registers by default, compute four outputs together.

## What the next rule would cost

A rule about values is now a function over stores, with no question about memory. Checking the first entry of each test before
any loop, the prototype's rule B, is six lines. Three kinds of change are still expensive:

- **Conditions.** `demand.py` is the newest file and held both late bugs. Change it only with new random programs running, `uv run pytest -m slow tests/fuzz`.
- **The cost of a value** is computed by four functions with four purposes.
- **The number of lanes** is stored in three layers, so running float32 in twice as many lanes touches all of them.

## What we would do differently

- **Profile before designing.** The last gap on the Mac had been put down to storage for a day. A profile took ten minutes and
  pointed at maxima.
- **Build the random tester first.** Random programs whose values are small multiples of powers of two never round, so NumPy
  must agree bit for bit. It found two crashes that 6,400 tests missed. Two wrong-result bugs were also missed by the twelve
  quick benchmark cells and caught by the derivative tests.
- **Never recognise a node by its shape.** Two wrong results came from it on this branch, in the newest file, after a design that set out to avoid it.
- **Test that an optimization happens.** A wrong filter once turned all fusion off and every test passed.
- **Look for the statement that makes a rule unnecessary.** For maxima, the width cap and the in-place proof, the gain came from
  deleting a promise or an estimate, not from a better rule.

## Decisions

Settled on 2026-12-25:

- **Callers promise that buffers do not overlap** (`restrict`, #74). Results may overlap neither the inputs nor each other, so
  `step(x, u, x)` from C is no longer allowed. The user guide and the generated header say so, and debug builds check it.
- **A maximum of two zeros may return either zero**, and which one depends on the machine: `maximum(0.0, -0.0)` is `0.0` on ARM
  and `-0.0` on x86.
- **The `in_place=` keyword is gone.** It had become an assertion that changed no generated code, and it could be refused at four
  lanes though accepted at one. Loops share the storage of their carries whenever that is safe.
- **This branch is polished and merged as one change**, after the random tester, instead of being rebuilt in steps on `main`.

Open:

1. **Does the generated C state its rounding?** Fused multiply-adds are left to the C compiler today, so results can differ in
   the last bits between compilers. `#pragma STDC FP_CONTRACT OFF` would fix that at some cost in speed.
2. **May the order of a sum depend on the size budget?** It does on `main` too: a five-term sum is written out in order, or is a
   loop with partial sums, depending on how much else is written out.
3. **Vector lanes always use the full width**, except in outputs computed together when the target is not known, which use registers of four lanes.
4. **Who picks block sizes.** Decision 14 of the roadmap leaves them to the author. The compiler
   computes enough independent outputs together to fill eight registers, and nothing larger.

The branch departs from the roadmap in the last point, and from `range_ir_2026_12_02/design.md` in having no scatter-add operation, no
separate in-place proof, and one more step between scheduling and storage.

## x86 without an x86 machine

On 2026-12-26 the branch was studied on the Mac for the width x86 uses. Every earlier measurement had used two lanes and Clang.

- **Results.** The suite passes with GCC 16. The benchmark programs agree with their references as AVX2 programs under Rosetta,
  which needs `ROSETTA_ADVERTISE_AVX=1`, except `shot_nipm/solve/21`, which does not converge on `main` either. Random programs agree with NumPy at four and eight lanes.
- **Estimates.** qemu counted how often each block of machine code runs, and llvm-mca priced the blocks for Zen 4. On 49 programs
  timed on the Radxa board, the same method was off by 14% on a typical program and correlated at 0.90 with the clock. At four
  lanes it puts the branch at 0.75 of the time of `main` with GCC 13 and 0.69 with Clang 20, on 47 of the programs.
- **What it found.** The schedule emitted four scalar sums and relied on the C compiler to merge them. That works at two lanes.
  At four, a 24x24 Gram product took twice the instructions of `main`. Contiguous outputs now run in lanes, in two or four registers.
- **GCC 13 vectorizes the wrong loop** of four scalar sums: it transposes the operand and adds in order. Turning its loop vectorizer off
  fixes that product but slows others by up to 31%, so it stays on.
- **The model's blind spot.** llvm-mca assumes that a load never waits for an earlier store, or that it always does. Products that `main`
  accumulates in memory depend on which: with GCC 13, the 4x32x4 product is estimated at 2.0 times `main` one way and 0.26 the other.
  The figures above are from the first assumption, the less favourable one. The second gives 0.56 and 0.53.
- **Not covered:** differences below about 15%, and the speed of eight lanes, since neither Rosetta nor qemu runs AVX-512. The timings below cover them. By default
  Scaly uses eight lanes on a few processors only, such as Zen 5. la015 is a Zen 4 and uses four.

## Timed on x86

Run time divided by that of `main` on hosted GitHub machines, 48 programs, geometric mean over families. `main` against itself gives 1.00.
`shot_nipm/solve/21` is left out because it does not converge there with either compiler.

| Machine | Compiler | Lanes of `main` | Lanes here | Time |
|---|---|--:|--:|--:|
| Intel Xeon 6975P-C | GCC 15.2 | 8 | 8 | 0.62 |
| Intel Xeon 6975P-C | Clang 22 | 8 | 8 | 0.65 |
| AMD EPYC 9V45 (Zen 5) | GCC 13.3 | 8 | 4 | 0.66 |
| Intel Xeon 8573C | GCC 13.3 | 4 | 4 | 0.76 |
| Intel Xeon 8573C | Clang 20 | 4 | 4 | 0.73 |

GCC before 13.4 and from 14.0 to 14.2 gets a shuffle of AVX-512 wrong, so Scaly now leaves AVX-512 off with them. With four lanes against eight, seven programs are
slower, by up to 25%. On the Xeon the dense PIQP solver on the oscillating masses is slower with GCC, by 25% at horizon 20 and 9% at horizon
10, and faster with Clang. Why is not known.

The last two rows turn AVX-512 off with `SCALY_AVX512=0`, which is what la015 uses, and agree with the estimates of 0.75 and 0.69. Two machines gave the same figures.
Solvers and derivatives alone (39 programs) take 0.70 with GCC and 0.72 with Clang. With GCC 13 these are slower: `micro_tile/product/32` at 3.9, for the reason given
above and in the range of [#74](https://github.com/PREDICT-EPFL/scaly/issues/74), `cholesky/factor/32` at 1.30, the dense PIQP solver at 1.17 and 1.21 for horizons 10 and 20,
`npmpc_decoder/hess/64` at 1.05 to 1.07 and `unbumpercars/hess/4` at 1.04. With Clang 20, `cholesky/factor/16` is at 1.15 and `micro_panel/factor/8` at 1.06.

**Since then**, sums computed together are written as vector registers in the C, so no compiler has to find them. A group fills four
registers with 16 columns of one row, 8 columns of two rows or 4 columns of four rows. Timed on 2026-12-27 at four lanes on an Intel
Xeon 8573C and an AMD EPYC 9V74, 60 programs take 0.60 of the time of `main` before the rebuild with GCC 13 and 0.65 to 0.66 with Clang 20.
With GCC 13, `micro_tile/product/32` is at 0.38, `cholesky/factor/32` at 0.62 and 0.54, and the dense PIQP solver at 0.83 to 0.86 for
horizons 10 and 20. All three had the same cause. Still slower than before the rebuild are `micro_product/product/64512012` at 1.17 to 1.26
with both compilers, whose loops are interchanged instead of grouped (what the remaining gap comes from was not isolated), and four programs whose time this change leaves alone:
`unbumpercars/hess/4` at 1.19 with GCC on the EPYC, `npmpc_decoder/hess/64` at 1.05 with GCC, `micro_panel/factor/8` at 1.06 and 1.37 with Clang, and
`cholesky/factor/16` at 1.14 with Clang on the Xeon.

## One rule for sums

On 2026-12-28 the choices made for products were replaced ([#741](https://github.com/PREDICT-EPFL/scaly/issues/741)). The rebuild had made
products with a transposed operand, and products with few columns, up to 3.5 times slower than before it.

- **The rule.** Neighbouring sums run together until they fill eight registers, and rows fill a group that has registers left. Lanes that read
  entries apart copy the operand first when at least 32 outputs use the copy, the output of four groups. Both statements are about how operands are read and how large they are.
- **What it deleted.** The interchange of loops for the cache with its estimate of the L1 size, the copy of a scalar operand, and the cap of four registers.
- **What it rewrote.** A sum inside another sum or a test is stored first, so that it can be grouped, unless the array would be larger than what the sum reads.
  Lanes take the last loop when its outputs read neighbouring entries, and otherwise leave it to a group.
- **Why eight registers.** Eight is a budget, not a promise: with two lanes a register of four is split, so a group holds 16 registers there. A core starts two multiply-adds per cycle and each takes four, so fewer sums leave it waiting. Eight sums, the shared operand and one loaded entry fit
  in the 16 registers of AVX2.
- **Clang unrolled such a loop once more**, ran out of registers and passed one sum through memory on every turn, which held back the whole loop. The renderer now turns
  unrolling off for loops with eight vector sums, for Clang only. GCC does not unroll them.
- **Lanes of 8** fill their registers when the target is known. When it is not, a register has four lanes, because on two-lane targets each is split in two.
- **Tried and dropped.** Swapping the two outer loops, so that a group runs over rows of the copied operand, gained up to 45% on a few large products and lost up to 60% on
  others at four lanes. Four sums per group for scalar sums was slower everywhere. A copy that pays off after 16 outputs measured the same as after 32.
- **Known losses.** On two-lane Apple cores with operands beyond the L1 cache, a 64x512x64 product takes 1.44 times as long as with the interchange, and 1x512x64 takes 1.50. Panels sized
  for the cache are left to the author (Decision 14).
- **Rows 4096 bytes apart.** On an AMD EPYC 9V74 (Zen 4), a product of 12x512 by 512x64 mapped over a batch takes 1.3 to 1.4 times as long as with groups of four rows, with GCC and Clang. Its rows of
  512 doubles start 4096 bytes apart, so they share the same L1 sets. With 500 or 496 terms the same product takes 0.8 to 0.9 of the time, and so does the 512 case on Zen 5 and Intel.
- **A test that stops early keeps its sums inside.** `max(...) <= limit` becomes a loop that stops at the first entry that fails. Storing its product first computes every entry, which made the dense PIQP solver
  at horizon 3 1 to 3% slower.

Timed on hosted machines with GCC 13.3 and Clang 20, time divided by that of the compiler before the rebuild. Every product takes less time, or the same within 2%:

| Product | GCC, 4 lanes | Clang, 4 lanes | Clang, 8 lanes |
|---|--:|--:|--:|
| 32x64 by 64x32 | 0.35 to 0.44 | 0.40 to 0.79 | 0.50 to 0.55 |
| 64x128 by 128x64 | 0.29 to 0.51 | 0.65 to 0.80 | 0.66 to 0.71 |
| 32x128 by 128x4 | 0.57 to 0.60 | 0.65 to 0.74 | 0.65 to 0.95 |
| 32x64 by (32x64)ᵀ | 0.71 to 0.74 | 0.68 to 0.77 | 0.92 to 0.94 |
| 64x128 by (64x128)ᵀ | 0.66 to 0.67 | 0.63 to 0.69 | 0.88 to 0.92 |
| 32x128 by (4x128)ᵀ | 0.99 to 1.02 | 1.00 to 1.01 | 0.69 |

Four lanes are an Intel Xeon 6975P-C and an AMD EPYC 9V74 (with Clang also an EPYC 7763, with GCC also an EPYC 9V45, which is Zen 5), eight lanes that Xeon and a Xeon Platinum 8573C. la015 was not timed. The last product has four columns, so one pass
computes all of it both before and after.

## Tried and dropped: decide which entries are stored in one place

`rangeify` chooses the entries of a stored value from its readers, and `demand.py` cuts stores again later. tinygrad's
[rangeify rewrite](https://github.com/tinygrad/tinygrad/pull/19548) does such cuts in one late pass. [#704](https://github.com/PREDICT-EPFL/scaly/pull/704) tried the same:
store every value whole, then cut it. Do not try it again without an answer to the first point.

- **`rangeify` builds index tables, so it must know the entries first.** Two slices of three entries from the sums of a sparse matrix with four stored values and 16 million rows
  need a table of 16 million rows, and no longer compile. tinygrad has no such tables.
- **A cut works on listed entries, up to 65,536 of them.** Two small slices of the sine of a 512x512 matrix computed 262,144 sines instead of 15.
- **It lost speed in several places**, each needing a rule of its own: 50% on the Hessian of the guarded chain of masses, 9% on the interior-point solver, and twice the work
  for two readers of the same half of a value.
- **It saved almost no code**, and the C was no faster overall.

## What the reviews changed

- **A long sum in a called function stays a loop.** Writing it out used to be limited only by the 4,096 operations of a function, so a
  maximum over 2,000 entries became 64 kB of C that GCC 15 took seconds to compile. A sum now has at most 256 terms when it is
  written out, because each term waits for the one before. The interior-point solver is 2% faster for it.
- **The entry copies a call only within that budget.** Before, three callers that transposed the argument of one 32x32 function gave three copies of it.
- **A product under a condition is skipped too.** The schedule marks a product before conditions are placed, and marked stores were passed over.
- **AVX-512 depends on the compiler that builds the code.** The first check ran one shuffle with the default compiler while probing the
  processor, which said nothing about another compiler. It is now a rule per GCC version, beside the two others.
- **Constant seed assembly.** At the time of the rebuild, assembling weighted seeds from their nonzero terms cut the index tables
  from 19 kB to 3 kB for 30 overlapping stages. The 400-stage race-car Hessian used 346 kB of caller workspace with the rule,
  307 kB on the then-current main, and 269 kB without the rule. The stage formation follow-up measured 0 B of caller workspace
  with both the current and earlier seed policies. The overlap case still uses 2,877 B of tables against 19,308 B with the earlier
  policy, so the nonzero-term assembly stays. [PR #757](https://github.com/PREDICT-EPFL/scaly/pull/757)

## Known limit: C compile time of long straight-line functions

`restrict` lets a C compiler group stores that it had to keep apart before. GCC 12 and 13 are slow at this when they tune for a
Neoverse N2: the first derivatives of a 40x8x40 product, written out as 1,600 sums, take over a minute instead of 9 s without
`restrict`. GCC 14 takes 24 s, and GCC 13 for x86 takes 8 s, as on `main`. The remedy would be to keep such a product as a loop.

## Before it merges

1. Measure on la015, where both sides use four lanes.
2. Rewrite the commits as a series a reviewer can follow, one pass at a time.

Done: the random tester is on `main`, in `tests/fuzz/`, and debug builds check that the caller's buffers do not overlap.

The renderer has three rules about the target that were measured only on ARM: `restrict`, the maximum instruction, and keeping clang from
vectorizing across loops already written in blocks (needed by one benchmark on the Mac). Switch each off in turn on la015 and keep what matters there.
