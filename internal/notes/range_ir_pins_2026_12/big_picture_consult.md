# Big-picture consult on issue #571's open pins

Asked 2026-12-05 at `8f5a529e`, before asking the maintainer, about example 1's C size and lowering
time, example 6's line target, and any overfit in part C. Reviewer: the big-picture reviewer, high effort.
Verdict: `fix-here`.

## Findings

1. `fix-here`. After part C, the PIQP C grew by 460–495 KB over A2 (15 sparse: 1,297,767 bytes against
   the default's 504,262). `_vectorize` marks every unnested dense `max`/`min` reduction with
   `length >= 2 * width` (PIQP's 60- and 79-element masked infinity norms) as `VECTOR`, because it checks
   `eligible()` on the body only. `bufferize.py`'s `partial_reduce` then emits about 3.2 KB of scalar C
   per site: accumulators, index tracking and NaN-preserving branches, not SIMD. About 106–112 such
   sites, plus 69 vector `SELECT` helpers (about 88 KB). The default lowering emits none.
2. `fix-here`. `scalarize` sets `scalar_kernel = g.sparse`, true whenever any input or output is
   sparse, even for callees that stay rolled. A call site then inlines and partially evaluates a sparse
   callee when `small or callee.scalar_kernel`, overriding `small=False` in large callers. At N = 15,
   `eval_P_x` (nnz 98) is unrolled and inlined into `kkt_solve`, its support variant and four times
   into the kernel, about 184 KB. `scalarize` spends 8.9 s there. This is why 15 sparse is the only case
   above 2× and larger than 40 sparse. Set `scalar_kernel` only when a graph actually scalarized, and
   do not let it force-inline into large callers.
3. `update-downstream`. With 1 and 2 fixed, about 100–130 KB remains (40 dense in A2: 618,910 against
   492,815). About 80 KB belongs to #561: 538 copy loops against 126, 179 zero-trip loops, passthrough
   copies. The rest is `_support` variants duplicating inlined carried and cond bodies
   (`factor_kkt_16_raw` and its support variant differ by 8 bytes). #562 has no pin for outlining
   them, so name an owner: #562 or a new issue.
4. `update-downstream`. The 2,800–3,200 line target is unreachable without removing pinned features:
   #570 added 191 lines after the issue was written, coverage is 97%, and #582 grows `bufferize.py`
   by 471 lines. Real duplication is about 250–350 lines: the two partial evaluators in `scalarize.py`
   (`_Evaluator` and `expand`/`fold_value`/`read`), duplicated box tabulation and affine-box inversion
   across `rangeify.py`, `symbolic.py`, `scalarize.py` and `inline_stores.py`, and `split()` plus
   `place_invariants()` in `schedule.py` repeating `ending_ranges` staging. Drop the pin and do the
   unification after #561 and #562.
5. `update-downstream`. `stage_read`'s eight-lane rule accepts any power-of-two stride, even 2 or 4
   elements inside one cache line; a byte-stride floor fixes it, or #492 takes the threshold. `auto`
   keeps four accumulators and never stages at eight lanes until #492. #582 edits `expand.py`
   (`enters_loop`, a fill-mode `at < 0` skip), which this branch replaces with `scalarize.py`, and this
   branch edits `bufferize.py` (`outer_reduction`, `reduction_axis`), which #582 rewrites.

## Final big-picture review

At `1a1248f4`, verdict `fix-here`. Findings 1 and 2 were fixed in `c1e75195` and `0739f4d2`.

1. `fix-here`. Nested cond branches reset `scalarize`'s budget and count calls and carried loops as free, so
   PIQP's `refinement_yes` still unrolled `eval_P_x` and `eval_A_xn_and_AT_xt` (about 37 KB per
   `kkt_solve` variant at N = 15 sparse), and `refinement_no` unrolled 296 passthrough copies.
2. `fix-here`. The extrema split guard applied to `Dense` domains only; `Compressed` and `Carried` extrema
   still split into scalar accumulators with index tracking.
3. `update-downstream`. `place_invariants` and the two-pass `split` in `schedule.py` restage what
   `ending_ranges` should own; delinearizing before `ending_ranges` should move them out, and the design
   note should say so.
4. `update-downstream`. Boundaries with #561 (PR #582 edits `expand.py`, which this branch deletes; in-place
   carry safety belongs after `scalarize`), #562 (no pin for outlining carried and cond bodies, though
   `test_stage_code_is_the_same_at_every_horizon` points to it) and #492 (the hardcoded thresholds:
   scalarization growth and work limits, `stage_read` reuse and stride, portable `auto` at four lanes).
5. `update-downstream`. Complexity and output trajectory: after #582 the Range IR passes and dialect would
   be about as long as the legacy passes they retire, and Unbumpercars under Range IR emits 67% more C,
   5.3× the constant-table bytes, a 49% larger executable and a 38% larger workspace, and takes 45% longer
   to generate and compile. #562's pre-cutover sweep should check source size, constant tables,
   executable size, workspace and compile time.
