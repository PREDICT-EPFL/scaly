# Journal: Pi Zero 2 W compiler study

Checkpoint file. Newest entries at the bottom. A new session starts here, then reads `brief.md`
and the `astra/round*.md` notes.

## Standing facts

- Host: bestiav2 (macOS). Worktree branch `ted/pi-zero-compiler-experiment`, baseline main `365713a7`.
- Board: Raspberry Pi Zero 2 W, `ubuntu@10.55.0.2` over USB-NCM (laptop side `en12`, 10.55.0.1).
  `ssh -i /Users/tudoroancea/dev/scaly-boards/keys/boards_ed25519 -o IdentitiesOnly=yes -o IdentityAgent=none -o BatchMode=yes -o UserKnownHostsFile=benchmarks/results/pi_zero_2026-12-21/known_hosts ubuntu@10.55.0.2`
- Agents: Fable coordinates. Astra (`gpt-6.3-astra`, high) is the thinking partner, one continuing
  thread, notes in `astra/`. Sol (`gpt-6.2-sol`, xhigh, priority) and Opus (`claude-opus-5-5`, high)
  take bounded implementation tasks only.
- Nothing is pushed, merged or published. No tracker changes.

## 2026-12-21

- 18:19 Card identified: `disk6`, built-in SDXC reader, SanDisk `SDSR64G` 63.86 GB, serial
  `0xca96c6ed`, one Linux partition at 4 MiB (another board's image, not usable for the Pi).
- 18:25 Ubuntu Server 24.04.5 `arm64+raspi` downloaded to `internal/scratch/pi_zero_setup_2026-12-21/`,
  `.xz` checksum matches Ubuntu's `SHA256SUMS`. `README.md` of scaly-boards lists a cached
  `images/ubuntu-24.04.5-raspi.img` that no longer exists there.
- 18:27 Flashed with `flash.sh` (identity rechecked inside the script). Read-back: the root
  partition is byte-identical; 406,593 bytes differ, all inside the FAT boot partition, written by
  macOS when it auto-mounted it (`.fseventsd`, `.Spotlight-V100`). The script's own read-back
  check died on a pipe error (`head` closing the pipe under `pipefail`); verified separately.
- 18:32 Boot files edited as in `rpi_zero_2w_setup.md` (stock copies in `stock/`), card ejected.
- 18:3x Both pilot cases pass the laptop smoke
  (`tinympc_safety_filter/solve/scaly`, `oscillating_masses/solve/scaly_multistage:10`).
- Astra round 1 (`astra/round1.md`): test stopping tests and reductions first, then state traffic,
  then factorization; copy count in the compiler report overstates TinyMPC copies (counts the
  iteration cap). Round 2 asked: design of the attribution run.
- Sol task 1: board timing harness in `benchmarks/board/` (generate, compile, C harness, resumable
  batches, check, analyze).
- Card moved to the Pi by Ted, Pi answers ping.
- Board up (first boot 170 s, cloud-init done). Inventory in `board_inventory/first_boot.txt`:
  Pi Zero 2 W Rev 1.0, 4 x Cortex-A53, L1d 32K 4-way, L1i 32K 2-way, L2 512K shared, `ondemand`
  600 to 1000 MHz in 100 MHz steps, one frequency policy for all four cores (sampling 10 ms,
  up threshold 95), 409 MB RAM (250 available), 512 MB swap unused, 45 to 46 C, `throttled=0x0`,
  `perf_event_paranoid=4` and no `perf` binary, so no hardware counters without changing a system
  setting. Board clock is wrong (no RTC, no network): board timestamps are not wall time.
- Do not read `/sys/devices/platform/soc/soc:firmware/get_throttled`: it logs a kernel WARNING.
  Use `vcgencmd get_throttled`.
- Timing stability (`stability/ramp.c`, 20,000 repeats of a fixed 187 microsecond workload pinned
  to cpu3): minimum 187,187 ns, median 187,240 ns, p90 199,948 ns, p99 233,073 ns. The clock
  ticks in 52 ns steps (19.2 MHz) and the median equals the minimum to one tick. Time scales
  exactly with frequency: the first samples ran at 900 MHz and took 208,0xx ns = 187,2xx x 10/9.
  So operating-system noise is a tail, not a shift; the risks are the frequency step and code
  layout, and a block not at 1000 MHz is off by a clean 10% or more and must be discarded.
- Probe `probes/maxabs/` (first board measurement of a hypothesis; kernel-level, not a solver
  score). TinyMPC's stopping test reduces `max(abs(a - b))` over 80, 38, 80 and 38 doubles every
  iteration, emitted as `acc = (acc != acc || v < acc) ? acc : v`, which clang 21 cannot
  vectorize (16 `fabd`/`fcmp`/`fccmp`/`fcsel` groups in a serial chain). On the Pi, pinned:

  | spelling | n = 80 | n = 38 |
  |---|---:|---:|
  | chain, as emitted today | 714.8 ns | 359.4 ns |
  | `__builtin_elementwise_maximum` (IEEE maximum, propagates NaN, vectorizes to `fmax`) | 355.7 ns | 196.3 ns |
  | C99 `fmax` (ignores NaN, not equivalent) | 671.9 ns | 352.1 ns |
  | early-exit predicate `all(abs(a - b) < t)`, worst case (all pass) | 827.1 ns | 407.0 ns |

  The chain costs about 9 cycles per entry. `maximum` halves it, not more: NEON on two doubles
  buys little on this core. The early-exit predicate is slower than the chain when every entry
  passes, so it only pays if the test usually fails early. `__builtin_fmaximum` does not exist in
  clang 21; `__builtin_elementwise_maximum` does. Difference in meaning: a +0/-0 tie.
  Per TinyMPC iteration the four reductions cost about 2.15 microseconds today; whether that
  matters depends on the time per iteration, which the baseline run will give.
- Sol task 1 done: `benchmarks/board/` (committed locally as "Add disposable board timing tools
  for the Pi Zero study"). Commands: `uv run benchmarks/board/board.py generate|compile|plan|push|start|status|pull|check|analyze`.
  Frozen baseline C: `generated/pilot/`. Baseline executables: `builds/base/`, padded `builds/base-pad400/`.
  Generation settings recorded in each cell's `meta.json`: GNU C, two-lane vectors, scalar libm,
  65,536-byte frame budget, no reciprocal transforms; `-O3 -fno-math-errno -mcpu=cortex_a53 -static`.
- First board solve times (smoke, block medians): TinyMPC 101.3 / 88.0 / 74.7 microseconds for
  samples 0 / 1 / 2 (15 / 13 / 11 iterations) = 6.75 microseconds per iteration. PIQP 1.81 ms.
  The four stopping reductions (2.15 microseconds per iteration, from the probe) are therefore
  about 32% of TinyMPC time.
- Misleading measurement, fixed: frequency read by the shell around each process says 800 to
  900 MHz for blocks that ran at full speed, because the board is idle when the shell reads it.
  The harness now reads `scaling_cur_freq` itself after warm-up and after the timed calls.
- Astra round 2 (`astra/round2.md`): attribute time with a timer-signal sampler on the unchanged
  kernel plus a logical trace from a rewritten copy of the C; in the NumPy reference the fourth
  TinyMPC stopping test fails at flat index 0 in 35 of 36 non-final iterations. Sol task 2
  (running): build both, write `attribution/README.md`.
- Running on the board: `noise-aa` (base against base) then `noise-layout` (base against
  base-pad400), 40 pairs per sample, 64 calls per block, 500 ms warm-up.
- Queued behind them with `queue.sh`: hand-edited diagnostic TinyMPC variants from
  `probes/hand_tinympc/make_variants.py`: `tiny-max` (reductions through
  `__builtin_elementwise_maximum`), `tiny-probe` (test the first two entries of each of the four
  tests before the full reductions), `tiny-probe-max` (both). All pass `Sample.check` natively.
  Laptop ratios 1.65x to 1.96x, not evidence for the board. Diagnostic only; not a compiler rule yet.
- Astra round 3 asked: state the stopping-test idea as a general compiler rule, split into
  (A) vectorizable NaN-propagating max/min emission and (B) predicate rewrite, with counterexamples.
- Astra round 3 (`astra/round3.md`): make rule B the pilot rule (probe the first two entries of
  every test in an AND of `[c *] max(abs(f)) < t` tests before the full reductions; lives in
  `bufferize.py`; stored Boolean stays bit-identical). Rule A (vectorizable maximum) only for a max
  of absolute values that feeds nothing but a comparison, because Scaly's reduction keeps the last
  zero's sign and the first NaN, which the IEEE builtin does not. PIQP: all explicit extrema are
  about 14% of 1.81 ms by entry count, so reductions give at most about 1.05x to 1.07x there; no
  single 30% lead yet; next bets are guarding certificate work and repeated factor work.
  Predictions recorded before the board runs: Astra 1.17x max, 1.37x probe, 1.39x both;
  Fable 1.19x, 1.40x, 1.42x.
- Sol task 3 (running): implement rule B behind an off-by-default switch, tests first, byte-identical
  C with the switch off, then generate and compile variant `rule-b`. No board contact.
- Board schedule: `noise-layout` runs until about 19:45, then Sol's attribution profiles (2 to 3
  minutes), then `queue.sh hand-tiny-max hand-tiny-probe hand-tiny-probe-max` (not started yet;
  start it when Sol's attribution task reports the board free).
- Noise floor (`batches/noise-aa`, `batches/noise-layout`; 40 pairs per sample, 64 calls per
  block, all 640 blocks at 1000 MHz by the in-process reading, all outputs pass, 46 to 59 C):

  | sample | base / base | base-pad400 / base | block-median spread |
  |---|---|---|---|
  | TinyMPC 0 | 1.00001 [0.9996, 1.0005] | 0.99987 [0.9995, 1.0000] | 0.05% |
  | TinyMPC 1 | 0.99971 [0.9994, 1.0001] | 1.00000 [0.9994, 1.0000] | 0.06% |
  | TinyMPC 2 | 1.00001 [1.0000, 1.0007] | 1.00000 [1.0000, 1.0003] | 0.07% or less |
  | PIQP | 0.99566 [0.9921, 0.9978] | 0.99945 [0.9960, 1.0034] | about 1%, with slow blocks |

  TinyMPC: floor about 0.1%; a 400-byte code shift changes nothing measurable. PIQP: the
  baseline-against-itself interval excludes 1, so the bootstrap interval understates the error;
  treat anything under 1% on PIQP as unresolved. About one PIQP block in eight is 8 to 15% slow,
  in runs of two to four consecutive blocks (blocks 33 to 36, 61 to 62, 74 to 75 of `noise-aa`),
  which points at something else running on the board for a few seconds (shared 512 KB L2), not
  at the block itself. TinyMPC does not react (it lives in L1). The pair median is robust to it.
- The `involuntary_switches` flag fires on about 80% of blocks (kernel threads on the pinned
  core), so "pairs without observed disturbance" is not a usable subset. Wanted instead: busy
  time of the other three cores during the block, from `/proc/stat`.
- Correction: blocks take about 1.3 s each, not 5 s. I had misjudged elapsed time; the board uptime shows it.
- Sol task 2 done: `attribution/README.md` (sampler + decision trace; tools committed locally).
  Sampler overhead 4.3 to 4.6% at 6.5 and 7.9 ms periods (26% at about 1 kHz), 3:1 calibration passes.
  TinyMPC input 0 shares: backward pass 27.4%, stopping tests 21.9%, forward 15.5%, clipping
  12.5%, dual update 9.7%, slack selection 6.4%, unknown 5.2%. The four reductions cost 1.43 to
  1.48 microseconds per iteration in place, not the 2.15 the standalone probe gave: **a standalone
  kernel overstated the in-place cost by 45%**, so the "32% of TinyMPC" above is wrong; 21 to 22%.
  PIQP shares: solves and direction recovery 27.1%, residuals and stopping 19.1%, scaling and
  assembly 14.6%, certificates and selection 11.6%, factorization 7.7%; extrema cross-cut 15.8%.
  PIQP trace: 8 stopping visits, 7 steps, 8 factorizations, no refinement; both infeasibility
  certificates could be skipped by a cheap guard on all 8 visits.
- Sol task 3 done: rule B committed locally ("Experiment: probe two entries of each test before
  an AND of max-abs threshold reductions"), switch `SCALY_EXP_PROBE_THRESHOLDS=1`, 20 tests, full
  suite 6,059 passed, C byte-identical with the switch off, PIQP C unchanged with it on.
  Variant `rule-b` generated and built.
- Running on the board through `queue.sh` (log `batches/queue_1.log`): `rule-b-1` (base against
  rule-b, 40 pairs), then `hand-tiny-probe`, `hand-tiny-max`, `hand-tiny-probe-max` (20 pairs each).
- Astra round 4 asked: next two TinyMPC rules after B (scan carries, row peeling, loop fusion,
  hoisting the `done` select), the certificate guard rule for PIQP, whether 2x on PIQP is
  plausible, and the merged tooling ranking.
- Astra round 4 (`astra/round4.md`). Corrections: sampled compare instructions with no source
  line feed the reduction selects, so the TinyMPC reductions are about 26% of solve time (1.75
  microseconds per iteration), and PIQP extrema about 19.5%. My standalone probe (2.15) is then
  23% high, and its frequency was never verified, so the earlier "isolation overstates by 45%"
  claim is withdrawn: unresolved. Forecast for rule B now 1.27x to 1.30x (Astra), about 1.25x (Fable).
  Next TinyMPC rules, by expected payoff in points of original solve time: scan carries in locals
  (6 to 10), fusing clip with the dual updates (4 to 7); row peeling and skipping the `done`
  copies under 1 point each. TinyMPC ceiling with those: 1.47x to 1.64x, no supported route to 2x.
  PIQP: guard the certificates (8 to 9 points), then scaling and assembly, solves, residuals
  (2 to 4 each); working target 1.2x to 1.3x.
- Sol task 4 (running, laptop only): hand-edited headroom variants `t-carry`, `t-fuse`,
  `t-skipcopy`, `t-all` (over rule-B C) and `p-guard` (over baseline PIQP C) in
  `probes/headroom/`, byte-identity checks, disassembly evidence, planned batches; plus the
  corrected attribution table with line-less compares.
- **First measured compiler rule: rule B on the board** (`batches/rule-b-1`, 40 pairs per sample,
  all blocks at 1000 MHz, all outputs pass the case's check and hash-equal to baseline):

  | sample | rule-b / base (95% interval) | speedup |
  |---|---|---:|
  | TinyMPC 0 (15 iterations) | 0.7718 [0.7717, 0.7722] | 1.296x |
  | TinyMPC 1 (13 iterations) | 0.7756 [0.7751, 0.7756] | 1.289x |
  | TinyMPC 2 (11 iterations) | 0.7788 [0.7785, 0.7795] | 1.284x |
  | PIQP (C unchanged by the rule) | 0.9966 [0.9927, 0.9988] | inside the 1% floor |

  TinyMPC family 1.290x; score over the two families (geometric mean) 1.138x.
  Costs: TinyMPC kernel text 8,676 to 8,900 bytes (+2.6%), stack 3,640 to 3,656 bytes, C source
  28,218 to 28,804 bytes, generation 103 to 105 ms. Forecasts: Astra 1.27x to 1.30x after the
  compare correction (1.37x before), Fable 1.25x (1.40x before).
- Misleading measurement: `build.json` compile times are not usable (Zig caches compilations;
  the 450 KB PIQP kernel "compiles" in 45 ms). Compile-time comparison needs a cold cache.
- Hand-edited stopping-test diagnostics on the board (`batches/hand-tiny-*`, 20 pairs per sample,
  outputs pass and hash-equal; TinyMPC only, against the unedited C):

  | variant | speedup (samples 0 / 1 / 2) | family |
  |---|---|---:|
  | `tiny-probe` (hand version of rule B) | 1.298 / 1.293 / 1.286 | 1.292x |
  | `tiny-max` (`__builtin_elementwise_maximum`, rule A by hand) | 1.144 / 1.144 / 1.144 | 1.144x |
  | `tiny-probe-max` (both) | 1.308 / 1.305 / 1.300 | 1.304x |

  The compiler's rule B (1.290x) reproduces the hand-edited probe (1.292x). Rule A alone would
  give 1.14x, which matches halving a 26% share, so Astra's compare correction is confirmed by
  an independent measurement. On top of B, A adds under 1% (only the final iteration scans), so
  rule A is not worth its semantic risk for TinyMPC; it stays a candidate only for returned
  norms and for PIQP's extrema. Predictions were 1.17x / 1.37x / 1.39x (Astra) and
  1.19x / 1.40x / 1.42x (Fable): both right on A, both high on B.
- Sol task 4 done (`probes/headroom/`): variants `t-carry`, `t-fuse`, `t-skipcopy`, `t-all`
  (over rule-B TinyMPC C) and `p-guard` (over baseline PIQP C), all byte-identical natively, also
  on a 500-iteration TinyMPC input and an infeasible PIQP input (primal certificate path; dual
  untested). With carries in locals Clang vectorizes both scans (855 to 304 and 665 to 217
  executed instructions per scan). Corrected attribution table added to `attribution/README.md`
  (reductions 25 to 26% of TinyMPC, 19.5% of PIQP). Batches `headroom-*` running through
  `queue.sh` (log `batches/queue_2.log`).
- Ted asked to consult `gemini-4-neon` (Antigravity) for optimization ideas and a north-star C.
  Task running, laptop only: `probes/north_star/` with TinyMPC `ns-exact` (byte-identical) and
  `ns-relaxed` (within the case's check), PIQP hot regions `ns-piqp`, a ranked idea list, and
  planned batches `north-star-*` for me to run.
- **Headroom on the board** (`batches/headroom-*`; hand-edited C, diagnostic, byte-identical
  outputs; TinyMPC variants against the rule-B build, 40 pairs; PIQP against baseline, 60 pairs):

  | variant | speedup over its parent | note |
  |---|---:|---|
  | `t-carry` (scan carries in locals) | 1.315x | Astra predicted 6 to 10 points; saved about 18.6, Clang vectorizes the scans |
  | `t-fuse` (clip fused with dual update) | 1.063x | about 4.6 points, bottom of the predicted range |
  | `t-skipcopy` (`if (!done)` around two copies) | 1.053x | predicted half a point; about 3.9. Mechanism not yet understood |
  | `t-all` (the three together) | 1.5425x | more than the product 1.472 |
  | `p-guard` (certificates under a scalar guard) | 1.105x | 0.9049 [0.9036, 0.9089] |

  TinyMPC with rule B and all three hand edits: 1.290 x 1.5425 = **1.99x over baseline**.
  If all became rules the two-family score would be sqrt(1.99 x 1.105) = 1.48x.
- Sol task 5 (running, laptop only): rule C, scan carries in locals, switch
  `SCALY_EXP_LOCAL_CARRIES=1`, target `t-carry`; will plan batch `rule-bc-1` (rule-b against rule-bc).
- Astra round 5 asked: why `t-skipcopy` and `t-all` beat the predictions, specs for rule D
  (conditional whole-array copy) and rule F (fusion), the smallest form of the PIQP guard as a
  compiler rule (E, intended for Opus), and whether anything structural changes the PIQP picture.
- Astra round 5 (`astra/round5.md`). The three TinyMPC edits are additive in time, not
  superadditive (0.7588 + 0.9402 + 0.9494 - 2 = 0.6484 predicted, 0.6462 measured). `t-skipcopy`
  is not about the skipped copy: `select(done, old, new)` makes the copy's source address vary per
  iteration, so Clang emits 16 pairwise overlap checks and nine fallback branches every iteration
  (195 instructions against 84). Order: rule D (conditional full overwrite with an identity arm,
  `bufferize.run`, Sol, expected 1.07x on top of B+C), rule E (guard a contiguous group of private
  producers at scheduled-Range level, Opus, target 1.105x on PIQP), then rule F (fuse clip with
  dual update, Sol, expected 1.09x). Forecast with B, C, D as rules: 1.82x on TinyMPC; with F 1.99x.
  PIQP forecast stays 1.2x to 1.25x; the structural bet is propagating static block and triangle
  masks through assembly, products and solves.
- Opus task 1 (running, own worktree, laptop only): rule E, switch `SCALY_EXP_GUARD_PRODUCERS=1`.
  It commits in its checkout; integrate by cherry-pick, then generate and build the variant here.
- When Sol's rule-C task reports: review, commit, queue `rule-bc-1`, then send the rule-D spec
  (round5.md section 2) to the same Sol thread, then rule F.
- **Rule C delivered by Sol and committed locally** ("Experiment: keep small scan carries in
  scalar locals instead of a two-slot ring", switch `SCALY_EXP_LOCAL_CARRIES=1`). Scans with a
  scalar-only body and at most eight float carry lanes; the proof matches the parity-slot loads
  and stores after sharing. TinyMPC kernel text matches the hand-edited `t-carry` byte for byte
  (8,980 bytes against 8,900 for B alone; scans 855 to 304 and 665 to 217 instructions). PIQP
  also changes: the six-lane forward and backward banded solves are promoted (text 180,492 to
  180,188); the 36-lane factorization carry is over the limit. Checks: 13 new tests with two
  mutations, full suite switches off 6,072 passed / 32 skipped / 13 xfailed, range suite
  switches on 923 passed; I re-ran the three range test files (75 passed, 1 xfailed).
  Fragile part per Sol: address recognition expects parity-slot base plus constant lane offset.
- Board: `queue.sh rule-bc-1 rule-bc-base` running (log `batches/queue_3.log`): rule-bc against
  rule-b (seed 401) and against the frozen baseline `base` (seed 402), 40 pairs each.
- Sol continues in the same thread on rule D (switch `SCALY_EXP_GUARD_IDENTITY_COPIES=1`,
  builds `rule-bcd`, plans `rule-bcd-1` against `rule-bc`, seed 501). Uncommitted in this
  checkout until I review it.
- **Neon's north-star study delivered** (`probes/north_star/README.md`, variants `ns-exact`,
  `ns-relaxed` over `t-parent`, `ns-piqp` over `p-parent`; laptop only, nothing tracked touched).
  Native checks: `ns-exact` and `ns-piqp` byte-identical (also 500-iteration cap, non-zero xref,
  primal-infeasible PIQP input), `ns-relaxed` within 1e-15 on samples with the same iteration
  counts. Claims from instruction counts only: executed instructions per TinyMPC iteration 2,784
  (rule B) / 1,549 (`t-all`) / 1,120 (`ns-exact`) / 912 (`ns-relaxed`); PIQP kernel text 180,492
  to 127,256 bytes. Claims worth checking as compiler defects: the 6x6 Cholesky emitted twice
  per block in `factor_kkt_21_raw` (pilot lines 5377-5411 against 5426-5456), full instead of
  lower-triangle assembly, piecewise loops with `/6` and `%6` not split, 11x to 16x unrolled
  extrema loops against a 32 KB instruction cache. Projected: TinyMPC 3.3-3.8x exact over the
  frozen baseline, PIQP 1.35-1.45x from `ns-piqp` alone.
- Board: `queue.sh north-star-ns-exact north-star-ns-relaxed north-star-ns-piqp` chained behind
  queue 3 (log `batches/queue_4.log`).
- Astra round 6 asked (before any of these numbers): predictions for rule-bc on PIQP and for the
  three north-star batches, an attack on Neon's exactness claims (fmax on fabs and non-zero
  clamps, guarded step-length minimum, skipped result stores and buffer swap, duplicated
  Cholesky), which ideas are general rules, and what tooling would have surfaced the duplicated
  factorization.
- Fable's predictions, written before results: rule-bc against rule-b TinyMPC 1.31x (same text
  as `t-carry`), PIQP 1.01-1.03x. `ns-exact` against `t-parent` 2.1x (instruction ratio 2.49,
  discounted by the 0.86 that `t-all` showed between instruction ratio and time ratio),
  `ns-relaxed` 2.5x, `ns-piqp` 1.25x.
- **Rule C on the board** (`batches/rule-bc-1`, rule-bc against rule-b, 40 pairs, all outputs
  pass): TinyMPC 0.7581 / 0.7603 / 0.7619 (family 0.7603, **1.315x**, equal to the hand-edited
  `t-carry`); PIQP 0.9894 [0.9844, 0.9962] (**1.011x**; base against base was 0.9957
  [0.9921, 0.9978], so this is at the edge of what the PIQP floor resolves). Two-family
  1.153x over rule B. Predictions for PIQP: Astra 1.005x, Fable 1.01-1.03x. Two PIQP pairs
  (20, 21) carried a `swap_change` flag for the first time; board had 228 MB available and 1 MB
  of swap in use afterwards, `throttled=0x0`, 58.5 C.
- **Astra round 6** (`astra/round6.md`, written before the numbers). Predictions: PIQP B+C
  1.005x, `ns-exact` 2.21x, `ns-relaxed` 2.62x, `ns-piqp` 1.30x over their parents.
  - Duplicate Cholesky confirmed and located: Expr, Rangeify, scheduling all have 6 square roots
    and 39 divisions per block; `bufferize.share` only names common values within consecutive
    store runs, and two zero-fill loops for the padded carry split the run between the status
    and the first Schur store, so it becomes 11 roots and 54 divisions (`astra/factor-share.txt`).
    Fix for Sol: move independent constant-fill loops ahead of the preceding scalar store run
    when disjointness is proved on resolved buffers (rule G).
  - Neon's exactness claims narrowed: `fabs` settles the signed-zero tie, but a returned vector
    reduction can pick a different NaN payload, and hardware maximum quiets a signaling NaN;
    safe first for comparison-only uses, Boolean casts and proved clamps. The guarded
    step-length minimum has a concrete signed-zero counterexample (`astra/round6-native.txt`
    line 14); its filtering argument otherwise holds. Skipping the trajectory stores is sound
    here given cap, initial-state and aliasing conditions.
  - Keep the eight-lane limit (the 36-lane factor carry already updates in place and has vector
    nests that stop C anyway).
  - Order: finish D, E, F; the fill-motion fix when bufferize has one owner; then PIQP items 4
    and 5 together (demanded coordinates through private temporaries, static piece splitting,
    diagonal fusion). Neon's items 9 and 10 stay diagnostic. General-rule PIQP forecast raised
    to 1.30-1.40x.
  - Tooling: a per-callee inspection view with distinct expensive nodes per pass and the first
    statement that separates them ("share 6 -> 11 roots across two fills"), and written against
    demanded coordinates of small private buffers ("15 unwitnessed entries of 36").
- **Rule D delivered by Sol and committed locally** ("Experiment: branch around a conditional
  whole-array copy whose other arm is the destination", switch
  `SCALY_EXP_GUARD_IDENTITY_COPIES=1`, `identity_copy` in `bufferize.py`). TinyMPC: one
  `if (!done)` around both slack copies; Clang hoists the two overlap checks out of the
  iteration loop; the path from the probe failure through both copies is 81 instructions (196
  for B+C, 84 for `t-skipcopy`); kernel text 8,980 to 8,388 bytes. PIQP C, header and text
  unchanged. Requires the flag to live in a compiler-owned buffer (caller pointers could alias)
  and at least 16 elements. Six tests with mutations; full suite switches off 6,078 passed /
  32 skipped / 13 xfailed; range suite switches on 929 passed; I re-ran the three rule test
  files (39 passed). All eight switch combinations render.
- Board queue order: queue 3 (`rule-bc-1`, `rule-bc-base`), queue 4 (three north-star batches),
  queue 5 (`rule-bcd-1` seed 501, `rule-bcd-base` seed 502). Later queues wait on the previous
  queue's process id; a pattern-based wait matched its own command line once and was replaced.
- Sol continues in the same thread: rule F (clip and dual fusion, builds `rule-bcdf`, plans
  `rule-bcdf-1` seed 601), then rule G (share across constant fills, switch
  `SCALY_EXP_SHARE_ACROSS_FILLS=1`, builds `rule-g`, plans `rule-g-1` against `base`, 60 pairs,
  seed 701).
- **Rule B+C against the frozen baseline** (`batches/rule-bc-base`, 40 pairs, outputs pass):
  TinyMPC 0.5856 / 0.5897 / 0.5939 (family 0.5897, **1.696x**, product of the separate steps
  1.290 x 1.315 = 1.696); PIQP 1.0019 [0.9993, 1.0043] (**no resolved change**; the 1.011x
  against rule B was inside the floor, so rule C's PIQP effect is reported as under 1%).
  Two-family score **1.301x**.
- **North-star variants on the board** (`batches/north-star-*`; hand-written C, diagnostic, not
  score; all blocks pass the output check; `ns-exact` and `ns-piqp` hash-equal to their parents
  on the board; 0 failed blocks):

  | variant | parent | ratio (samples) | speedup over parent | over frozen baseline |
  |---|---|---|---:|---:|
  | `ns-exact` | `t-parent` (rule B) | 0.3588 / 0.3611 / 0.3644 | **2.767x** | 3.57x (78.5 to 28.0 us on sample 0) |
  | `ns-relaxed` | `t-parent` | 0.3174 / 0.3198 / 0.3236 | **3.122x** | 4.03x (24.8 us) |
  | `ns-piqp` | `p-parent` (baseline) | 0.7228 [0.7208, 0.7244] | **1.384x** | 1.384x (1.831 to 1.325 ms) |

  Predictions: Neon 2.5-2.9x / 3.1-3.6x / 1.35-1.45x (all three inside its ranges); Astra
  2.21x / 2.62x / 1.30x; Fable 2.1x / 2.5x / 1.25x. The discount I took from `t-all` (time
  ratio 0.86 of instruction ratio) was wrong in direction: `ns-exact` runs 2.49x fewer
  instructions and is 2.77x faster, so the removed instructions were costlier than average
  (stores, reloads, spills). Stack: `ns-exact` 5,088 bytes against 3,656 (+39%, would trip the
  10% memory flag if it were a rule).
  With these as upper marks the two-family headroom is sqrt(3.57 x 1.384 x guard) and the 2x
  aim is reachable only if most of the TinyMPC north star becomes general rules.
- Neon follow-up (running, laptop only): leave-one-out ablations of `ns-exact` (`nsx-no-*`,
  planned against `ns-exact`, 20 pairs) and `ns-piqp` (`nsp-no-*`, 40 pairs), answers to
  Astra's signed-zero, NaN-payload and empty-reduction objections, and an optional exact
  second-tier `ns-piqp2`.
- Astra round 7 asked: why both forecasts were low on `ns-exact` and a calibrated cost model
  with a number per ablation; the shortest ordered list of general rules from 1.48x toward the
  2.3x the north stars allow; which third robotics task tests generality hardest.
- **Rule E delivered by Opus** in its own checkout
  (`/Users/tudoroancea/.t3/worktrees/scaly/ted-97726462-2862304357e346f6`, one commit on top of
  the attribution commit, "Experiment: run a group of pure private producers under one scalar
  if", switch `SCALY_EXP_GUARD_PRODUCERS=1`). Not yet cherry-picked here: Sol has uncommitted
  rule-F edits in `bufferize.py`; integrate when that file is quiet.
  - Fires on PIQP (16-statement certificate group, C lines 7360-7462 of the guarded file), not
    on TinyMPC. Switch off: both cells byte-identical to the pilot (I re-checked with `diff`).
  - Departures from round 5: escape check by the select conditions each outside read sits
    under, guard condition = AND of the cheap common conditions, ANDed with the OR of each
    flag's cheap necessary conditions; skipped path stores false flags and 0.0 norms.
  - Evidence: 12 tests exact against NumPy; 5 of 7 mutations caught, 2 are no-ops here;
    native hashes equal on the benchmark and the primal-infeasible input; JIT runs bit-identical
    off/on on a primal-infeasible and a **dual-infeasible** input (the gap left by the hand
    variant) and match reference PIQP to 7e-13; full suite switches off 6,071 passed / 32
    skipped / 13 xfailed; PIQP integration tests switch on 51 passed.
  - Counterexample found by Opus: a dual-infeasible input made with an infinite bound changes
    the problem structure, the bufferizer then shares certificate buffers in place, and the
    rule (correctly) does not fire. So the rule depends on buffer sharing, which depends on
    problem structure.
  - Opus's view on ownership: keep the switch only to measure; a production version should be
    laziness at the expression level (a `cond` or lazy `where` around the certificate), not a
    pattern match after scheduling.
  - Cost: PIQP C +766 bytes, +9 lines; analysis 7.9 ms per PIQP generation.
- `generated/rule-e` copied from Opus's `generated/final-on` (only E on), built as `rule-e`;
  batch `rule-e-1` (against `base`, 60 pairs, seed 801, 480 blocks; the TinyMPC cells are
  identical code and serve as one more base-against-base run) queued as queue 6.
- **Rule D on the board** (`batches/rule-bcd-1`, rule-bcd against rule-bc, 40 pairs, outputs
  pass): TinyMPC 0.9324 / 0.9327 / 0.9330 (family 0.9327, **1.072x**; Astra expected 1.07x, the
  hand edit gave 1.053x over B alone); PIQP 1.0023 (identical code, one more null comparison).
- **Astra round 7** (`astra/round7.md`): per-iteration slope of `ns-exact` is 1,712 cycles plus
  2,367 per solve (5,000 for rule B, 3,190 for `t-all`, 1,501 relaxed). Against `t-all` the
  arithmetic count barely moves (715 to 711 two-double instructions); vector loads go 440 to
  249 and stores 312 to 136 per iteration (5,872 fewer bytes moved) and the clamp chains stop
  being serial; cycles per instruction 2.08 to 1.55. Ablation forecasts (time relative to
  `ns-exact`): no-fuse-back 1.15, no-fuse-fwd 1.29, no-minmax 1.11, no-skip 1.06, no-swap
  1.11, no-pack 1.04, no-unroll-cap 1.18. Order to fund: (1) fusion across fixed-trip scans,
  forward consumers first, (2) safe extrema and Boolean reductions, (3) static domain splitting
  and register-resident dot accumulators, (4) continuation specialisation only if needed.
  PIQP B+C stays unresolved (sign flips between batches on identical binaries).
- **Third task frozen before any timing: quadcopter tracking** (the OSQP example in the brief:
  12 states, 4 inputs, horizon 10, box constraints). Reporting role, fixed now: it enters as a
  third equally weighted family; I report the two-pilot score and the three-family score side
  by side, with unchanged-baseline C against the full rule set, whatever the result. Astra's
  bet: settled hover slows down under rule B. At 1x on the third family, 3.57x and 1.50x on the
  pilots would give only 1.75x overall. A second Sol (own worktree) builds the benchmark
  family: PIQP multistage cell and a TinyMPC cell on the same data, three samples chosen by rule
  from a replay (reference step, settled hover, active bound), OSQP as host reference in a
  throwaway environment, baseline byte-identity against the frozen revision, no timing, no
  changes under `src/` or to the solvers.
- **Rules F and G delivered by Sol and committed locally** (one commit: "Experiment: fuse a
  clip store with its dual update, and share work across constant fills").
  - F (`SCALY_EXP_FUSE_CLIP_DUAL=1`): TinyMPC state prefix, state suffix and control update
    each become one two-lane nest; the temporary sum array is gone; affected static
    instructions 276 to 109 (state) and 259 to 206 (control); kernel text 8,388 to 7,300
    bytes; PIQP unchanged. It relies on caller-owned inputs, outputs and workspace being
    disjoint (a contract, not a proof). About 250 lines for one ADMM-shaped pattern: the least
    general rule so far.
  - G (`SCALY_EXP_SHARE_ACROSS_FILLS=1`): moves the two private padding fills ahead of the
    status store in Range bufferization; per factor block 11 to 6 square roots and 54 to 39
    lane divisions at Program level and in the Cortex-A53 assembly; PIQP text 180,492 to
    180,188; TinyMPC unchanged.
  - Checks: full suite switches off 6,088 passed / 32 skipped / 13 xfailed; range suite all
    switches on 940 passed; all 32 combinations give distinct cache artifacts; I re-ran the
    five rule test files (50 passed).
- Board queue 7 (behind `rule-e-1`): `rule-bcdf-1` (seed 601), `rule-bcdf-base` (seed 602),
  `rule-g-1` (against `base`, 60 pairs, seed 701).
- Sol (same thread) next: integrate Opus's rule E into this checkout uncommitted, build
  `rule-all` (B to G) and plan `rule-all-base` (60 pairs, seed 901); then rule H, fusion of
  stage-local work into fixed-trip scans (`SCALY_EXP_FUSE_INTO_SCANS=1`, forward first, plan
  `rule-h-1` against `rule-all`, seed 1001).
- **Rules B+C+D against the frozen baseline** (`batches/rule-bcd-base`, 40 pairs, outputs
  pass): TinyMPC family 0.5500 (**1.818x**; Astra's round-5 forecast for B, C, D as rules was
  1.82x); PIQP 1.0029 (no resolved change). Two-family score **1.346x**.
- **Third task delivered by the second Sol** (worktree
  `/Users/tudoroancea/.t3/worktrees/scaly/ted-e22af072-b9658acb309d4043`, one commit "Add the
  quadcopter tracking benchmark" on top of the rule-D commit; scripts and README in
  `third_task/`). Not yet cherry-picked here (the first Sol is integrating rule E in this
  checkout).
  - Scored cell `quadcopter_tracking/solve/scaly_multistage:10` (generated PIQP, exact OSQP
    example data, terminal weight = stage weight). Samples by rule from one 64-step replay:
    step 2 (first solve after the yaw step, 7 iterations), step 1 (hover, 6), step 33 (first
    descent step with input and state bounds active, 6). Agrees with OSQP 1.1.3 to 7e-8 and
    with upstream multistage PIQP. Switches-off C and headers byte-identical to the frozen
    baseline revision with the problem file added. C 497,365 bytes, kernel text 144,032, stack
    35,576.
  - **Rules B, C, D change nothing in this cell** (byte-identical C on and off). The
    12-element scan carries exceed rule C's eight-lane limit.
  - TinyMPC cell on the same data **fails the solve gate**: with the solver's defaults
    (penalty 0.1, tolerances 1e-3, cap 1,000) the active-bound sample hits the cap with a state
    consensus residual of 0.097 and misses OSQP by 0.4. Sol stopped instead of tuning; the
    candidate lives in `third_task/candidate/`. The other two samples pass (88 iterations and
    1 iteration). On it, B and D fire, C does not (12 lanes). Two-entry prefix of the first test
    passes 88/88, 1/1, 1,000/1,000 visits; the full four-test probe passes 1/88, 1/1, 249/1,000.
  - Consequence for the score, fixed before timing: the third family is the PIQP cell. As of
    now only E and G can move it. The TinyMPC cell is measured as an unscored diagnostic of
    rule transfer (the same Sol prepares `quadt-rules-1`, `quadt-probe-1` and, for the PIQP
    cell, `quad-g-1` in its own worktree).
- Second Sol's follow-up (its worktree, overlay uncommitted there; runbook in its
  `quadcopter-follow-up/README.md`): on the quadcopter TinyMPC diagnostic, B guards all four
  reductions, D guards both slack copies, **F fuses only the input update** (its clip matcher
  needs scalar constant bounds; the state bounds are table loads), C does not fire (12 lanes).
  Text: 13,476 off, 13,764 B only, 13,428 B+C+D+F. On the scored quadcopter PIQP cell **rule G
  changes nothing** (C, header and kernel object byte-identical; no duplicated roots there), so
  `quad-g-1` is not run. Outputs byte-identical across variants natively and under QEMU.
- Board queue 8 (run from the second Sol's worktree with copies of `queue.sh`, `board.sh`,
  `known_hosts`; log in that worktree's `batches/queue_8.log`): `quadt-rules-1` (seed 1101) and
  `quadt-probe-1` (seed 1102), 20 pairs, 16 calls per block. Unscored diagnostics.
- **Neon's ablations delivered** (`probes/north_star/make_ablations.py`, README lines 215-370;
  laptop only). Seven leave-one-out TinyMPC variants against `ns-exact` (20 pairs, seeds
  5211-5217), six PIQP variants against `ns-piqp` (40 pairs, seeds 5301-5306), and a second
  tier `ns-piqp2` against `ns-piqp` (60 pairs, seed 5310). All byte-exact natively.
  Predictions before the board (candidate / parent):

  | batch | Neon | Astra |
  |---|---:|---:|
  | `nsx-no-fuse-back` | 1.24 | 1.15 |
  | `nsx-no-fuse-fwd` | 1.27 | 1.29 |
  | `nsx-no-minmax` | 1.09 | 1.11 |
  | `nsx-no-skip` | 1.10 | 1.06 |
  | `nsx-no-swap` | 1.09 | 1.11 |
  | `nsx-no-pack` | 1.00 | 1.04 |
  | `nsx-no-unroll-cap` | 1.23 | 1.18 |
  | `nsp-no-extrema` | 1.160 | - |
  | `nsp-no-triangle` | 1.065 | - |
  | `nsp-no-chol-share` | 1.033 | - |
  | `nsp-no-split` | 1.048 | - |
  | `nsp-no-steplen` | 1.050 | - |
  | `nsp-no-recovery` | 1.050 | - |
  | `ns-piqp2` | 0.81 | - |

  Without the unroll cap Clang unrolls nine times and adds 106 stack spills (text 4,444 to
  6,780). Exactness: Neon reproduced Astra's signed-zero counterexample and fixed the
  step-length helper (now 70 divisions against 2,724 in the parent on sample 0); reproduced
  the NaN lane swap on a returned norm (payload 0x222 instead of 0x111) and fixed it with a
  cold ordered replay when the result is NaN; all 15 rewritten Boolean reductions have
  positive static trip counts. `ns-piqp2` = `ns-piqp` + guard + both fixes + cold-path
  outlining and unroll caps (kernel text 126,320 to 82,064 bytes) + 31 fused length-60 sweeps
  + register-resident `eval_G`.
- Board queue 9 (behind queue 8): the fourteen ablation batches, log `batches/queue_9.log`.
- **Rule E on the board** (`batches/rule-e-1`, rule-e against base, 60 pairs, outputs pass):
  PIQP 0.9039 [0.9017, 0.9055] (**1.106x**; the hand variant `p-guard` gave 1.105x). TinyMPC
  (identical code in both arms) 1.000000 on all three samples, intervals within 0.07%: a
  fourth clean base-against-base run for that family.
- **Rule F on the board** (`batches/rule-bcdf-1`, rule-bcdf against rule-bcd, 40 pairs,
  outputs pass): TinyMPC 0.9173 / 0.9182 / 0.9193 (family 0.9182, **1.089x**; Astra expected
  1.09x); PIQP 0.9986 [0.9949, 1.0034] (identical code).
- **Sol delivered the rule-E integration and rule H; both committed locally** as two commits
  ("Experiment: run a group of pure private producers under one scalar if" applied from Sol's
  saved integration patch, then "Experiment: fuse stage-local work into fixed-trip scans").
  - Order in `_Bufferize.run()`: G moves statements, F pairs clip and update, H plans scan
    work, D finds identity copies, E looks for guard groups on the resulting order and skips
    statements F or D claimed. D's batching and E's adjacency depend on that order.
  - E integration: all 64 settings render both cells; all-off, E-only, B+C+D+F and G-only
    reproduce their frozen C byte for byte; 68 PIQP integration tests pass with E on.
  - H (`SCALY_EXP_FUSE_INTO_SCANS=1`), both directions. Forward: F's clip and update pairs
    move into the scan step and consume the emitted row at its offset; trajectory and clip
    stores are kept. Reverse: the two r and four q lanes are computed in the step at logical
    stage length-1-iteration; their private arrays are removed. Per continuing iteration
    (instructions / vector loads / vector stores): reverse including stage costs 582/241/79 to
    500/171/19 (`ns-exact` 520/166/18); forward including clip and dual 849/139/177 to
    742/82/177 (`ns-exact` 537/80/118, which also drops trajectory stores on continuation and
    unrolls two ways). Clang keeps the carries in registers, unrolls four ways, no stack
    references in either scan body. TinyMPC text 7,300 to 6,036 bytes, generated frame 6,362
    to 5,418. H does not fire in PIQP. Forward fusion depends on an F match; H assumes disjoint
    caller buffers. Ten tests, nine mutations caught; 128 settings render; full suite switches
    off 6,111 passed / 32 skipped / 13 xfailed; range suite all on 962 passed. I re-ran the
    seven rule test files (72 passed).
- **Third family, result fixed without a timing run:** quadcopter benchmark cherry-picked here
  ("Add the quadcopter tracking benchmark"). With all seven rules on, and with E, G, C and H
  singly, the generated C of `quadcopter_tracking/solve/scaly_multistage:10` is byte-identical
  to switches off (`cmp` on `generated/quad-base` against `generated/quad-all` and
  `quad-one-*`). The third family therefore scores exactly 1.000. Rule E not firing there is
  the structure dependence Opus warned about. Batch `quad-aa` (base against base, 10 pairs)
  only records its solve time and noise on the board.
  (Slip while checking: a first loop reused an existing output directory and compared stale
  files; redone with fresh directories.)
- Board queue 10 (behind queue 9): `rule-h-1` (rule-all against rule-h, seed 1001),
  `rule-h-base` (base against rule-h, seed 1002), `rule-all-base` (60 pairs, seed 901),
  `quad-aa`.
- Astra round 8 asked: what the third task says about the seven rules (keep, generalise or
  drop each), where the remaining effort goes (my reading: rules on what every PIQP problem
  compiles to move two of three families), why E does not fire on the quadcopter cell and
  whether laziness belongs in the solver source, the evidence needed to lift C's eight-lane
  limit and F's scalar-bound restriction, and predictions for H, rule-all, G and the
  quadcopter TinyMPC diagnostics.
- Sol (same thread) next: rule I, safe extrema and Boolean reductions as vector
  minimum/maximum with bounded unrolling (`SCALY_EXP_VECTOR_EXTREMA=1` plus an unroll
  sub-switch), under Astra's round-6 restrictions; builds `rule-i` and `quad-i`, plans
  `rule-i-1` (seed 1301), `quad-i-1` (seed 1302), `rule-i-nounroll-1` (seed 1303).
- **Rules B+C+D+F against the frozen baseline** (`batches/rule-bcdf-base`, 40 pairs, outputs
  pass): TinyMPC 0.5010 / 0.5050 / 0.5087 (family 0.5049, **1.980x**; Astra forecast 1.98x);
  PIQP 1.0003 [0.9974, 1.0033]. Two-family score 1.407x (before E, G, H).
- **Astra round 8** (`astra/round8.md`). Predictions: H 1.22x over rule-all on TinyMPC;
  rule-all against base 1.98x TinyMPC and 1.13x PIQP; G alone 1.02x; quadcopter TinyMPC
  diagnostic B+C+D+F 1.21 / 1.04 / 1.16 and B alone 1.18 / 0.99 / 1.13 (yaw / hover /
  descent).
  - Verdict on the rules: keep C, D, G (general lowering fixes; G's absence on the quadcopter
    cell is healthy, its 16- and 28-wide factors are outlined with status and factor together);
    keep B's short circuit but treat "two coordinates of every operand" as a cost guess; keep
    H's reverse producer fusion under a budget; retire F and forward H as separate matchers
    and generalise to pure same-coordinate producers and consumers with a proved stage map;
    replace E's contiguous-group heuristic in production by laziness in the solver source.
    Every declined rule should report one of: work absent, proof failed, cost limit.
  - Why E misses the quadcopter cell: two private unshared arrays are written in two pieces
    each by the bound unscaling, so the second destination is a store version. Dropping the
    four leading setup stores from the group makes the unchanged checker accept the remaining
    ten statements including both expensive calls (`astra/round8-guards.txt`).
  - H's remaining 205 forward instructions against `ns-exact`: 118 selects next to 118
    compares where the hand version has 118 min/max (safe extrema removes them), 49 extra
    store instructions (the trajectory, which the hand version drops on continuation), small
    rest.
  - PIQP order after extrema: E suffix, step-length minimum (lengths 62 and 73 on the
    quadcopter), register accumulators (check Clang first), lower-triangle demand and static
    pieces (144 Schur dots to 78 on the quadcopter), pointwise fusion at partition boundaries.
    Textual counts: 41 abs-max and six Boolean reductions in the quadcopter C, 62 and six in
    masses.
  - With H at 1.22x the three-family score would be about 1.40x; the two PIQP cells would
    need a geometric mean of 1.82x for 2x overall.
- Opus (same thread, own worktree moved to the current tip) asked for the E suffix change:
  longest eligible suffix after the last ineligible leading producer, all checks kept; builds
  `quad-e2` and `rule-e2` there; plus a paragraph on what expression-level laziness would need.
- **Rule G on the board** (`batches/rule-g-1`, rule-g against base, 60 pairs, outputs pass):
  PIQP 0.9811 [0.9801, 0.9836] (**1.019x**; Astra predicted 1.02x, Neon's ablation estimate
  for the same change was 1.033). TinyMPC identical code: 0.9995 / 1.0000 / 1.0000. Board
  after queue 7: `throttled=0x0`, 53.7 C, 227 MB available, 1 MB swap.
- **Quadcopter TinyMPC diagnostic on the board** (unscored; second Sol's worktree
  `batches/quadt-*`, 20 pairs, 16 calls, outputs pass and hash-equal; sample 0 takes 1.24 ms):

  | variant against switches off | yaw step (88 it.) | hover (1 it.) | descent (1,000 it., capped) |
  |---|---:|---:|---:|
  | B alone | 0.8271 (1.209x) | 1.0058 [0.9993, 1.0258] | 0.8685 (1.151x) |
  | B+C+D+F | 0.8444 (1.184x) | 0.9934 [0.9776, 1.0154] | 0.8849 (1.130x) |

  B transfers (the probe skips the four reductions on 87/88 and 751/1,000 visits) and costs
  nothing resolvable on the one-iteration hover (Astra's slowdown bet did not show). **D plus
  input-only F make this problem about 2% slower than B alone** (0.8444 against 0.8271 and
  0.8849 against 0.8685, intervals far apart): a measured slowdown from rules that helped the
  pilot. Astra had predicted the opposite order (1.21 / 1.04 / 1.16 for the set, 1.18 / 0.99 /
  1.13 for B). Which of D and F loses is not separated yet.
- **Rule I delivered by Sol and committed locally** ("Experiment: lower provably exact extrema
  and Boolean reductions to vector minimum and maximum"; `SCALY_EXP_VECTOR_EXTREMA=1`,
  sub-switch `SCALY_EXP_EXTREMA_NO_UNROLL=1`; legality in `bufferize.py`, rendering in
  `codegen/c.py`). **First rule to reach the quadcopter cell.**

  | cell | abs-max compared / replayed | Boolean min / max | clamp pairs | kernel text off / uncapped / capped | fcsel off to capped |
  |---|---:|---:|---:|---:|---:|
  | TinyMPC | 1 / 2 | 0 / 0 | 1 | 8,676 / 9,220 / 8,068 | 55 to 21 |
  | oscillating masses | 3 / 59 | 13 / 2 | 0 | 180,492 / 190,240 / 146,516 | 2,905 to 965 |
  | quadcopter | 2 / 38 | 10 / 2 | 0 | 144,032 / 155,800 / 139,888 | 1,528 to 928 |

  With H on, seven TinyMPC clamp pairs lower. Rejections recorded with reasons (operand
  containing another maximum, operand not provably quiet, zero or non-finite bounds, possible
  change of multiply-add contraction; 515 and 915 extrema with variable bounds are outside the
  clamp rule). Exactness: replay keeps the first NaN's payload and signaling bit (mutation
  without replay returns the later lane's payload); step-length ratio untouched. Native bytes
  equal to the frozen baselines on every sample, the primal-infeasible input and both
  NaN-injection inputs. 25 tests, 14 mutations caught; full suite switches off 6,138 passed /
  32 skipped / 13 xfailed; range suite all on 987 passed; 68 PIQP integration tests pass; the
  four Linux-only Cortex-A53 tests skip on macOS. I re-ran four rule test files (56 passed).
  Costs: C grows 453,423 to 480,196 bytes (masses), generation 5.9 to 6.6 s capped (two
  renders each, laptop).
- `generated/rule-all-i` = all eight rule switches plus the unroll cap, both pilots; built.
- Board queue 11 (behind queue 10): `rule-i-1` (I alone against base, 60 pairs, seed 1301),
  `quad-i-1` (40 pairs, seed 1302), `rule-all-i-base` (60 pairs, seed 1401),
  `rule-i-nounroll-1` (seed 1303).
- Sol (first thread) next: rule J, skip divisions in the guarded ratio minimum (step length)
  when they provably cannot lower the incumbent (`SCALY_EXP_GUARD_RATIO_MIN=1`; builds
  `rule-j`, `quad-j`; plans `rule-j-1` seed 1501, `quad-j-1` seed 1502).
- Second Sol next (own worktree, moved to the current tip): separate D from F on the
  quadcopter TinyMPC diagnostic (`quadt-bd`, `quadt-bf`, `quadt-bfh`, `quadt-bi`, `quadt-all`
  against `quadt-probe`, seeds 1111-1115), and test rule C's lane limit at 12 and 16 through an
  experimental override (`quadt-bc12`, `quadt-bc16`, seeds 1116-1117).
- Agents active now: Sol (rule J, shared checkout), second Sol (quadcopter diagnostics, own
  worktree), Opus (E suffix, own worktree). Astra and Neon idle. Board: queue 9 (ablations),
  then 10 (H, all rules, quadcopter baseline), then 11 (rule I and all rules with I).
- **Opus delivered the E suffix change** in its worktree (one commit on top of the quadcopter
  benchmark commit, "Experiment: let a producer guard start after its last member it cannot
  hold"; +22/-12 in rule E's functions only). Not cherry-picked yet: Sol has uncommitted rule-J
  edits in `bufferize.py` here.
  - Quadcopter cell: guard over 10 of 243 body statements including both expensive calls,
    same condition as on the masses; taken 0 of 8, 1 of 7 and 0 of 7 stopping visits on the
    three samples. Off and on bit-identical on the samples and on a primal-infeasible and a
    dual-infeasible quadcopter input (both match reference PIQP). Pilot cells byte-identical to
    `generated/rule-e/` (I re-checked with `cmp`).
  - Behaviour change: two former "must not fire" cases (a returned norm, a printing product)
    now guard the flag work after them while those run unconditionally; tests updated, print
    still happens once per evaluation.
  - 16 tests; one mutation survives because another check covers it. Full suite switches off
    6,117 passed / 32 skipped / 13 xfailed; PIQP integration with the switch on 51 passed.
  - Opus's reading on laziness in the solver source: main already lowers `sc.cond` to a C `if`
    around a separate arm procedure with an empty identity arm, so writing the certificate
    under `eligible` would be exact (keep PIQP's own comparisons for NaN) and free on the
    skipped path; the rare taken path pays about 200 pointer arguments and a field-by-field
    copy back. Not built: the study freezes the solver source.
- `generated/quad-e2` copied from Opus's worktree, built here; `quad-e2-1` (quad-base against
  quad-e2, 40 pairs, seed 1601) queued as queue 12.
- **Second Sol: D, F and the carry limit on the quadcopter TinyMPC diagnostic** (its worktree,
  `quadcopter-attribution/README.md`; outputs byte-equal natively and under emulation).
  - Executed instructions per continuing iteration (probe fails): B 6,997; B+D 6,936; B+F
    6,925; B+C+D+F 6,864. So the measured 2% slowdown comes with *fewer* instructions. Clang
    already guards the slack copies in B alone here, so D saves nothing and shifts the two scan
    entries from offset 0 to offsets 52 and 32 within their 64-byte lines (layout suspect). F
    saves 50 vector loads per iteration but puts the dual subtraction in the clip's dependent
    chain.
  - Carry limit: at 12 (and 16, identical binary) the backward scan is promoted, Clang keeps
    11 lanes in registers and spills the twelfth, and 70 two-lane fused multiply-adds become
    140 scalar ones: backward step 355 to 520 instructions, stack loads 148 to 226. A
    regression in instruction count; the forward scan keeps its ring. Local commit there:
    "Make the experimental scan lane limit configurable" (override default 8, used by C and H).
  - Planned against `quadt-probe`, 20 pairs: `quadt-bd-1`, `quadt-bf-1`, `quadt-bfh-1`,
    `quadt-bi-1`, `quadt-all-1`, `quadt-bc12-1` (seeds 1111-1116). `quadt-bc16` skipped
    (identical binary). Queued as queue 13 from that worktree.
- **Rule J delivered by Sol and committed locally** ("Experiment: skip divisions in a guarded
  ratio minimum that cannot lower the incumbent"; `SCALY_EXP_GUARD_RATIO_MIN=1`; legality in
  `bufferize.py`). Eight reductions matched in each PIQP cell, none in TinyMPC (C
  byte-identical). Ratio divisions per native solve: masses 2,724 to 410; quadcopter 3,161 /
  2,845 / 2,843 to 332 / 360 / 258. (The hand version reaches 70 by sharing a tighter
  incumbent across the pair; J keeps each accumulator independent.) Skip only when
  `s > round(d * (-a))`; ordered update kept for zero, negative or unordered incumbents.
  34 tests, 12 mutations caught, 16,384 native fuzz cases bit-equal; native bytes equal on all
  seven samples, the primal-infeasible input and both NaN-injection inputs; full suite
  switches off 6,172 passed / 32 skipped / 13 xfailed; range suite all on 1,021 passed. Sol's
  own verdict: a recognised idiom; production should be an explicit solver primitive with
  specified tie and NaN behaviour.
- **Integrated here by cherry-pick**: Opus's "Experiment: let a producer guard start after its
  last member it cannot hold" and the second Sol's "Make the experimental scan lane limit
  configurable". After integration: nine rule test files pass (135 tests), all switches off
  still reproduces `generated/pilot/` for both cells (`cmp`). The full suite was not re-run
  on the integrated tip (each piece ran it separately).
- **Final all-rules variants**: `generated/final` (pilots) and `generated/quad-final`, every
  switch on (B, C, D, E with suffix, F, G, H, I with the unroll cap, J; lane limit 8). Native
  check against `base` and `quad-base`: output hashes equal and `Sample.check` passes on all
  samples (16 and 12 blocks).
- Board queue 14 (behind queue 13): `final-base` (60 pairs, seed 1701), `quad-final-1`
  (60 pairs, seed 1702), `rule-j-1` (seed 1501), `quad-j-1` (seed 1502).
- Ablations so far (time relative to `ns-exact`; Neon / Astra predictions): no-fuse-back
  1.328 (1.24 / 1.15), no-fuse-fwd 1.339 (1.27 / 1.29), no-minmax 1.071 (1.09 / 1.11),
  no-skip 1.083 (1.10 / 1.06), no-swap 1.116 (1.09 / 1.11), no-pack 1.068 (1.00 / 1.04).
- Full suite on the integrated tip (switches off) running in the background, log
  `internal/scratch/integrated-full-off.log`.
- Sol (first thread) next: rule K, demanded coordinates for private arrays, starting with the
  lower triangle of factorization inputs (`SCALY_EXP_DEMANDED_COORDS=1`; builds `rule-k`,
  `quad-k`; plans `rule-k-1` seed 1801, `quad-k-1` seed 1802), with the "N of M coordinates
  never read" report as a tooling by-product.
- Full suite on the integrated tip, switches off: see `internal/scratch/integrated-full-off.log`
  (result recorded in the next entry).
- **Ted (in thread): Opus 5.6 may be used for performance optimization** ("supposed to be very
  good, even better than neon"). Available as `claudeAgent` / `claude-opus-5-6`. Started one
  task at effort high, shared checkout, laptop only, no tracked files: a byte-identical north
  star for the quadcopter PIQP cell (`nsq-exact`, none existed), leave-one-out ablations, a
  second look at oscillating masses on top of `ns-piqp2` (`nsm-exact`), and the ranked list of
  general rules shared by both PIQP cells with proof obligations and counterexamples. It
  writes only under `probes/north_star_quad/` and `nsq-*` / `nsm-*` directories; plans batches
  with seeds 6101, 6201+, 6301.
- Full suite on the integrated tip, switches off: **6,176 passed, 32 skipped, 13 xfailed**
  (Sol may already have had rule-K edits in the working tree while it ran; none are switched
  on by default).
- **Ablations on the board** (`batches/nsx-*`, `batches/nsp-*`, `north-star-ns-piqp2`; all
  blocks pass and are hash-equal). Time relative to the parent north star; larger means the
  removed idea mattered more.

  | removed from `ns-exact` (TinyMPC) | measured | Neon | Astra |
  |---|---:|---:|---:|
  | fusion into the backward scan | 1.328 | 1.24 | 1.15 |
  | fusion into the forward scan | 1.339 | 1.27 | 1.29 |
  | unroll cap | 1.279 | 1.23 | 1.18 |
  | buffer swap | 1.116 | 1.09 | 1.11 |
  | skipped result stores | 1.083 | 1.10 | 1.06 |
  | hardware min/max clamps | 1.071 | 1.09 | 1.11 |
  | stage packing | 1.068 | 1.00 | 1.04 |

  | removed from `ns-piqp` (masses) | measured | Neon |
  |---|---:|---:|
  | vector extrema | 1.081 | 1.160 |
  | static piece splitting | 1.081 | 1.048 |
  | lower-triangle assembly | 1.066 | 1.065 |
  | step-length guard | 1.064 | 1.050 |
  | register-resident recovery | 1.047 | 1.050 |
  | shared Cholesky | 1.032 | 1.033 |

  `ns-piqp2` against `ns-piqp`: 0.8365 (**1.195x**; Neon predicted 0.81), so the PIQP hand
  north star on oscillating masses is 1.384 x 1.195 = **1.654x** over the frozen baseline,
  byte-identical. Reading: both scan fusions and the unroll cap are the three large TinyMPC
  items (the cap matters because Clang otherwise unrolls nine times and spills); on PIQP no
  single idea exceeds 8%, extrema was over-predicted by half, splitting under-predicted.
  The rule versions measured so far agree in size with the ablations where both exist
  (shared Cholesky: rule G 1.019x against ablation 1.032 on a faster parent).
- **Rule K delivered by Sol and committed locally** ("Experiment: compute only the coordinates
  of private arrays that a later reader can observe"; `SCALY_EXP_DEMANDED_COORDS=1`; new module
  `src/scaly/passes/program/demanded_coords.py`, runs before workspace packing, with
  `coordinate_report()` as the compiler-side diagnostic).
  - Masses: unread coordinates proved in five buffers (15/36, 135/324, 15/36, 45/100, 15/36),
    four producers narrowed; assembly dots per factorization 524 to 329.
  - Quadcopter: three buffers narrowed (1,080/2,304, 120/256, 378/784 unread) through
    read-only summaries of the outlined Cholesky calls; one declined because scalarising its
    vector multiply-add could change contraction; the Schur restriction blocked by retained
    vector reads. Assembly multiply-adds per factorization 2,988 to 1,650; the Schur
    correction (1,296 length-16 dots) and Cholesky (9,774 dot terms) remain.
  - TinyMPC: byte-identical. Kernel text grows slightly (masses 180,492 to 181,452;
    quadcopter 144,032 to 145,152); generation +4% and +6%.
  - Native bytes equal on 28 blocks, the primal-infeasible input and NaN injections; eight
    mutations caught. Sol's full suite (6,190 passed) began before its last guards landed, so
    I am re-running the suite on the committed tip (`internal/scratch/integrated-full-off-k.log`).
- `generated/final2` and `generated/quad-final2`: all ten rules (B to K, extrema capped).
  TinyMPC C identical to `final`. Native check against baselines passes (hash-equal).
- Board queue 15 (behind queue 14): `final2-base` (60 pairs, seed 1901), `quad-final2-1`
  (60 pairs, seed 1902), `rule-k-1` (seed 1801), `quad-k-1` (seed 1802).
- Sol (first thread) next: rule L, split loops over statically piecewise index domains
  (`SCALY_EXP_SPLIT_STATIC_PIECES=1`; builds `rule-l`, `quad-l`; plans `rule-l-1` seed 2001,
  `quad-l-1` seed 2002).
- Full suite on the tip including rule K, switches off: **6,191 passed, 32 skipped, 13
  xfailed** (`internal/scratch/integrated-full-off-k.log`).
- **Rule H on the board** (`batches/rule-h-1`, rule-h against rule-all, 40 pairs, outputs
  pass): TinyMPC 0.7846 / 0.7866 / 0.7887 (family 0.7867, **1.271x**; Astra predicted 1.22x);
  PIQP 0.9975 (identical code).
- **Rules B to H against the frozen baseline** (`batches/rule-h-base`, 40 pairs): TinyMPC
  0.3932 / 0.3973 / 0.4013 (family 0.3972, **2.518x**; sample 0 about 101 to 40 us); PIQP
  masses 0.8879 [0.8859, 0.8893] (**1.126x**, E and G together; Astra predicted 1.13x).
  Two-pilot score 1.684x; three families with the quadcopter at 1.000: **1.415x**.
- **Rule L delivered by Sol and committed locally** ("Experiment: split scalar loops over
  statically piecewise index domains"; `SCALY_EXP_SPLIT_STATIC_PIECES=1`; new module
  `src/scaly/passes/program/static_pieces.py`, after lane scheduling and rule I, before mask
  packing and rule K).
  - Masses: 14 loops into 33 bodies; the 64-row right-hand-side loop goes from 448 to 132 dots
    and 2,688 to 696 multiply-adds per call, and loses 128 integer divisions and 158
    remainders; no `sdiv`/`udiv` left in either Cortex-A53 build.
  - Quadcopter: 30 loops into 80 bodies; six masked P-times-x reductions split into two runs
    each (their 6,176 multiply-adds stay, including `0 * x` on inactive runs, as exactness
    requires; the table-mask selects go). One loop declined on the cost limit (eight bodies).
  - TinyMPC: two initial-state selection loops split (160 scalar selects fewer per iteration);
    kernel text unchanged at 8,676.
  - Kernel text: masses 180,492 to 183,260; quadcopter 144,032 to 144,016. Native bytes equal
    on 28 blocks, the primal-infeasible input and NaN injections; twelve mutations caught;
    full suite switches off 6,201 passed / 32 skipped / 13 xfailed; range suite all on 1,050
    passed. I re-ran three test files (32 passed).
- `generated/final3`, `generated/quad-final3`: all eleven rules (B to L). Native check against
  the baselines passes (hash-equal, 16 and 12 blocks).
- Board queue 16 (behind queue 15): `final3-base` (seed 2101), `quad-final3-1` (seed 2102),
  `rule-l-1` (seed 2001), `quad-l-1` (seed 2002).
- **Rules B to G against the frozen baseline** (`batches/rule-all-base`, 60 pairs, outputs
  pass): TinyMPC 0.5048 (**1.981x**), masses 0.8832 (**1.132x**). Astra's round 8 forecasts
  were 1.98x and 1.13x.
- **Compiler-flag experiment (mine, no compiler change).** Same all-rules C (`final3`,
  `quad-final3`) built with one extra flag. Kernel text in bytes:

  | build | masses | quadcopter | TinyMPC |
  |---|---:|---:|---:|
  | baseline C, `-O3` | 180,492 | 144,032 | 8,676 |
  | all rules, `-O3` | 147,876 | 142,464 | 5,380 |
  | all rules, `-fno-unroll-loops` | 68,556 | 88,512 | 2,996 |
  | all rules, `-Os` | 76,800 | 85,716 | 2,308 |

  `-O2` gives the same object as `-O3`. Also built `base-nounroll` and `quad-base-nounroll`
  (baseline C with `-fno-unroll-loops`) to see what the flag alone is worth.
- Board queue 17 (behind queue 16, 40 pairs each): `flag-nounroll-final3` (seed 2201),
  `flag-nounroll-quad3` (2203), `flag-os-final3` (2202), `flag-os-quad3` (2204),
  `flag-nounroll-base` (2205), `flag-nounroll-quadbase` (2206). In each the flag build is the
  candidate.
- Cost readings already recorded by the tools (one generation each, so only indicative):
  generation time baseline to all rules: masses 5.13 s to 5.38 s (+5%), TinyMPC 102 ms to
  112 ms (+10%), quadcopter 10.62 s to 10.63 s. Generated stack frame: masses 65,492 to
  63,860 bytes, TinyMPC 7,130 to 5,418, quadcopter unchanged at 62,628. State and workspace
  sizes unchanged. Source lines grow 13% (masses), 8% (TinyMPC), 11% (quadcopter).
- Astra round 9 opened (scored round 8 forecasts, asked for numeric forecasts of every queued
  batch, remaining work per cell, an unrolling rule, a layout-noise check, upstream order).
- Full suite on the tip with rule L started (`internal/scratch/integrated-full-off-l.log`).
- Opus 5.6 has already produced `nsq-*` and `nsm-*` builds (quadcopter and masses north
  stars with ablations); waiting for its report before queueing them.
- Full suite on the tip with rule L, switches off: **6,201 passed, 32 skipped, 13 xfailed**
  (`internal/scratch/integrated-full-off-l.log`).
- **The queue's own polling disturbed memory-heavy blocks (found from `quad-aa`).**
  - `batches/quad-aa` (quadcopter baseline against itself, 10 pairs): family 0.989, but pair
    range 0.86 to 1.14. Per-call times show whole blocks about 15% slow (10.7 ms against
    9.25 ms) with a few fast calls inside.
  - Slow blocks recur every 21 to 23 s (at 10, 32, 53 to 57, 78, 101 s into the batch). That
    is the period of `queue.sh`'s status poll: `sleep 20` plus one ssh login. Nothing else
    runs beside a block; `run.sh` is sequential.
  - Share of blocks with median above 1.05 times the block minimum, all batches: TinyMPC 1.0%,
    masses 10.5%, quadcopter 37%. It follows block length (0.5 s, 0.6 s, 1.1 s) and working
    set (a few KB; about 270 KB; about 490 KB of state, workspace, stack and code against a
    512 KB L2 shared by the four cores).
  - Slow blocks have **fewer** involuntary context switches than quiet ones (31 to 48 against
    50 to 63), so the flag I had pointed the wrong way.
  - No bias: order is randomized and the estimate is the median of paired ratios. The cost was
    wider intervals on PIQP cells. Earlier results stand.
  - Fix 1: `queue.sh` now holds one ssh session per batch that blocks on the runner's process
    id (`tail --pid`), and checks status once afterwards. Replaced by moving a new file into
    place, so the running queue 11 keeps the old script and queues 12 onward use the new one
    (also copied to the second Sol's worktree for queue 13).
  - Fix 2 (committed locally, "Flag board blocks whose calls are mostly slower than the
    fastest one"): `analyze.py` drops the involuntary-switch flag and flags a block whose
    median exceeds 1.04 times its minimum. On `rule-all-base` it marks 9 of 60 masses pairs
    and 2 of 180 TinyMPC pairs; the undisturbed subset gives 0.8824 against 0.8832 overall.
  - Left over: undisturbed quadcopter pairs still spread 0.97 to 1.01 between processes
    (block minima 9.04 to 9.44 ms on the same binary). Probably physical page placement with
    a working set the size of L2. Sixty pairs should resolve about 0.5%.
  - Tooling lesson: per-call times were already stored; a plot of block median over block
    minimum against wall time would have shown the 22 s period on day one.
- **Cold-cache compile time** (kernel object only, fresh Zig cache directories per run, three
  runs per build in shuffled order on the idle laptop, seconds): masses baseline 2.67 / 2.75 /
  2.78, all rules 2.51 / 2.52 / 2.53 (ratio 0.92); TinyMPC 0.17 to 0.18 against 0.13 to 0.14
  (0.78); quadcopter 2.01 to 2.20 against 2.10 to 2.14 (1.00). No rule set raises compile time.
- **Astra round 9** (`astra/round9.md`). Forecasts on record: `final3` against base 2.73x
  TinyMPC, 1.38x masses, `quad-final3` 1.17x, overall 1.64x; single rules on masses /
  quadcopter: I 1.089 / 1.036, J 1.043 / 1.014, K 1.029 / 1.004, L 1.060 / 1.038; E suffix
  quadcopter 1.087; `-fno-unroll-loops` on all-rules code 0.88 TinyMPC (slower), 1.026 masses,
  0.964 quadcopter; `-Os` 0.86 / 0.972 / 0.903; `-fno-unroll-loops` on baselines 1.039 masses,
  0.978 quadcopter. Next shared PIQP rule: stop storing partial sums on every term (the
  quadcopter Schur loop does 9,720 avoidable vector stores per factorization). TinyMPC: rotate
  private slack buffers, drop trajectory stores, two against four scan steps per backedge.
  Unrolling: per-loop hints, not a global flag. Effects under 3% need four verified layouts
  before a rule decision. Upstream first: B, I, L.
- **Opus 5.6 north stars** (`probes/north_star_quad/README.md`), model only, nothing on the
  board yet. `nsq-exact` predicted 0.330 of `quad-base`; `nsm-exact` 0.794 of `ns-piqp2`.
  Two mechanical rules applied by script to all-rules C: `restrict` on internal pointer
  parameters (quadcopter 0.913, masses 0.848) and unswitching fixed selects (0.977, 0.913),
  both 0.891 and 0.772. Its model predicts `-fno-unroll-loops` makes all-rules PIQP code
  slower (1.44 quadcopter, 1.55 masses), the opposite of Astra's forecast on masses. It notes
  Clang un-fuses one group of multiply-adds in the A53 baseline that Apple's compiler fuses,
  so bit-equality depends on the toolchain. 23 batches planned (seeds 6101, 6201 to 6214,
  6301 to 6308). All variants verified byte-identical under emulation and natively.
- **Board queue rebuilt** as one file-driven runner: `driver.sh` pops the top line of
  `queue.txt`, runs it through `queue.sh`, logs to `batches/driver.log`, appends to
  `queue.done`. Old chained queues 11 to 17 stopped (the seven "failed" background tasks are
  my kills); `rule-i-1` was already running and is resumed for pull and analysis. Order:
  `final3-base`, `quad-final3-1`, `nsq-exact`, `nsq-rule-both`, `nsm-rule-both`, `nsm-exact`,
  the four single north-star rule batches, single-rule batches I/E suffix/J/K/L on both PIQP
  cells, six flag batches, `rule-all-i-base`, `final-base`, `quad-final-1`, `final2-base`,
  `quad-final2-1`, `rule-i-nounroll-1`, fifteen north-star ablations, six `quadt-*`
  diagnostics. To reorder: write a new `queue.txt` and move it into place.
- Sol (first thread): rule M, `SCALY_EXP_RESTRICT_INTERNAL` at two levels (`1`: compiler-owned
  storage only; `public`: also assume caller inputs and outputs do not overlap). Builds
  `rule-m`, `quad-m`, `final4`, `quad-final4`, `final4p`, `quad-final4p`; plans `rule-m-1`
  (2301), `quad-m-1` (2302), `rule-mp-1` (2303), `quad-mp-1` (2304).
- Astra round 10 opened: critique of the Opus 5.6 model and rules, the polling flaw, explicit
  `fma`, a small general form of the tile rule.
- **Correction (Astra, round 10): the slow-block shares above pooled laptop `--local` runs
  with board runs.** Board only, median above 1.05 times the block minimum: TinyMPC 0 of
  6,732, masses 202 of 2,204 (9.2%), quadcopter 8 of 60 (13.3%). The 22 s period and the fix
  stand. Masses results with all pairs against quiet pairs only: E 0.90385 / 0.90382, G
  0.98106 / 0.98106, B to G 0.88322 / 0.88243. No blanket rerun; `quad-aa-2` (20 pairs, seed
  2401) is queued under the new queue to set the quadcopter floor.
- **Rule I alone on the board** (`batches/rule-i-1`, 60 pairs, outputs pass): masses 0.9512
  [0.9497, 0.9523] (**1.051x**; Astra forecast 1.089). **TinyMPC 1.0807 on all three samples:
  rule I alone is 8% slower there**, above the 5% flag. It has no rule B in front, so every
  iteration runs the full max-abs reductions, now as capped vector maxima. To settle in
  combination: `final3-base` (running), `rule-all-i-base`, `rule-i-nounroll-1`.
- **Astra round 10** (`astra/round10.md`): retracts its unrolling forecast (masses all-rules
  code executes 618,172 instructions per solve with unrolling and 1,406,408 without; revised
  forecast 1.60 slower). `restrict` helps recovery and `eval_G` at the compiler-owned level
  but leaves the Schur loop's 48 stores per backedge, because both slices come from one
  workspace pointer; stores must be sunk explicitly (added to Sol's task as
  `SCALY_EXP_SINK_PARTIAL_STORES`). Opus's tile ablation 1.61 is a bundle: 42% of the added
  instructions are restored `memset` calls. Model concern: the harness compares 121 KiB of
  snapshots between calls, which the simulator leaves out, and quad-base's footprint is near
  512 KiB. Forecast for `nsq-exact`: 0.35; outside 0.30 to 0.38 stop extrapolating from the
  model. Explicit `fma`: keep frozen rounding in this study, decide upstream separately.
- **HEADLINE: all eleven rules (B to L) against the frozen baseline, new queue.**
  - `batches/final3-base` (60 pairs, outputs pass): TinyMPC 0.3882 / 0.3930 / 0.3978 (family
    0.3930, **2.545x**); masses 0.7356 [0.7343, 0.7368] (**1.359x**).
  - `batches/quad-final3-1` (60 pairs, outputs pass, 179 of 180 pairs quiet): quadcopter
    0.8341 / 0.8434 / 0.8306 (family 0.8360, **1.196x**).
  - **Two-pilot score 1.860x. Three-family score 1.605x.** Astra's round 9 forecasts: 2.73,
    1.38, 1.17, overall 1.64.
  - Rules I to L added almost nothing on TinyMPC over B to H (2.518x to 2.545x), 21% on masses
    (1.126x to 1.359x) and all of the quadcopter's 1.196x.
- **Rule M delivered by Sol and committed locally** ("Experiment: mark internal pointer
  parameters non-overlapping and store partial sums once"). Two switches:
  `SCALY_EXP_RESTRICT_INTERNAL` (`1`: workspace assumed separate from arguments and results,
  nothing else; `public`: caller buffers also assumed disjoint) and
  `SCALY_EXP_SINK_PARTIAL_STORES`. New modules `passes/program/restrict_internal.py` and
  `sink_partial_stores.py`.
  - Schur loop: `restrict` at either level leaves 48 vector stores per backedge (as Astra
    traced). Sinking gives 16 multiply-adds into a register and one store per output:
    quadcopter sample 0 goes from 82,944 partial vector stores to 5,184, same 82,944
    multiply-adds. Sinking fires on 12 loops (masses), 8 (quadcopter), 0 (TinyMPC).
  - Recovery and `eval_G`: both levels match the hand rewrite (masses recovery 8,325 to 4,125
    stores, `eval_G` 1,952 to 448; quadcopter recovery 31,665 to 10,845).
  - Composition is fragile: sinking alone raises quadcopter executed instructions 4.291M to
    4.316M; with `restrict` 3.981M. `public` raises TinyMPC's count 21,132 to 23,630 and its
    stack bound 1,568 to 1,920 while its text falls 5,380 to 3,860. Emulator counts only.
  - Kernel text baseline rules / level 1 / public: masses 147,876 / 147,528 / 146,840;
    quadcopter 142,464 / 138,672 / 136,704. Stack within 2%.
  - Interface: the C guide shows dedicated scratch storage and the pointer ABI describes
    separate buffers, but neither states that the workspace must not overlap arguments. Rules
    F and H already carry their own disjoint-buffer precondition. With switches off, a shifted
    overlap already lets later reads see earlier writes, so the baseline makes no promise.
  - My checks: 24 new tests pass; Ruff clean; switches-off C identical to `pilot` and
    `quad-base` (generate each cell in its own process: procedure name counters carry across
    cells in one process, which first looked like a difference); native `final4`, `final4p`,
    `quad-final4`, `quad-final4p` hash-equal to baselines; full suite switches off **6,218
    passed, 32 skipped, 13 xfailed** (`internal/scratch/integrated-full-off-m.log`).
  - Queued: `quad-m-1` (2302), `rule-m-1` (2301) right after `nsq-exact`; `quad-m2-1`,
    `quad-mp-1`, `rule-mp-1`, `rule-m2-1` after the two `ns*-rule-both` batches.
- Assigned. Sol (first thread, coordinator worktree): rule N `SCALY_EXP_UNSWITCH_SELECTS`
  and rule O `SCALY_EXP_DROP_DEAD_FILLS`; builds `rule-n`, `quad-n`, `rule-o`, `quad-o`,
  `final5`, `quad-final5`; plans seeds 2401 to 2406 (note `quad-aa-2` also used 2401; no
  conflict, different batch). Second Sol (own worktree, moved to the coordinator tip, one
  commit per rule to cherry-pick): TinyMPC rule P `SCALY_EXP_ROTATE_BUFFERS` and rule Q
  `SCALY_EXP_ELIDE_OVERWRITTEN_STORES`; builds `tiny-p`, `tiny-q`, `tiny-pq`; plans
  `tiny-p-1` (2501), `tiny-q-1` (2502), `tiny-pq-1` (2503) in its own study directory.
- Still unassigned: output tiles (Opus rule 1, Astra's smallest form in `astra/round10.md`:
  four adjacent independent outputs of one triangular-solve row), triangle demand through
  vector reads, masked triangles with a fallback, look-ahead loads.
- **`quad-aa-2`** (quadcopter baseline against itself under the new queue, 20 pairs): samples
  0.9963 / 0.9969 / 1.0017, family 0.9983; 59 of 60 pairs quiet. Quadcopter floor about 0.5%.
- **`nsq-exact` on the board** (Opus 5.6's byte-identical hand kernel against `quad-base`, 60
  pairs, outputs pass, 179 of 180 pairs quiet): 0.3658 / 0.3706 / 0.3654, family **0.3673,
  2.72x**. Opus's model said 0.330 (accepting 0.32 to 0.37); Astra forecast 0.35 and set 0.30
  to 0.38 as the range inside which the model may still be used. The model is about 11%
  optimistic on this cell.
  - Hand-written exact ceiling now measured on all three cells: TinyMPC 3.57x, masses at least
    1.654x (`nsm-exact` pending, predicted about 2.1x), quadcopter 2.72x. Their geometric
    mean is 2.52x (2.73x if masses reaches 2.1x). The rules stand at 1.605x.
- **Rules N and O delivered by Sol and committed locally** ("Experiment: test loop-invariant
  selects once and drop zero fills nobody reads"; `SCALY_EXP_UNSWITCH_SELECTS`, new module
  `passes/program/unswitch_selects.py`; `SCALY_EXP_DROP_DEAD_FILLS` inside
  `demanded_coords.py`).
  - N: 25 loops specialised in each PIQP cell, 18 (masses) and 15 (quadcopter) self-copy
    branches removed; covers both TinyMPC copies that rule D handles (D keeps them under one
    guard, N emits two); hoists all four masses certificate decisions. Emulated executed
    instructions against B to M: masses -8.1%, quadcopter -3.0%.
  - O: five quadcopter fills removed (1,288 doubles, including the 16x16 and 28x28 Cholesky
    clears), 541,368 executed `memset` instructions gone; one fill kept per PIQP cell. The
    Cholesky column stores still write the upper zeros. N and O together: quadcopter -16.8%
    executed instructions.
  - Costs against B to M: text masses 147,528 to 137,892, quadcopter 138,672 to 134,336;
    stack bound quadcopter 39,440 to 41,376 (+4.9%, from N); **generation time on the
    quadcopter 12.5 s to 14.6 s in Sol's single runs (O alone 16.5 s)**, to be measured
    properly against the 25% flag (running: three shuffled fresh-process runs per cell).
  - My checks: 43 focused tests pass; Ruff clean; switches-off C identical to `pilot` and
    `quad-base` (one cell per process); native `final5` and `quad-final5` hash-equal to the
    baselines; full suite switches off **6,237 passed, 32 skipped, 13 xfailed**
    (`internal/scratch/integrated-full-off-n.log`).
  - Queue: `quad-final5-1` (2406) and `final5-base` (2405) moved to the top; `quad-n-1`,
    `quad-o-1`, `rule-n-1`, `rule-o-1` after the `ns*-rule-both` batches.
- Sol (first thread) next: rule R `SCALY_EXP_TILE_OUTPUTS` (four adjacent independent outputs
  of a reduction at once, first the triangular solve's right-hand sides) and rule S (lower
  triangle demand through vector reads). Builds `quad-r`, `rule-r`, `quad-s`, `rule-s`,
  `final6`, `quad-final6`; plans seeds 2601 to 2606.
- **Rules P and Q delivered by the second Sol** as two commits in its own worktree
  (`/Users/tudoroancea/.t3/worktrees/scaly/ted-e22af072-b9658acb309d4043`; P "rotate" then Q
  "elide", in that order on top of the coordinator tip with rule M). **Not cherry-picked yet:
  the laptop counts say neither is a clear win, so the board decides first.**
  - P (`SCALY_EXP_ROTATE_BUFFERS`): rotates both slack pairs through private storage with a
    third slot for the distinct initial value. Continuing iteration 1,251 to 1,184
    instructions, but setup and exit grow by 805, so the 11 to 15 iteration solves break even
    (totals 21,119 / 18,639 / 16,115 against 20,986 / 18,648 / 16,250). Text 5,380 to 4,484;
    **native stack 1,528 to 4,528 bytes**, far over the 10% flag.
  - Q (`SCALY_EXP_ELIDE_OVERWRITTEN_STORES`): peels one forward stage to evaluate the stopping
    prefix early. About 2% fewer instructions (20,636 / 18,230 / 15,780); text 5,380 to 5,908.
  - P and Q together are worse than either: forward scan 587 to 786 instructions, stack stores
    33 to 72, totals 24,701 / 21,866 / 18,977.
  - Neither fires on the PIQP cells (C byte-identical). On the unscored quadcopter TinyMPC
    diagnostic P fires (607,347 to 570,713 instructions at 88 iterations, stack 6,952 to
    11,168) and Q declines (nested loop, clipping passes read the trajectory).
  - Its checks: switches-off C identical to `pilot`; all variants byte-identical natively and
    under emulation, including runs reaching the iteration cap; 8 focused tests; full suite
    6,225 passed before a last tightening of Q's proof (not re-run after).
  - The hand ablations had promised 1.116 (swap) and 1.083 (stores) on `ns-exact`'s schedule;
    on the rules' schedule the general forms cost setup, exit and stack. Counterexample for
    "an ablation of the hand version predicts a rule's worth".
  - Queued after `final5-base`: `tiny-q-1` (2502), `tiny-p-1` (2501), `tiny-pq-1` (2503), all
    against the TinyMPC cell of `final3`, run from the second Sol's study directory.
- **Rule M on the quadcopter** (`batches/quad-m-1`, `quad-final4` against `quad-final3`, 60
  pairs, outputs pass): 0.8753 / 0.8748 / 0.8759, family **0.8753, 1.142x**. Chained with
  `quad-final3-1` that puts rules B to M at about 1.37x on the quadcopter. Opus's model had
  `restrict` alone at 0.913 on this cell; M also sinks the Schur stores.
- **Generation time, baseline against all sixteen switches (B to O)**, three shuffled
  fresh-process runs per cell, seconds (generated C checked equal to `final5`/`quad-final5`):
  TinyMPC 0.10 to 0.11 against 0.11 (ratio 1.09); masses 5.01 to 5.05 against 5.43 to 5.45
  (1.09); quadcopter 9.68 to 9.73 against 10.75 to 10.77 (**1.11**). Under the 25% flag.
  Sol's single runs (12.5 s to 14.6 s) were taken on a loaded laptop.
- **HEADLINE 2: all sixteen switches (rules B to O) against the frozen baseline.**
  - `batches/final5-base` (60 pairs, outputs pass): TinyMPC 0.3882 / 0.3931 / 0.3978 (family
    0.3930, **2.544x**, unchanged by M, N, O); masses 0.6132 [0.6120, 0.6147] (**1.631x**,
    from 1.359x; the hand version `ns-piqp2` measured 1.654x).
  - `batches/quad-final5-1` (60 pairs, outputs pass, 179 of 180 pairs quiet): quadcopter
    0.6683 / 0.6840 / 0.6675 (family 0.6732, **1.485x**, from 1.196x; hand version 2.72x).
  - **Two-pilot score 2.037x. Three-family score 1.834x.**
  - Costs of this rule set against the baseline: generation +9% to +11%; cold compile not
    re-measured since rule L (was 0.78 to 1.00); kernel text masses 180,492 to 137,892,
    quadcopter 144,032 to 134,336, TinyMPC 8,676 to 5,380; stack bound quadcopter 38,672 to
    41,376 (+7%), masses 46,304 to 46,720.
- **Rules R and S delivered by Sol and committed locally** ("Experiment: compute four
  independent reduction outputs at once and follow triangle demand through vector reads";
  `SCALY_EXP_TILE_OUTPUTS`, `SCALY_EXP_DEMANDED_COORDS_VECTOR`).
  - R matches only the quadcopter's 16x16 triangular solve with 12 right-hand sides: loads
    172,800 to 70,848, 103,680 scalar multiply-adds become 51,840 vector ones, stores 13,824
    to 6,912 (emulated sample 0). Schur (ordered chain), recovery and `eval_G` (different
    contraction) and Cholesky (pivot, division and failure check in order) are not reached.
  - S: Schur dot products per stage 144 to 78 (36 full pairs and six one-column tails);
    multiply-adds 82,944 to 48,384; also narrows one masses producer from 100 to 55
    coordinates. Coordinate analysis time on the quadcopter 0.47 s to 1.12 s.
  - Quadcopter executed instructions 3,311,650 (B to O) to 2,976,730 (B to S). Text and stack
    unchanged within 0.5%. TinyMPC C unchanged.
  - My checks: 26 focused tests; Ruff clean; switches-off C identical to `pilot` and
    `quad-base`; native `final6` and `quad-final6` hash-equal to baselines; full suite
    switches off **6,248 passed, 32 skipped, 13 xfailed**
    (`internal/scratch/integrated-full-off-r.log`).
  - Queue: `quad-final6-1` (2605), `final6-base` (2606), `quad-r-1` (2601), `quad-s-1` (2603)
    after the TinyMPC batches; `rule-r-1`, `rule-s-1` later.
- **Rules P and Q on the board** (second Sol's study directory, against the TinyMPC cell of
  `final3`, 40 pairs each, outputs pass, all pairs quiet):
  - **Q is 4.7% slower** (`tiny-q-1`: 1.0477 / 1.0467 / 1.0474) although it executes 2% fewer
    instructions. Astra had forecast 1.024x faster. Fourth time an instruction count pointed
    the wrong way.
  - **P is 3.0% faster** (`tiny-p-1`: 0.9643 / 0.9699 / 0.9772; Astra forecast 1.046x) with
    the stack going from 1,528 to 4,528 bytes, which the brief flags (over 10%).
  - Neither is merged into the rule set. Both stay as commits in the second Sol's worktree
    and as negative findings: the hand version's swap and store skipping do not transfer as
    general rules at these solve lengths.
- **Astra round 11** (`astra/round11.md`): traced `final5` against `ns-exact` on sample 1.
  Of the 9.95 us gap about 8.4 us recurs in the 12 continuing visits, most of it in the
  forward scan and probe (same 99-operation chain, but the hand version clips the incoming
  state while computing the next: 2 of 59 dependent max-to-min pairs within two instructions
  against 59 of 59). The hand swap is not free either (291 instructions on exit, 5,088 bytes
  of stack). Rule I's cap makes two- and four-element inner reductions scalar, which explains
  its 8% loss when alone. Forecasts: `quad-final6` 1.64x, `nsm-exact` 1.20x over `ns-piqp2`.
  Advice: stop adding rules after R/S and one bounded extension of H; do not make 2x the
  stopping condition; start writing.
- Sol (first thread), last rule task: rule T `SCALY_EXP_SHIFT_SCAN_CONSUMERS` (run the scan's
  pointwise consumer on the incoming carry) and a fix to rule I's unroll cap on short inner
  axes. Builds `tiny-t`, `tiny-i2`, `tiny-ti`, `tiny-t-u2`; plans seeds 2701 to 2705.
- **Rules B to S on the quadcopter** (`batches/quad-final6-1`, 60 pairs, outputs pass, 176 of
  180 pairs quiet): 0.6004 / 0.6100 / 0.5958, family **0.6020, 1.661x** (Astra forecast
  1.64). With the pilots at their B to O values the three-family score is about 1.90x;
  `final6-base` is running to confirm the pilots.
- **P and Q together** (`tiny-pq-1`): 1.0653, 6.5% slower (Astra forecast 1.008x faster).
- **Rule T and the rule I fix delivered by Sol and committed locally** ("Experiment: run a
  scan's pointwise consumer on the incoming carry, and leave short inner extrema loops
  uncapped"; `SCALY_EXP_SHIFT_SCAN_CONSUMERS` with level `unroll2`,
  `SCALY_EXP_EXTREMA_NO_UNROLL=short-inner`).
  - T on TinyMPC visit two: instructions 1,251 to 1,278, dependent max-to-min pairs within two
    instructions 59 to 16, vector stores within two instructions of their producer 53 to 16.
    More instructions, better spacing: the board decides. With two-step unrolling 1,439
    instructions and worse spacing (40 pairs).
  - I fix: rule I alone goes from 5.9% more instructions than the frozen baseline to 10.6%
    fewer; the three affected reductions 342 / 282 / 344 to 130 / 223 / 131. PIQP C unchanged.
  - My checks: 42 focused tests; Ruff clean; switches-off C identical to `pilot` and
    `quad-base`; full suite switches off **6,255 passed, 32 skipped, 13 xfailed**
    (`internal/scratch/integrated-full-off-t.log`). Native equality is Sol's
    (`internal/scratch/rule-t/native.log`), not re-run by me.
  - Queue top: `tiny-t-1` (2701), `tiny-ti-1` (2703), `tiny-i2-1` (2702), `tiny-t-u2-1`
    (2704), `rule-i2-alone-1` (2705).
- **HEADLINE 3: rules B to S against the frozen baseline.** `batches/final6-base` (60 pairs,
  outputs pass): TinyMPC 0.3882 / 0.3931 / 0.3978 (**2.545x**); masses 0.6034 [0.6018,
  0.6042] (**1.657x**, 47 of 60 pairs quiet, quiet subset to check). With `quad-final6-1`
  (**1.661x**): **two-pilot score 2.054x, three-family score 1.913x.**
- **Rule T and the rule I fix on the board** (TinyMPC cell, parent `tiny-final6` = rules B to
  S, 40 pairs each, outputs pass, 158 of 160 pairs quiet per batch or better):
  - `tiny-t-1`: 0.9285 / 0.9292 / 0.9316, family 0.9298, **T is 1.076x** with 2% more
    executed instructions. Astra's spacing diagnosis holds.
  - `tiny-i2-1`: 0.9817, the I fix is 1.019x.
  - `tiny-ti-1`: 0.9139 / 0.9112 / 0.9105, family 0.9119, **both together 1.097x**.
  - `tiny-t-u2-1`: 1.0404, T with two-step unrolling is 4% slower than the parent (so 12%
    slower than T at Clang's default). Fewer steps per backedge is not what the hand version
    gains from.
  - `rule-i2-alone-1` (frozen base against rule I alone with the fix): TinyMPC 0.9751 (2.5%
    faster, was 8% slower), masses 0.9510 (unchanged). The 5% slowdown flag on rule I alone
    is cleared.
- **Final rule set = all switches with `EXTREMA_NO_UNROLL=short-inner` and
  `SHIFT_SCAN_CONSUMERS=1`** (rules B to T; P and Q excluded). `generated/final7` (pilots):
  TinyMPC C equals Sol's `tiny-ti`, masses C equals `final6`; the quadcopter C equals
  `quad-final6` per Sol's render comparison. Native check against the baseline passes (16
  blocks). Kernel text TinyMPC 5,556, masses 138,068. Expected by chaining: TinyMPC about
  2.79x, three families about 1.97x. Direct batch `final7-base` (60 pairs, seed 2801) queued
  first.
- **Cold-cache compile time of the final builds** (kernel object, fresh Zig caches, three
  shuffled runs, seconds): masses 2.68 to 2.71 against 2.50 to 2.55 (0.93); TinyMPC 0.18 to
  0.19 against 0.14 to 0.15 (0.78); quadcopter 2.02 to 2.07 against 2.14 to 2.18 (**1.06**).
  Under the 25% flag.
- **FINAL HEADLINE: rules B to T against the frozen baseline.** `batches/final7-base` (60
  pairs, seed 2801, outputs pass, 238 of 240 pairs quiet): TinyMPC 0.3542 / 0.3583 / 0.3622
  (family 0.3582, **2.792x**); masses 0.6046 [0.6032, 0.6053] (**1.654x**). Quadcopter from
  `quad-final6-1` (same C as the final set): **1.661x**.
  **Two-pilot score 2.149x. Three-family score 1.972x.**
- `quad-r-1` (rule R alone on top of B to O, 60 pairs): 0.9207 / 0.9228 / 0.9202, family
  0.9212, **1.086x** on the quadcopter.
- Rule building stops here (Astra round 11: do not tune to 2x on three known cases).
- **Placement check for the one sub-3% decision in the final set** (the rule I fix, 1.9% on
  TinyMPC). Parent `tiny-final6` and candidate `tiny-i2` relinked with 16, 32 and 48 bytes of
  padding before the kernel; kernel entry address modulo 64 is 48 (no padding), 0, 16, 32,
  identical between the two builds at each padding. Batches, 20 pairs each: `place-i2-pN`
  (parent against candidate at the same padding, seeds 2901, 2903, 2905) and
  `place-parent-pN` (parent unpadded against parent padded, seeds 2902, 2904, 2906). Queued
  first. Rule: call the direction stable only if all four placements agree and the median
  exceeds the parent's own spread across placements.
- **Placement check, rule I fix** (TinyMPC, 20 pairs per batch, outputs pass): candidate over
  parent at paddings 16 / 32 / 48 bytes: 0.98166 / 0.98165 / 0.98165, and 0.98166 unpadded.
  Parent unpadded against parent padded: 1.000000 / 1.000000 / 1.000008. On this
  L1-resident cell a 16-byte shift of the kernel changes nothing measurable, so the 1.9%
  gain is not a layout accident. (This says nothing about the PIQP cells, whose loops span
  many lines; their sub-3% effects, rule S at 3.0% and rule G at 1.9%, are untested.)
- `quad-s-1` (rule S alone on top of B to O, 60 pairs): 0.9712 / 0.9695 / 0.9693, family
  0.9700, **1.031x** on the quadcopter.
- Queue pruned to save board time. Dropped as superseded: `final-base`, `quad-final-1`,
  `final2-base`, `quad-final2-1` (intermediate all-rules builds), `rule-all-i-base`,
  `rule-i-nounroll-1` (replaced by the rule I fix batches), and the four single hand-rule
  batches `ns{q,m}-rule-{restrict,unswitch}` (the `-both` batches stay as the model test).
  Their plans remain under `batches/` if wanted.
- `rule-m-1` (rule M, `final4` against `final3`, 40 pairs, outputs pass): masses 0.8929
  [0.8922, 0.8960], **1.120x**; TinyMPC 1.000000 (identical code at level 1).
- **Batches finished 01:50 to 03:40** (candidate / parent; all outputs pass):
  - `nsm-exact` / `ns-piqp2`: 0.8326, **1.201x** (Astra forecast 1.20, Opus's model 0.794).
    Hand-written exact masses is therefore 1.654 x 1.201 = **1.99x** over the baseline; the
    rules are at 1.654x.
  - `-fno-unroll-loops` on all-rules (B to L) code: masses **1.537 slower**, TinyMPC **1.354
    slower**, quadcopter **1.498 slower**. Opus's model said 1.55 and 1.44; Astra's round 9
    forecast (near neutral) was wrong and retracted in round 10 (1.60). Much smaller code,
    much slower: on this board the instruction cache is not what limits these kernels.
  - Opus's two hand-applied rules on all-rules C: `nsq-rule-both` 0.9067 (model 0.891),
    `nsm-rule-both` 0.8008 (model 0.772). The model is 2 to 4% optimistic here.
  - Rule N alone on B to M: quadcopter 0.9777 (1.023x), masses 0.9337 (**1.071x**), TinyMPC
    1.000.
  - Rule O alone on B to M: quadcopter 0.9405 (**1.063x**), masses 0.9979, TinyMPC 1.000.
  - Rule R alone on B to O: masses 0.9973 (does not fire; noise), quadcopter 1.086x (above).
  - Rule S alone on B to O: masses 0.9816 (1.019x), quadcopter 1.031x (above).
  - Store sinking alone on B to L (`quad-m2-1`): quadcopter 0.9288 (**1.077x**); with
    `restrict` level 1 the pair gave 1.142x, so `restrict` adds about 1.06x there.
  - `restrict` level `public` over level 1: quadcopter 0.9920, masses 0.9737, TinyMPC 0.9813.
    The promise that caller buffers do not overlap is worth 1 to 3%; not in the final set.
- **Batches finished 03:40 to 05:30** (candidate / parent; all outputs pass). Astra's round 9
  forecasts in brackets, as speedups.
  - Rule I alone on the quadcopter baseline: 0.9803, 1.020x [1.036].
  - Rule E with the suffix change alone on the quadcopter baseline: 0.9068, **1.103x** [1.087].
  - Rule J alone: masses 0.9733, 1.027x [1.043]; quadcopter 0.9939, 1.006x [1.014]; TinyMPC
    1.000.
  - Rule K alone: masses 0.9549, 1.047x [1.029]; quadcopter 0.9990, no resolved change
    [1.004]; TinyMPC 1.000.
  - Rule L alone: masses 0.9344, **1.070x** [1.060]; quadcopter 0.9476, **1.055x** [1.038];
    TinyMPC 1.000.
  - Store sinking alone on B to L, masses: 0.9775, 1.023x.
  - `-Os` on all-rules (B to L) code: masses 1.411 slower, TinyMPC 1.275 slower, quadcopter
    1.453 slower [Astra 0.972, 0.86, 0.903 as speedups: direction right, size far off on
    PIQP].
  - `-fno-unroll-loops` on the frozen baseline C: masses 1.711 slower, **TinyMPC 2.537
    slower** [Astra 1.039 faster on masses]. Clang's unrolling is worth more than any single
    rule here; the capped unrolling in rule I is a narrow exception for long reductions.
- **Queue drained at 07:12.** Last batches (candidate / parent; outputs pass):
  - `-fno-unroll-loops` on the quadcopter baseline C: 1.445 slower.
  - Ablations of `nsq-exact` (slowdown when one idea is removed; Opus's model in brackets):
    tiles 1.610 [1.61]; keep dead fills 1.174 [1.15]; no rules B to J 1.174 [1.15]; register
    sums 1.169 [1.29]; masked full squares 1.099 [1.13]; generated substitution 1.052 [1.11];
    no unswitch 1.045 [1.05]; full Schur square 1.042 [1.03]; no `restrict` 1.024 [1.05];
    no pass fusion 1.013 [1.015]; **look-ahead loads 0.994 [1.11]: no effect on the board**.
    The model was right about order and size except where it priced load placement.
  - Ablations of `nsm-exact`: blocked Gram assembly 1.065 [1.080]; no `restrict` 1.054
    [1.081]; no unswitch 1.038 [1.047]; right-hand side 1.036 [1.041].
- **Unscored quadcopter TinyMPC diagnostic, isolating batches** (second Sol's study directory;
  parent is rule B alone, 20 pairs; analysed after re-applying its stashed overlay, then the
  worktree was put back): B+D 1.027 slower; B+F 0.981 (1.9% faster); **B+F+H 1.053 slower**;
  B+I (before the cap fix) 1.044 slower; all rules of that time 1.031 slower; B+C at 12 lanes
  1.127 slower. On this problem only B and F help; D, H and the capped I cost 3 to 5% each.
  It is the study's one check on a problem the rules were not developed against (same solver
  as the TinyMPC pilot, different dimensions), and it says the TinyMPC gains above B do not
  transfer automatically. It could not be scored because its solve fails the output gate at
  the iteration cap.
- **Recovery after a dropped connection, tested**: `recover-1` (10 pairs) started through the
  driver; the blocking ssh session was killed 40 s in; the runner on the board kept going,
  `queue.sh` reattached after its 60 s back-off, pulled, checked (60 blocks pass) and
  analysed. A real laptop sleep was not tested; the laptop stayed awake through the night.
- **Astra round 12** (`astra/round12.md`): hostile read of `report.md` against the journal.
  Headline scores reproduce; all 840 final blocks have matching output bytes per sample.
  Corrections applied to the report: 60 pairs per sample, not per cell; seven rules (B to H),
  not eight, left the quadcopter unchanged; the diagnostic's rules B to I are 1.08x over its
  baseline, not 1.15x; P and Q were fourth and fifth in the hand ablation; the final TinyMPC
  gap is 6.9 us; the tiling ablation is a bundle; ablations are not bounds; narrower wording
  for the unrolling flags and the tooling observation; F and H need disjoint caller buffers.
- **Pilot closed.** Final report: `report.md`. Board idle, queue empty, nothing pushed.
