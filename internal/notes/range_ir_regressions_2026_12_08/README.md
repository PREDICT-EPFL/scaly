# Range IR regressions on main

This study retimes the ten cells in [#611](https://github.com/PREDICT-EPFL/scaly/issues/611)
on `00471d12`, after the [scalarization rollback](https://github.com/PREDICT-EPFL/scaly/pull/610)
and [shared seed loops](https://github.com/PREDICT-EPFL/scaly/pull/609) merged.

## Reference retiming

The saved binaries ran on la015 with the performance governor and boost off. The run
checked every CPU policy before and after each sample and pinned the executable to
core 3. Each case uses five processes per binary, with alternating or rotating order.
All 135 compiled correctness gates passed. [Raw timings](reference_timings.csv)

| Cell | Default µs | Range µs | Ratio | CV default / Range |
| --- | ---: | ---: | ---: | ---: |
| `race_cars 5` | 1.349 | 1.055 | 0.782× | 1.2% / 3.9% |
| `race_cars 50` | 9.073 | 8.368 | 0.922× | 5.1% / 1.0% |
| `race_cars 400` | 70.450 | 66.483 | 0.944× | 0.8% / 1.8% |
| `chain 3` | 16.135 | 26.607 | 1.649× | 0.1% / 1.4% |
| `chain 5` | 97.561 | 145.371 | 1.490× | 1.0% / 0.6% |
| `chain 9` | 256.962 | 427.116 | 1.662× | 0.3% / 6.5% |
| `chain_jac 3` † | 6.901 | 7.323 | 1.061× | 0.2% / 0.1% |
| `npmpc 200` † | 244.068 | 245.330 | 1.005× | 0.6% / 0.3% |
| `unbumpercars 2` | 156.594 | 139.783 | 0.893× | 1.1% / 0.3% |
| `unbumpercars 32` | 3208.824 | 3513.215 | 1.095× | 0.2% / 1.5% |

† The first Chain Jacobian and NP-MPC passes had enough variation to warrant a separate
rerun. The table uses the reruns with a one-second minimum per process. The raw file
retains both passes. NP-MPC clears 1.05×. The separate packing pass for the Chain
Jacobian remains in [#595](https://github.com/PREDICT-EPFL/scaly/issues/595).

The three race-car Hessians, NP-MPC N=200, and Unbumpercars C=2 clear 1.05×.
Five cases were above the threshold at `00471d12`. They were the three Chain Hessians,
Chain Jacobian M=3, and Unbumpercars C=32. The
[updated fusion measurements](#fused-kernel-follow-up) show what remains for Chain.

## Diagnostic retiming

The initial measurements used powersave with boost on. They guided the profiles
and the C=32 table-width experiment.

Each median uses five fresh native processes, alternating the two routes on core 3. They
use the same saved inputs, Clang 20.1.8, `-O3 -march=native -mno-avx512f -fno-math-errno`,
and glibc vector math. This sets a four-lane hardware limit. The programs can select fewer
lanes for particular loops. Each cell ran both stock correctness gates. The 20 builds and
100 retained native timings passed. The smoke suite passed. [Raw timings](timings.csv) ·
[Benchmark protocol](../benchmark_protocol.md#measurement-protocol)

| Cell | Default µs | Range µs | Ratio | CV default / Range | Sweep builds | Gated reruns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `race_cars 5` | 1.022 | 0.790 | 0.773× | 0.3% / 9.7% | 2/2 | 10/10 |
| `race_cars 50` | 6.860 | 6.446 | 0.940× | 0.1% / 2.1% | 2/2 | 10/10 |
| `race_cars 400` | 53.397 | 52.369 | 0.981× | 0.2% / 2.1% | 2/2 | 10/10 |
| `chain 3` | 12.278 | 20.260 | 1.650× | 0.2% / 0.2% | 2/2 | 10/10 |
| `chain 5` | 74.325 | 110.816 | 1.491× | 0.2% / 0.3% | 2/2 | 10/10 |
| `chain 9` | 196.183 | 324.887 | 1.656× | 0.7% / 1.9% | 2/2 | 10/10 |
| `chain_jac 3` | 5.279 | 5.595 | 1.060× | 2.3% / 2.1% | 2/2 | 10/10 |
| `npmpc 200` | 187.669 | 193.019 | 1.029× | 0.6% / 10.5% | 2/2 | 10/10 |
| `unbumpercars 2` | 119.092 | 106.635 | 0.895× | 2.2% / 1.3% | 2/2 | 10/10 |
| `unbumpercars 32` | 2476.504 | 2749.221 | 1.110× | 0.4% / 2.0% | 2/2 | 10/10 |

CV is the coefficient of variation across fresh processes. A separate diagnostic rerun
with a one-second minimum put race cars N=5 at 0.752×, with 1.6% and 2.1% variation.
Neural-process model predictive control N=200 returned 1.009×, with 11.7% and 10.7%
variation in that longer diagnostic rerun. The initial ratios put the three Chain Hessians,
its small Jacobian, and the 32-car Hessian above 1.05×.
[Longer reruns](rechecks.csv)

## Unbumpercars C=32 index tables

The Range IR kernel runs two table-driven contractions over 64 groups of 3,379 and 3,441
positions. Its two helpers and their inlined stores account for 5,807 of 13,973 CPU-time samples,
or 41.6%. The profile uses the same kernel machine code. The benchmark still passed the
compiled gate with the sampler linked in. The two loops read 24 constant index tables holding
81,840 entries in all.

In a scratch copy of the generated C, `narrow_tables.py` changes only the storage type and
the corresponding helper argument type for those tables. It checks every entry against the
new storage width. The coefficient tables use 8-bit storage and the pair-output tables use
32-bit storage. The two loop bodies, their arithmetic, and the stored values are preserved.
Together the tables shrink from 654,720 to 204,600 bytes.

The three binaries were retimed together under the reference policy.

| Kernel | Median, ms | CV | Ratio to default |
| --- | ---: | ---: | ---: |
| Default | 3.201 | 0.2% | 1.000× |
| Range IR | 3.544 | 1.0% | 1.107× |
| Range IR with narrower tables | 3.290 | 0.4% | 1.028× |

Five runs per binary rotate the three routes. All 15 pass the compiled gate. Narrowing
the 24 tables removes 254 µs of the 343 µs gap, or 74%, and brings the result
to 1.028× default. The diagnostic three-way comparison measured a 73% reduction.
The experiment measures the combined effect of the smaller tables and the instructions
Clang emits for their loads. [#623](https://github.com/PREDICT-EPFL/scaly/issues/623) owns
the post-cutover change.
[Reference timings](reference_timings.csv) · [Diagnostic timings](timings.csv)

## Chain derivative stages

At `00471d12`, the dominant mapped family does extra arithmetic in the Hessian at all
three sizes.
The operation counts below come from lowered programs before C optimization.
`count_stages.py` also counts uses of arithmetic nodes once per store in the Range IR
body. This reveals when expressions get copied across stores. It does not weight loops
or account for sharing later in bufferization. [Per-pass counts](chain_stage_counts.tsv)

| Masses | Default ops/stage | Range ops/stage | Repeated node uses after inline stores | After scalarize |
| --- | ---: | ---: | ---: | ---: |
| 3 | 3,285 | 3,968 | 0 | 98,286 |
| 5 | 17,383 | 21,526 | 0 | 734,881 |
| 9 | 46,736 | 67,281 | 3 | 2,170,438 |

The cross-store repetition first appears in `scalarize`. Scheduling leaves the counts
unchanged. The compiler shares some of those uses when it emits the stores.

Samples in the compiled derivative loop separate the stage from later output packing.
The arithmetic category includes floating-point adds, multiplies, divides, square roots,
and related instructions. Other stack accesses use the stack pointer and exclude the
arithmetic instructions already counted. The slab itself resides in caller workspace
for all three Hessians. Each estimate multiplies the profile fraction by the native
median for that route. [Raw sample counts](chain_profile_counts.csv)

| Masses | Total gap, µs | Extra time in stage, µs | Extra arithmetic time, µs | Extra time in other stack accesses, µs | Arithmetic and stack share of gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 7.98 | 6.80 | 2.51 | 2.71 | 65% |
| 5 | 36.49 | 31.51 | 8.35 | 17.78 | 72% |
| 9 | 128.70 | 112.18 | 46.52 | 46.50 | 72% |

The slowdown is concentrated in the derivative loop's arithmetic and local stack
traffic. Those instruction categories account for most of each gap. The per-pass
counts identify scalarization as the source of copied arithmetic. The stack samples
combine compiler temporaries with local buffers in the generated C. Both routes use
one lane across the derivative stage on this target at all three sizes.

The draft shared-value change in [PR #616](https://github.com/PREDICT-EPFL/scaly/pull/616)
is a control for M=3. Its generated kernel keeps the same 80,640-byte slab and changes the
dispatch count from 3,968 to 3,966. A fresh gated comparison measured 20.257 µs through
main's Range IR and 20.113 µs through the draft, a 0.7% change. All ten native runs passed.
[Raw timings](rechecks.csv)

[#595](https://github.com/PREDICT-EPFL/scaly/issues/595)
owns the cross-horizon derivative slabs.

In the Jacobian at M=3, the Range IR derivative loop writes 4,320 doubles into a stack slab.
The separate pack helper accounts for 674 of 6,201 CPU-time samples, or 10.9% of the
Range kernel. At the measured median that is about 0.61 µs, compared with a 0.32 µs
total gap. The derivative loop itself has a lower estimated time than the default
stage under this profiler. The packed output pass explains the small regression in
this diagnostic. Its owner is [#595](https://github.com/PREDICT-EPFL/scaly/issues/595).

### Fused-kernel follow-up

The [earlier fusion sweep](https://github.com/PREDICT-EPFL/scaly/pull/617#issuecomment-7523852375)
removed the caller workspace for the three Chain Hessians. Their run times stayed within
0.975–1.004× the Range IR baseline at `00471d12`. In the emitted M=9 code, each stage
wrote 3,858 scratch entries, including 2,411 literal zeros, and the fused pack read 816.
Clang inlined the lane helpers, so its time trace covered the packed kernel as a whole.

The [updated sweep](https://github.com/PREDICT-EPFL/scaly/pull/617#issuecomment-7525931600)
rebases [#595](https://github.com/PREDICT-EPFL/scaly/issues/595) on `c471fff0` and skips
scratch writes that no fused store reads. All 90 timed runs passed their numerical gates.
The [merged pull request](https://github.com/PREDICT-EPFL/scaly/pull/617) reports
byte-identical generated C for each of the six cells between the timed revision and
the final head. The squash merge `c0c9ac6` has the same tree as that final head.

| Cell | Default µs | Main Range IR µs | Fused Range IR µs | Fused / default | Fused / main Range IR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chain M=3 | 15.96 | 26.22 | 18.02 | 1.12924× | 0.687× |
| Chain M=5 | 97.50 | 136.92 | 102.37 | 1.04994× | 0.748× |
| Chain M=9 | 256.36 | 373.80 | 270.88 | 1.05664× | 0.725× |
| Chain Jacobian M=3 | 6.77 | 4.32 | 4.09 | 0.604× | 0.947× |

M=9 now compiles in 4.9 s, compared with 128.2 s for Range IR at `c471fff0` and 7.1 s
for default lowering. The early fused kernel took 12.5 s and emitted 1.79 MB of C.
The updated branch emits 0.86 MB. M=3 and M=9 still exceed 1.05× at the measured
medians. M=5 sits at the threshold. The Jacobian clears it on `c471fff0` and on the
fusion branch.

An earlier experiment joined small scatter sums with distinct sources and sped up
Chain while slowing down Race Cars. The merged version limits joining to reshaped
scatters that share a source and emits the same C as the pre-merge baseline for Race
Cars N=5 and N=400.

### Remaining Chain Hessian runtime gap

I rebuilt both routes on `577b3a1b` and measured them on la015 with the reference
CPU policy. Each median uses five fresh runs per route on CPU 3. All four builds
passed both stock gates, and all 20 native timings and four sampled runs passed.
The sample build preserves the original kernel object's machine code. The target allows four lanes.
Register pressure selects one lane for the mapped Hessian in both routes.

| Cell | Default µs | Range IR µs | Ratio | CV default / Range | Floating ops per stage default / Range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chain M=3 | 16.136 | 18.029 | 1.117× | 0.07% / 0.46% | 3,285 / 3,387 |
| Chain M=9 | 257.173 | 270.868 | 1.053× | 0.41% / 0.56% | 46,736 / 48,046 |

The default stage writes 78 or 816 Hessian entries directly to packed output.
Range IR first writes that many entries to stage scratch. Two loops then read
the scratch through index tables and write the output. No slab spans the horizon.
The profile counts scratch stores where the stack offset matches the C scratch
index. The packing count includes the reads, index calculation, additions and
output stores in the fused epilogue. For default lowering it includes the final
output store sites, with floating-point instructions and stack accesses counted
separately. Each estimate multiplies the instruction sample fraction by its
route's native median. [Profile counts](post_fusion_profile.csv)

| Cell | Total gap µs | Scratch stores and packing µs | Stage arithmetic µs | Other stack accesses µs | Other samples µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chain M=3 | +1.89 | +1.18 | +0.90 | −0.29 | +0.11 |
| Chain M=9 | +13.70 | +20.80 | +3.23 | −12.47 | +2.14 |

The extra scratch and packing time accounts for 62% of the M=3 gap. At M=9, it
exceeds the whole gap because Range IR spends less time on other stack accesses.
Lowered arithmetic is still about 3% higher at both sizes. [#619](https://github.com/PREDICT-EPFL/scaly/issues/619)
owns direct packing and will measure how much time the new schedule saves.

Reproduce this run from a clean checkout of `577b3a1b` on la015 after `uv sync --locked`.
Use the absolute path to this note's directory for `notes` and a fresh output
directory for `out`.

```bash
bash "$notes/post_fusion.sh" "$out"
uv run --no-sync "$notes/post_fusion_summary.py" "$out"
SCALY_AVX512=0 PYTHONPATH="$PWD:$PWD/src" uv run --no-sync "$notes/count_stages.py" 3 9
```

## Reproduction

The full worktree log, provenance sidecars, generated code, gated binaries and sample
files are in `benchmarks/results/range-ir-611/` on la015. Run `uv sync --locked` in a
clean checkout at `00471d12`, then use the commands below with the reference CPU
policy active. Set `notes` to the absolute path of this directory in a checkout
that contains the study.

```bash
export SCALY_AVX512=0 SCALY_VECTOR_LIBM=glibc SCALY_CC=clang-20 CXX=clang++-20
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
unset SCALY_LANES
export PYTHONPATH="$PWD/internal/notes/range_ir_schedule_2026_12:$PWD:$PWD/src"
notes=/path/to/study-checkout/internal/notes/range_ir_regressions_2026_12_08
study="$PWD/benchmarks/results/range-ir-611"

build_case() {
  local workload=$1 size=$2 route=$3
  local out="$study/diagnostic/$workload/$size/$route"
  SCALY_STUDY_RANGE_IR="$route" SCALY_CACHE_DIR="$out/jit" \
    bash "$notes/locked.sh" taskset -c 3 uv run --no-sync benchmarks/run.py sweep \
    --workloads "$workload" --sizes "$size" --backends scaly --repetitions 1 \
    --order-seed 0 --benchmark-min-time 0.5s --headline --boost off --out "$out/sweep.csv"
}
```

Use route 0 for default and 1 for Range IR. Hold `~/.scaly-measuring` for timed
blocks. `locked.sh` takes and releases it. `repeat.py` times binaries in fresh
processes. `retime.sh` reruns the validated binaries and checks the reference CPU
policy before and after each sample. The scripts can live outside the clean checkout
used to run the original compiler.

After calling `build_case` for both routes of each cell in the table, retime the
whole grid and reproduce the Chain pass counts.

```bash
bash "$notes/retime.sh"
PYTHONPATH="$PWD:$PWD/src" uv run --no-sync "$notes/count_stages.py" 3 5 9
```

Build both original C=32 binaries, narrow the selected tables, and time the three
binaries in rotating order. Run this from the same shell as the setup block.

```bash
build_case unbumpercars 32 0
build_case unbumpercars 32 1

case_dir="$study/diagnostic/unbumpercars/32"
cell="$case_dir/1/repeat_1/unbumpercars/scaly_C32"
pair=$(mktemp -d "$study/c32-triplet.XXXXXX")
mkdir -p "$pair/0" "$pair/1" "$pair/2/repeat_1/unbumpercars"
ln -sr "$case_dir/0/repeat_1" "$pair/0/repeat_1"
ln -sr "$case_dir/1/repeat_1" "$pair/1/repeat_1"
bash "$notes/locked.sh" taskset -c 3 uv run --no-sync "$notes/narrow_tables.py" \
  "$cell" "$pair/2/repeat_1/unbumpercars/scaly_C32"
bash "$notes/locked.sh" taskset -c 3 uv run --no-sync "$notes/repeat.py" reference "$pair" 0 1 2
cat "$pair/timing.json"
```

To reproduce the C=32 profile from the generated Range IR binary, use the same
`cell` path.

```bash
bash "$notes/locked.sh" taskset -c 3 uv run "$notes/profile.py" "$cell" /path/to/profile-c32
uv run "$notes/profile_summary.py" /path/to/profile-c32 lanes_12 lanes_14
```

The profiler recompiles with line tables, verifies that the original and instrumented
kernel object `.text` bytes match, and collects process CPU timer samples from the
native executable. It leaves the original artifacts available for comparison.
