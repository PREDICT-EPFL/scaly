# Range IR scheduling measurements on la015

[Issue #560](https://github.com/PREDICT-EPFL/scaly/issues/560) and the
[measurement plan](https://github.com/PREDICT-EPFL/scaly/pull/568). Each entry is
the median and range across five fresh native processes. Main is `501e02aa`.
The Range IR revision is the approved Part 7 benchmark revision recorded in
the [raw provenance](raw/branch-unbumpercars.csv.provenance.json).

The grid ran on CPU 3 with the performance governor and boost off. GCC
13.3.0 and Clang 20.1.8 used `-march=native -mno-avx512f`. The compiler
preprocessor selected four lanes for `auto`. The issue's 912 µs, 18 µs and
85–125 ns figures came from eight-lane AVX-512 runs. All 24 cells passed
their numerical gates and all 120 timing processes finished. The grid took 139 seconds in
`study-range-ir-560`. The [summary](summary.csv) includes the sample coefficient
of variation for each row.

## 1. Fatrop paper chain, six masses

| Lowering | Hessian, µs | Max absolute error vs CasADi | Integer divides / remainders in vector helpers |
| --- | ---: | ---: | ---: |
| Main | 4,647.4 [4,641.4–4,651.2] | 1.07e-14 | 60 / 28 |
| Range IR | 621.9 [620.0–626.4] | 1.11e-14 | 0 / 0 |

Range IR passes both numerical pins and beats 912 µs by 290 µs with four
lanes. Main misses the time pin by 3,735 µs. The
[main stage body](c/main/fatrop/paper_M6_N25_stages_mapped_hess.c#L6683) writes
separate direction-sized link products to scratch and recovers coordinates
with quotient and remainder. The
[Range IR body](c/branch/fatrop/paper_M6_N25_stages_mapped_hess.c) keeps the
products together and uses affine indices in its vector helpers. The counts
cover helper bodies, including inlined stage code, and exclude the
compile-time remainder tests for tail lanes. The
[raw replay](raw/fatrop.json) records the counts per procedure.

An untimed render of December's guarded oracle found 12 private Boolean
buffers of 1,638 entries on main and zero in Range IR. The
[main source](c/main/fatrop-guarded/paper_chain_M6_stages_mapped_hess.c#L6145)
expands the masks over the direction axis. The
[Range IR source](c/branch/fatrop-guarded/paper_chain_M6_stages_mapped_hess.c)
has no matching predicate-expansion loop. The
[buffer counts for main](raw/main-fatrop-guarded.json) and
[Range IR](raw/branch-fatrop-guarded.json) include numeric buffers of that size.

## 2. Mapped and explicit matrix-vector product

| Compiler | Lowering | Mapped, µs | Explicit, µs | Slower / faster |
| --- | --- | ---: | ---: | ---: |
| GCC | Main | 26.46 [26.45–26.48] | 130.98 [128.84–132.20] | 4.95× |
| GCC | Range IR | 74.85 [74.73–74.90] | 80.18 [79.80–80.58] | 1.07× |
| Clang | Main | 26.59 [26.54–26.62] | 181.87 [171.63–188.79] | 6.84× |
| Clang | Range IR | 93.55 [93.51–93.70] | 95.09 [95.08–95.18] | 1.02× |

Range IR meets the within-2× pin with both compilers. Mapped misses the 18 µs
reference by 56.85 µs with GCC and 75.55 µs with Clang. Main at four lanes is
26.5–26.6 µs, so the Range IR regression is also present at the same width
(2.83× and 3.52× slower).

Both Range IR forms put four inputs in adjacent lanes, copy the strided
input once per group, read the staged input at unit stride in the reduction,
and broadcast the weight. Disassembly found zero gather instructions.
The 512 terms accumulate in index order. Main's
[mapped code](c/main/matvec/mapped/mapped.c#L80) advances four independent
output rows through each trip of the inner reduction. Range IR's
[mapped code](c/branch/matvec/mapped/mapped.c#L78) and
[explicit code](c/branch/matvec/explicit_product/explicit_product.c#L78)
advance one vector accumulator through all 512 trips before advancing the
output row. The lost independent accumulators are the likely main cause of
the mapped slowdown. The mapped form also writes a 12-row scratch tile
before copying to the destination. The explicit form writes its output
directly and takes about as long.

## 3. Gram product, 8 × 16

Every cell copied the right transpose.

| Compiler | Lane setting | Main, ns | Range IR, ns |
| --- | --- | ---: | ---: |
| GCC | 4 | 118.00 [117.95–122.02] | 116.54 [115.58–117.68] |
| GCC | 8 | 314.42 [312.80–315.20] | 338.37 [338.29–344.06] |
| GCC | Auto (4) | 117.84 [117.79–118.93] | 116.24 [115.89–120.54] |
| Clang | 4 | 119.33 [118.88–121.02] | 123.36 [123.18–126.03] |
| Clang | 8 | 298.00 [296.31–471.96] | 175.63 [175.61–175.67] |
| Clang | Auto (4) | 119.26 [118.72–121.02] | 123.65 [123.25–126.21] |

Range IR meets the one-group schedule pin. At fixed eight, its
[generated C](c/branch/gram/8/gram.c#L92) calls a single eight-lane helper for
the transpose and for each output-row update. Main
[copies and updates scalar elements](c/main/gram/8/gram.c#L70) at fixed eight
because eight columns fall below its two-group widening threshold.

Range IR fixed eight takes 2.91× its own auto time with GCC and 1.42× with
Clang. It exceeds the historical 125 ns upper bound by 213 ns and 51 ns,
respectively. Under the planned AVX-512-off flags, each eight-double update
uses two 256-bit halves. Disassembly shows GCC accumulating the fixed-eight
halves on the stack; Clang retains register accumulators. The fixed-eight
timing miss persists with the requested copy and vector schedule. The
historical native-eight comparison would require AVX-512.

Two main/Clang cells had high spread. Five fresh one-second runs reduced
the coefficient of variation from 3.47% to 1.93% for the explicit product
(187.05 µs median, 185.01–193.56 µs) and from 23.46% to 1.47% for fixed-eight
Gram (303.54 ns median, 297.79–307.33 ns). The slow 472 ns Gram sample did
not recur. Neither rerun changes the pin assessment. The
[rerun samples](raw/spread-recheck.json) are separate from the grid.

## 4. Unbumpercars, eight cars

| Lowering | Hessian, ms | Counted arithmetic per car in the dominant map |
| --- | ---: | ---: |
| Main | 0.4024 [0.4020–0.4056] | 976,438 |
| Range IR | 262.1202 [261.0837–262.3266] | 143,388,616 |

Range IR misses the 5% pin by a factor of about 620 against the 0.423 ms
upper bound. It takes 651× the main runtime with the same four-lane flags
and passes the CasADi MX check. The sweep calls Range IR directly without
replaying the default optimization pipeline.

The Range IR [per-car second derivative](c/branch/unbumpercars/ctdt_scaly_problem_N8_walls_hess_lower.c#L3170)
recomputes a 256-term hidden-layer dot product inside another 256-trip
reduction. The inner sum depends on the car, the seed and the 128-trip row,
so the enclosing 256-trip range and the two output columns repeat it 512
times. That source loop executes 268,435,456 term updates per Hessian. The
[main C](c/main/unbumpercars/ctdt_scaly_problem_N8_walls_hess_lower.c#L771)
materializes intermediate network derivatives. A profile using identical
kernel object code attributes 91% of sampled Range IR cycles to the
two machine-code copies of the repeated inner dot product. Preserving that
intermediate is the first runtime gate to check in the buffer-lifetime work
for [#561](https://github.com/PREDICT-EPFL/scaly/issues/561). See the
[profile record](raw/unbumpercars-profile.json) for the two sampled ranges.

## Structural checks

The existing Range IR tests passed all 158 cases in the scheduler,
vectorization, expansion and stage-removal files. They exercise ordered
matrix-vector sums, aliasing and 32-bit integer views, and test that mapped
and direct Gram calls share one lowering. The grid checks the runtime part
of example 4 separately.

## Reproduction

Run from the clean checkout of the measured Range IR revision. Use an
absolute path to the scripts from this commit as `driver`.

```bash
main=$(mktemp -d /tmp/scaly-range-ir-560-main.XXXXXX)
export SCALY_STUDY_EXPECTED_MAIN=501e02aa
git worktree add --detach "$main" "$SCALY_STUDY_EXPECTED_MAIN"
uv sync --locked
(cd "$main" && uv sync --locked)
study="$PWD/benchmarks/results/range-ir-560"
export SCALY_STUDY_EXPECTED_HEAD=$(git rev-parse HEAD)

(cd "$main" && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 SCALY_CC=gcc-13 CXX=clang++-20 SCALY_CACHE_DIR="$study/smoke-jit" \
  taskset -c 3 uv run --no-sync benchmarks/run.py smoke)
bash "$driver/run.sh" smoke "$main" "$study/smoke-verified"
mkdir -p "$study/full"
tmux new-session -d -s study-range-ir-560 -c "$PWD" \
  "bash '$driver/run.sh' full '$main' '$study/full' > '$study/full/session.log' 2>&1"
```

The runner prints each command and writes its log to `full/run.log`. It
uses the November native timer for Fatrop (200 batches per process),
Google Benchmark for the products, and
`benchmarks/run.py sweep --workloads unbumpercars --sizes 8 --backends scaly --repetitions 5 --headline --boost off`
for Unbumpercars. The smoke uses one process and C = 2 for the sweep.

After the grid finishes, collect the artifacts and remove the temporary
main checkout.

```bash
for revision in main branch; do
  uv run --no-sync benchmarks/run.py report "$study/full/$revision"
done
uv run --project "$PWD" --no-sync "$driver/summarize.py" "$study/full" "$study/assembled"
```

The follow-up runs use the measurement lock and the same core. The profile
reuses the sweep wrapper, rebuilds the kernel with debug line information,
and checks that the profiled and timed object code match.

```bash
(
  set -e
  lock=~/.scaly-measuring
  (set -o noclobber; printf 'range-ir-560 follow-up pid:%s\n' "$$" > "$lock")
  trap 'rm "$lock"' EXIT
  taskset -c 3 uv run --project "$PWD" --no-sync "$driver/profile_unbumpercars.py" \
    "$study/full" "$study/unbumpercars-profile"
  perf annotate --stdio -i "$study/unbumpercars-profile/branch/perf.data" \
    --symbol SCALY_KERNEL_ctdt_scaly_problem_N8_walls_hess_lower
  PYTHONPATH="$PWD" taskset -c 3 uv run --project "$PWD" --no-sync "$driver/recheck_spread.py" \
    "$study/full" "$study/assembled/raw/spread-recheck.json"
)
```

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 SCALY_CC=gcc-13 SCALY_AVX512=0 \
  SCALY_CACHE_DIR="$study/verify-jit" taskset -c 3 uv run --no-sync pytest -q --range-ir \
  tests/passes/range/test_schedule.py tests/passes/range/test_vectorize.py \
  tests/passes/range/test_expand.py tests/passes/range/test_remove_stage.py

export SCALY_STUDY_BRANCH="$PWD" SCALY_AVX512=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
for revision in main branch; do
  (
    if test "$revision" = main; then
      cd "$main"
      export SCALY_STUDY_RANGE_IR=0
    else
      export SCALY_STUDY_RANGE_IR=1
    fi
    export PYTHONPATH="$driver:$PWD:$PWD/src"
    taskset -c 3 uv run --project "$PWD" --no-sync "$driver/measure.py" \
      fatrop_guarded "$study/guarded/$revision" --repetitions 1
  )
done
git worktree remove "$main"
```
