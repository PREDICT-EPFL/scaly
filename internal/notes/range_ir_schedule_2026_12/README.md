# Range IR scheduling measurements on la015

[Issue #560](https://github.com/PREDICT-EPFL/scaly/issues/560) and the
[measurement plan](https://github.com/PREDICT-EPFL/scaly/pull/568). The first
run measured Range IR at `11a5cf6d` after Part 7. The second measured
`f9072f1b` after Part 8. Both ran a fresh main baseline at `501e02aa`.
Each entry is the median and range across five fresh native processes.

The grid ran on CPU 3 with the performance governor and boost off. GCC
13.3.0 and Clang 20.1.8 used `-march=native -mno-avx512f`. The compiler
preprocessor selected four lanes for `auto`. The issue's 912 µs, 18 µs and
85–125 ns figures came from eight-lane AVX-512 runs. In each run, all 24
cells passed their numerical gates and all 120 timing processes finished.
The first grid took 139 seconds in `study-range-ir-560`. The second took
136 seconds in `study-range-ir-560-r2`. The [Part 7 summary](summary.csv)
and [Part 8 summary](rerun_f9072f1b/summary.csv) include the sample
coefficient of variation for each row.

## 1. Fatrop paper chain, six masses

| Lowering | First run, µs | Second run, µs | Max absolute error vs CasADi | Integer divides / remainders in vector helpers |
| --- | ---: | ---: | ---: | ---: |
| Main | 4,647.4 [4,641.4–4,651.2] | 4,646.5 [4,645.3–4,659.1] | 1.07e-14 | 60 / 28 |
| Range IR | 621.9 [620.0–626.4] | 622.0 [621.2–623.8] | 1.11e-14 | 0 / 0 |

Range IR passes the Fatrop pins at both revisions and beats 912 µs by
290 µs with four lanes. Its median moved by 0.02% between runs. The
[main stage body](c/main/fatrop/paper_M6_N25_stages_mapped_hess.c#L6683) writes
separate direction-sized link products to scratch and recovers coordinates
with quotient and remainder. The
[Range IR body](rerun_f9072f1b/c/branch/fatrop/paper_M6_N25_stages_mapped_hess.c) keeps the
products together and uses affine indices in its vector helpers. The counts
cover helper bodies, including inlined stage code, and exclude the
compile-time remainder tests for tail lanes. The
[Part 7 replay](raw/fatrop.json) and [Part 8 replay](rerun_f9072f1b/raw/fatrop.json)
record the counts per procedure.

An untimed render of December's guarded oracle found 12 private Boolean
buffers of 1,638 entries on main and zero on both Range IR revisions. The
[main source](c/main/fatrop-guarded/paper_chain_M6_stages_mapped_hess.c#L6145)
expands the masks over the direction axis. The
[Range IR source](rerun_f9072f1b/c/branch/fatrop-guarded/paper_chain_M6_stages_mapped_hess.c)
has no matching predicate-expansion loop. The
[buffer counts for main](rerun_f9072f1b/raw/main-fatrop-guarded.json) and
[Range IR](rerun_f9072f1b/raw/branch-fatrop-guarded.json) include numeric buffers of that size.

## 2. Mapped and explicit matrix-vector product

| Compiler | Form | Main, first run, µs | Main, second run, µs | Range IR, Part 7, µs | Range IR, Part 8, µs |
| --- | --- | ---: | ---: | ---: | ---: |
| GCC | Mapped | 26.46 [26.45–26.48] | 26.46 [26.44–26.49] | 74.85 [74.73–74.90] | 30.75 [30.34–31.08] |
| GCC | Explicit | 130.98 [128.84–132.20] | 128.79 [127.20–129.76] | 80.18 [79.80–80.58] | 30.35 [30.34–30.89] |
| Clang | Mapped | 26.59 [26.54–26.62] | 26.92 [26.86–27.00] | 93.55 [93.51–93.70] | 30.69 [30.49–30.75] |
| Clang | Explicit | 181.87 [171.63–188.79] | 181.13 [176.60–184.08] | 95.09 [95.08–95.18] | 30.27 [30.21–30.29] |

The within-2× pin holds at both revisions and with both compilers. With
Part 8, the two forms are within 1.4% of one another. Its mapped times fell
59% with GCC and 67% with Clang. They still exceed the 18 µs historical
native-eight reference by roughly 13 µs and trail the matching four-lane
main results by 16% and 14%, respectively.

The [Part 7 mapped code](c/branch/matvec/mapped/mapped.c#L86) finishes one
output row at a time. In Part 8, the
[mapped](rerun_f9072f1b/c/branch/matvec/mapped/mapped.c#L86) and
[explicit](rerun_f9072f1b/c/branch/matvec/explicit_product/explicit_product.c#L89)
kernels advance four independent output rows through each trip. Both
retain unit-stride loads from the staged input and broadcast weights.
Disassembly found zero gathers on both compilers, and the exact-order
checks matched a sequential 512-term reference bit for bit with
floating-point contraction disabled.

## 3. Gram product, 8 × 16

| Compiler | Lanes | Main, first run, ns | Main, second run, ns | Range IR, Part 7, ns | Range IR, Part 8, ns |
| --- | --- | ---: | ---: | ---: | ---: |
| GCC | 4 | 118.00 [117.95–122.02] | 117.87 [117.81–118.00] | 116.54 [115.58–117.68] | 115.82 [115.28–116.20] |
| GCC | 8 | 314.42 [312.80–315.20] | 315.25 [314.92–317.05] | 338.37 [338.29–344.06] | 343.11 [341.79–346.39] |
| GCC | Auto (4) | 117.84 [117.79–118.93] | 119.08 [119.00–123.37] | 116.24 [115.89–120.54] | 116.83 [116.58–118.35] |
| Clang | 4 | 119.33 [118.88–121.02] | 120.56 [120.40–121.07] | 123.36 [123.18–126.03] | 125.04 [124.91–127.47] |
| Clang | 8 | 298.00 [296.31–471.96] | 301.09 [300.38–311.56] | 175.63 [175.61–175.67] | 176.95 [176.94–296.08] |
| Clang | Auto (4) | 119.26 [118.72–121.02] | 120.54 [120.26–122.55] | 123.65 [123.25–126.21] | 124.96 [124.89–127.69] |

The schedule pin passes at both revisions. Every cell copied the right
transpose. The [Range IR fixed-eight code](rerun_f9072f1b/c/branch/gram/8/gram.c#L92)
uses one eight-lane group for each row update, while
[main](rerun_f9072f1b/c/main/gram/8/gram.c#L70) updates the copied data with
scalar C. All Gram C files are byte-identical across runs.

The maintainer accepted that the historical fixed-eight timing pin requires
AVX-512. With AVX-512 off, this study judges only the schedule pin and
records the times for reference. Each fixed-eight update takes two
256-bit halves on this target.

The [first spread recheck](raw/spread-recheck.json) brought main/Clang
explicit product to 187.05 µs with 1.93% variation and main/Clang fixed-eight
Gram to 303.54 ns with 1.47% variation. The second grid had a slow 296 ns
sample in Range IR fixed-eight Gram with Clang. Five fresh one-second
processes came back at 175.67 ns [175.62–178.17] with 0.64% variation.
See the [second spread recheck](rerun_f9072f1b/raw/spread-recheck.json).

## 4. Unbumpercars, eight cars

| Lowering | First run, ms | Second run, ms | Counted arithmetic per car, first → second |
| --- | ---: | ---: | ---: |
| Main | 0.4024 [0.4020–0.4056] | 0.4059 [0.4053–0.4083] | 976,438 → 976,438 |
| Range IR | 262.1202 [261.0837–262.3266] | 6.3744 [5.5760–6.5451] | 143,388,616 → 3,207,624 |

The maintainer moved the 5% runtime gate to example 4 of
[#571](https://github.com/PREDICT-EPFL/scaly/issues/571). These are
measurements for that follow-up. The Part 8 median is 41× faster than
Part 7 and 15.7× the time of its matching main baseline. Both runs passed
the CasADi MX correctness check. The sweep calls Range IR directly without
replaying the default optimization pipeline.

In [Part 7](c/branch/unbumpercars/ctdt_scaly_problem_N8_walls_hess_lower.c#L3170)
the per-car derivative recomputed the 256-term hidden-layer dot product
512 times per car, seed, and hidden-layer row. The repeated loop accounted
for 91% of sampled cycles in the [first profile](raw/unbumpercars-profile.json).
[Part 8](rerun_f9072f1b/c/branch/unbumpercars/ctdt_scaly_problem_N8_walls_hess_lower.c#L3196)
computes it once per point into `s24` and reads that buffer in the next
reduction. The new structural test also checks that an invariant dense
reduction executes once per point.

The one-second Unbumpercars recheck still spread from 5.46 to 6.60 ms
(6.27 ms median, 7.18% variation). Six more processes with 256 calls each
reproduced the spread. Their instruction counts stayed within 1,000 of
8.59 billion and their effective frequencies stayed near 3.94 GHz. The faster process took
fewer cycles for the same work. The source of that cycle variation remains
unresolved. Both runs put the improvement at about 40×.
See the [counter samples](rerun_f9072f1b/raw/unbumpercars-counters.json).

## Structural checks

At Part 7, all 158 cases in the scheduler, vectorization, expansion and
stage-removal test files passed. At Part 8, 26 targeted tests passed with
GCC, covering reduction placement, exact matrix-vector order, aliasing,
32-bit integer views, and direct and mapped Gram calls. The four
matrix-vector schedule and exact-order cases also passed with Clang.

## Reproduction

Run from the clean checkout of the measured Range IR revision. Use an
absolute path to the scripts as `driver`. For Part 8, set the output
directory to `benchmarks/results/range-ir-560-r2` and the session name
to `study-range-ir-560-r2`.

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

The Part 7 follow-up runs use the measurement lock and the same core.
The profile reuses the sweep wrapper, rebuilds the kernel with debug line
information, and checks that the profiled and timed object code match.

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

For the Part 8 spread recheck and counter samples, take the same lock.
Each counter sample times 256 calls in a fresh process using the first
compiled Unbumpercars cell.

```bash
(
  set -e
  lock=~/.scaly-measuring
  (set -o noclobber; printf 'range-ir-560-r2 follow-up pid:%s\n' "$$" > "$lock")
  trap 'rm "$lock"' EXIT
  PYTHONPATH="$PWD" taskset -c 3 uv run --project "$PWD" --no-sync "$driver/recheck_spread.py" \
    "$study/full" "$study/assembled/raw/spread-recheck.json" \
    --cell gram_fixed_8 branch/gram/clang-20/8 \
    --cell unbumpercars branch/sweep/unbumpercars/repeat_1/unbumpercars/scaly_C8
  out="$study/perf-spread"
  mkdir -p "$out"
  cd "$study/full/branch/sweep/unbumpercars/repeat_1/unbumpercars/scaly_C8"
  for rep in 1 2 3 4 5 6; do
    awk '$1 == "cpu11" {print}' /proc/stat > "$out/$rep.sibling-before"
    taskset -c 3 perf stat -j -e cycles:u,instructions:u,cache-misses:u,task-clock,context-switches \
      --output "$out/$rep.counters.jsonl" -- ./benchmark --benchmark_min_time=256x \
      --benchmark_format=json > "$out/$rep.timing.log"
    awk '$1 == "cpu11" {print}' /proc/stat > "$out/$rep.sibling-after"
  done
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
