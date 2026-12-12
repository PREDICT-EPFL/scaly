# GCC time of the first multistage PIQP solve

Measurements for [#632](https://github.com/PREDICT-EPFL/scaly/issues/632), taken on la015 on
December 12, 2026 with GCC 13.3, the default JIT flags (`-O2 -march=native -mno-avx512f
-fno-math-errno -fPIC`), four vector elements, the `performance` governor and boost off.
`study/provenance.txt` records the machine, the compiler and both commits.

## The construct

After the Range IR cutover, `bufferize` spliced every branch of `sc.cond` into its caller. The
multistage PIQP solve `piqp_multistage_update_solve` became one C function of 20,903 lines, into
which GCC also inlines 687 forced-inline lane helpers at 1,271 call sites. Before the cutover, each branch was its own
procedure, and the largest function had 5,351 lines.

GCC's `-ftime-report` (`time_reports/`) puts the extra time in the back end of that one function.
Register-liveness dataflow and PRE cost grows faster than the function's size:

| Pass | Before cutover | Cutover | This change |
| --- | ---: | ---: | ---: |
| Back-end expansion of all functions | 19.0 s | 44.8 s | 16.9 s |
| `df live regs` and `df live&initialized regs` | 0.7 s | 15.0 s | 1.2 s |
| RTL PRE | 1.1 s | 4.9 s | 0.6 s |
| GCC compile and link, measured around it | 30.7 s | 54.1 s | 23.3 s |

Each column is one profiled build, read from the wall-clock column. `time_reports/<name>.json` has its sizes and timings.

## What was tried

Single builds of the cutover's C, rewritten as text (`outline.py`, `measure.py --rewrite`). All
were profiled with `-ftime-report` except the `noinline` one:

| Rewrite of the cutover C | GCC | Native solve |
| --- | ---: | ---: |
| None | 54.1 s | 227 µs |
| Lane helpers `noinline` instead of `always_inline` | 29.4 s | 262 µs |
| The nine `cond` branches over 50 lines moved into `static inline` functions | 28.8 s | 227 µs |

The outlined functions take every buffer they read as a pointer argument, up to 706 of them; the
three short branches stay inline.

Making the lane helpers `noinline` halves GCC time but slows the solve by 15%. Moving the branches
out keeps the solve and gives the same GCC saving, so the change restores roadmap decision #53:
`COND` lowers to an `IF` chain that calls one procedure per branch. Range IR scheduling of each
branch is unchanged. Bufferization now runs on each branch with only its parameters, so a branch's
private buffers belong to its procedure: they are declared and packed there instead of being
hoisted into the caller and shared with its other buffers.

## Controlled comparison

`study.sh` builds each shape three times per revision from an empty cache, alternating which
revision goes first, on CPU 3. It times generation and the GCC compile-and-link of the solve
separately, checks status, iterations and solution against PIQP, and then times native execution
as the median of seven batches of 1,000 solves. `summarize.py` prints `study/summary.txt`.

`mpc_qp(10, 4, 2, 3, seed=0)`, `piqp_multistage_update_solve`:

| Median of 3 | Cutover `95cbe399` | This change |
| --- | ---: | ---: |
| Generation | 23.4 s | 22.6 s |
| GCC compile and link | 48.5 s (48.5–51.2) | 17.9 s (17.7–18.9) |
| Native solve | 228 µs (227–228) | 217 µs (215–226) |
| C source | 1,990,605 B | 1,775,062 B |
| Shared library | 475,512 B | 457,136 B |
| Object file (profiled build) | 481,216 B | 476,480 B |
| Workspace (`_WORKSPACE_BYTES`) | 150,528 B | 148,736 B |

The banded case without equalities from `tests/integration/test_piqp_multistage.py`,
`piqp_banded_no_eq_solve`:

| Median of 3 | Cutover `95cbe399` | This change |
| --- | ---: | ---: |
| Generation | 15.4 s | 15.7 s |
| GCC compile and link | 13.3 s (12.9–13.7) | 5.6 s (5.6–5.9) |
| Native solve | 16.4 µs (16.4–17.9) | 16.1 µs (16.0–16.2) |
| C source | 811,847 B | 817,972 B |
| Shared library | 217,904 B | 226,248 B |
| Workspace (`_WORKSPACE_BYTES`) | 11,328 B | 24,128 B |

The banded workspace doubles. `pack_workspace` counts the private buffers of each branch procedure
against its caller's 64 KiB frame budget at every call, and cannot share them across calls, so more
of them spill to the workspace. Sharing buffers across procedure calls is #587's option (b).

Every build solves with PIQP's status and iteration count (9 and 1). The largest absolute
difference from PIQP's solution is 9.5e-13 and 1.4e-17 on both revisions.

## Commands

```bash
BASELINE=<checkout of 95cbe399> taskset -c 3 bash study.sh   # under ~/.scaly-measuring
uv run --no-sync python summarize.py
bash diagnostics.sh <checkout> <out> [--rewrite noinline|outline_all_inline]
```
