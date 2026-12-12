# Four-worker Linux CI scheduling and the GCC 14/15 banded compile

Measurements for [#633](https://github.com/PREDICT-EPFL/scaly/issues/633). The Linux `platforms`
job ran 5,982 tests on four xdist workers in 2,000–2,650 s, and three banded sparse factorization
cases took 200–380 s each against 5 s in total on la015. Two separate causes add up to that:

1. **Scheduling.** xdist's default `load` mode hands each worker contiguous chunks of the
   collection. Every `tests/integration/test_piqp_*` file lands on one worker, which then runs
   alone for about 1,060 s while the other three sit idle. Work stealing (`--dist=worksteal`)
   moves the pending tests of the busy worker to idle ones.
2. **Compiler cost.** GCC 14 and 15 spend 75–135 s compiling one 37 KB banded factorization
   source that GCC 13 compiles in under 4 s. This time is inside the test, all of it in the
   compiler process, and no scheduler removes it. It is a separate fix.

## Scheduling

Every run started with an empty JIT directory and ran the default selection with four workers.
Each executed the same 5,982 node IDs (digest `903593cd49f3` from `summarize.py`), and all
passed. The hosted runner pool mixes CPUs, so runs are compared on the same model. Busy is the
time spent inside tests divided by four times the elapsed time.

| CPU | Scheduler | Elapsed | Busy | Time with one worker in a test |
| --- | --- | ---: | ---: | ---: |
| Intel Xeon 6975P-C | load | 1,746.7 s | 47% | 1,064 s |
| Intel Xeon 6975P-C | load | 1,884.3 s | 46% | 1,186 s |
| Intel Xeon 6975P-C | worksteal | 1,114.8 s | 89% | 75 s |
| AMD EPYC 9V74 | load | 2,050.7 s | 49% | 1,055 s |
| AMD EPYC 9V74 | load, `--maxschedchunk=2` | 1,995.5 s | 52% | 1,024 s |
| AMD EPYC 9V74 | worksteal | 1,402.8 s | 90% | 98 s |
| AMD EPYC 9V45 | worksteal | 1,064.8 s | 92% | 37 s |

Work stealing shortens the run by 36–41% on the Xeon and 32% on the EPYC 9V74. Smaller dispatch
chunks do not help, because the initial distribution already gives one worker the whole
integration block. With all four workers busy, each test takes longer (time inside tests rises
from 4,020 s to 5,058 s on the EPYC 9V74), since four vCPUs share cores, but the elapsed time
still falls. The banded compiles are 85–133 s with one or two workers busy and 150–265 s with
four, against 80–85 s alone on the same runner type.

`summary.txt` is the full output of `python summarize.py runs/*`. `runs/` holds the raw timelines
recorded by `worker_timing.py`, a pytest plugin that appended one JSON line per test and per
banded compile. It was loaded with `-p worker_timing` on the diagnostic branch of
[#636](https://github.com/PREDICT-EPFL/scaly/pull/636) (commits `e04d3a6e` and `53147f2f`, runs
48982247004 and 48986038650) and is not part of CI.

## GCC 14 and 15 compile time

`banded_natural.c` is the generated source of
`tests/linalg/test_sparse.py::test_factors_and_solves_match_scipy[banded-natural]` at vector width
4 (SHA-256 `ceba5763…`). `repro.sh CC [routine] [flags]` compiles it with Scaly's JIT flags,
optionally keeping one of the four kernel calls.

On la015 (AMD Ryzen 9 7940HS), with `-O2 -march=native -mno-avx512f -fno-math-errno -fPIC`
(`la015_gcc-13.txt`, `la015_gcc-15.txt`):

| Compiler | Time | Dominator optimization | Backwards jump threading | Tree VRP |
| --- | ---: | ---: | ---: | ---: |
| GCC 13.3 | 0.54 s | 0.19 s | 0.00 s | 0.00 s |
| GCC 15.2 (Ubuntu 26.04 packages) | 135.57 s | 83.66 s | 26.83 s | 24.86 s |

On a hosted Intel Xeon 6973P-C (`hosted_gcc_repro.txt`), same flags:

| Compile | Time |
| --- | ---: |
| GCC 13 | 3.39 s |
| GCC 14 | 75.48 s |
| GCC 15 | 82.53 s |
| GCC 15, `sparse_cholesky` call only | 35.25 s |
| GCC 15, `solve_pos` call only | 1.87 s |
| GCC 15, `-fno-thread-jumps` | 9.91 s |
| GCC 15, `-fno-tree-dominator-opts` | 29.10 s |
| GCC 15, `-fno-tree-vrp` | 62.38 s |
| GCC 15, `-fno-thread-jumps -fno-tree-dominator-opts` | 4.97 s |
| GCC 15, `-O1` | 8.16 s |

The regression appeared in GCC 14 and is mostly jump threading. The `sparse_cholesky` routine
alone, a fully unrolled factorization over constant index arrays, carries the largest share. The
other single-routine numbers are not additive, since dropping calls also drops the data flow
between them. Neither flag is a fix for Scaly: the issue keeps optimization as it is, and the cost
reaches every user who builds this kind of solver with GCC 14 or later.

```bash
./repro.sh gcc-15                       # ~80–135 s
./repro.sh gcc-15 all -fno-thread-jumps # ~10 s
./repro.sh gcc-13                       # under 4 s
```
