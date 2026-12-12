# Four-worker Linux CI scheduling and the GCC 14 and 15 banded compile

Measurements for [#633](https://github.com/PREDICT-EPFL/scaly/issues/633). The Linux `platforms`
job ran 5,982 tests on four pytest-xdist workers in 2,000–2,650 s. Three banded sparse factorization
cases took 200–380 s each there, against 5 s for all three on la015 with GCC 13. Two separate
causes add up to that:

1. **Scheduling.** xdist's default `load` mode hands each worker contiguous chunks of the
   collection. All 51 `tests/integration/test_piqp_*` tests land on one worker. That worker then
   runs alone for 1,055–1,157 s while the other three sit idle. Work stealing
   (`--dist=worksteal`) moves the busy worker's waiting tests to idle ones.
2. **Compiler cost.** GCC 14 and 15 spend 75–135 s compiling one 37 KB banded factorization
   source that GCC 13 compiles in under 4 s. This time is inside the test, all of it in the
   compiler process, and no scheduler removes it. Its fix is
   [#640](https://github.com/PREDICT-EPFL/scaly/issues/640).

## Scheduling

Every run started with an empty compile cache and ran the default selection with four workers.
Each executed the same 5,982 node IDs, and all passed. The hosted runner pool mixes CPUs, so runs
are compared on the same model. Busy is the time spent inside tests divided by four times the
elapsed time. Each row is one run of
[48982247004](https://github.com/PREDICT-EPFL/scaly/actions/runs/48982247004) (first diagnostic) or
[48986038650](https://github.com/PREDICT-EPFL/scaly/actions/runs/48986038650) (second).

| CPU | Scheduler | Run | Elapsed | Busy | Time with one worker in a test |
| --- | --- | --- | ---: | ---: | ---: |
| Intel Xeon 6975P-C | load | second | 1,746.7 s | 47% | 1,064 s |
| Intel Xeon 6975P-C | load | second | 1,884.3 s | 46% | 1,157 s |
| Intel Xeon 6975P-C | worksteal | second | 1,114.8 s | 89% | 75 s |
| AMD EPYC 9V74 | load | first | 2,050.7 s | 49% | 1,055 s |
| AMD EPYC 9V74 | load, `--maxschedchunk=2` | first | 1,995.5 s | 52% | 1,024 s |
| AMD EPYC 9V74 | worksteal | second | 1,402.8 s | 90% | 98 s |
| AMD EPYC 9V45 | worksteal | first | 1,064.8 s | 92% | 37 s |

Work stealing shortens the run by 36–41% on the Xeon, over two `load` runs, and by 32% on the
EPYC 9V74, from one run on each side. Smaller dispatch chunks do not help: 49 of the 51 PIQP tests
still ran on one worker. With all four workers busy, each test takes longer, because four vCPUs
share cores. On the EPYC 9V74, time inside tests rises from 4,020 s to 5,058 s, but the elapsed
time still falls.

The same effect explains the banded outliers. Banded compiles that ran at one level of load took:

| CPU | Alone | Two workers busy | Four workers busy |
| --- | ---: | ---: | ---: |
| Intel Xeon 6975P-C | 80–85 s | 85 s | 127–135 s |
| AMD EPYC 9V74 | not measured | 152–154 s | 241–265 s |
| AMD EPYC 9V45 | not measured | not measured | 187–191 s |

Wall time equals the compiler's CPU time within 3% in every case, so the test is compiling, not
waiting.

`summary.txt` holds every number above. It is the output of a summary script run over the raw
worker timelines. A temporary pytest plugin recorded those timelines on the diagnostic commits
`e04d3a6e` and `53147f2f` of [#636](https://github.com/PREDICT-EPFL/scaly/pull/636). The plugin
appended one JSON line per test and per banded compile. The timelines, the plugin and the script
were kept in the gitignored `internal/scratch/ci_scheduling_2026_12_12/` of the #636 worktree on
la015. They are also the `pytest-*` artifacts of both runs and the `banded-*` artifacts of the
first, until those expire. The second run's compiler output is in its `gcc-repro` job log.

## GCC 14 and 15 compile time

`banded_natural.c` is the generated source of
`tests/linalg/test_sparse.py::test_factors_and_solves_match_scipy[banded-natural]` at vector width
4 (SHA-256 `ceba5763…`). `repro.sh CC [routine] [flags]` compiles it with Scaly's JIT flags and
can keep only one of the four kernel calls.

On la015 (AMD Ryzen 9 7940HS), the flags were `-O2 -march=native -mno-avx512f -fno-math-errno
-fPIC -ftime-report -c`. The compilers were Ubuntu's `gcc-13` 13.3.0-6ubuntu2~24.04.1 and GCC
15.2.0-14ubuntu1~24~ppa1, from the noble packages `gcc-15-x86-64-linux-gnu`,
`cpp-15-x86-64-linux-gnu` and `libgcc-15-dev` unpacked into a build directory. The full reports
are `la015_gcc-13.txt` and `la015_gcc-15.txt`. The pass columns are wall time.

| Compiler | Total | Dominator optimization | Backwards jump threading | Tree VRP |
| --- | ---: | ---: | ---: | ---: |
| GCC 13.3 | 0.54 s | 0.18 s | 0.01 s | 0.00 s |
| GCC 15.2 | 135.57 s | 83.66 s | 26.83 s | 24.86 s |

VRP is value range propagation. On a hosted Intel Xeon 6973P-C, in the `gcc-repro` job of run
48986038650 (`hosted_gcc_repro.txt`), with the same flags:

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

The regression appeared in GCC 14 and is mostly jump threading. `-fno-thread-jumps` also turns off
the threading done inside the dominator pass, which is why that pass dominates the time reports.
The `sparse_cholesky` routine alone carries the largest share. It is straight-line code ending in
a 14-step pivot status chain. The same chain ends `solve_pos`, which compiles quickly, so the chain
alone does not explain the cost. The single-routine numbers are not additive, because dropping
calls also drops the data flow between them. Neither flag is a fix for Scaly: #633 keeps
optimization unchanged, and the cost reaches every user who builds this kind of solver with GCC 14
or later.

```bash
./repro.sh gcc-15                       # 80–135 s
./repro.sh gcc-15 all -fno-thread-jumps # about 10 s
./repro.sh gcc-13                       # under 4 s
```
