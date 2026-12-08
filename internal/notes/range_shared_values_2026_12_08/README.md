# Shared stage values in Range IR, measured on la015

[Issue #596](https://github.com/PREDICT-EPFL/scaly/issues/596). Range IR used to compute a mapped
stage's shared values once per store. The branch names them once per stage, forwards a store's value
to the loads that read it back, runs the values that do not vary along the map once before it, and
broadcasts a load that does not vary across lanes.

## Operation counts

[`race_cars_jac.py`](race_cars_jac.py) counts dispatch operations per stage at four lanes, with the
stage loop's parameter reads and its `dt` divisions. The branch is at
[`race_cars_jac_branch.csv`](race_cars_jac_branch.csv), main at `00471d12` at
[`race_cars_jac_main_00471d12.csv`](race_cars_jac_main_00471d12.csv).

| N | Main Range IR ops | Branch Range IR ops | Default ops | Branch / default |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 958 | 478 | 465 | 1.028 |
| 50 | 958 | 478 | 470 | 1.017 |
| 400 | 958 | 478 | 470 | 1.017 |

On the branch, no lane loop reads `p`, the stage loop reads `p` six times instead of 43, and it
divides by nothing that does not vary.

## Run times

[`run.sh`](run.sh) timed each cell five times on CPU 3 with Clang 20.1.8,
`-march=native -mno-avx512f` and four lanes. All cells passed their correctness checks.
[`summarize.py`](summarize.py) prints the table from [`raw/provisional`](raw/provisional). The run is
provisional: the governor stayed `powersave` with boost on, because setting the headline policy needs
sudo. It used `HEADLINE=0`.

| Cell | Default µs | Main Range IR µs | Branch Range IR µs | Branch / default | Branch / main | Max / min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| race_cars_jac 5 | 0.37 | 0.48 | 0.36 | 0.961 | 0.740 | 1.022 |
| race_cars_jac 50 | 2.31 | 3.46 | 2.65 | 1.145 | 0.765 | 1.026 |
| race_cars_jac 400 | 18.37 | 27.54 | 21.38 | 1.164 | 0.776 | 1.114 |
| race_cars 5 | 1.04 | 0.78 | 0.80 | 0.762 | 1.023 | 1.039 |
| unbumpercars 2 | 121.18 | 108.49 | 111.18 | 0.918 | 1.025 | 1.058 |
| unbumpercars 8 | 315.13 | 273.82 | 266.02 | 0.844 | 0.972 | 1.037 |
| npmpc_jac 6 | 4.12 | 3.75 | 3.85 | 0.935 | 1.026 | 1.046 |
| npmpc_jac 200 | 102.52 | 92.94 | 96.91 | 0.945 | 1.043 | 1.164 |
| npmpc_decoder_jac 64 | 21.23 | 19.41 | 19.24 | 0.906 | 0.991 | 1.360 |

`race_cars_jac` misses the 1.05 target at N=50 and 400. An earlier branch revision broadcast with
`(vec){} + x`, which the compiler cannot fold because of signed zeros. It made npmpc 1.11–1.18 times
slower than main. Subtracting `(vec){}` folds to one broadcast instruction and removed that.

## Where the race_cars_jac gap sits

[`stage_split.py`](stage_split.py) rebuilds the N=50 benchmarks from the run above with parts
removed and times them in turn, seven rounds each. It needs the build directories `run.sh` writes,
which are not committed. Another thread ran tests during rounds four to
seven, so the table uses each variant's fastest round. [`raw/stage_split.csv`](raw/stage_split.csv)
has every round.

| Variant | Default ns | Range IR ns | Range IR / default |
| --- | ---: | ---: | ---: |
| As generated | 2,378 | 2,656 | 1.12 |
| Stage body removed | 344 | 347 | 1.01 |
| Compiled by GCC 13 | 2,441 | 2,696 | 1.10 |
| Dead private stores removed | | 2,714 | 1.14 |

The whole gap is in the stage body, which runs nearly the same number of operations (478 against
470 per stage), the same sine, cosine and tanh calls and the same gathers and scatters in both lowerings. Three causes were tested
and ruled out:

- The stage body stored 43 values to lane scratch and read them straight back. Forwarding the stored
  value removed every reload and did not change the time.
- The stores that remain go to one packed slot that nothing reads. Removing them by hand gave no
  measurable change: its fastest round was 2,714 ns against 2,656 ns, but its rounds spread from
  2,714 to 3,571 ns while another thread ran tests. Prototype 3 below drops them too and moves
  N=50 from 1.06 to 1.07, so their placement matters more than their cost. The branch now drops
  them, which brings the stage's dispatch workspace from 1,000 doubles at N=50 back to 0.
- GCC shows the same gap, so it does not come from one compiler.

## The gap comes from statement order

The big-picture review pointed at the order of the stage's 20 output stores. Range IR writes the
stage Jacobian as four strided pieces, last piece first (offsets 3, 7, …, 19, then 2, 6, …), and
`share` declares each named value just before the first store that reads it, so the store order
also decides when each value is computed. Default lowering writes offsets 0 to 19 in order.

Four prototypes of `share` change only the statement order, with the same 478 operations per stage.
Each is a patch on this branch in [`schedule_prototypes/`](schedule_prototypes). The timings
alternate default, the branch and the prototype for seven rounds on CPU 3, with the provisional CPU
policy; the machine ran slower than during the run above, so only the ratios compare.

| Prototype | N=50 / default | N=400 / default |
| --- | ---: | ---: |
| Branch as committed | 1.14 | 1.16 |
| 1. Sort a run's stores by buffer name, then offset, when nothing in the run reads what it writes | 0.94 | |
| 2. Sort each buffer's stores by offset in place, under the same condition | 1.06 | 1.11 |
| 3. Prototype 2, after dropping the private stores that nothing reads | 1.07 | 1.05 |
| 4. Declare each value as early as it can run, after the last store whose write it reads | 2.22 | 2.23 |

[`results.csv`](schedule_prototypes/results.csv) has the medians. Statement order alone moves the
stage body from 0.94 to 2.2 times default at equal work, which verifies that the gap is an order
effect. Prototype 1 is fast by accident: sorting by name happens to put the stores of the stage's
43 private values before its 20 output stores, so those values are computed before any output is
written. Prototype 4
keeps every value of the stage live at once, across the vector math calls, which clobber every
vector register. No simple rule tested here is reliably within 1.05; choosing how Range IR orders
a stage's statements is a scheduling decision for the maintainer.

## Final run at e8aa3072

`run.sh` ran again at the reviewed head, in [`raw/final`](raw/final), with the same provisional CPU
policy. Another thread ran tests during it, with the load average reaching 7.95 during the
`unbumpercars` cells, so it is noisier than the first run.

| Cell | Branch / default | Branch / main Range IR | Max / min |
| --- | ---: | ---: | ---: |
| race_cars_jac 5 | 0.959 | 0.744 | 1.081 |
| race_cars_jac 50 | 1.173 | 0.795 | 1.081 |
| race_cars_jac 400 | 1.153 | 0.803 | 1.246 |
| race_cars 5 | 0.761 | 1.024 | 1.043 |
| npmpc_jac 6 | 0.946 | 1.001 | 1.039 |
| npmpc_jac 200 | 0.938 | 1.008 | 1.057 |
| npmpc_decoder_jac 64 | 0.966 | 0.865 | 1.210 |
| unbumpercars 2 | 1.106 | 1.246 | 1.268 |
| unbumpercars 8 | 1.103 | 1.277 | 1.263 |

The `unbumpercars` rows came from the loaded minutes. [`unbumpercars_alternate.sh`](unbumpercars_alternate.sh)
then timed the default build, main's Range IR build and both branch builds in turn, seven rounds
each, with the load below 1.5: the branch at e8aa3072 runs at 1.000 and 0.992 times main's Range IR
for C2 and C8, and below default lowering
([`raw/unbumpercars_alternate.txt`](raw/unbumpercars_alternate.txt)).
