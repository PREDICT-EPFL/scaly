# Sharing across stores into a ping-pong carry

The multistage PIQP measurement of [#586](https://github.com/PREDICT-EPFL/scaly/issues/586), on la015,
one run per case on core 2 under `~/.scaly-measuring`, with the performance governor. The driver is
[the #571 study's script](../range_ir_piqp_2026_12/lowering_time.py), unchanged.

```sh
SCALY_SOURCE_DIR=<dir> taskset -c 2 uv run internal/notes/range_ir_piqp_2026_12/lowering_time.py
uv run internal/notes/ping_pong_sharing_2026_12/summarize.py <output> <dir>
```

[lowering_time.txt](lowering_time.txt) is the branch and [lowering_time_main.txt](lowering_time_main.txt)
is main at `1d551224`, measured from the same worktree with `bufferize.py` checked out from main. The
generated C was counted and then deleted, since it is about 8 MB.

| Case | Default, s | Main, s | Branch, s | Main ratio | Branch ratio | Main C bytes | Branch C bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N = 15, sparse | 4.36 | 9.62 | 7.45 | 2.18 | 1.71 | 1,331,938 | 653,488 |
| N = 15, dense | 5.02 | 8.25 | 6.51 | 1.61 | 1.30 | 1,274,482 | 587,276 |
| N = 40, sparse | 4.79 | 9.04 | 7.25 | 1.77 | 1.51 | 1,330,388 | 651,816 |
| N = 40, dense | 4.64 | 8.47 | 6.50 | 1.68 | 1.40 | 1,277,549 | 590,319 |

The default column is the branch run's; main's run measured 4.42, 5.14, 5.12 and 5.03 s. The default
lowering's C is the same in both runs. Status and iterations match the default lowering in all eight
runs (solved, 10 iterations).

`factor_kkt_16_raw` and `factor_kkt_16_support_raw` in the sparse solves:

| Case | Main `sqrt(` | Branch `sqrt(` | Main bytes | Branch bytes |
| --- | ---: | ---: | ---: | ---: |
| N = 15 | 275 | 5 | 332,701 | 48,799 |
| N = 40 | 275 | 5 | 341,824 | 57,861 |
