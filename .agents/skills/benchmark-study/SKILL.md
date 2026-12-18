---
name: benchmark-study
description: Plan, run and report a Scaly benchmark study or headline measurement on the reference machine, la015, from kernel sweeps to refreshing the published benchmark pages. Use only when the user or another skill asks for it by name, never on your own initiative.
---

# Run a Scaly benchmark study

Read [the benchmark protocol](../../../internal/notes/benchmark_protocol.md), which owns what a
comparison holds constant and why, and [`benchmarks/README.md`](../../../benchmarks/README.md) for the
commands. Read the benchmark pages under `docs/benchmarks/` that the results will feed.

## Plan before running

Post the plan on the issue or pull request before starting anything longer than a smoke run:

- the question, and what result would change a decision
- the comparison and what it holds constant, citing the protocol
- the grid: case selectors with their sizes, solvers and repetitions
- the exact commands and environment, the output directory and the expected duration (the full
  September 23 study took five and a half hours)
- who launches it: the agent, or the maintainer from their own terminal

Wait for the maintainer's answer on the last point. If they launch it, give them the command block
to paste and stop there.

## Prepare

1. Measure only a pushed revision, in a worktree no other thread is using, with no uncommitted
   changes. Sync with `uv sync`, which restores the solver builds from the shared cache.
2. Headline numbers come only from la015. Check the `performance` governor and the boost state the
   plan names. `--headline` verifies them but does not set them.
3. Check for other studies, builds and tests with `tmux ls`, `pgrep -af 'benchmarks/run.py|pytest'`
   and the load average. If `~/.scaly-measuring` exists, another study owns the machine. Stop and report.
4. Run `uv run benchmarks/run.py smoke`, then check the toolchain with one repetition of the
   smallest size, written outside the study directory:
   `uv run benchmarks/run.py sweep <selector>:<smallest> --out benchmarks/results/<study-name>-check.csv`.

## Run as a persistent job

Reserve la015 only for the timed study. Finish preparation and smoke checks first. Inside
tmux, take both [suite slots](../../../AGENTS.md#commands) used by `~/.scaly-suite/run` to
prevent a race with a starting suite. If either slot is busy, `flock -n` exits without
starting the study. Check the log for lock failures, let the suite finish and repeat the
idle check. If the queue keeps both slots busy, coordinate a window with the maintainer.

```bash
tmux new-session -d -s study-<study-name> \
  '<environment> flock -n --verbose ~/.scaly-suite.lock flock -n --verbose ~/.scaly-suite/slot.1.lock \
   uv run benchmarks/run.py study --out-dir benchmarks/results/<study-name> <options> \
   > benchmarks/results/<study-name>.log 2>&1'
```

`study` holds `~/.scaly-measuring` while it runs and removes it when it exits. A custom timing
command must do the same under both locks. Create the file exclusively with the process ID and
output directory, abort if creation fails, and remove only your own reservation on exit.

The log sits beside the output directory because `study` refuses a nonempty directory. Post the session
name, log path, output directory and expected end on the issue, so any thread on la015 can check
progress with `tmux has-session -t '=study-<study-name>:'` and the log. The trailing colon makes
tmux read the whole name as a session, so a dot in the name is not taken for a window and pane.
While it runs, start no tests, builds or other measurements on la015. To follow it up, ask the maintainer or schedule a
check through T3 rather than holding the thread open.

If the study fails early, stop it, report the failure and the log lines, and propose the smallest
rerun. Do not restart the whole grid on your own.

## Read the results

1. Run `uv run benchmarks/run.py report benchmarks/results/<study-name>` and read `report.md`.
2. Confirm that every timed input set passed its Python check. Match `input_index` and
   `inputs_sha256` across repetitions of a case and size. Count timeouts, failures and cells skipped
   after a failure, and compare them with the previous study in
   [the comparison history](../../../internal/notes/benchmark_comparison_history.md).
3. Explain every number you act on. A large coefficient of variation is a measurement problem to
   rerun, not a result. Say which conclusions were measured and which are inferred. Call a cause
   verified only when a measurement breaks the gap down (a profile, an operation count after each
   pass, exact byte accounting) or a change removes it (a prototype fix, C rewritten by hand). A
   cause read from function names, loop structure or a summary column such as dispatch
   arithmetic is a hypothesis, and the study labels it so. Each slow cell carries its own
   evidence and does not inherit a similar cell's cause. Issues that follow from the study are
   written with `record-decisions`.
4. Keep raw study outputs, logs and one-off analysis scripts in gitignored
   `benchmarks/results/<study-name>/`, and put headline tables and commands in the issue or pull
   request description (`<details>` block). Commit a concise README or reusable driver script under
   `internal/notes/` only when an open downstream issue depends on reproducing it, and never commit
   raw CSV, provenance JSON or generated C dumps.

## Publish

Update the published pages only from one complete study. Never mix machines, numerical policies
or studies in one table. Copy the study's sweep files to `docs/assets/benchmarks/` as the
protocol describes, splitting each `case` into the `workload` and `backend` columns the published
figures read. Prefer a figure to a table, and write the page text with the `write-docs`
skill. Full tables and cross-study comparisons go to the comparison history. A change of protocol
or of the reference machine's software goes to the protocol note. Python-level timings are smoke
evidence and never a result.

If a study exposes a compiler path that only a benchmark exercises, copy a small reproduction into
`tests/` before changing the benchmark, as `AGENTS.md` requires.

Report the revision, commands, study directory, gate and failure counts, the headline changes with
their dispersion, and the pages changed. On an issue or pull request, keep the headline changes
visible and put full tables and log excerpts in a `<details>` block.
