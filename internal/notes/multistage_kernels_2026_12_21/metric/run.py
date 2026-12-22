"""Cross-compile generated solvers for the Cortex-A53, run them on rpi0 and tabulate the metrics.

    python run.py RESULTS VARIANT [VARIANT ...] [--rounds 3] [--reps 200]

Each RESULTS/VARIANT holds what generate.py wrote. For each variant this script:

- compiles setup.c and solve.c with aarch64-linux-gnu-gcc -O3 -mcpu=cortex-a53 -fno-math-errno,
  three times each one after another, and keeps the median wall-clock time of each file;
- links bench (bench.c, glue.c, both objects, -static) and bench_phases (solve.c instrumented by
  instrument.py, built with -DPHASES), and reads the section sizes of the two solver objects;
- links bench_hot, bench_phases built with -DHOT as well, which times one call of factor_kkt and of
  kkt_solve with its data in cache (see instrument.py);
- copies the binaries to rpi0:~/ms_metric/VARIANT.

On the board, with the performance governor and core 3, it runs every variant's bench and
bench_phases once per round, the variants interleaved, waiting for an idle board before each run.
It keeps the median over the rounds of each run's median, writes RESULTS/VARIANT/metrics.json and
prints one table, with the solution's largest difference from the first variant.
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CC = "aarch64-linux-gnu-gcc"
SIZE = "aarch64-linux-gnu-size"
CFLAGS = ["-O3", "-mcpu=cortex-a53", "-fno-math-errno"]
HOST, CPU, BOARD_DIR = "rpi0", "3", "ms_metric"


def name_of(v: Path) -> str:
  """The generated solver's name, from the horizon generate.py recorded."""
  return f"osc_mass_sparse_multistage_T{json.loads((v / 'gen.json').read_text())['T']}"


def board_dir(v: Path) -> str:
  """The variant's directory on the board: its parent's name and its own, so that two trees' variants differ."""
  return f"{v.parent.name}_{v.name}"


def sh(cmd: list[str], **kw) -> str:
  r = subprocess.run(cmd, capture_output=True, text=True, **kw)
  if r.returncode:
    sys.exit(f"failed: {' '.join(map(str, cmd))}\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}")
  return r.stdout


def sections(obj: Path) -> dict[str, int]:
  out = {"text": 0, "rodata": 0, "data": 0, "bss": 0}
  for line in sh([SIZE, "-A", str(obj)]).splitlines()[2:]:
    f = line.split()
    if len(f) >= 2 and f[1].isdigit():
      for key in out:
        if f[0] == f".{key}" or f[0].startswith(f".{key}."):
          out[key] += int(f[1])
  return out


def build(v: Path, copy: bool = True) -> dict:
  b = v / "build"
  b.mkdir(exist_ok=True)
  inc = [f"-I{v / 'setup'}", f"-I{v / 'solve'}", f"-I{HERE}"]
  rec: dict = {"compile_s": {}, "sections": {}}
  for part in ("setup", "solve"):
    src, obj = v / part / f"{name_of(v)}_{part}.c", b / f"{part}.o"
    times = []
    for _ in range(3):
      t0 = time.perf_counter()
      sh([CC, *CFLAGS, *inc, "-c", str(src), "-o", str(obj)])
      times.append(time.perf_counter() - t0)
    rec["compile_s"][part] = statistics.median(times)
    rec["sections"][part] = sections(obj)
  sh([sys.executable, str(HERE / "instrument.py"), str(v / "solve" / f"{name_of(v)}_solve.c"), str(b / "solve_phases.c")])
  sh([CC, *CFLAGS, *inc, "-c", str(b / "solve_phases.c"), "-o", str(b / "solve_phases.o")])
  sh([CC, *CFLAGS, "-DHOT", *inc, "-c", str(b / "solve_phases.c"), "-o", str(b / "solve_hot.o")])
  for obj, out, defs in (("solve.o", "bench", []), ("solve_phases.o", "bench_phases", ["-DPHASES"]), ("solve_hot.o", "bench_hot", ["-DPHASES"])):
    sh([CC, *CFLAGS, *defs, *inc, str(HERE / "bench.c"), str(v / "glue.c"), str(b / "setup.o"), str(b / obj), "-static", "-lm", "-o", str(b / out)])
  if not copy:
    return rec
  sh(["ssh", HOST, f"mkdir -p {BOARD_DIR}/{board_dir(v)}"])
  sh(["scp", "-q", str(b / "bench"), str(b / "bench_phases"), str(b / "bench_hot"), f"{HOST}:{BOARD_DIR}/{board_dir(v)}/"])
  return rec


BOARD = """set -e
for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance | sudo tee $g >/dev/null; done
cd ~/{d}/{v}
while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -gt 0 ]; do sleep 5; done
taskset -c {cpu} ./bench {reps} x.bin
taskset -c {cpu} ./bench_phases {reps}
taskset -c {cpu} ./bench_hot 3 | grep '^hot='
echo "freq=$(cat /sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq) $(vcgencmd measure_temp) $(vcgencmd get_throttled)"
"""


def parse(text: str) -> dict:
  out: dict = {}
  for tok in text.split():
    if "=" in tok:
      k, val = tok.split("=", 1)
      try:
        out.setdefault(k, []).append(float(val))
      except ValueError:
        out.setdefault(k, []).append(val)
  return out


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("results", type=Path)
  ap.add_argument("variants", nargs="+")
  ap.add_argument("--rounds", type=int, default=3)
  ap.add_argument("--reps", type=int, default=200)
  ap.add_argument("--no-board", action="store_true", help="build again, but take the board's output from the last run")
  a = ap.parse_args()
  vs = [a.results / v for v in a.variants]
  # keyed by the board directory, which tells two trees' variants of one size apart
  builds = {board_dir(v): build(v, copy=not a.no_board) for v in vs}
  runs: dict[str, list[dict]] = {board_dir(v): [] for v in vs}
  if a.no_board:
    for v in vs:
      runs[board_dir(v)] = [parse(f.read_text()) for f in sorted((v / "build").glob("board_round*.txt"))]
  for r in range(0 if a.no_board else a.rounds):
    for v in vs:
      text = sh(["ssh", HOST, BOARD.format(d=BOARD_DIR, v=board_dir(v), cpu=CPU, reps=a.reps)])
      (v / "build" / f"board_round{r}.txt").write_text(text)
      runs[board_dir(v)].append(parse(text))
      print(f"round {r} {board_dir(v)}: {' '.join(line for line in text.splitlines() if 'solve_ns' in line)}", flush=True)
  xs = {}
  for v in vs:
    if not a.no_board:
      sh(["scp", "-q", f"{HOST}:{BOARD_DIR}/{board_dir(v)}/x.bin", str(v / "build" / "x.bin")])
    xs[board_dir(v)] = np.fromfile(v / "build" / "x.bin")
  first = board_dir(vs[0])
  table = []
  for v in vs:
    gen = json.loads((v / "gen.json").read_text())
    rs = runs[board_dir(v)]
    med = lambda key: statistics.median(x for run in rs for x in run[key])  # noqa: E731
    m = {
      "gen_s": gen["gen_s"],
      "gen_solve_s": gen["solve"]["write_s"],
      "compile_s": builds[board_dir(v)]["compile_s"],
      "solve_c_bytes": gen["solve"]["c_bytes"],
      "solve_c_lines": gen["solve"]["c_lines"],
      "setup_c_bytes": gen["setup"]["c_bytes"],
      "workspace_bytes": gen["solve"]["workspace_bytes"],
      "frame_bytes": gen["solve"]["frame_bytes"],
      "sections": builds[board_dir(v)]["sections"],
      "iters": med("iters"),
      "solve_us": statistics.median(run["solve_ns_median"][0] for run in rs) / 1e3,
      "solve_us_min": min(run["solve_ns_min"][0] for run in rs) / 1e3,
      "solve_us_instrumented": statistics.median(run["solve_ns_median"][1] for run in rs) / 1e3,
      # per procedure, the median over the rounds: self and inclusive time per solve, calls per solve
      "phases": {
        name: {
          "self_us": statistics.median(run["self_ns"][k] for run in rs) / 1e3,
          "incl_us": statistics.median(run["incl_ns"][k] for run in rs) / 1e3,
          "calls": rs[0]["calls"][k],
        }
        for k, name in enumerate(rs[0]["phase"])
      },
      # variants of another problem size have nothing to compare
      # one call with its data in cache, median over the rounds
      "hot_us": {name: statistics.median(run["ns"][k] for run in rs) / 1e3 for k, name in enumerate(rs[0].get("hot", []))},
      "dx_vs_first": float(np.abs(xs[board_dir(v)] - xs[first]).max()) if xs[board_dir(v)].shape == xs[first].shape else None,
      "board": [
        line for run_text in (v / "build").glob("board_round*.txt") for line in run_text.read_text().splitlines() if line.startswith("freq=")
      ],
    }
    (v / "metrics.json").write_text(json.dumps(m, indent=1))
    table.append((board_dir(v), m))
  for name, m in table:
    print(
      f"{name}: gen {m['gen_s']:.1f} s | compile solve {m['compile_s']['solve']:.2f} s, setup {m['compile_s']['setup']:.2f} s | "
      f"solve.c {m['solve_c_bytes'] / 1e3:.1f} kB | workspace {m['workspace_bytes']} B | text {m['sections']['solve']['text']} B | "
      f"solve {m['solve_us']:.1f} us (instrumented {m['solve_us_instrumented']:.1f}) | iters {m['iters']:.0f} | dx {m['dx_vs_first'] if m['dx_vs_first'] is None else format(m['dx_vs_first'], '.1e')}"
    )
    total = m["solve_us_instrumented"]
    for ph, x in sorted(m["phases"].items(), key=lambda kv: -kv[1]["self_us"]):
      print(f"  {ph:52s} self {x['self_us']:8.1f} us {100 * x['self_us'] / total:5.1f}%  incl {x['incl_us']:8.1f} us  calls {x['calls']:.0f}")


if __name__ == "__main__":
  main()
