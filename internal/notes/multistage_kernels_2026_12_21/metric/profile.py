"""Where a solve spends its cycles on rpi0, by statement of the generated solve.c.

    python profile.py RESULTS VARIANT [--reps 300] [--period 20000]

Builds bench as run.py does, with -g added (the code is the same), copies it to the board and runs
it under ``perf record -e cycles:u`` with one sample every ``period`` cycles. Each sampled address
is mapped to its innermost source line with addr2line -i. Samples in solve.c are summed per
*region*: a top-level statement of a generated procedure (indented two spaces), such as a loop
nest with everything inside it. Writes RESULTS/VARIANT/profile.json and prints the regions that
hold most of the samples, with the procedure, the line range and the region's first line.
"""

import argparse
import collections
import json
import re
import subprocess
import sys
from pathlib import Path

from run import CC, CFLAGS, HERE, HOST, board_dir, name_of, sh

ADDR2LINE = CC[: -len("gcc")] + "addr2line"


def regions(src: list[str], split_above: int = 40) -> list[tuple[str, int, int]]:
  """(procedure, first line, last line) of the statements of every procedure, 1-based.

  The top-level statements, indented two spaces; one longer than ``split_above`` lines is replaced
  by the statements inside it, one level deeper, and so on.
  """
  out: list[tuple[str, int, int]] = []

  def split(proc: str, lo: int, hi: int, indent: int) -> None:
    starts = [i for i in range(lo, hi + 1) if re.match(rf"^ {{{indent}}}\S", src[i - 1]) and not src[i - 1].lstrip().startswith(("}", "#"))]
    for k, start in enumerate(starts):
      end = (starts[k + 1] - 1) if k + 1 < len(starts) else hi
      if end - start + 1 > split_above and src[start - 1].rstrip().endswith("{"):
        out.append((proc, start, start))
        split(proc, start + 1, end, indent + 2)
      else:
        out.append((proc, start, end))

  proc, first = None, 0
  for i, line in enumerate(src, 1):
    m = re.match(r"^(?:static [\w ()]*?)?(?:void|int) (\w+)\(", line)
    if m and line.rstrip().endswith("{"):
      proc, first = m.group(1), i + 1
    elif proc is not None and line.startswith("}"):
      split(proc, first, i - 1, 2)
      proc = None
  return out


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("results", type=Path)
  ap.add_argument("variant")
  ap.add_argument("--reps", type=int, default=300)
  ap.add_argument("--period", type=int, default=20000)
  ap.add_argument("--reuse", action="store_true", help="analyse the samples of the last run again")
  a = ap.parse_args()
  v = a.results / a.variant
  b = v / "build"
  b.mkdir(exist_ok=True)
  inc = [f"-I{v / 'setup'}", f"-I{v / 'solve'}", f"-I{HERE}"]
  solve_c = v / "solve" / f"{name_of(v)}_solve.c"
  if not a.reuse:
    objs = []
    for part in ("setup", "solve"):
      obj = b / f"{part}_g.o"
      sh([CC, *CFLAGS, "-g", *inc, "-c", str(v / part / f"{name_of(v)}_{part}.c"), "-o", str(obj)])
      objs.append(str(obj))
    sh([CC, *CFLAGS, "-g", *inc, str(HERE / "bench.c"), str(v / "glue.c"), *objs, "-static", "-lm", "-o", str(b / "bench_g")])
    sh(["scp", "-q", str(b / "bench_g"), f"{HOST}:ms_metric/{board_dir(v)}/"])
    cmd = (
      f"sudo sysctl -q kernel.perf_event_paranoid=1; cd ms_metric/{board_dir(v)} && "
      f"taskset -c 3 perf record -q -e cycles:u -c {a.period} -o perf.data ./bench_g {a.reps} >/dev/null && "
      "perf script -i perf.data -F ip 2>/dev/null"
    )
    (b / "perf_ips.txt").write_text(sh(["ssh", HOST, cmd]))
  ips = (b / "perf_ips.txt").read_text().split()
  counts = collections.Counter(ips)
  r = subprocess.run([ADDR2LINE, "-i", "-e", str(b / "bench_g"), "-a", *counts], capture_output=True, text=True, check=True)
  src = solve_c.read_text().splitlines()
  regs_all = regions(src)
  proc_of_line = {i: proc for proc, lo, hi in regs_all for i in range(lo, hi + 1)}
  # addr2line -a -i: the address, then one file:line per inlined frame, innermost first; a sample
  # goes to the innermost frame in a procedure of its own, past inlined helpers (lanes_*, scaly_*)
  frames: dict[str, list[str]] = collections.defaultdict(list)
  cur = None
  for line in r.stdout.splitlines():
    if line.startswith("0x"):
      cur = format(int(line, 16), "x")
    elif cur is not None:
      frames[cur].append(line.split(" (")[0])
  where: dict[str, str] = {}
  for addr, fs in frames.items():
    pick = fs[0]
    for f in fs:
      file, _, num = f.rpartition(":")
      if Path(file).name == solve_c.name and num.isdigit() and proc_of_line.get(int(num), "lanes_").startswith(("lanes_", "scaly_")) is False:
        pick = f
        break
    where[addr] = pick
  by_line: collections.Counter[int] = collections.Counter()
  by_file: collections.Counter[str] = collections.Counter()
  for ip, n in counts.items():
    loc = where.get(format(int(ip, 16), "x"), "??:0")
    file, _, num = loc.rpartition(":")
    name = Path(file).name
    by_file[name] += n
    if name == solve_c.name and num.split() and num.split()[0].isdigit():
      by_line[int(num.split()[0])] += n
  total_solve = sum(by_line.values())
  regs = []
  for proc, lo, hi in regs_all:
    n = sum(by_line[i] for i in range(lo, hi + 1))
    if n:
      regs.append({"proc": proc, "lines": [lo, hi], "samples": n, "share": n / total_solve, "first": src[lo - 1].strip()[:140]})
  regs.sort(key=lambda x: -x["samples"])
  per_proc: collections.Counter[str] = collections.Counter()
  for x in regs:
    per_proc[x["proc"]] += x["samples"]
  out = {"samples": sum(counts.values()), "by_file": dict(by_file.most_common()), "solve_samples": total_solve, "per_proc": dict(per_proc.most_common()), "regions": regs}
  (v / "profile.json").write_text(json.dumps(out, indent=1))
  print(f"{out['samples']} samples; by file: {dict(by_file.most_common(6))}")
  print("per procedure (share of solve.c samples):")
  for p, n in per_proc.most_common(16):
    print(f"  {p:52s} {100 * n / total_solve:5.1f}%")
  print("regions:")
  for x in regs[:40]:
    print(f"  {100 * x['share']:5.1f}%  {x['proc'][:34]:34s} {x['lines'][0]:5d}-{x['lines'][1]:<5d} {x['first'][:100]}")


if __name__ == "__main__":
  sys.path.insert(0, str(HERE))
  main()
