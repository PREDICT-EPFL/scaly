"""Time benchmark kernels before and after #427 on la015, alternating the revisions.

Usage, from the repository root of a clean checkout of the branch:

  uv run --no-sync internal/notes/hessian_assembly_2026_12_02/timings.py BASE OUT_DIR [--workloads chain] [--sizes 5,9] [--rounds 5]

Each round runs one fresh-process sweep per revision, in alternating order, through this checkout's
harness with ``PYTHONPATH`` set to the revision's ``src/`` (the base from ``git archive BASE src``).
The sweep records evaluation, generation and compile time, source size and operations per stage.
The script holds ``~/.scaly-measuring`` and refuses a load average above 1.0."""

import argparse
import csv
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("base")
  parser.add_argument("out", type=Path)
  parser.add_argument("--workloads", default="chain")
  parser.add_argument("--sizes", default="5,9")
  parser.add_argument("--rounds", type=int, default=5)
  args = parser.parse_args()
  if platform.node() != "la015":
    raise SystemExit("The timings require la015")
  args.out.mkdir(parents=True)
  lock = Path.home() / ".scaly-measuring"
  try:
    with lock.open("x") as stream:
      stream.write(f"#427 timings pid:{os.getpid()}\n")
  except FileExistsError:
    raise SystemExit(f"Another measurement holds {lock}") from None
  try:
    if os.getloadavg()[0] > 1.0:
      raise SystemExit(f"The one-minute load average is {os.getloadavg()[0]:.2f}, above 1.0")
    with tempfile.TemporaryDirectory() as scratch:
      subprocess.run(f"git archive {args.base} src | tar -x -C {scratch}", shell=True, check=True, cwd=ROOT)
      sources = {"before": Path(scratch) / "src", "after": ROOT / "src"}
      for round_ in range(args.rounds):
        for revision in ("before", "after") if round_ % 2 == 0 else ("after", "before"):
          env = {**os.environ, "PYTHONPATH": f"{sources[revision]}:{ROOT}", "PYTHONHASHSEED": "0", "SCALY_VECTOR_LIBM": "glibc"}
          out = args.out / revision / f"round_{round_}.csv"
          command = [
            "uv",
            "run",
            "--no-sync",
            "benchmarks/run.py",
            "sweep",
            "--workloads",
            args.workloads,
            "--sizes",
            args.sizes,
            "--backends",
            "scaly",
          ]
          subprocess.run([*command, "--headline", "--boost", "off", "--out", str(out)], check=True, cwd=ROOT, env=env)
  finally:
    lock.unlink()
  rows = [
    {"revision": revision, **row}
    for revision in ("before", "after")
    for path in sorted((args.out / revision).glob("round_*.csv"))
    if not path.name.endswith(".summary.csv")
    for row in csv.DictReader(path.open())
  ]
  (args.out / "rows.json").write_text(json.dumps({"base": args.base, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
  main()
