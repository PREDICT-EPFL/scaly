"""Run the sweeps of the published study and render the report."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmarks.harness import ROOT, gbench
from benchmarks.harness.provenance import collect
from benchmarks.harness.report import report

# The exact sparse Lagrangian Hessian grids the results pages quote, as sweep selectors. Chain is
# internal validation.
SWEEP_GRID = {
  "race_cars": "race_cars/hess:5,10,25,50,100,200,400",
  "npmpc": "npmpc/hess:6,12,25,50,100,200",
  "unbumpercars": "unbumpercars/hess:2,4,8,16,32",
  "chain": "chain/hess:3,5,9",
}


def run_study(args, cli_args: list[str]) -> bool:
  measuring = Path.home() / ".scaly-measuring"
  out = args.out_dir.resolve()
  try:
    with measuring.open("x") as f:
      f.write(f"{out.name} pid:{os.getpid()} out:{out}\n")
  except FileExistsError:
    raise SystemExit(f"measurement already owns this machine ({measuring}):\n{measuring.read_text()}") from None
  try:
    return _run_study(args, cli_args, out)
  finally:
    measuring.unlink()


def _run_study(args, cli_args: list[str], out: Path) -> bool:
  if out.exists() and any(out.iterdir()) and not args.overwrite:
    raise SystemExit(f"study requires an unused output directory: {out} (or pass --overwrite)")
  out.mkdir(parents=True, exist_ok=True)
  run_py = str(ROOT / "benchmarks" / "run.py")
  common = ["--repetitions", str(args.repetitions), "--order-seed", str(args.order_seed)]
  if args.headline:
    common += ["--headline", "--boost", args.boost]
  commands = []
  for entry in args.entries:
    target = out / "sweep" / entry / f"{entry}.csv"
    commands.append([sys.executable, run_py, "sweep", SWEEP_GRID[entry], "--benchmark-min-time", "0.5s", *common, "--out", str(target)])
  record = []
  manifest = {**collect(ROOT, gbench.compiler(), cli_args), "commands": record}
  for command in commands:
    print("$ " + " ".join(command[1:]), flush=True)
    started = datetime.now(timezone.utc)
    tick = time.monotonic()
    status = subprocess.run(command).returncode
    record.append({"command": command[1:], "returncode": status, "started": started.isoformat(), "seconds": round(time.monotonic() - tick, 1)})
    (out / "study.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
  (out / "study.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
  print(f"report written to {report(out)}")
  return all(item["returncode"] == 0 for item in record)
