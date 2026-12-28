"""Run the slow random programs one at a time, each in a process of its own that is stopped after a time limit.

``uv run -m tests.fuzz.slice`` is what a change to the compiler's semantics, code generation or differentiation runs before it
merges, and what CI runs for it. A program that fails, or that takes too long to generate, compile or run, is named by its seed
with the command that runs it alone. With ``--sanitizers`` a C compiler without sanitizers is a failure, where the runs that
need them are otherwise left out.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import shlex
import signal
import subprocess
import sys

from .programs import draw
from .run import NATIVE, check, check_derivatives, sanitizers

assert sys.platform != "win32", "the runner needs dlopen, and the time limit needs process groups"

SEEDS = range(24, 96)  # those of the slow shards in test_random_programs.py
LIMIT = 900  # seconds for one program, above the 300 that run.py gives the C compiler before it tries again without optimizing
CHECKS = {
  "values": lambda seed: check([draw(seed)], (1, "auto"), NATIVE),
  "addresses": lambda seed: check([draw(seed)], (1, 4), sanitizers()),
  "derivatives": lambda seed: check_derivatives([draw(seed, smooth=True)], (1,), NATIVE),
  "workspace": lambda seed: check([draw(seed)], (1, "auto"), NATIVE, frame_budget=0),
}


def _command(kind: str, seed: int) -> list[str]:
  return [sys.executable, "-c", f"from tests.fuzz.slice import CHECKS; CHECKS[{kind!r}]({seed})"]


def _failure(kind: str, seed: int) -> str | None:
  """What went wrong with one program, or nothing."""
  child = subprocess.Popen(_command(kind, seed), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, start_new_session=True)
  try:
    _, errors = child.communicate(timeout=LIMIT)
  except subprocess.TimeoutExpired:
    os.killpg(child.pid, signal.SIGKILL)  # the C compiler and the program too
    child.communicate()
    return f"stopped after {LIMIT} s"
  return errors.strip()[-2000:] if child.returncode else None


def main() -> int:
  kinds = [kind for kind in CHECKS if kind != "addresses" or sanitizers() != NATIVE]
  if "--sanitizers" in sys.argv[1:] and "addresses" not in kinds:
    print("the C compiler has no sanitizers")
    return 1
  cases = [(kind, seed) for kind in kinds for seed in SEEDS]
  with ThreadPoolExecutor(os.cpu_count()) as pool:
    failures = [(case, why) for case, why in zip(cases, pool.map(lambda case: _failure(*case), cases), strict=True) if why]
  for (kind, seed), why in failures:
    print(f"{kind}, seed {seed}: {why}\n  uv run python {shlex.join(_command(kind, seed)[1:])}\n")
  print(f"{len(cases) - len(failures)} of {len(cases)} runs of random programs passed ({', '.join(kinds)})")
  return bool(failures)


if __name__ == "__main__":
  sys.exit(main())
