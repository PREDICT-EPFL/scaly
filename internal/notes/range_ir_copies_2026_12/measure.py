"""Build and profile the Maros–Mészáros copy cases on la015."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
BENCHMARK = HERE.parents[2] / "examples" / "case_studies" / "maros_meszaros"
sys.path.insert(0, str(BENCHMARK))

import benchmark  # noqa: E402


def build(problem: str, work: Path, lowering: str) -> None:
  from scaly.codegen import aot
  from scaly.passes.range import lower_function_range

  original_run = subprocess.run

  def with_debug(command, *args, **kwargs):
    if "-c" in command and str(command[-1]).endswith(".o"):
      command = [*command, "-g"]
    return original_run(command, *args, **kwargs)

  def lower(fun, *, lanes=1, **kwargs):
    return lower_function_range(fun, vector_width=lanes, **kwargs)

  with patch.object(aot, "lower_function", lower if lowering == "range" else aot.lower_function), patch.object(subprocess, "run", with_debug):
    benchmark.build(problem, work)


def profile(work: Path, core: int, command: list[str], repeats: int, *, entry: str | None = None) -> None:
  valgrind = BUILD / "valgrind" / "usr"
  env = {**os.environ, "VALGRIND_LIB": str(valgrind / "libexec" / "valgrind")}
  run = lambda *args, **kwargs: subprocess.run(["taskset", "-c", str(core), *args], check=True, env=env, **kwargs)  # noqa: E731
  raw = work / "callgrind.out"
  with (work / "valgrind.log").open("w") as log:
    run(
      str(valgrind / "bin" / "valgrind"),
      "--tool=callgrind",
      "--collect-atstart=no",
      *([f"--toggle-collect={entry}"] if entry else []),
      f"--callgrind-out-file={raw}",
      *command,
      stderr=log,
      stdout=log,
    )
  report = {}
  for tree in ("caller", "none"):
    flags = ["--inclusive=yes"] if tree == "caller" else []
    annotated = subprocess.check_output(
      [str(valgrind / "bin" / "callgrind_annotate"), "--threshold=100", "--auto=no", f"--tree={tree}", *flags, str(raw)], env=env, text=True
    )
    (work / f"callgrind-{tree}.txt").write_text(annotated)
    if tree == "none":
      total = re.search(r"([\d,]+) \(100\.0%\)\s+PROGRAM TOTALS", annotated)
      assert total
      report["instructions"] = int(total[1].replace(",", "")) // repeats
      copies = 0
      for line in annotated.splitlines():
        match = re.match(r"\s*([\d,]+) \([^)]*\)\s+\S*?:(\S+)", line)
        if match and any(name in match[2] for name in ("memcpy", "memmove", "memset")):
          copies += int(match[1].replace(",", ""))
      report["memory_routines"] = copies // repeats
  (work / "counts.json").write_text(json.dumps(report, indent=2) + "\n")


def profile_driver(work: Path, record: dict) -> Path:
  """Relink the benchmark driver with one call per phase and the original debug objects."""
  import shlex

  path = work / "profile-driver.c"
  text = (BENCHMARK / "driver.c").read_text().replace("n = n < 3 ? 3 : n > 1000 ? 1000 : n;", "n = 0;")
  text = text.replace("t[n / 2] * 1e6", "first * 1e6").replace("t[0] * 1e6", "first * 1e6")
  path.write_text(text)
  command = shlex.split(record["compile_command"])
  command.remove("-c")
  symbols = {part: next((work / part).glob("*.c")).stem for part in ("setup", "solve")}
  libmvec = ["-lmvec"] if record["recipe"]["vector_libm"] == "glibc" else []
  binary = work / "profile-run"
  subprocess.run(
    [
      *command,
      str(path),
      str(work / "setup.o"),
      str(work / "solve.o"),
      f"-DSETUP={symbols['setup']}_abi",
      f"-DSOLVE={symbols['solve']}_abi",
      *libmvec,
      "-lm",
      "-o",
      str(binary),
    ],
    check=True,
  )
  return binary


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("stage", choices=("build", "profile", "time", "piqp-child"))
  parser.add_argument("label")
  parser.add_argument("problem", choices=("YAO", "CVXQP1_M"))
  parser.add_argument("--lowering", choices=("default", "range", "piqp"), default="range")
  parser.add_argument("--core", type=int, default=2)
  args = parser.parse_args()
  work = BUILD / args.label / args.problem
  work.mkdir(parents=True, exist_ok=True)
  os.environ.setdefault("SCALY_MAROS_MESZAROS_DIR", str(BUILD / "data"))
  if args.stage == "build":
    build(args.problem, work, args.lowering)
    return
  if args.stage == "piqp-child":
    if args.label == "timing":
      benchmark.piqp(args.problem, work)
    else:
      from piqp_sparse import reference

      native_library = reference._library
      measured = ctypes.CDLL(str(BUILD / "profile-piqp.so")).profile_piqp
      measured.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
      measured.restype = ctypes.c_int

      def library():
        native = native_library()
        solve = native.piqp_solve
        native.piqp_solve = lambda workspace: measured(solve, workspace)
        return native

      with patch.object(reference, "_library", library):
        result = reference.solve(**benchmark.mm.load(args.problem))
      print(json.dumps({"status": int(result.status), "iterations": result.info["iter"]}))
    return
  if args.lowering == "piqp":
    command = [sys.executable, __file__, "piqp-child", "timing" if args.stage == "time" else args.label, args.problem]
    if args.stage == "profile":
      subprocess.run(
        [
          "cc",
          "-shared",
          "-fPIC",
          "-O2",
          "-I" + str(BUILD / "valgrind" / "usr" / "include"),
          str(HERE / "profile_piqp.c"),
          "-o",
          str(BUILD / "profile-piqp.so"),
        ],
        check=True,
      )
      profile(work, args.core, command, 1)
    else:
      subprocess.run(["taskset", "-c", str(args.core), *command], check=True)
      (work / "timing.json").write_bytes((BUILD / "timing" / args.problem / "piqp.json").read_bytes())
    return
  record = json.loads((work / "build.json").read_text())
  symbol = next((work / "solve").glob("*.c")).stem
  command = [str(work / "run"), str(work)]
  if args.stage == "profile":
    profile(work, args.core, [str(profile_driver(work, record)), str(work), "0"], 1, entry=f"{symbol}_abi")
  else:
    with (work / "timing.json").open("w") as out:
      subprocess.run(["taskset", "-c", str(args.core), *command, str(benchmark.BUDGET_S)], check=True, stdout=out)
  data = benchmark._scaly_outputs(work)
  (work / "result.json").write_text(json.dumps({"status": int(data["status"][0]), "iterations": int(data["iter"][0])}) + "\n")
  assert record["stage"] == "built"


if __name__ == "__main__":
  main()
