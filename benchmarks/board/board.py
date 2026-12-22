"""Run a reproducible paired benchmark on the study's Raspberry Pi Zero 2 W."""

# ruff: noqa: E402 -- support direct execution from a checkout
import argparse
from pathlib import Path
import re
import sys

from artifacts import RESULTS, ROOT, build, generate
from batch import operate, plan, pull, push

sys.path.insert(0, str(ROOT))

from analyze import checked, summarize


def label(value: str) -> str:
  if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
    raise argparse.ArgumentTypeError("use a name containing letters, digits, dots, underscores or hyphens")
  return value


def nonnegative(value: str) -> int:
  number = int(value)
  if not 0 <= number <= 2147483647:
    raise argparse.ArgumentTypeError("expected an integer between 0 and 2147483647")
  return number


def positive(value: str) -> int:
  number = nonnegative(value)
  if not number:
    raise argparse.ArgumentTypeError("expected a positive integer")
  return number


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest="command", required=True)

  gen = commands.add_parser("generate", help="freeze C, headers and sample inputs from this checkout")
  gen.add_argument("name", type=label)
  gen.add_argument("selectors", nargs="+")
  gen.add_argument("--dialect", choices=("gnu", "c"), default="gnu")
  gen.add_argument("--width", type=int, choices=(1, 2, 4, 8))
  gen.add_argument("--frame-budget", type=nonnegative, default=65536)
  gen.add_argument("--reciprocal", action="store_true")
  gen.add_argument("--source-only", action="store_true", help="generate once without freezing samples")
  gen.add_argument("--native", action="store_true", help="render for the native cc JIT target")

  compile_cmd = commands.add_parser("compile", help="build a static AArch64 or native executable from frozen files")
  compile_cmd.add_argument("name", type=label)
  compile_cmd.add_argument("source", help="generated variant name or path to a directory of frozen cells")
  compile_cmd.add_argument("--native", action="store_true")
  compile_cmd.add_argument("--padding", type=nonnegative, default=0, metavar="BYTES")
  compile_cmd.add_argument("--cflag", action="append", default=[], help="extra kernel flag, e.g. --cflag=-fno-unroll-loops")

  schedule = commands.add_parser("plan", help="freeze a paired schedule and its executable and input payload")
  for arg in ("name", "baseline", "candidate"):
    schedule.add_argument(arg, type=label)
  schedule.add_argument("--pairs", type=positive, default=40)
  schedule.add_argument("--seed", type=int, default=0)
  schedule.add_argument("--warmup-ms", type=nonnegative, default=1000)
  schedule.add_argument("--calls", type=nonnegative, default=16, help="timed calls per block (0 for native validation only)")
  schedule.add_argument("--timeout", type=positive, default=30, help="seconds allowed per block")

  for command in ("push", "start", "status", "pull", "run-local", "check", "analyze"):
    sub = commands.add_parser(command)
    sub.add_argument("name", type=label)
    if command in ("status", "check", "analyze"):
      sub.add_argument("--local", action="store_true")

  args = parser.parse_args()
  if args.command == "generate":
    generate(
      args.name, args.selectors, args.dialect, args.width, args.frame_budget, args.reciprocal, source_only=args.source_only, native=args.native
    )
  elif args.command == "compile":
    source = Path(args.source)
    if not source.is_dir():
      source = RESULTS / "generated" / label(args.source)
    build(args.name, source, args.native, args.padding, args.cflag)
  elif args.command == "plan":
    plan(args.name, args.baseline, args.candidate, args.pairs, args.seed, args.warmup_ms, args.calls, args.timeout)
  elif args.command == "push":
    push(args.name)
  elif args.command == "pull":
    pull(args.name)
  elif args.command == "start":
    operate(args.name, "start")
  elif args.command == "run-local":
    operate(args.name, "local", local=True)
  elif args.command == "status":
    operate(args.name, "status", args.local)
  elif args.command == "check":
    checked(args.name, args.local)
  elif args.command == "analyze":
    summarize(args.name, args.local)


if __name__ == "__main__":
  main()
