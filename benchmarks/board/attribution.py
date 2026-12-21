"""Build and run the frozen Pi kernels for timing attribution and decision traces."""

import argparse
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess

from artifacts import CROSS, HERE, RESULTS, capture, elf, harness_header, read_json, sha256, write_json
from batch import HOST, SSH_OPTIONS
from trace_rewrite import SOURCE_HASHES, rewrite

OUT = RESULTS / "attribution"
PAYLOAD = OUT / "payload"
LLVM = Path("/opt/homebrew/opt/llvm/bin")
CASES = ("selftest", "tiny", "piqp")


def llvm(name: str) -> str:
  tool = f"llvm-{name}"
  return str(LLVM / tool) if (LLVM / tool).is_file() else (shutil.which(tool) or tool)


def build() -> None:
  PAYLOAD.mkdir(parents=True, exist_ok=True)
  shutil.copy2(HERE / "run_attribution.sh", PAYLOAD / "run.sh")
  for case in CASES:
    path = PAYLOAD / case
    local = OUT / "build" / case
    path.mkdir(exist_ok=True)
    local.mkdir(parents=True, exist_ok=True)
    flags = [*CROSS, "-O3", "-fno-math-errno"]
    link = [*CROSS, "-static"]
    commands: list[list[str]] = []
    kernel = local / "kernel.o"
    shutil.copy2(HERE / "profile.c", local / "profile.c")
    for mode in ("profile",) if case == "selftest" else ("profile", "once"):
      command = [*flags, "-g", "-std=c11", "-pthread", "-c", "profile.c", "-o", f"{mode}.o"]
      if mode == "once":
        command.insert(-4, "-DPROFILE_ONCE")
      commands.append(command)
    text_sha = None
    if case == "selftest":
      source_name = "profile_selftest.c"
      shutil.copy2(HERE / source_name, local)
      (local / "synthetic.h").write_text("int synthetic_abi(const void *const *, void *const *, void *);\ntypedef int synthetic_workspace_t;\n")
      meta = dict(
        symbol="synthetic",
        header="synthetic.h",
        source=source_name,
        inputs=[dict(c_type="unsigned", elements=1, bytes=4)],
        outputs=[dict(c_type="unsigned", elements=1, bytes=4)],
        samples=[dict(files=["count.bin"])],
      )
      (path / "count.bin").write_bytes(struct.pack("<I", 8000))
      commands.append([*flags, "-g", "-c", source_name, "-o", kernel.name])
      after = []
    else:
      cell = next(p for p in (RESULTS / "generated/pilot").rglob("meta.json") if read_json(p)["source_sha256"] == SOURCE_HASHES[case])
      meta = read_json(cell)
      base = RESULTS / "builds/base" / cell.parent.relative_to(RESULTS / "generated/pilot")
      base_build = read_json(base / "build.json")
      shutil.copy2(base / "kernel.o", kernel)
      for name in (meta["header"], meta["source"], *(name for s in meta["samples"] for name in s["files"])):
        source = cell.parent / name
        if sha256(source) != base_build["files"][name]:
          raise ValueError(f"{source}: differs from baseline input")
        shutil.copy2(source, local if name in (meta["header"], meta["source"]) else path)
      shutil.copy2(base / "run", path / "baseline")
      if sha256(path / "baseline") != base_build["files"]["run"]:
        raise ValueError("baseline run hash mismatch")
      rewrite(case, local / meta["source"], local / "rewritten.c")
      compile_kernel = base_build["commands"]["kernel"]
      commands.extend(
        [
          [*compile_kernel[:-2], "-g", "-o", "debug.o"],
          [*flags, "-c", "rewritten.c", "-o", "rewritten.o"],
        ]
      )
      after = [
        [*link, "kernel.o", "once.o", "-pthread", "-lm", "-o", str(path / "once")],
        [*link, "rewritten.o", "once.o", "-pthread", "-lm", "-o", str(path / "trace")],
      ]
    (local / "cell.h").write_text(harness_header(meta))
    shutil.copy2(HERE / "harness.c", local)
    commands += [[*link, "kernel.o", "profile.o", "-pthread", "-lm", "-o", str(path / "profile")], *after]
    with (local / "commands.log").open("w") as stream:
      for command in commands:
        print(shlex.join(command), file=stream, flush=True)
        subprocess.run(command, cwd=local, stdout=stream, stderr=subprocess.STDOUT, check=True)
    if case != "selftest":
      for name in ("kernel", "debug"):
        subprocess.run([llvm("objcopy"), "--dump-section", f".text={name}.text", f"{name}.o", f"{name}.copy.o"], cwd=local, check=True)
      text_sha = sha256(local / "kernel.text")

      def relocations(name: str) -> str:
        return capture([llvm("objdump"), "-r", "-j", ".text", name], cwd=local).partition("RELOCATION RECORDS")[2]

      if text_sha != sha256(local / "debug.text") or relocations("kernel.o") != relocations("debug.o"):
        raise ValueError(f"{case}: -g changed the kernel's machine code or relocations")
    elf(path / "profile", executable=True, names={f"{meta['symbol']}_abi"})
    write_json(local / "build.json", dict(meta=meta, text_sha256=text_sha, profile_sha256=sha256(path / "profile")))
    print(f"{case} built", flush=True)


def idle() -> None:
  processes = capture([str(RESULTS / "board.sh"), 'pgrep -af "[r]un.sh board" || echo idle']).strip()
  if processes != "idle":
    raise SystemExit(f"Timing batch active on the Pi\n{processes}")


def remote(command: str) -> str:
  return capture([str(RESULTS / "board.sh"), command])


def stage() -> None:
  idle()
  remote("mkdir -p scaly-attribution")
  subprocess.run(["scp", *SSH_OPTIONS, "-r", str(PAYLOAD), f"{HOST}:scaly-attribution/"], check=True)


def board_run(case: str, sample: int, label: str, period_a: int, period_b: int, window_ms: int, windows: int, seed: int) -> None:
  if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", label):
    raise ValueError(f"invalid run label {label!r}")
  idle()
  name = f"{case}-{sample}-{label}"
  command = shlex.join(map(str, ["sh", "run.sh", case, sample, name, period_a, period_b, window_ms, windows, seed]))
  print(remote(f"cd scaly-attribution/payload && {command}").strip())
  collected = OUT / "raw"
  collected.mkdir(exist_ok=True)
  subprocess.run(["scp", *SSH_OPTIONS, "-r", f"{HOST}:scaly-attribution/payload/results/{name}", str(collected)], check=True)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest="command", required=True)
  for name in ("build", "stage"):
    commands.add_parser(name)
  run = commands.add_parser("run")
  run.add_argument("case", choices=CASES)
  run.add_argument("sample", type=int)
  run.add_argument("label")
  run.add_argument("--period-a", type=int, default=997)
  run.add_argument("--period-b", type=int, default=1483)
  run.add_argument("--window-ms", type=int, default=2000)
  run.add_argument("--windows", type=int, default=6)
  run.add_argument("--seed", type=int, default=287)
  args = parser.parse_args()
  if args.command == "build":
    build()
  elif args.command == "stage":
    stage()
  else:
    board_run(args.case, args.sample, args.label, args.period_a, args.period_b, args.window_ms, args.windows, args.seed)


if __name__ == "__main__":
  main()
