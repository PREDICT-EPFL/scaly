"""Build QP solvers for the Raspberry Pi Zero 2 W, time them there and record the results.

A problem file, such as ``oscillating_masses.py``, generates the solvers and calls this module. Every
solver becomes two static binaries, cross-compiled with the same flags: the plain one gives the
solve time and the timed one splits it into three regions.

- factor: assembling and factoring the KKT matrix. piqp_scaly's ``factor_kkt``, PIQP's
  ``kkt_factor_time``, QOCOGEN's ``compute_WtW`` and ``ldl``.
- KKT solve: every solve with that factor, iterative refinement included. piqp_scaly's
  ``kkt_solve``, ``solve_refine`` and ``solve_check_finite``, PIQP's ``kkt_solve_time``,
  QOCOGEN's ``kkt_solve``.
- other: the rest of the solve.

The regions follow the procedures each solver has, so their limits differ a little: ``README.md``
says how. They compare versions of one solver exactly and different solvers roughly.
"""

from __future__ import annotations

import datetime
import hashlib
import importlib.metadata
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PIQP_SCALY, PLUGIN = ROOT / "examples" / "piqp_scaly", ROOT / "plugins" / "scaly-piqp" / "src"
BOARD_C = HERE / "board"
# the generated solvers and their builds, outside the checkout so that they outlive a worktree
WORK = Path(os.environ.get("SCALY_QP_BENCHMARKS", Path.home() / "scaly-qp-benchmarks"))

BOARD, CORE, KHZ = "rpi0", 3, 1_000_000
CROSS = "aarch64-linux-gnu-"
CPU_FLAGS = ["-mcpu=cortex-a53", "-fno-math-errno"]
CFLAGS = ["-O3", *CPU_FLAGS]
RUNS = 10
LINUX_ONLY = "the benchmark runs on Linux"


@dataclass(frozen=True, eq=False)
class Build:
  """One generated solver: the C files to compile, what the timed binary changes and what is reported about it.

  ``folder`` holds ``generated/``, whose files are never edited, and gets ``build/``. ``meta`` goes into the record as is.
  """

  solver: str
  case: str
  folder: Path
  sources: tuple[Path, ...]
  adapter: Path
  includes: tuple[Path, ...]
  meta: dict[str, Any]
  timed_sources: tuple[tuple[Path, str], ...] = ()  # the text that replaces a source in the timed binary
  wrap: tuple[str, ...] = ()  # functions the linker sends to the adapter in both binaries
  timed_wrap: tuple[str, ...] = ()
  defines: tuple[str, ...] = ()
  libraries: tuple[Path, ...] = ()
  active_b: np.ndarray | None = None  # another right-hand side of the equalities, solved to check the bounds
  counts_calls: bool = True  # whether the timed binary counts the calls of each region


@contextmanager
def lock() -> Generator[None]:
  """One benchmark at a time on this computer, as they share the solvers under ``WORK``."""
  assert sys.platform != "win32", LINUX_ONLY
  import fcntl  # here and not above, as the tests import this module on Windows too

  WORK.mkdir(parents=True, exist_ok=True)
  with (WORK / "lock").open("w") as f:
    try:
      fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
      print("waiting for another benchmark to finish", flush=True)
      fcntl.flock(f, fcntl.LOCK_EX)
    yield


def digest(*parts: Any) -> str:
  """A hash of arrays, of the source files under paths, and of anything else by its ``repr``."""
  h = hashlib.sha256()
  for part in parts:
    if isinstance(part, Path):
      files = sorted(f for f in part.rglob("*") if f.suffix in (".py", ".c", ".h", ".json")) if part.is_dir() else [part]
      for f in files:
        h.update(f"{f.relative_to(part)}\0{f.stat().st_size}\0".encode() + f.read_bytes())
    elif isinstance(part, np.ndarray):
      h.update(f"{part.dtype}{part.shape}".encode() + part.tobytes())
    else:
      h.update(repr(part).encode())
    h.update(b"\0")
  return h.hexdigest()[:16]


def sh(command: Sequence[str | Path], **kwargs: Any) -> str:
  result = subprocess.run([str(c) for c in command], capture_output=True, text=True, **kwargs)
  if result.returncode:
    raise RuntimeError(f"{shlex.join(map(str, command))}\n{result.stdout[-2000:]}\n{result.stderr[-4000:]}")
  return result.stdout


# ---- Generated C ----


def source_bytes(folder: Path, skip: Sequence[str] = ()) -> int:
  """The size of every generated .c and .h file."""
  return sum(f.stat().st_size for f in folder.rglob("*") if f.suffix in (".c", ".h") and f.name not in skip)


def c_array(name: str, values: np.ndarray, ctype: str = "double") -> str:
  number = (lambda v: "INFINITY" if v == np.inf else "-INFINITY" if v == -np.inf else repr(float(v))) if ctype == "double" else lambda v: str(int(v))
  body = ",".join(number(v) for v in np.ravel(values))
  return f"static const {ctype} {name}[{max(np.size(values), 1)}] __attribute__((aligned(64))) = {{{body or '0'}}};"


_REGION = {"factor_kkt": "FACTOR", "kkt_solve": "KKT_SOLVE", "solve_refine": "KKT_SOLVE", "solve_check_finite": "KKT_SOLVE"}
_PROCEDURE = re.compile(rf"^static inline void (({'|'.join(_REGION)})\w*_raw)\((.*?)\) \{{$", re.M | re.S)


def time_piqp_scaly(source: str) -> str:
  """``source`` with a timer around every procedure of ``_REGION``, whose bodies stay as they are."""
  found = {m.group(2) for m in _PROCEDURE.finditer(source)}
  if found != set(_REGION):
    raise RuntimeError(f"the solver's KKT procedures changed name or were inlined: found only {sorted(found)}")

  def wrap(m: re.Match[str]) -> str:
    name, kind, signature = m.groups()
    arguments = ", ".join(p.split()[-1].lstrip("*") for p in signature.split(","))
    region = _REGION[kind]
    uncount = "" if kind in ("factor_kkt", "kkt_solve") else f" if (!region_depth) --region_calls[{region}];"  # it is time, not another solve
    return (
      f"static __attribute__((noinline)) void {name}_untimed({signature});\n"
      f"static inline void {name}({signature}) {{\n"
      f"  uint64_t t0 = region_enter(); {name}_untimed({arguments}); region_exit({region}, t0);{uncount}\n}}\n"
      f"static __attribute__((noinline)) void {name}_untimed({signature}) {{"
    )

  return '#include "bench.h"\n' + _PROCEDURE.sub(wrap, source)


# ---- PIQP C++ for the board ----


def piqp_library() -> tuple[Path, tuple[Path, ...]]:
  """PIQP's C interface for the Cortex-A53, built once: its headers and static libraries, at the versions ``scaly-piqp`` vendors."""
  config = json.loads((ROOT / "plugins" / "scaly-piqp" / "src" / "scaly_piqp" / "build_config.json").read_text())
  tags = {k: config[k]["tag"] for k in ("piqp", "eigen", "blasfeo")}
  common = ["-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"]
  off = lambda prefix, *names: [f"-D{prefix}_{x}=OFF" for x in names]  # noqa: E731
  options = {
    "eigen": [*common, "-DBUILD_TESTING=OFF", *off("EIGEN_BUILD", "DOC", "BLAS", "LAPACK")],
    "blasfeo": [*common, "-DTARGET=ARMV8A_ARM_CORTEX_A53", "-DBLAS_API=OFF", "-DBLASFEO_EXAMPLES=OFF"],
    "piqp": [
      *common,
      f"-DCMAKE_C_FLAGS={' '.join(CPU_FLAGS)}",
      f"-DCMAKE_CXX_FLAGS=-DEIGEN_MPL2_ONLY {' '.join(CPU_FLAGS)}",
      "-DBUILD_WITH_BLASFEO=ON",
      "-DBUILD_C_INTERFACE=ON",
      "-DBUILD_SHARED_LIBS=OFF",
      *off("BUILD", "TESTS", "BENCHMARKS", "EXAMPLES", "PYTHON_INTERFACE", "MATLAB_INTERFACE", "OCTAVE_INTERFACE"),
    ],
  }
  top = WORK / "toolchain" / f"piqp-{tags['piqp']}-{digest(tags, options, compiler())}"
  include, libraries = top / "piqp" / "interfaces" / "c" / "include", tuple(top / name for name in ("libpiqpc.a", "libpiqp.a", "libblasfeo.a"))
  if (top / "complete").exists():
    return include, libraries
  shutil.rmtree(top, ignore_errors=True)
  top.mkdir(parents=True)
  urls = {
    "piqp": "https://github.com/PREDICT-EPFL/piqp.git",
    "eigen": "https://gitlab.com/libeigen/eigen.git",
    "blasfeo": "https://github.com/giaf/blasfeo.git",
  }
  for name, url in urls.items():
    sh(["git", "clone", "-q", "--depth", "1", "--branch", tags[name], url, top / name])
  tool = lambda name: shutil.which(CROSS + name) or CROSS + name  # noqa: E731
  toolchain = top / "aarch64.cmake"
  toolchain.write_text(
    "set(CMAKE_SYSTEM_NAME Linux)\nset(CMAKE_SYSTEM_PROCESSOR aarch64)\n"
    f"set(CMAKE_C_COMPILER {tool('gcc')})\nset(CMAKE_CXX_COMPILER {tool('g++')})\nset(CMAKE_ASM_COMPILER {tool('gcc')})\n"
    f"set(CMAKE_AR {tool('ar')})\nset(CMAKE_RANLIB {tool('ranlib')})\nset(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)\n"
  )
  cross = f"-DCMAKE_TOOLCHAIN_FILE={toolchain}"
  options["eigen"] += [f"-DCMAKE_INSTALL_PREFIX={top / 'eigen-install'}"]
  options["blasfeo"] += [cross, f"-DCMAKE_INSTALL_PREFIX={top / 'blasfeo-install'}"]
  options["piqp"] += [cross, f"-DEigen3_DIR={top / 'eigen-install' / 'share' / 'eigen3' / 'cmake'}", f"-Dblasfeo_DIR={top / 'blasfeo-install'}"]
  for name, args in options.items():
    build = top / f"{name}-build"
    sh(["cmake", "-S", top / name, "-B", build, *args])
    if name != "eigen":
      sh(["cmake", "--build", build, "-j", "6"])
    if name != "piqp":
      sh(["cmake", "--install", build])
  found = [top / "piqp-build" / "interfaces" / "c" / "libpiqpc.a", top / "piqp-build" / "libpiqp.a", top / "blasfeo-install" / "lib" / "libblasfeo.a"]
  for source, target in zip(found, libraries, strict=True):
    shutil.copy(source, target)
  (top / "complete").touch()
  return include, libraries


# ---- Compiling ----


def compiler() -> str:
  return sh([CROSS + "gcc", "--version"]).splitlines()[0]


def _compile(command: Sequence[str | Path], log: Path) -> float:
  """Run the compiler and return its CPU time."""
  assert sys.platform != "win32", LINUX_ONLY
  with log.open("w") as f:
    process = subprocess.Popen([str(c) for c in command], stdout=f, stderr=f)
    _, status, usage = os.wait4(process.pid, 0)
    process.returncode = os.waitstatus_to_exitcode(status)
  if process.returncode:
    raise RuntimeError(f"{shlex.join(map(str, command))}\n{log.read_text()[-4000:]}")
  return usage.ru_utime + usage.ru_stime


def object_key(source: Path, includes: Sequence[Path], defines: Sequence[str], gcc: str) -> str:
  """What an object file depends on."""
  headers = sorted({h for folder in includes for h in folder.glob("*.h")})
  return digest(source, *((h.name, h.read_bytes()) for h in headers), defines, CFLAGS, gcc)


def compile_all(builds: Sequence[Build], jobs: int) -> dict[Build, dict[str, Any]]:
  """Both binaries of every build, ``jobs`` files at a time, the largest first.

  An object is kept with a hash of its source, headers, flags and compiler, and compiled again when
  one of them changes. The time reported is the sum over the solver's own files.
  """
  gcc = compiler()
  flags = lambda b: [CROSS + "gcc", *CFLAGS, *(f"-D{d}" for d in b.defines), *(f"-I{i}" for i in (BOARD_C, *b.includes)), "-w"]  # noqa: E731
  tasks: list[tuple[Build, Path, Path, str]] = []
  for b in builds:
    out = b.folder / "build"
    out.mkdir(parents=True, exist_ok=True)
    for source, text in b.timed_sources:
      (out / f"{source.stem}_timed.c").write_text(text)
    copies = [(out / f"{source.stem}_timed.c", (*b.includes, BOARD_C)) for source, _ in b.timed_sources]
    for source, includes in [*((s, b.includes) for s in b.sources), *copies]:
      key = object_key(source, includes, b.defines, gcc)
      stamp = out / f"{source.stem}.json"
      if not stamp.exists() or json.loads(stamp.read_text())["key"] != key:
        stamp.unlink(missing_ok=True)
        tasks.append((b, source, out / f"{source.stem}.o", key))

  def work(task: tuple[Build, Path, Path, str]) -> None:
    b, source, obj, key = task
    parents = [f"-I{s.parent}" for s, _ in b.timed_sources]
    seconds = _compile([*flags(b), *parents, "-c", source, "-o", obj], obj.with_suffix(".log"))
    obj.with_suffix(".json").write_text(json.dumps({"key": key, "seconds": round(seconds, 3)}) + "\n")
    if seconds > 60:
      print(f"compiled {b.solver} {b.case} {source.name}: {seconds:,.0f} s", flush=True)

  with ThreadPoolExecutor(jobs) as pool:
    for future in [pool.submit(work, t) for t in sorted(tasks, key=lambda t: -t[1].stat().st_size)]:
      future.result()

  report = {}
  for b in builds:
    out = b.folder / "build"
    timed = {source: out / f"{source.stem}_timed.o" for source, _ in b.timed_sources}
    libraries = [*b.libraries, *(["-lstdc++"] if b.libraries else []), "-lm"]
    for binary, define, wrap, objects in (
      ("bench", [], b.wrap, [out / f"{s.stem}.o" for s in b.sources]),
      ("bench_timed", ["-DTIMED"], (*b.wrap, *b.timed_wrap), [timed.get(s, out / f"{s.stem}.o") for s in b.sources]),
    ):
      linked = [f"-Wl,--wrap={w}" for w in wrap]
      sh([*flags(b), *define, "-static", *linked, BOARD_C / "bench.c", b.adapter, *objects, *libraries, "-o", out / binary])
    seconds = {s.name: json.loads((out / f"{s.stem}.json").read_text())["seconds"] for s in b.sources}
    binaries = {name: hashlib.sha256((out / name).read_bytes()).hexdigest()[:16] for name in ("bench", "bench_timed")}
    report[b] = {"compile_s": round(sum(seconds.values()), 3), "compile_files_s": seconds, "defines": list(b.defines), "binaries": binaries}
  return report


# ---- The board ----

# Every round runs each binary of each solver once, in a process of its own, and starts one solver
# later than the round before, so that neither where a process lands in memory nor what the board
# does at one moment falls on one solver alone.
_RUN = """set -euo pipefail
exec 9> ~/qp_benchmarks/lock; flock 9
cd {folder}
before=
for p in /sys/devices/system/cpu/cpufreq/policy*; do governor=$(cat $p/scaling_governor); before+="$p $governor"$'\\n'; done
restore() {
  while read -r p governor; do
    [ -n "$p" ] || continue
    echo $governor | sudo tee $p/scaling_governor > /dev/null
    [ "$(cat $p/scaling_governor)" = $governor ] || { echo "could not restore the governor of $p" >&2; exit 1; }
  done <<< "$before"
}
trap restore EXIT
for p in /sys/devices/system/cpu/cpufreq/policy*; do echo performance | sudo tee $p/scaling_governor > /dev/null; done
sync; sleep 10
for i in $(seq 60); do [ "$(cut -d. -f1 /proc/loadavg)" -eq 0 ] && break; sleep 5; done
[ "$(cut -d. -f1 /proc/loadavg)" -eq 0 ] || { echo "the board stayed busy: $(cat /proc/loadavg)" >&2; exit 1; }
state() {
  cpu=/sys/devices/system/cpu/cpu{core}/cpufreq
  echo "state governor=$(cat $cpu/scaling_governor) khz=$(cat $cpu/scaling_cur_freq) $(vcgencmd measure_temp) $(vcgencmd get_throttled)"
}
state
cases=({cases}); n=${#cases[@]}
for round in $(seq 0 $(({runs} - 1))); do
  for i in $(seq 0 $((n - 1))); do
    case=${cases[$(((i + round) % n))]}
    for binary in bench bench_timed; do
      line=$(taskset -c {core} $case/$binary $case/$binary.$round.x)
      echo "$binary $case $line"
    done
  done
done
state
for case in ${cases[@]}; do
  [ -f $case/active.b ] || continue
  for binary in bench bench_timed; do
    line=$($case/$binary $case/active.$binary.x $case/active.b)
    echo "active $case $line"
  done
done
"""


@dataclass(frozen=True)
class Result:
  """What the board measured for a build, what is wrong with the timers, the solution of every run, and those with ``active_b`` by both binaries."""

  times: dict[str, Any]
  timing_errors: list[str]
  x: list[np.ndarray]
  active_x: list[np.ndarray]


def run_on_board(builds: Sequence[Build]) -> tuple[dict[Build, Result], list[str]]:
  """``RUNS`` solves with both binaries of every build on core ``CORE`` at a fixed clock, and the state of the board before and after."""
  path = {b: f"{b.solver}/{b.case}" for b in builds}
  folder = sh(["ssh", BOARD, "mkdir -p ~/qp_benchmarks && mktemp -d ~/qp_benchmarks/run.XXXXXX"]).strip()
  assert re.fullmatch(r"/home/\w+/qp_benchmarks/run\.\w+", folder)
  try:
    sh(["ssh", BOARD, "mkdir -p " + " ".join(f"{folder}/{p}" for p in path.values())])
    for b in builds:
      out = b.folder / "build"
      files = [out / "bench", out / "bench_timed"]
      if b.active_b is not None:
        b.active_b.astype(np.float64).tofile(out / "active.b")
        files.append(out / "active.b")
      sh(["scp", "-q", *files, f"{BOARD}:{folder}/{path[b]}/"])
    script = _RUN
    for key, value in {"folder": folder, "runs": RUNS, "core": CORE, "cases": " ".join(path.values())}.items():
      script = script.replace(f"{{{key}}}", str(value))
    lines = sh(["ssh", BOARD, "bash -s"], input=script).splitlines()
    states = [line.removeprefix("state ") for line in lines if line.startswith("state ")]
    if len(states) != 2 or not all(f"governor=performance khz={KHZ} " in s and "throttled=0x0" in s for s in states):
      raise RuntimeError(f"the board was not at a fixed clock: {states}")
    results = {}
    for b in builds:
      runs: dict[str, list[dict[str, float]]] = {"bench": [], "bench_timed": [], "active": []}
      for line in lines:
        kind, case, *fields = line.split()
        if kind in runs and case == path[b]:
          runs[kind].append({k: float(v) for k, v in (f.split("=") for f in fields)})
      solutions = b.folder / "build" / "x"
      shutil.rmtree(solutions, ignore_errors=True)
      solutions.mkdir()
      sh(["scp", "-q", f"{BOARD}:{folder}/{path[b]}/*.x", solutions])
      x = [np.fromfile(solutions / f"{binary}.{i}.x") for binary in ("bench", "bench_timed") for i in range(RUNS)]
      times = _summary(runs["bench"], runs["bench_timed"])
      active = [] if b.active_b is None else [np.fromfile(solutions / f"active.{binary}.x") for binary in ("bench", "bench_timed")]
      assert len(runs["active"]) == len(active)
      times["solved"] &= all(r["solved"] for r in runs["active"])
      results[b] = Result(times, timing_errors(runs["bench_timed"], b.counts_calls), x, active)
    return results, states
  finally:
    sh(["ssh", BOARD, f"rm -r {folder}"])


def timing_errors(timed: list[dict[str, float]], counts_calls: bool) -> list[str]:
  """What shows that the timers missed a region: no time in it, more time in the regions than in the solve, or call counts that change."""
  errors = []
  if any(r["factor_ns"] <= 0 or r["kkt_solve_ns"] <= 0 for r in timed):
    errors.append("a region has no time")
  if any(r["factor_ns"] + r["kkt_solve_ns"] > r["solve_ns"] + 1000 for r in timed):  # 1 us for the rounding of each timer
    errors.append("the regions take longer than the solve")
  counts = {(r["factor_calls"], r["kkt_solve_calls"]) for r in timed}
  if counts_calls and (len(counts) > 1 or min(min(c) for c in counts) <= 0):
    errors.append("the calls of the regions are missing or differ between runs")
  return errors


def _summary(plain: list[dict[str, float]], timed: list[dict[str, float]]) -> dict[str, Any]:
  assert len(plain) == len(timed) == RUNS
  us = lambda runs, key: [round(r[key] / 1e3, 2) for r in runs]  # noqa: E731
  regions = {key: us(timed, key) for key in ("solve_ns", "factor_ns", "kkt_solve_ns")}
  regions["other_ns"] = [round(s - f - k, 2) for s, f, k in zip(*regions.values(), strict=True)]
  median = lambda values: round(statistics.median(values), 2)  # noqa: E731
  return {
    "solved": all(r["solved"] and r["iterations"] == plain[0]["iterations"] for r in (*plain, *timed)),
    "iterations": int(plain[0]["iterations"]),
    "solve_us": median(us(plain, "solve_ns")),
    "solve_us_runs": us(plain, "solve_ns"),
    "setup_us": median(us(plain, "setup_ns")),
    "timed": {
      **{f"{key[:-3]}_us": median(values) for key, values in regions.items()},
      **{f"{key[:-3]}_us_runs": values for key, values in regions.items()},
      **{key: int(timed[0][key]) or None for key in ("factor_calls", "kkt_solve_calls")},  # PIQP C++ does not count them
    },
  }


# ---- Records ----


def source_state() -> dict[str, Any]:
  """The commit of ``main`` under the solver, the files that differ from it, and a hash of the code that was used."""
  git = lambda *args: sh(["git", "-C", ROOT, *args]).strip()  # noqa: E731
  main = git("merge-base", "HEAD", "origin/main")
  used = [ROOT / "src", PIQP_SCALY, PLUGIN]
  changed = [
    *git("diff", "--name-only", main, "--", *used).splitlines(),
    *git("ls-files", "--others", "--exclude-standard", "--", *used).splitlines(),
  ]
  return {
    "main": main[:8],
    "main_subject": git("log", "-1", "--format=%s", main),
    "branch": git("branch", "--show-current"),
    "changed": changed,
    "code": digest(*used),
    "benchmark": digest(*sorted(HERE.glob("*.py")), BOARD_C),
    "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy")},
  }


def record_path(problem: str, label: str) -> Path:
  return HERE / "records" / problem / f"{label}.json"


def new_record(problem: str, label: str, settings: dict[str, Any]) -> dict[str, Any]:
  assert sys.platform != "win32", LINUX_ONLY
  return {
    "problem": problem,
    "label": label,
    "date": datetime.datetime.now().isoformat(timespec="minutes"),
    "source": source_state(),
    "compiler": compiler(),
    "flags": " ".join(CFLAGS),
    "board": f"{BOARD}: Raspberry Pi Zero 2 W, Cortex-A53 at 1 GHz, core {CORE}, performance governor",
    "board_state": [],
    "pc_load": round(os.getloadavg()[0], 1),
    "runs": RUNS,
    "settings": settings,
    "cases": [],
  }


def save(record: dict[str, Any]) -> Path:
  """Write the record and its tables. The record appears complete or not at all, and never replaces another one."""
  path = record_path(record["problem"], record["label"])
  path.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=f"{path.stem}.", suffix=".tmp", delete=False) as f:
    f.write(json.dumps(record, indent=1) + "\n")
  Path(f.name).chmod(0o644)
  os.link(f.name, path)  # fails when the record exists, and then leaves the new one in the .tmp file
  os.unlink(f.name)
  path.with_suffix(".md").write_text(tables(record))
  return path


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
  return [
    "| " + " | ".join(header) + " |",
    "|" + "|".join("---" if h == "Solver" else "--:" for h in header) + "|",
    *("| " + " | ".join(r) + " |" for r in rows),
  ]


def tables(record: dict[str, Any]) -> str:
  """The record as Markdown: one row per instance, as in the QOCO paper, then the time by region."""
  cases = record["cases"]
  sizes = list(dict.fromkeys(c["size"] for c in cases))
  solvers = list(dict.fromkeys(c["solver"] for c in cases))
  at = {(c["size"], c["solver"]): c for c in cases}
  cell = lambda size, solver, f: f(at[size, solver]) if (size, solver) in at else "-"  # noqa: E731
  ms = lambda us: f"{us / 1e3:.2f}"  # noqa: E731
  backends = {c["solver"]: c["backend"] for c in cases if "backend" in c}
  generated = [s for s in solvers if any("generate_s" in c for c in cases if c["solver"] == s)]
  columns = [
    *((f"{s} iterations", s, lambda c: str(c["iterations"]) if c["solved"] else "failed") for s in solvers),
    *((f"{s} solve (ms)", s, lambda c: ms(c["solve_us"])) for s in solvers),
  ]
  code = [
    ("generation (s)", lambda c: f"{c['generate_s']:.1f}"),
    ("compilation (s)", lambda c: f"{c['compile_s']:,.1f}"),
    ("C source (kB)", lambda c: f"{c['source_bytes'] / 1e3:,.0f}"),
    ("workspace (kB)", lambda c: f"{c['workspace_bytes'] / 1e3:,.0f}"),
    ("with problem and solution (kB)", lambda c: f"{c['data_bytes'] / 1e3:,.0f}"),
  ]
  name = record["settings"]["size_name"]
  lines = [f"# {record['problem']}: {record['label']}", ""]
  source = record["source"]
  lines += [f"`main` at {source['main']} ({source['main_subject']}){', with local changes' if source['changed'] else ''}, {record['date']}.", ""]
  lines += [
    f"{record['board']}. {record['compiler']}, `{record['flags']}`. Solve times are the median of {record['runs']} runs of the plain binary.",
    "",
  ]
  lines += [f"`{solver}` is piqp_scaly's `{backend}` backend." for solver, backend in backends.items()] + [""] * bool(backends)
  lines += _table([name, *(c[0] for c in columns)], [[str(z), *(cell(z, s, f) for _, s, f in columns)] for z in sizes])
  lines += ["", "## Generated code", ""]
  lines += [f"The PC had a load of {record['pc_load']} when the run started. Generation and compile times grow when it is busy with other work.", ""]
  lines += ["A solver that did not change since an earlier run keeps the generation and compile times of that run.", ""]
  lines += _table([name, "Solver", *(c[0] for c in code)], [[str(z), s, *(cell(z, s, f) for _, f in code)] for z in sizes for s in generated])
  lines += ["", "## Time by region (ms, share of the timed solve)", ""]
  share = lambda key: lambda c: f"{ms(c['timed'][key])} ({c['timed'][key] / c['timed']['solve_us']:.0%})"  # noqa: E731
  regions = [
    ("factor", share("factor_us")),
    ("KKT solve", share("kkt_solve_us")),
    ("other", share("other_us")),
    ("timed vs plain", lambda c: f"{c['timed']['solve_us'] / c['solve_us'] - 1:+.1%}"),
  ]
  lines += _table([name, "Solver", *(r[0] for r in regions)], [[str(z), s, *(cell(z, s, f) for _, f in regions)] for z in sizes for s in solvers])
  lines += ["", "The regions of different solvers do not cover exactly the same work: `README.md` lists the differences."]
  failed = [f"- T = {c['size']}, {c['solver']}: {'; '.join(c['errors'])}" for c in cases if c.get("errors")]
  lines += ["", "## Failed", "", *failed] if failed else []
  return "\n".join(lines) + "\n"


def compare(old: dict[str, Any], new: dict[str, Any]) -> str:
  """How each solver's time moved between two records, in total and by region, after what makes the two differ.

  When each record has one mode of piqp_scaly, the two are compared even if the modes differ.
  """
  lines = [f"{old['label']} → {new['label']}", ""]
  modes_before, modes_after = ({c["solver"]: c["backend"] for c in record["cases"] if "backend" in c} for record in (old, new))
  if len(modes_before) == len(modes_after) == 1:
    ((name_before, backend_before),), ((name, backend),) = modes_before.items(), modes_after.items()
    if backend_before != backend:
      lines.append(f"{name} is `{backend_before}` in {old['label']} and `{backend}` in {new['label']}")
    old = {**old, "cases": [{**c, "solver": name} if c["solver"] == name_before else c for c in old["cases"]]}
  for key in ("board", "compiler", "flags", "runs", "settings"):
    if old[key] != new[key]:
      lines.append(f"WARNING: {key} differs, {old[key]} → {new[key]}")
  before, after = ({(c["size"], c["solver"]): c for c in record["cases"]} for record in (old, new))
  for (size, solver), c in {**before, **after}.items():
    for record, cases in ((old, before), (new, after)):
      if (size, solver) not in cases:
        lines.append(f"{solver} at {new['settings']['size_name']} = {size} is not in {record['label']}")
      elif not cases[size, solver]["solved"]:
        lines.append(f"WARNING: {solver} at {new['settings']['size_name']} = {size} failed in {record['label']}")
  change = lambda a, b: f"{a / 1e3:.2f} → {b / 1e3:.2f}" + (f" ({b / a - 1:+.1%})" if a else "")  # noqa: E731
  rows = []
  for (size, solver), c in after.items():
    b = before.get((size, solver))
    if b is not None and b["solved"] and c["solved"]:
      regions = (change(b["timed"][k], c["timed"][k]) for k in ("solve_us", "factor_us", "kkt_solve_us", "other_us"))
      rows.append([str(size), solver, f"{b['iterations']} → {c['iterations']}", change(b["solve_us"], c["solve_us"]), *regions])
  header = ["Solver", "Iterations", "Solve (ms)", "Timed solve (ms)", "Factor (ms)", "KKT solve (ms)", "Other (ms)"]
  return "\n".join([*lines, *([""] if len(lines) > 2 else []), *_table([new["settings"]["size_name"], *header], rows)]) + "\n"
