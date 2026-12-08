"""Where the race_cars_jac N=50 gap sits: rebuild run.sh's default and Range IR benchmarks with parts removed and time them in turn.

Usage: uv run internal/notes/range_shared_values_2026_12_08/stage_split.py RUN_DIR WORK_DIR [ROUNDS]

Variants per route: the C as generated (full), the stage body's calls removed (nostage), and the C compiled by GCC
(gcc). Range IR also gets its stores to the packed private slot s0[5] removed (nodead), which nothing reads. The
benchmark ignores its correctness check, so the variants that drop work still run. Run it under ~/.scaly-measuring.
"""

import json
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

run, work = Path(sys.argv[1]), Path(sys.argv[2])
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 7
gbench = next(Path.home().glob(".cache/scaly/gbench/v1.9.5/*"))
flags = ["-O3", "-march=native", "-mno-avx512f", "-fno-math-errno"]
stage = {"default": "lanes_2", "range": "lanes_4"}
name = "race_car_closed_loop_N50_jac.c"


def link(d: Path, obj: str, out: str) -> Path:
  subprocess.run(["clang++", "-pthread", obj, "wrapper.o", "-o", out, f"{gbench}/lib/libbenchmark.a", "-lmvec", "-lm"], cwd=d, check=True)
  return d / out


def build(d: Path, out: str, source: str, compiler: str = "clang") -> Path:
  (d / f"{out}.c").write_text(source)
  extra = ["-fveclib=libmvec"] if compiler == "clang" else []
  subprocess.run([compiler, *flags, *extra, "-I", ".", "-c", f"{out}.c", "-o", f"{out}.o"], cwd=d, check=True)
  return link(d, f"{out}.o", out)


binaries: dict[str, Path] = {}
for route in ("default", "range"):
  d = work / route
  shutil.copytree(run / route / "repeat_1" / "race_cars_jac" / "scaly_N50", d, dirs_exist_ok=True)
  bench = (d / "benchmark.cpp").read_text()
  (d / "benchmark.cpp").write_text(re.sub(r"if \(correctness_check\(\) != 0\) \{.*\}", "correctness_check();", bench))
  subprocess.run(
    [
      "clang++",
      "-O3",
      "-march=native",
      "-mno-avx512f",
      "-std=c++17",
      "-I",
      ".",
      "-I",
      f"{gbench}/include",
      "-pthread",
      "-c",
      "benchmark.cpp",
      "-o",
      "wrapper.o",
    ],
    cwd=d,
    check=True,
  )
  src = (d / name).read_text()
  at = src.index("static inline void SCALY_KERNEL")
  binaries[f"{route}/full"] = build(d, "full", src)
  binaries[f"{route}/nostage"] = build(d, "nostage", src[:at] + re.sub(rf"\b{stage[route]}\(", f"if (0) {stage[route]}(", src[at:]))
  binaries[f"{route}/gcc"] = build(d, "gcc", src, "gcc")
  if route == "range":
    dead = re.compile(r"^\s*\*\(lanes_\w+_vec_mem\*\)\(&s0\[\(\(\(\(0 \* SCALY_WIDTH_\w+\) \+ 0\) \+ 5\)\) \+ 0\]\) = .*\n", re.M)
    binaries["range/nodead"] = build(d, "nodead", dead.sub("", src))

times: dict[str, list[float]] = {k: [] for k in binaries}
for _ in range(rounds):
  for key, binary in binaries.items():
    args = ["taskset", "-c", "3", str(binary), "--benchmark_min_time=0.2s", "--benchmark_format=json", "--benchmark_filter=N50"]
    out = subprocess.run(args, cwd=binary.parent, capture_output=True, text=True, check=True).stdout
    times[key].append(json.loads(out[out.index("{") :])["benchmarks"][0]["real_time"])
print("variant,median_ns,runs_ns")
for key, t in times.items():
  print(f"{key},{statistics.median(t):.1f},{' '.join(f'{x:.0f}' for x in t)}")
