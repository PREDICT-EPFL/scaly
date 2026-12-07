"""Report object-code counts and approximate per-stage arithmetic."""

import os
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SWEEP = Path(os.environ.get("SWEEP_DIR", HERE.parents[3] / "benchmarks/results/monday-2026-12-06/perf-study/sweep"))
STEM = "chain_M9_N40_hess_lower"
CELL = Path("chain/repeat_1/chain/scaly_M9")
MASSES, FREE = 8, 7


def instructions(path):
  assembly = subprocess.check_output(["objdump", "-d", "-M", "intel", "--no-show-raw-insn", path], text=True)
  counts = {"ymm": 0, "xmm": 0, "scalar": 0}
  for mnemonic, operands in re.findall(r"^\s*[\da-f]+:\s+(\S+)([^\n]*)", assembly, re.M):
    assert not re.search(r"\bzmm\d+\b", operands), path
    if re.search(r"\bymm\d+\b", operands):
      counts["ymm"] += 1
    elif re.search(r"\bxmm\d+\b", operands) and not mnemonic.endswith(("sd", "ss", "si", "siq")):
      counts["xmm"] += 1
    else:
      counts["scalar"] += 1
  return counts


def text_size(path):
  output = subprocess.check_output(["size", "-A", path], text=True)
  return sum(int(count) for count in re.findall(r"^\.text(?:\.\S+)?\s+(\d+)", output, re.M))


def column_ops(mass, limit, scaled=True):
  left = 3 * (mass > 0)
  right = 3 * (mass + 1 < limit)
  diagonal_add = 3 * (mass < limit and mass < FREE)
  diagonal_scale = 3 * (mass < limit)
  return diagonal_add + scaled * (left + right + diagonal_scale)


def window_ops(first, last):
  return 15 + 18 * (min(FREE, last + 1) - first) + 3 * (last - first)


def tier1_ops():
  ops = 0
  for position in (True, False):
    for mass in range(MASSES):
      first, last = max(0, mass - 1), min(FREE, mass + 1)
      first2, last2 = max(0, mass - 2), min(FREE - 1, mass + 2)
      ops += 3 * (
        position * (column_ops(mass, FREE) + column_ops(mass, MASSES, scaled=False))
        + column_ops(mass, FREE)
        + column_ops(mass, MASSES, scaled=not position)
        + 2
        + (window_ops(first, last) if position else window_ops(mass, mass))
        + window_ops(first, last)
        + (window_ops(first2, last2) if position else window_ops(first, min(FREE - 1, last)))
        + window_ops(first2, last2)
        + 30 * (min(FREE, mass + 3) - max(0, mass - 3) + 1)
      )
  return ops


def tier2_ops():
  # Scale two Jacobians, form distance-derivative blocks, cache C D and early sums.
  active_blocks = sum(min(FREE, edge + 1) - max(0, edge - 2) + 1 for edge in range(MASSES))
  ops = 2 * (8 * 6 + 6 * 6 + 8 * 3 + 14 * 6 + active_blocks * 9 * 5) + 8 * 6 * 3
  for r in range(MASSES):
    for c in range(max(0, r - 3), r + 1):
      entries = 6 if r == c else 9
      for edge in range(max(0, r - 1), min(FREE, c + 2) + 1):
        touches_r, touches_c = edge in (r, r + 1), edge in (c, c + 1)
        ops += entries * (12 + 3 * touches_r + 3 * touches_c + 4 * (touches_r and touches_c))
      ops += 5 * entries + 2 * (entries - (3 if r == c else 0))
  return ops


def main():
  # Geometry, RK4 position and weight arithmetic, link Jacobians and curvatures.
  common = sum((48, 105, 42, 90, 500, 104, 384, 318, 84, 1256))
  # End-position, velocity and control diagonals. Terminal work is outside the stage.
  common += 27
  print("kernel    C source      .text       YMM   other XMM    scalar  ops/stage")
  for kernel, operations in (("tier1", common + tier1_ops()), ("tier2", common + tier2_ops()), ("default", 46736), ("range", 67208)):
    obj = HERE / "build" / f"{kernel}.o"
    path = HERE / f"chain_m9_{kernel}.c" if kernel.startswith("tier") else SWEEP / kernel / CELL / f"{STEM}.c"
    counts = instructions(obj)
    print(
      f"{kernel:8s} {path.stat().st_size:9d}  {text_size(obj):9d}  {counts['ymm']:8d}  {counts['xmm']:10d}  {counts['scalar']:8d}  {operations:9d}"
    )
  print(f"Shared header: {(HERE / 'chain_m9.h').stat().st_size} bytes")


if __name__ == "__main__":
  main()
