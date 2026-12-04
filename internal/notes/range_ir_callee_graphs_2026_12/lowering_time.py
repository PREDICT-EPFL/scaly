"""Time the lowering of every function a pytest node compiles, under the default and the Range IR lowering.

Run from the repository root: ``uv run python internal/notes/range_ir_callee_graphs_2026_12/lowering_time.py NODEID``.
Each lowering runs in a fresh process with an empty JIT cache, so every function is lowered.
"""

import json
import os
import subprocess
import sys
import tempfile

CHILD = r"""
import json, sys, time
import pytest
import scaly.codegen.aot as aot

total = [0.0, 0]

import scaly.passes.range as range_pkg

def wrap(module, name):
  original = getattr(module, name)
  def timed(*args, **kwargs):
    start = time.perf_counter()
    try:
      return original(*args, **kwargs)
    finally:
      total[0] += time.perf_counter() - start
      total[1] += 1
  setattr(module, name, timed)

wrap(range_pkg, "lower_function_range")
wrap(aot, "lower_function")
code = pytest.main(["-q", "-p", "no:cacheprovider", *sys.argv[1:]])
print("RESULT", json.dumps({"seconds": total[0], "lowerings": total[1], "exit": int(code)}))
"""


def run(node: str, range_ir: bool) -> dict:
  with tempfile.TemporaryDirectory() as cache:
    args = [sys.executable, "-c", CHILD, node, *(["--range-ir"] if range_ir else [])]
    out = subprocess.run(args, capture_output=True, text=True, env={**os.environ, "SCALY_CACHE_DIR": cache}, check=False).stdout
  line = next(line for line in out.splitlines() if line.startswith("RESULT "))
  return json.loads(line.removeprefix("RESULT "))


if __name__ == "__main__":
  node = sys.argv[1]
  default, ranged = run(node, False), run(node, True)
  print(json.dumps({"node": node, "default": default, "range_ir": ranged, "ratio": ranged["seconds"] / default["seconds"]}, indent=1))
