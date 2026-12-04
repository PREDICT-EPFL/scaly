"""Check store-inlining regression gates against baseline, fixed and deliberately perturbed code.

Run with ``uv run internal/notes/range_ir_callee_graphs_2026_12/verify_inline_store_gates.py BASELINE OUTPUT``.
Each subprocess changes the imported module in memory, leaving the source file untouched.
"""

import json
from pathlib import Path
import subprocess
import sys

MODULE = "src/scaly/passes/range/inline_stores.py"
TESTS = "tests/passes/range/test_inline_stores.py::"
CHILD = """
import importlib, json, sys
import pytest
payload = json.load(sys.stdin)
module = importlib.import_module('scaly.passes.range.inline_stores')
exec(compile(payload['source'], module.__file__, 'exec'), module.__dict__)
raise SystemExit(pytest.main(['-q', *payload['tests']]))
"""


def main():
  fixed = Path(MODULE).read_text()
  baseline = subprocess.check_output(["git", "show", f"{sys.argv[1]}:{MODULE}"], text=True)
  multi = TESTS + "test_a_store_in_pieces_is_never_inlined_across_a_loop"
  cheap = TESTS + "test_cheap_work_is_not_recomputed_across_a_large_loop"
  decoding = TESTS + "test_decoding_gapped_store_coordinates_is_not_free"
  cases = [
    ("baseline", baseline, [multi, cheap, decoding], 1),
    ("fixed", fixed, [multi, cheap, decoding], 0),
    ("multi_piece_always", fixed.replace("len(pieces) == 1 and (body.op", "(body.op"), [multi], 1),
    ("consumer_memory_credit", fixed.replace("< _MEMORY_COST * stored", "< _MEMORY_COST * (stored + count)"), [cheap], 1),
    (
      "omit_coordinate_cost",
      fixed.replace(
        "max(_cost(_read(result, read.args[1], memo), read.args[1]) for _, read, _ in reads)",
        "sum(_cost(piece.args[2], piece.args[3]) for piece in pieces) + len(pieces) - 1",
      ),
      [multi + "[2]", decoding],
      1,
    ),
  ]
  results = []
  for name, source, tests, expected in cases:
    assert name in ("baseline", "fixed") or source != fixed
    run = subprocess.run([sys.executable, "-c", CHILD], input=json.dumps({"source": source, "tests": tests}), text=True, capture_output=True)
    results.append({"case": name, "exit": run.returncode, "expected_exit": expected, "stdout": run.stdout, "stderr": run.stderr})
    print(f"{name}: exit {run.returncode}, expected {expected}", flush=True)
  Path(sys.argv[2]).write_text(json.dumps(results, indent=2) + "\n")
  assert all(row["exit"] == row["expected_exit"] for row in results)


if __name__ == "__main__":
  main()
