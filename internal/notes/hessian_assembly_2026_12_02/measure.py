"""Record each benchmark kernel's generated source, operations per stage and caller workspace.

Usage, from the repository root, once per revision:

  PYTHONPATH=SRC:. PYTHONHASHSEED=0 SCALY_VECTOR_LIBM=glibc uv run --no-sync internal/notes/hessian_assembly_2026_12_02/measure.py OUT.json

where SRC is that revision's ``src/``. Counts are exact. Generation covers building the kernel and
rendering it, and is an observation on a shared machine, not a timing."""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

from benchmarks.harness import sweep

CELLS = (
  ("chain", 5),
  ("chain", 9),
  ("chain_jac", 5),
  ("race_cars", 5),
  ("race_cars", 50),
  ("race_cars_jac", 5),
  ("unbumpercars", 8),
  ("npmpc", 12),
  ("npmpc", 100),
  ("npmpc_jac", 100),
  ("npmpc_decoder", 128),
)

cells = {}
for workload, size in CELLS:
  with tempfile.TemporaryDirectory() as folder:
    built = sweep.build_kernel(workload, size, "scaly", Path(folder))
    source = Path(folder, built["source"]).read_bytes() if Path(folder, built["source"]).exists() else Path(built["source"]).read_bytes()
  cells[f"{workload}_{size}"] = {
    "source_bytes": built["source_bytes"],
    "source_sha256": hashlib.sha256(source).hexdigest(),
    "operations_per_stage": built["dispatch_arithmetic"],
    "workspace_doubles": built["w_size"],
    "generation_ms": round(built["build_ms"] + built["render_ms"], 1),
  }
  print(workload, size, cells[f"{workload}_{size}"], flush=True)
Path(sys.argv[1]).write_text(json.dumps(cells, indent=2) + "\n")
