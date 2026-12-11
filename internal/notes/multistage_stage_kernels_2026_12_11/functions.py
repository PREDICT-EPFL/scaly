"""The largest functions of the generated C of the multistage PIQP solver's ``solve`` on the oscillating masses.

    uv run internal/notes/multistage_stage_kernels_2026_12_11/functions.py N [--range] [--save FILE]
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples"))
import scaly.codegen.aot as aot  # noqa: E402
from scaly.codegen.aot import render_c_source  # noqa: E402

if "--range" in sys.argv:
  import scaly.passes.range as range_ir

  aot.lower_function = lambda fun, *, lanes=1, **kw: range_ir.lower_function_range(fun, vector_width=lanes, **kw)

from piqp_scaly import Settings, build_solver  # noqa: E402
from piqp_scaly.benchmark_problems import oscillating_masses  # noqa: E402
from piqp_scaly.multistage import SPARSE_MULTISTAGE  # noqa: E402

N = int(sys.argv[1])
q = oscillating_masses(N)
s = build_solver(q.P, q.A, q.G, q.h_l, q.h_u, settings=Settings(), backend=SPARSE_MULTISTAGE, name=f"oscmass_T{N}")
src = render_c_source(s.solve)
if "--save" in sys.argv:
  Path(sys.argv[sys.argv.index("--save") + 1]).write_text(src)
# a function starts at a line in column 0 ending with "{" and ends at the next "}" in column 0
sizes = {}
for m in re.finditer(r"^(?:static )?[\w ]+?\b(\w+)\([^;{]*\)\s*\{\n.*?^\}\n", src, re.S | re.M):
  sizes[m.group(1)] = len(m.group(0))
print(len(src), sum(sizes.values()))
for name, size in sorted(sizes.items(), key=lambda kv: -kv[1])[:40]:
  print(f"{size:>8} {name}")
