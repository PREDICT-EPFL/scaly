"""The C that padding ``B`` saves: the multistage PIQP solver on the chain mass (M = 2, N = 15), built with the stage kernels of ``StageKernels.of`` or with a variant that never pads.

    uv run internal/notes/multistage_stage_kernels_2026_12_11/padding_c.py pad|nopad

Without padding, stages share a kernel only when their ``(d, o, E)`` agree. One build per process.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/case_studies/chain_mass_scenario"))
from problem import ChainMassScenarioProblem  # noqa: E402

from scaly.codegen.aot import render_c_source  # noqa: E402

from piqp_scaly import Settings, build_solver  # noqa: E402
from piqp_scaly.multistage import MULTISTAGE_DENSE_BLOCKS  # noqa: E402
from piqp_scaly.multistage import stage_kernels as sk  # noqa: E402

mode = sys.argv[1]
if mode == "nopad":

  def unpadded(cls, block_info, kkt_fac):
    stages = block_info[:-1]
    a = block_info[-1].diag_size
    keys = [
      (b.diag_size, bool(kkt_fac.E[i]) and a > 0, b.off_diag_size if i < len(kkt_fac.B) and kkt_fac.B[i] else 0)
      for i, b in enumerate(stages)
    ]
    loops = sk._merged([(range(i, i + 1), key) for i, key in enumerate(keys)])
    distinct = list(dict.fromkeys(key for _, key in loops))
    kernels = tuple(sk.StageKernel(n, k[0], k[2], a, k[1], tuple(g for g, kk in loops if kk == k)) for n, k in enumerate(distinct))
    by_key = dict(zip(distinct, kernels, strict=True))
    return cls(block_info, kernels, tuple((g, by_key[k]) for g, k in loops))

  sk.StageKernels.of = classmethod(unpadded)

m = ChainMassScenarioProblem(M=2, Ns=1, N=15).matrices
t = time.perf_counter()
s = build_solver(m["P"], m["A"], m["G"], m["h_l"], m["h_u"], m["x_l"], m["x_u"], settings=Settings(), backend=MULTISTAGE_DENSE_BLOCKS, name=f"chain_{mode}")
record = {"mode": mode}
for part in ("setup", "solve", "update"):
  record[f"{part}_bytes"] = len(render_c_source(getattr(s, part)))
record["total_bytes"] = sum(record[f"{p}_bytes"] for p in ("setup", "solve", "update"))
record["seconds"] = round(time.perf_counter() - t, 1)
print(json.dumps(record))
