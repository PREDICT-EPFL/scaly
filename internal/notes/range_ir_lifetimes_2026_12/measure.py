"""Count caller workspace and root arrays for the neural MPC Jacobian."""

import json

import scaly.codegen.aot as aot
from benchmarks.harness import sweep
from internal.notes.lowering_fusion_layer4_2026_11_19.measure import storage
from scaly.codegen import render_c_module
from scaly.passes.range import lower_function_range


def _lower(fun, *, lanes=1, **kwargs):
  return lower_function_range(fun, vector_width=lanes, **kwargs)


def main() -> None:
  aot.lower_function = _lower
  results = []
  for horizon in (6, 100):
    # The same descriptor builder as the original npmpc_jac measurements.
    decoder = sweep.npmpc.Decoder()
    fun, _, _ = sweep._descriptor_kernel(sweep.npmpc.npmpc_nlp(horizon, decoder), "jac")
    for lanes in ("auto", 2, 4):
      module = render_c_module(fun, lanes=lanes, vector_libm="glibc")
      counts = storage(module)
      assert counts["workspace_bytes"] == 0, (horizon, lanes, counts["workspace_elements"])
      results.append(
        {
          "horizon": horizon,
          "lanes": lanes,
          "caller_workspace_doubles": counts["workspace_bytes"] // 8,
          "root_local_doubles": counts["declared_local_double_slots"],
          "root_double_arrays": sorted(size for _, dtype, size in counts["root_declarations"] if dtype == "double"),
        }
      )
  print(json.dumps(results, indent=2))


if __name__ == "__main__":
  main()
