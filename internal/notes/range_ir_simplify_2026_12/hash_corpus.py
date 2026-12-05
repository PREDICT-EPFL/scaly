"""Hash explicit test renders and benchmark kernels through Range IR at widths 1, 4 and 8."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess
import sys

import numpy as np
import pytest
from scaly.codegen import aot, jit
from scaly.passes.range import lower_function_range


ROOT = Path(__file__).resolve().parents[3]
NOTES = ROOT / "internal/notes"
WIDTHS = (1, 4, 8)
sys.path.insert(0, str(ROOT))


def digest(source):
  return sha256(source.encode()).hexdigest()


def lower(fun, *, lanes, **kwargs):
  return lower_function_range(fun, vector_width=lanes, **kwargs)


class TestRenders:
  def __init__(self, hashes):
    self.hashes = hashes

  @pytest.hookimpl(wrapper=True)
  def pytest_runtest_call(self, item):
    render, render_jit = aot._render_observed, jit.render_c_module
    captures = []

    def capture(fun, *, casadi, recipe, source_name=None):
      captures.append((fun, casadi, recipe, source_name))
      return render(fun, casadi=casadi, recipe=recipe, source_name=source_name)

    def jit_module(*args, **kwargs):
      with pytest.MonkeyPatch.context() as mp:
        mp.setattr(aot, "_render_observed", render)
        return render_jit(*args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
      mp.setattr(aot, "_render_observed", capture)
      mp.setattr(jit, "render_c_module", jit_module)
      result = yield

    with pytest.MonkeyPatch.context() as mp:
      mp.setattr(aot, "lower_function", lower)
      for i, (fun, casadi, recipe, source_name) in enumerate(captures):
        self.hashes[f"{item.nodeid}/{i}/{fun.name}"] = {
          str(width): digest(render(fun, casadi=casadi, recipe=replace(recipe, lanes=width), source_name=source_name)[1]) for width in WIDTHS
        }
    return result


def benchmark_renders(hashes):
  from benchmarks.harness.sweep import _descriptor_kernel
  from benchmarks.problems.unbumpercars.common import ClosedLoopConfig, FilterConfig
  from benchmarks.problems.unbumpercars.filters import build_scaly_nlp
  from tests.integration.test_piqp_multistage import _backend_inputs, chain_mass
  from piqp_multistage.backends import build_solver
  from piqp_sparse import Settings

  solver = build_scaly_nlp(ClosedLoopConfig(ncars=8), FilterConfig(model="dt"))
  hess, _, _ = _descriptor_kernel(solver, "hess")
  kernels = {"unbumpercars/8/hess": hess}
  study = NOTES / "range_ir_2026_12_02/issue71_studies"
  matvec = runpy.run_path(str(study / "issue71_mapped_matvec_2026_12/measure.py"))["kernels"]
  kernels.update(matvec(np.random.default_rng(0).normal(size=(12, 512))))
  kernels["gram"] = runpy.run_path(str(study / "issue71_transpose_schedules_2026_12/measure.py"))["gram"]
  problem = chain_mass.ChainMassScenarioProblem(M=2, Ns=1, N=15)
  for backend in ("sparse", "dense"):
    matrices = _backend_inputs(problem, backend)
    settings = Settings(eps_abs=1e-6, eps_rel=1e-6)
    _, solve, _ = build_solver(matrices["P"], matrices["A"], matrices["G"], settings, backend=backend)
    kernels[f"piqp/{backend}/2x15/solve"] = solve
  with pytest.MonkeyPatch.context() as mp:
    mp.setattr(aot, "lower_function", lower)
    for name, fun in kernels.items():
      hashes[name] = {str(width): digest(aot.render_c_module(fun, lanes=width).source) for width in WIDTHS}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("output", type=Path)
  parser.add_argument("--group", choices=("tests", "benchmarks"))
  args = parser.parse_args()
  hashes = {}
  if args.group != "benchmarks":
    if pytest.main(
      ["-q", "--range-ir", "--vector-width=4", "-m", "", "tests/passes/range", "tests/codegen/test_vmap.py"],
      plugins=[TestRenders(hashes)],
    ):
      return 1
  if args.group == "benchmarks":
    benchmark_renders(hashes)
  elif args.group is None:
    # The PIQP names depend on which solver functions this process has already built.
    hashes.update(json.loads(subprocess.check_output([sys.executable, __file__, "--group=benchmarks", "-"])))
  manifest = json.dumps(hashes, indent=2, sort_keys=True) + "\n"
  if args.output == Path("-"):
    sys.stdout.write(manifest)
  else:
    args.output.write_text(manifest)
  return 0


if __name__ == "__main__":
  sys.exit(main())
