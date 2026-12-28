"""PIQP's oscillating-masses QP solved by ``qp_ipm`` (PIQP 0.7.0 in Scaly) with its sparse, dense and multistage backends.

The timed call is ``solve`` on the state ``setup`` prepared, checked against PIQP itself through the
``scaly-piqp`` plugin's library.
"""

from __future__ import annotations

from functools import cache, partial

import numpy as np

from benchmarks.harness.case import Case, Sample

SIZES = (3, 10, 20)


@cache
def _solver(backend: str, n: int):
  from examples.piqp_scaly.benchmark_problems import oscillating_masses
  from scaly.solvers.generated.qp_ipm import DENSE, MULTISTAGE_DENSE_BLOCKS, QPSettings, SPARSE, build_qp_solver

  qp = oscillating_masses(n)._asdict()
  settings = QPSettings()
  structure = {name: value for name, value in qp.items() if name not in ("c", "b")}
  selected = {"dense": DENSE, "sparse": SPARSE, "multistage": MULTISTAGE_DENSE_BLOCKS}[backend]
  return build_qp_solver(**structure, settings=settings, backend=selected), qp, settings


def build(backend: str, n: int):
  solver, _, _ = _solver(backend, n)
  return solver.solve.instantiate()


def sample(backend: str, n: int, function) -> Sample:
  from examples.piqp_scaly import reference
  from scaly.solvers.generated.qp_ipm import FROM_SCALY_STATUS, INFO_FIELDS, SOLUTION_FIELDS, Status
  from scaly.solvers.stats import ScalySolveStatus

  solver, qp, settings = _solver(backend, n)
  state = solver.setup(solver.values(**qp))
  inputs = function.input_spec.flatten_numerical((state,), function.name)
  solve_reference = {
    "dense": reference.solve_dense,
    "sparse": reference.solve,
    "multistage": partial(reference.solve, kkt_solver=reference.SPARSE_MULTISTAGE),
  }[backend]
  expected = solve_reference(**qp, settings=settings)
  num_vars = len(SOLUTION_FIELDS)
  iteration = 1 + num_vars + INFO_FIELDS.index("iter")

  def check(index: int, outputs: tuple[np.ndarray, ...]) -> None:
    status = FROM_SCALY_STATUS.get(ScalySolveStatus(int(outputs[0].item())))
    assert status == Status.SOLVED, f"status {status}, expected SOLVED"
    assert status == expected.status, f"status {status}, expected {expected.status}"
    assert outputs[iteration] == expected.info["iter"], f"iterations {outputs[iteration]}, expected {expected.info['iter']}"
    result = dict(zip(SOLUTION_FIELDS, outputs[1 : 1 + num_vars], strict=True))
    for name, want in expected.variables.items():
      got = result[name]
      finite = np.isfinite(want)
      scale = max(1.0, np.abs(want[finite]).max(initial=0.0))
      np.testing.assert_array_equal(got[~finite], want[~finite], err_msg=name)
      np.testing.assert_allclose(got[finite], want[finite], rtol=0.0, atol=1e-6 * scale, err_msg=name)

  return Sample((inputs,), check, state_bytes=sum(value.nbytes for value in inputs))


CASES = tuple(
  Case(f"oscillating_masses/solve/scaly_{backend}", SIZES, partial(build, backend), partial(sample, backend), solvers=("piqp",))
  for backend in ("sparse", "dense", "multistage")
)
