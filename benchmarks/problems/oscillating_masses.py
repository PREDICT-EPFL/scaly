"""PIQP's oscillating-masses QP solved by the PIQP solver generated with Scaly, with its sparse, dense and multistage backends.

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
  from examples.piqp_scaly import DENSE, SPARSE, Settings, build_solver
  from examples.piqp_scaly.benchmark_problems import oscillating_masses
  from examples.piqp_scaly.multistage import SPARSE_MULTISTAGE

  qp = oscillating_masses(n)._asdict()
  settings = Settings()
  structure = {name: value for name, value in qp.items() if name not in ("c", "b")}
  selected = {"dense": DENSE, "sparse": SPARSE, "multistage": SPARSE_MULTISTAGE}[backend]
  return build_solver(**structure, settings=settings, backend=selected), qp, settings


def build(backend: str, n: int):
  solver, _, _ = _solver(backend, n)
  return solver.solve.instantiate()


def sample(backend: str, n: int, function) -> Sample:
  from examples.piqp_scaly import reference

  solver, qp, settings = _solver(backend, n)
  solve_reference = {
    "dense": reference.solve_dense,
    "sparse": reference.solve,
    "multistage": partial(reference.solve, kkt_solver=reference.SPARSE_MULTISTAGE),
  }[backend]
  c = qp["c"].copy()
  c[4] = -100.0
  return sample_piqp(solver, function, solve_reference, settings, (qp, qp | {"c": c}), active=1)


def sample_piqp(solver, function, solve_reference, settings, problems, *, active: int) -> Sample:
  """Freeze PIQP inputs with a near-active, fast and slow solve after any original samples."""
  from examples.piqp_scaly import Status
  from examples.piqp_scaly.build import FROM_SCALY_STATUS, INFO_FIELDS, SOLUTION_FIELDS

  qp = problems[0]
  centered = qp | {"c": np.zeros_like(qp["c"]), "b": np.zeros_like(qp["b"])}
  early, late = (centered | {"h_l": qp["h_l"] * scale, "h_u": qp["h_u"] * scale} for scale in (1e-8, 1e3))
  problems = (*problems, early, late)
  inputs = tuple(function.input_spec.flatten_numerical((solver.setup(solver.values(**p)),), function.name) for p in problems)
  expected = tuple(solve_reference(**p, settings=settings) for p in problems)
  assert all(result.status == Status.SOLVED and result.info["iter"] < settings.max_iter for result in expected)
  assert expected[-2].info["iter"] <= 2 and expected[-1].info["iter"] >= 8
  bounded = problems[active]
  gx = bounded["G"] @ expected[active].variables["x"]
  assert min(np.abs(gx - bounded["h_l"]).min(), np.abs(gx - bounded["h_u"]).min()) < 1e-6
  num_vars = len(SOLUTION_FIELDS)
  iteration = 1 + num_vars + INFO_FIELDS.index("iter")

  def check(index: int, outputs: tuple[np.ndarray, ...]) -> None:
    want_result = expected[index]
    status = FROM_SCALY_STATUS.get(int(outputs[0].item()))
    assert status == want_result.status, f"status {status}, expected {want_result.status}"
    assert outputs[iteration].item() == want_result.info["iter"], f"iterations {outputs[iteration]}, expected {want_result.info['iter']}"
    result = dict(zip(SOLUTION_FIELDS, outputs[1 : 1 + num_vars], strict=True))
    for name, want in want_result.variables.items():
      got = result[name]
      finite = np.isfinite(want)
      scale = max(1.0, np.abs(want[finite]).max(initial=0.0))
      np.testing.assert_array_equal(got[~finite], want[~finite], err_msg=name)
      np.testing.assert_allclose(got[finite], want[finite], rtol=0.0, atol=1e-6 * scale, err_msg=name)

  return Sample(inputs, check, state_bytes=sum(value.nbytes for value in inputs[0]))


CASES = tuple(
  Case(f"oscillating_masses/solve/scaly_{backend}", SIZES, partial(build, backend), partial(sample, backend), solvers=("piqp",))
  for backend in ("sparse", "dense", "multistage")
)
