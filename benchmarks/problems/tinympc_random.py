"""A random linear model predictive control problem solved by generated TinyMPC."""

from __future__ import annotations

from functools import cache

import numpy as np

from benchmarks.harness.case import Case, Sample
from examples.tinympc import STATE_FIELDS, Settings, build_solver, reference_solve
from examples.tinympc.random_mpc import make_random_mpc

DIMENSIONS = {6: (3, 2), 10: (5, 2), 15: (8, 3)}
SETTINGS = Settings(rho=1.0, max_iter=300)


@cache
def _problem(n: int):
  A, B, Q, R, xref, uref, xmin, xmax, umin, umax = make_random_mpc(*DIMENSIONS[n], n)
  bounds = dict(xmin=xmin, xmax=xmax, umin=umin, umax=umax)
  solver = build_solver(A, B, Q, R, n, settings=SETTINGS, name=f"benchmark_random_mpc_{n}")
  return solver, (A, B, Q, R, n), xref, uref, bounds


def build(n: int):
  return _problem(n)[0].solve


def sample(n: int, function) -> Sample:
  solver, model, xref, uref, bounds = _problem(n)
  state = solver.zero_state()
  inputs, expected = [], []
  # Zero tracking terminates immediately. Full tracking takes many iterations.
  # The last sample asks for less motion but still reaches the input bound.
  for scale in (0.0, 1.0, 0.3):
    x0 = np.full(xref.shape[1], 0.25 * scale)
    target = scale * xref
    problem = dict(x0=x0, xref=target, uref=uref, **bounds)
    inputs.append(function.input_spec.flatten_numerical((state, solver.values(**problem)), function.name))
    expected.append(reference_solve(*model, state, **problem, settings=SETTINGS))
  assert all(status == 0 and iters < SETTINGS.max_iter for status, _, _, iters in expected)
  assert expected[0][-1] == 1 and expected[1][-1] > expected[2][-1] > 1
  slacks = dict(zip(STATE_FIELDS, expected[2][1], strict=True))
  assert np.any(slacks["znew"] == bounds["umax"]) or np.any(slacks["znew"] == bounds["umin"])

  def check(index: int, outputs: tuple[np.ndarray, ...]) -> None:
    status, state_end, (x, u), iters = expected[index]
    assert outputs[0].item() == status
    assert outputs[-1].item() == iters
    for got, want in zip(outputs[1:-1], (*state_end, x, u), strict=True):
      np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)

  return Sample(tuple(inputs), check, state_bytes=sum(part.nbytes for part in state))


CASES = (Case("tinympc_random/solve/scaly", tuple(DIMENSIONS), build, sample),)
