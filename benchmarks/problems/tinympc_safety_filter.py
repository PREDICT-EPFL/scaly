"""The TinyMPC safety filter of ``examples/tinympc``: one generated ``solve`` at three points of its closed loop.

The samples are the first solve from a zero warm start, a warm solve whose slacks stay off the box
and a warm solve whose state slack lies on it. Each one's incoming state comes from the closed loop
run with the NumPy reference, which also checks its outputs. ``solve`` does not write its inputs,
so every timed call starts from the same incoming state.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from benchmarks.harness.case import Case, Sample

SIZES = (20,)
STEPS = (0, 5, 52)


@cache
def _filter(n: int):
  from examples.tinympc import safety_filter

  s = safety_filter.scenario(N=n)
  return s, safety_filter.build(s)


def build(n: int):
  return _filter(n)[1].solve


def sample(n: int, function) -> Sample:
  from examples.tinympc import STATE_FIELDS, reference_solve, safety_filter

  s, solver = _filter(n)
  xref = np.zeros((n, s.A.shape[0]))
  calls = []

  def reference(state, x0, uref):
    result = reference_solve(s.A, s.B, s.Q, s.R, n, state, x0, xref, uref, **s.bounds, settings=safety_filter.SETTINGS)
    calls.append(((state, solver.values(x0=x0, xref=xref, uref=uref)), result))
    return result

  safety_filter.episode(s, solver, reference, steps=STEPS[-1] + 1)
  samples = [calls[k] for k in STEPS]
  off, on = (dict(zip(STATE_FIELDS, result[1], strict=True)) for _, result in samples[1:])
  assert np.abs(off["vnew"]).max() < safety_filter.X_BOUND and np.abs(off["znew"]).max() < safety_filter.U_BOUND, (
    f"step {STEPS[1]} lies on the box at N = {n}"
  )
  assert np.abs(on["vnew"]).max() == safety_filter.X_BOUND, f"step {STEPS[2]} is off the state bound at N = {n}"
  inputs = tuple(function.input_spec.flatten_numerical(args, function.name) for args, _ in samples)

  def check(index: int, outputs: tuple[np.ndarray, ...]) -> None:
    status, state, (x, u), iters = samples[index][1]
    assert int(outputs[0]) == status, f"status {int(outputs[0])}, expected {status}"
    assert int(outputs[-1]) == iters, f"iterations {int(outputs[-1])}, expected {iters}"
    for got, want in zip(outputs[1:-1], (*state, x, u), strict=True):
      np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)

  return Sample(inputs, check, state_bytes=sum(part.nbytes for part in samples[0][0][0]))


CASES = (Case("tinympc_safety_filter/solve/scaly", SIZES, build, sample),)
