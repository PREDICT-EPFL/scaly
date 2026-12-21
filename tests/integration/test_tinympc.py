"""Integration checks for ``examples/tinympc``: NumPy oracle parity, warm starts, fixed bounds, and rolled horizon loops."""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

import scaly as sc
from scaly.codegen import render_c_source

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def _load_tinympc():
  spec = importlib.util.spec_from_file_location(
    "tinympc", EXAMPLES / "tinympc" / "__init__.py", submodule_search_locations=[str(EXAMPLES / "tinympc")]
  )
  assert spec is not None and spec.loader is not None
  module = sys.modules.setdefault("tinympc", importlib.util.module_from_spec(spec))
  if not hasattr(module, "build_solver"):
    spec.loader.exec_module(module)
  return module


tinympc = _load_tinympc()
random_mpc = importlib.import_module("tinympc.random_mpc")
safety_filter = importlib.import_module("tinympc.safety_filter")
Settings = tinympc.Settings
build_solver = tinympc.build_solver
reference_solve = tinympc.reference_solve


def _assert_matches_reference(actual, expected, *, rtol: float = 1e-9, atol: float = 1e-9) -> None:
  status, state_next, (x, u), (iters,) = actual
  exp_status, exp_state, (exp_x, exp_u), exp_iters = expected
  assert np.asarray(status).dtype == np.int32
  assert np.asarray(iters).dtype == np.int32
  assert int(status) == exp_status
  assert int(iters) == exp_iters
  np.testing.assert_allclose(np.asarray(x), exp_x, rtol=rtol, atol=atol)
  np.testing.assert_allclose(np.asarray(u), exp_u, rtol=rtol, atol=atol)
  for got, want in zip(state_next, exp_state, strict=True):
    np.testing.assert_allclose(np.asarray(got), want, rtol=rtol, atol=atol)


def test_box_constrained_solve_matches_reference_and_warm_starts() -> None:
  """Converged solve matches the NumPy oracle in status, iterations, trajectory, and warm-started next step."""
  nx, nu, N = 6, 3, 10
  A, B, Q, R, xref, uref, xmin, xmax, umin, umax = random_mpc.make_random_mpc(nx, nu, N, seed=7, u_bound=0.5)
  settings = Settings(rho=2.0, abs_pri_tol=1e-3, abs_dua_tol=1e-3, max_iter=300)
  solver = build_solver(A, B, Q, R, N, settings=settings, name="tinympc_conv")
  assert solver.solve.name == "tinympc_conv_solve"

  state0 = solver.zero_state()
  x0 = np.full(nx, 0.2)
  actual = solver.solve(state0, solver.values(x0=x0, xref=xref, uref=uref, xmin=xmin, xmax=xmax, umin=umin, umax=umax))
  expected = reference_solve(A, B, Q, R, N, state0, x0, xref, uref, xmin=xmin, xmax=xmax, umin=umin, umax=umax, settings=settings)
  assert expected[0] == int(sc.ScalySolveStatus.OK)
  _assert_matches_reference(actual, expected)

  # Warm-start a second closed-loop step using state_next from the first solve.
  state1 = tuple(np.asarray(arr) for arr in actual[1])
  x1 = A @ x0 + B @ np.asarray(actual[2][1])[0]
  actual2 = solver.solve(state1, solver.values(x0=x1, xref=xref, uref=uref, xmin=xmin, xmax=xmax, umin=umin, umax=umax))
  expected2 = reference_solve(A, B, Q, R, N, state1, x1, xref, uref, xmin=xmin, xmax=xmax, umin=umin, umax=umax, settings=settings)
  assert expected2[0] == int(sc.ScalySolveStatus.OK)
  _assert_matches_reference(actual2, expected2)


def test_iteration_limit_returns_max_iter_and_last_iterate() -> None:
  """Hitting ``max_iter`` returns ``ScalySolveStatus.MAX_ITER`` and matches the reference's final iterate."""
  nx, nu, N = 6, 3, 8
  A, B, Q, R, xref, uref, xmin, xmax, umin, umax = random_mpc.make_random_mpc(nx, nu, N, seed=11, u_bound=0.2)
  settings = Settings(rho=0.1, abs_pri_tol=1e-13, abs_dua_tol=1e-13, max_iter=15)
  solver = build_solver(A, B, Q, R, N, settings=settings, name="tinympc_max_iter")

  state0 = solver.zero_state()
  x0 = np.full(nx, 0.5)
  actual = solver.solve(state0, solver.values(x0=x0, xref=xref, uref=uref, xmin=xmin, xmax=xmax, umin=umin, umax=umax))
  expected = reference_solve(A, B, Q, R, N, state0, x0, xref, uref, xmin=xmin, xmax=xmax, umin=umin, umax=umax, settings=settings)
  assert expected[0] == int(sc.ScalySolveStatus.MAX_ITER)
  assert expected[3] == 15
  _assert_matches_reference(actual, expected)


def test_fixed_bounds_omit_runtime_inputs_and_match_reference() -> None:
  """Bounds passed via ``fixed_bounds`` are baked as constants and omitted from ``solver.inputs``."""
  nx, nu, N = 4, 2, 8
  A, B, Q, R, xref, uref, xmin, xmax, umin, umax = random_mpc.make_random_mpc(nx, nu, N, seed=19, u_bound=0.4, x_bound=0.2)
  settings = Settings(rho=0.2, abs_pri_tol=1e-4, abs_dua_tol=1e-4, max_iter=200)
  solver = build_solver(
    A,
    B,
    Q,
    R,
    N,
    settings=settings,
    fixed_bounds={"xmin": xmin, "xmax": xmax, "umin": umin, "umax": umax},
    name="tinympc_fixed",
  )
  assert solver.inputs == ("x0", "xref", "uref")

  state0 = solver.zero_state()
  x0 = np.full(nx, 0.3)
  actual = solver.solve(state0, solver.values(x0=x0, xref=xref, uref=uref))
  expected = reference_solve(A, B, Q, R, N, state0, x0, xref, uref, xmin=xmin, xmax=xmax, umin=umin, umax=umax, settings=settings)
  unbounded = reference_solve(
    A,
    B,
    Q,
    R,
    N,
    state0,
    x0,
    xref,
    uref,
    umin=umin,
    umax=umax,
    settings=Settings(rho=0.2, abs_pri_tol=1e-4, abs_dua_tol=1e-4, max_iter=200, en_state_bound=False),
  )
  assert float(np.max(np.abs(expected[2][0] - unbounded[2][0]))) > 1e-2
  _assert_matches_reference(actual, expected)


@pytest.mark.parametrize(("en_state", "en_input"), [(False, True), (True, False)])
def test_disabled_bounds_and_affine_dynamics_match_reference(en_state: bool, en_input: bool) -> None:
  """Disabled bounds are omitted from inputs and nonzero affine dynamics ``f`` match the reference."""
  nx, nu, N = 4, 2, 8
  A, B, Q, R, xref, uref, xmin, xmax, umin, umax = random_mpc.make_random_mpc(nx, nu, N, seed=23, u_bound=0.35)
  f = np.linspace(-0.05, 0.05, nx)
  settings = Settings(rho=0.1, abs_pri_tol=1e-4, abs_dua_tol=1e-4, max_iter=150, en_state_bound=en_state, en_input_bound=en_input)
  solver = build_solver(A, B, Q, R, N, f=f, settings=settings, name=f"tinympc_bounds_{int(en_state)}_{int(en_input)}")

  parts: dict[str, np.ndarray] = {"x0": np.full(nx, 0.15), "xref": xref, "uref": uref}
  if en_state:
    parts["xmin"], parts["xmax"] = xmin, xmax
  if en_input:
    parts["umin"], parts["umax"] = umin, umax
  assert set(solver.inputs) == set(parts)

  state0 = solver.zero_state()
  actual = solver.solve(state0, solver.values(**parts))
  expected = reference_solve(A, B, Q, R, N, state0, parts["x0"], xref, uref, xmin=xmin, xmax=xmax, umin=umin, umax=umax, f=f, settings=settings)
  _assert_matches_reference(actual, expected)


def test_safety_filter_episode_matches_reference_and_keeps_the_box() -> None:
  """Every solve of the safety-filter episode matches the NumPy oracle, and the filter keeps the plant in the box the nominal plan leaves."""
  sf = safety_filter
  s = sf.scenario()
  solver = sf.build(s)
  generated = sf.generated(s, solver)
  xref = np.zeros((s.N, 4))
  incoming = [solver.zero_state()]

  def checked(state, x0, uref):
    for got, want in zip(state, incoming[-1], strict=True):
      np.testing.assert_array_equal(got, want)
    result = generated(state, x0, uref)
    incoming.append(result[1])
    status, state_next, (x, u), iters = result
    want_status, want_state, (want_x, want_u), want_iters = reference_solve(
      s.A, s.B, s.Q, s.R, s.N, state, x0, xref, uref, **s.bounds, settings=sf.SETTINGS
    )
    assert (status, iters) == (want_status, want_iters)
    for got, want in zip((x, u, *state_next), (want_x, want_u, *want_state), strict=True):
      np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)
    return result

  ep = sf.episode(s, solver, checked)
  assert np.all(ep.status == int(sc.ScalySolveStatus.OK))
  assert ep.unsafe.any()
  assert sf.SETTINGS.abs_pri_tol == 1e-2
  assert 1.5 - 1e-2 < np.abs(ep.x).max() <= 1.5 + 1e-2
  assert np.abs(ep.u).max() <= 2.0 + 1e-2


def test_horizon_loops_stay_rolled_in_generated_c() -> None:
  """The backward pass and rollout stay rolled loops whose code size is independent of the horizon."""
  sources: list[str] = []
  for N in (10, 50):
    A, B, Q, R, *_ = random_mpc.make_random_mpc(6, 3, N, seed=5)
    solver = build_solver(A, B, Q, R, N, settings=Settings(rho=0.1, max_iter=50), name=f"tinympc_h{N}")
    source = render_c_source(solver.solve)
    assert len(re.findall(rf"for \((?:long long|int64_t) \w+ = 0; \w+ < {N - 1};", source)) >= 2
    sources.append(source)
  # Horizon 50 must not unroll 5x the generated C of horizon 10.
  assert len(sources[1]) < 1.25 * len(sources[0])


def test_random_mpc_script_runs() -> None:
  """``python -m tinympc.random_mpc`` runs end to end and prints each closed-loop step."""
  env = {**os.environ, "PYTHONPATH": str(EXAMPLES)}
  result = subprocess.run([sys.executable, "-m", "tinympc.random_mpc"], env=env, capture_output=True, text=True, check=True, timeout=120)
  lines = result.stdout.strip().splitlines()
  assert len(lines) == 5
  assert all(line.startswith("step=") for line in lines)
