"""A predictive safety filter: TinyMPC keeps a double integrator in its box while following a nominal controller.

A proportional-derivative (PD) controller chases ``2 sin(t)``, with ``t`` in seconds, in both
positions, although the box ``|x| <= 1.5`` forbids it. At each step the controller's inputs over
the horizon, rolled out on the nominal model, are the input reference of an MPC problem with
``Q = 0`` and ``R = 100``. The first filtered input is applied, the plant advances and the solver's
warm-start state carries into the next solve.

The solver keeps TinyMPC's conventions. It weights the references by ``R + rho`` rather than ``R``,
and its terminal cost is the Riccati solution for ``Q + rho I``, which pulls the last state towards
zero. The filtered inputs therefore differ from the nominal ones even where the nominal plan is
safe. In this episode the input bound and the terminal cost hold the plant near the box. The
solution reaches the state bound at a few steps, but that bound moves the trajectory by less than
1e-5. The applied input is the solver's ``u[0]``, not its projection on the box, so the input and
the next state meet their bounds to within the primal tolerance of 1e-2.

The scenario is the safety-filter benchmark of the TinyMPC paper at the 2024 IEEE Conference on
Decision and Control (CDC), from https://github.com/RoboticExplorationLab/mcu-solver-benchmarks
(MIT), ``safety_filter/``, with PD gains of 2.5 instead of 7 and 3. With the benchmark's gains the
nominal inputs reach 5, and the ADMM stops at its 500-iteration limit on 142 of the 180 steps, as
the original code does, so the plant leaves the box by up to 0.036. With gains of 2.5 every solve
converges.

    PYTHONPATH=examples uv run python -m tinympc.safety_filter
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from .solver import STATE_FIELDS, Settings, Solver, build_solver

DT = 0.05
X_BOUND = 1.5
U_BOUND = 2.0
KP = KD = 2.5
STEPS = 180
SETTINGS = Settings(rho=100.0, abs_pri_tol=1e-2, abs_dua_tol=1e-2, max_iter=500)

Array = NDArray[np.float64]
State = tuple[Array, ...]
Solve = Callable[[State, Array, Array], tuple[int, State, tuple[Array, Array], int]]
"""``(state, x0, uref) -> (status, state_next, (x, u), iterations)``."""


class Scenario(NamedTuple):
  """The double integrator, the filter's weights and box, and the initial state."""

  A: Array
  B: Array
  Q: Array
  R: Array
  N: int
  bounds: dict[str, Array]
  x_init: Array


class Episode(NamedTuple):
  """The plant states, the applied inputs, whether the solution lies on the input and state bounds, and the status and iterations at each step."""

  x: Array
  u: Array
  input_active: NDArray[np.bool_]
  state_active: NDArray[np.bool_]
  status: NDArray[np.int32]
  iterations: NDArray[np.int32]


def scenario(N: int = 20) -> Scenario:
  """A double integrator in two axes sampled at 50 ms, with ``|x| <= 1.5`` and ``|u| <= 2`` over horizon ``N``."""
  m, nx = 2, 4
  A = np.block([[np.eye(m), DT * np.eye(m)], [np.zeros((m, m)), np.eye(m)]])
  B = np.vstack([0.5 * DT * DT * np.eye(m), DT * np.eye(m)])
  bounds = {
    "xmin": np.full((N, nx), -X_BOUND),
    "xmax": np.full((N, nx), X_BOUND),
    "umin": np.full((N - 1, m), -U_BOUND),
    "umax": np.full((N - 1, m), U_BOUND),
  }
  x_init = 0.1 * np.random.default_rng(1).uniform(-1.0, 1.0, nx)
  return Scenario(A, B, np.zeros(nx), np.full(m, 100.0), N, bounds, x_init)


def build(s: Scenario) -> Solver:
  """The generated filter, with the box baked into the C."""
  return build_solver(s.A, s.B, s.Q, s.R, s.N, settings=SETTINGS, fixed_bounds=s.bounds, name=f"safety_filter_nx{s.A.shape[0]}_N{s.N}")


def nominal_inputs(s: Scenario, step: int, x: Array) -> Array:
  """The PD controller's inputs over the horizon, rolled out on the nominal model from ``x``."""
  m = s.B.shape[1]
  uref = np.empty((s.N - 1, m))
  for k in range(s.N - 1):
    target = 2.0 * np.sin(DT * (step + k))
    uref[k] = KP * (target - x[:m]) - KD * x[m:]
    x = s.A @ x + s.B @ uref[k]
  return uref


def episode(s: Scenario, solver: Solver, solve: Solve, steps: int = STEPS) -> Episode:
  """Run the closed loop for ``steps`` steps from a zero warm-start state."""
  nx, nu = s.B.shape
  xs, us = np.empty((steps + 1, nx)), np.empty((steps, nu))
  input_active, state_active = np.empty(steps, np.bool_), np.empty(steps, np.bool_)
  status, iterations = np.empty(steps, np.int32), np.empty(steps, np.int32)
  xs[0] = s.x_init
  state = solver.zero_state()
  for k in range(steps):
    status[k], state, (_, u), iterations[k] = solve(state, xs[k], nominal_inputs(s, k, xs[k]))
    slacks = dict(zip(STATE_FIELDS, state, strict=True))
    input_active[k] = np.abs(slacks["znew"]).max() >= U_BOUND
    state_active[k] = np.abs(slacks["vnew"]).max() >= X_BOUND
    us[k] = u[0]
    xs[k + 1] = s.A @ xs[k] + s.B @ us[k]
  return Episode(xs, us, input_active, state_active, status, iterations)


def generated(s: Scenario, solver: Solver) -> Solve:
  """Call the generated ``solve`` with zero state references."""
  xref = np.zeros((s.N, s.A.shape[0]))

  def solve(state: State, x0: Array, uref: Array) -> tuple[int, State, tuple[Array, Array], int]:
    status, state_next, (x, u), (iters,) = solver.solve(state, solver.values(x0=x0, xref=xref, uref=uref))
    return int(status), state_next, (x, u), int(iters)

  return solve


def main() -> None:
  s = scenario()
  solver = build(s)
  ep = episode(s, solver, generated(s, solver))
  print(f"{STEPS} steps, {ep.iterations.mean():.1f} ADMM iterations per step (max {ep.iterations.max()}), {int((ep.status != 0).sum())} unconverged")
  print(f"the solution lies on the input bound at {ep.input_active.sum()} steps and on the state bound at {ep.state_active.sum()}")
  print(f"largest |x| {np.abs(ep.x).max():.3f} (box {X_BOUND}), largest |u| {np.abs(ep.u).max():.3f} (bound {U_BOUND})")


if __name__ == "__main__":
  main()
