"""Compile and run a rollout from a core-only wheel installation."""

from importlib.metadata import distributions, entry_points

import numpy as np
import scaly as sc


@sc.function
def step(state: sc.Vector2d, control: sc.Scalar64) -> sc.Tup[sc.Vector2d, sc.Vector2d]:
  next_state = state + 0.5 * sc.stack([state[1], control])
  return sc.tup(next_state, next_state)


@sc.function
def rollout(initial: sc.Vector2d, controls: sc.Vector3d):
  final, (states,) = sc.scan(step, initial, (controls,), length=3)
  return sc.tup(final, states)


solvers = entry_points(group="scaly.solvers")
assert not solvers, solvers
for backend in ("piqp", "ipopt", "sqp", "fatrop"):
  distribution = f"scaly-{backend}"
  assert not list(distributions(name=distribution)), distribution

final, states = rollout(np.array([1.0, 2.0]), np.array([2.0, -4.0, 6.0]))
np.testing.assert_array_equal(final, [4.0, 4.0])
np.testing.assert_array_equal(states, [[2.0, 3.0], [3.5, 1.0], [4.0, 4.0]])
print("core rollout ok", final)
