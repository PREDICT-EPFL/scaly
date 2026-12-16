"""Run with `uv run examples/grouped_c.py` to export a planar motion model and a grouped C interface."""

from pathlib import Path
from typing import Annotated

import numpy as np

import scaly as sc
from scaly.codegen import write_module

type Position = sc.Vector2d
type Velocity = sc.Vector2d
type Acceleration = sc.Vector2d
type Duration = sc.Scalar64

type State = Annotated[sc.Tup[Position, Velocity], sc.CStruct]
type Control = Annotated[sc.Tup[Acceleration, Duration], sc.CStruct]


@sc.function
def advance(state: State, control: Control) -> State:
  position, velocity = state
  acceleration, dt = control
  next_velocity = velocity + dt * acceleration
  next_position = position + 0.5 * dt * (velocity + next_velocity)
  return sc.tup(next_position, next_velocity)


if __name__ == "__main__":
  state = np.array([1.0, 2.0]), np.array([2.0, -1.0])
  control = np.array([0.0, 4.0]), np.array(0.5)
  position, velocity = advance(state, control)
  np.testing.assert_allclose(position, [2.0, 2.0])
  np.testing.assert_allclose(velocity, [2.0, 1.0])
  print("Next position", position, "and velocity", velocity)
  module = write_module(advance, Path(__file__).parent / "generated")
  print(module.header)
