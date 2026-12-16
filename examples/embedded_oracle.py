"""The mapped-derivatives example in float32, exporting values and a sparse Jacobian together."""

from pathlib import Path
from typing import Annotated

import scaly as sc
from scaly.codegen import write_module

N = 4
type Trajectory = Annotated[sc.VectorXf, 2 * N]


@sc.function
def stage(z: sc.Vector2f) -> Annotated[sc.Vector2f, "residual"]:
  """The ``.block()`` hint forces a workspace for this check, and omitting it gives an object of 206 bytes with no workspace."""
  return sc.stack([z[0].sin() * z[1], z[0] + z[1] ** 2]).block()


@sc.function
def stages(zs: Trajectory) -> Annotated[Trajectory, "residuals"]:
  return sc.vmap(stage, N)(zs.reshape((N, 2))).ravel()


oracle = stages.factory("embedded_oracle", ["zs"], ["residuals", sc.factory.SpJac("residuals", "zs")])


if __name__ == "__main__":
  module = write_module(oracle, Path(__file__).parent / "generated" / "embedded", dialect="c", vector_width=1, frame_budget=0)
  print(f"Caller workspace: {module.workspace_size} bytes")
