"""Mapped stage calculations and their block-diagonal sparse Jacobian."""

from pathlib import Path
from typing import Annotated

import numpy as np
from scipy import sparse

import scaly as sc
from scaly.codegen import write_module

N = 4
type Trajectory = Annotated[sc.VectorXd, 2 * N]


@sc.function
def stage(z: sc.Vector2d) -> Annotated[sc.Vector2d, "residual"]:
  return sc.stack([z[0].sin() * z[1], z[0] + z[1] ** 2])


@sc.function
def stages(zs: Trajectory) -> Annotated[Trajectory, "residuals"]:
  return sc.vmap(stage, N)(zs.reshape((N, 2))).ravel()


jac = sc.sparse_jacobian(stages)
zs = np.arange(1.0, 2 * N + 1) / 10.0
pattern = jac.sparsity()
assert pattern is not None
matrix = sparse.csc_array(jac(zs))
print(stages(zs))
print("Jacobian shape:", pattern.shape)
print("Stored entries:", pattern.nnz)
print("Column pointers:", matrix.indptr)
print("Row indices:", matrix.indices)
print("Values in CSC order:", matrix.data)

generated = Path(__file__).parent / "generated"
write_module(stages, generated)
write_module(jac, generated)
