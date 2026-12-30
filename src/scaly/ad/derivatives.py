"""Whole-derivative constructions assembled from the two modes.

``jacobian`` batches forward mode over the identity or takes one reverse sweep per row, ``gradient``
is one reverse sweep, and ``hessian`` composes the two.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..ir.expr import Expr, pack, _scatter_zero, to_dense, values
from ..ir.types import stored_indices
from ..passes.expr import simplify_cse_fixpoint
from .calls import sweeps
from .forward import jvp_many
from .reverse import _ones_like, reverse_agrees, vjp
from .sparsity import _wrt_input


# A forward direction is cheaper than a reverse sweep: a batch shares the primal work and its loops vectorize, while
# sweeps run one after another. Four to one is an estimate that holds for every target, because differentiation may not
# read the target. It equals the vector width that lowering assumes when the C compiler chooses the lanes.
_DIRECTIONS_PER_SWEEP = 4


def passes(nsweeps: Any, directions: Any) -> Any:
  """The estimated number of passes over the graph that reverse sweeps and forward directions take together, for counts or arrays of them."""
  return nsweeps - (-directions // _DIRECTIONS_PER_SWEEP)


def jacobian(expr: Expr, wrt: Expr) -> Expr:
  """Dense Jacobian ``d expr / d wrt``, shape ``(expr.size, wrt.size)``.

  ``wrt`` must be an independent input from ``sc.sym`` or a Function declaration.
  Column ``j`` is the derivative with respect to ``wrt[j]``. Forward mode computes the columns in one batched pass.
  With few outputs and many inputs, reverse mode computes the rows instead, one sweep each, when that takes fewer
  passes over the graph and gives the same derivative. Like ``gradient``, it can then overflow on very large
  intermediate factors.
  """
  wrt = _wrt_input(wrt)
  rows, columns = expr.type.storage_size, wrt.type.storage_size
  if not rows or not wrt.type.dtype.is_floating or rows >= passes(0, columns) or not reverse_agrees((expr,)):
    return forward_jacobian(expr, wrt)
  (adjoints,) = sweeps(expr, (wrt,), np.eye(rows, dtype=np.bool_), vjp)
  return _dense_jacobian(adjoints.reshape((rows, columns)), expr, wrt)


def forward_jacobian(expr: Expr, wrt: Expr) -> Expr:
  """``jacobian`` in forward mode whatever its shape."""
  wrt = _wrt_input(wrt)
  rows, columns = expr.type.storage_size, wrt.type.storage_size
  if columns == 0:
    return Expr.const(np.zeros((expr.size, wrt.size), dtype=expr.type.dtype.numpy()), dtype=expr.type.dtype)
  seeds = Expr.const(np.eye(columns, dtype=wrt.type.dtype.numpy()).reshape((columns, *wrt.type.storage_shape)), dtype=wrt.type.dtype)
  if wrt.type.pattern is not None:
    seeds = pack(seeds, wrt.type.pattern, shape=(columns, *wrt.shape))
  return _dense_jacobian(values(jvp_many(expr, wrt, seeds)).reshape((columns, rows)).T, expr, wrt)


def _dense_jacobian(stored: Expr, expr: Expr, wrt: Expr) -> Expr:
  """The Jacobian from its rows and columns that belong to stored entries."""
  if expr.type.pattern is not None or wrt.type.pattern is not None:
    indices = (stored_indices(expr.type)[:, None] * wrt.size + stored_indices(wrt.type)[None, :]).reshape(-1)
    stored = _scatter_zero(stored, indices, (expr.size, wrt.size))
  return simplify_cse_fixpoint(stored)


def gradient(expr: Expr, wrt: Expr) -> Expr:
  """Gradient of a scalar ``expr`` with respect to ``wrt``, as one reverse sweep.

  ``wrt`` must be an independent input from ``sc.sym`` or a Function declaration.
  """
  if expr.size != 1:
    raise ValueError("gradient expects a scalar expression")
  return vjp((expr,), (wrt,), (_ones_like(expr),))[0]


def hessian(expr: Expr, wrt: Expr) -> Expr:
  """Second derivatives of a scalar ``expr``: the Jacobian of its gradient.

  ``wrt`` must be an independent input from ``sc.sym`` or a Function declaration.
  """
  return jacobian(to_dense(gradient(expr, wrt)).reshape((wrt.size,)), wrt)


def finite_difference(fun: Any, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
  """Approximate the Jacobian of the numerical ``fun`` at ``x`` by central differences.

  Returns shape ``(output size, x.size)``. Useful as an independent check of a symbolic derivative.
  """
  x = np.asarray(x, dtype=np.float64)
  y0 = np.asarray(fun(x), dtype=np.float64).reshape(-1)
  jac = np.empty((y0.size, x.size), dtype=np.float64)
  flat = x.reshape(-1)
  for i in range(flat.size):
    xp = flat.copy()
    xm = flat.copy()
    xp[i] += eps
    xm[i] -= eps
    jac[:, i] = (np.asarray(fun(xp.reshape(x.shape))).reshape(-1) - np.asarray(fun(xm.reshape(x.shape))).reshape(-1)) / (2 * eps)
  return jac
