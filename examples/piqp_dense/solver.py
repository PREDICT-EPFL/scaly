"""The solver, PIQP 0.7.0's ``DenseSolver``: ``piqp_sparse``'s iteration over the dense backend.

PIQP runs one ``solver.tpp`` and one ``kkt_system.tpp`` for its dense and sparse modes, templated on
the mode. This example does the same: the iteration is ``piqp_sparse.solver``'s, and ``DENSE``
supplies the dense data, equilibration and KKT system it runs over.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import scaly as sc

from piqp_sparse.settings import Settings
from piqp_sparse.solver import Backend, SparseSolver, _method

from . import data, preconditioner
from .data import Structure
from .kkt import KKT

DENSE = Backend(
  name="piqp_dense",
  kkt=KKT,
  raw_types=data.raw_types,
  key=lambda s: (s.n, s.p, s.m),
  make_data=data.make_data,
  data_types=data.data_types,
  scale_data=preconditioner.scale_data,
  reuse_scaling=preconditioner.reuse_scaling,
)


def _dense(matrix: Any, shape: tuple[int, int]) -> np.ndarray:
  """A dense array of ``shape`` from a NumPy or SciPy matrix, or zeros for an absent one."""
  if matrix is None:
    return np.zeros(shape)
  array = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix, dtype=np.float64)
  return np.asarray(array, dtype=np.float64).reshape(array.shape)


def build_solver(P: Any, A: Any = None, G: Any = None, settings: Settings | None = None, name: str = "piqp_dense") -> tuple[sc.Function, sc.Function, sc.Function]:
  """The generated ``setup``, ``solve`` and ``update`` for the sizes of ``P``, ``A`` and ``G``.

  Only the shapes are read. The raw inputs are ``P`` (``n x n``, of which the upper triangle is
  read), ``c``, ``A`` (``p x n``), ``b``, ``G`` (``m x n``), ``h_l``, ``h_u``, ``x_l`` and ``x_u``,
  nested by ``piqp_sparse.pack_raw``, and the outputs are ``piqp_sparse.build_solver``'s.
  """
  n = np.shape(P)[0]
  A = np.zeros((0, n)) if A is None else A
  G = np.zeros((0, n)) if G is None else G
  method = _method(Structure(n, np.shape(A)[0], np.shape(G)[0]), settings or Settings(), name, DENSE)
  return method.setup_function, method.solve_function, method.update_function


class DenseSolver(SparseSolver):
  """PIQP's ``DenseSolver`` with the KKT system ``dense_cholesky``, generated with Scaly.

  ``setup`` takes dense matrices, NumPy arrays or SciPy matrices, of which ``P``'s upper triangle
  is read, and generates the solver for their sizes. ``update`` and ``solve`` are
  ``piqp_sparse.SparseSolver``'s, and a new matrix may have any entries.
  """

  backend = DENSE

  @staticmethod
  def _matrices(P: Any, A: Any, G: Any) -> tuple[Any, Any, Any]:
    P = _dense(P, np.shape(P))
    n = P.shape[0]
    return P, _dense(A, (0, n)), _dense(G, (0, n))

  @staticmethod
  def _structure_of(P: Any, A: Any, G: Any) -> tuple[Any, Any, Any, Any]:
    return Structure.of(P, A, G), P, A, G

  @staticmethod
  def _values(structure: Any, name: str, matrix: Any) -> Any:
    shape = {"P": (structure.n, structure.n), "A": (structure.p, structure.n), "G": (structure.m, structure.n)}[name]
    values = _dense(matrix, shape)
    if values.shape != shape:
      raise ValueError(f"{name} must be {shape[0]} x {shape[1]}, got {values.shape[0]} x {values.shape[1]}")
    return values
