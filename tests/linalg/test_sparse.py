"""Sparse ``cholesky``, ``ldl`` and ``solve(assume="pos"|"sym")`` against SciPy on random, banded,
arrow and block-tridiagonal patterns under each ordering, the pivot status, and the derivatives of
the solves against finite differences and against the dense solve of the same matrix."""

from __future__ import annotations

from typing import Annotated
from typing import Any, cast

import gc
import re
import weakref

from functools import partial

import numpy as np
import pytest
import scipy.linalg
from scipy import sparse
from scipy.sparse.linalg import spsolve

import scaly as sc
from scaly import linalg
from scaly.codegen import render_c_source
import scaly.passes.range as range_ir
from scaly.function.model import as_concrete
from scaly.ir.expr import ExprOp, topo
from scaly.ir.program import ProgramOp, walk_program
from scaly.ir.types import CanonicalPattern
from scaly.linalg import symbolic
from scaly.linalg.sparse import _factorization, _triangle, positive_shift
from scaly.linalg.symbolic import ORDERINGS, Ordering
from scaly.passes.range import lower_function

from .test_dense import _in_place_loop_counts
from .test_entry import _runs
from .test_symbolic import _arrow, _banded, _multistage, _random

STATUS = sc.TensorType((), sc.dtypes.int32)


def test_sparse_factorization_releases_old_patterns() -> None:
  def factor(size: int):
    diagonal = tuple(range(size))
    pattern = CanonicalPattern((size, size), diagonal, diagonal)
    analysis = symbolic.ldl(pattern, "natural")
    shape = sc.TensorType(pattern.shape, pattern=pattern)
    function = _factorization("cholesky", "natural", shape)
    columns = _triangle(pattern, lower=False)["cols"]
    return weakref.ref(columns), weakref.ref(analysis), function

  old_columns, old_analysis, old_function = factor(67)
  old = weakref.ref(old_function)
  del old_function
  for size in range(2, 34):
    latest = factor(size)[2]
  gc.collect()
  assert old() is None
  assert old_analysis() is None
  assert old_columns() is None
  assert factor(33)[2] is latest


PATTERNS = {
  "random": lambda: _random(18, 0.15, 5),
  "banded": lambda: _banded(14, 2),
  "arrow, hub first": lambda: _arrow(10, hub_first=True),
  "arrow, hub last": lambda: _arrow(10, hub_first=False),
  "block-tridiagonal": lambda: _multistage(4, 3, 2, 6),
}


def _values(mask: np.ndarray, rng: np.random.Generator, *, negative: int = 0) -> np.ndarray:
  """A matrix on the lower-triangular ``mask``, diagonally dominant enough that no elimination
  pivots, with the last ``negative`` diagonal entries negative: positive definite without them,
  quasi-definite with them."""
  n = mask.shape[0]
  a = np.where(mask, rng.normal(size=(n, n)), 0.0)
  a[np.diag_indices(n)] = 0.0
  full = a + a.T
  dominance = 2.0 * np.abs(full).sum(axis=1) + 1.0
  a[np.diag_indices(n)] = np.where(np.arange(n) < n - negative, dominance, -dominance)
  return a


def _symmetric(a: np.ndarray) -> np.ndarray:
  return np.tril(a) + np.tril(a, -1).T


def _pattern(a: np.ndarray) -> CanonicalPattern:
  """The pattern of the nonzero entries of ``a``, which a CSC array of it stores."""
  return sc.SparsityPattern.from_mask(a != 0).canonicalize()[0]


def _sparse_type(a: np.ndarray) -> sc.TensorType:
  return sc.TensorType(a.shape, pattern=_pattern(a))


def _factor_and_solve(a: np.ndarray, ordering: Ordering):
  n = a.shape[0]
  K_type = _sparse_type(a)
  outputs = sc.Tup.of(
    sc.Tup.of(Annotated[sc.AnyTensor, "L_pos"], Annotated[sc.Expr[np.ndarray], STATUS, "status_pos"]),
    sc.Tup.of(Annotated[sc.AnyTensor, "L_sym"], Annotated[sc.Expr[np.ndarray], n, "d"], Annotated[sc.Expr[np.ndarray], STATUS, "status_sym"]),
    sc.Tup.of(Annotated[sc.Expr[np.ndarray], (n, 2), "x_pos"], Annotated[sc.Expr[np.ndarray], n, "x_sym"]),
  )

  def run_body(K, b):
    return (
      linalg.cholesky(K, ordering=ordering),
      linalg.ldl(K, ordering=ordering),
      (linalg.solve(K, b, assume="pos", ordering=ordering)[0], linalg.solve(K, b[:, 0], assume="sym", ordering=ordering)[0]),
    )

  run = sc.Function.build(
    run_body,
    (
      Annotated[sc.AnyTensor, K_type, "K"],
      Annotated[sc.Expr[np.ndarray], (n, 2), "b"],
    ),
    outputs=outputs,
    name="run",
  )

  return run


@pytest.mark.parametrize(
  ("name", "ordering"),
  [
    pytest.param(name, ordering, marks=pytest.mark.slow if name == "banded" and ordering != "natural" else ())
    for name in PATTERNS
    for ordering in ORDERINGS
  ],
)
def test_factors_and_solves_match_scipy(name: str, ordering: Ordering) -> None:
  rng = np.random.default_rng(1)
  mask = PATTERNS[name]()
  n = mask.shape[0]
  a = _values(mask, rng)
  K = sparse.csc_array(a)
  b = rng.normal(size=(n, 2))
  run = _factor_and_solve(a, ordering)
  analysis = symbolic.ldl(_pattern(a), ordering)
  perm = np.asarray(analysis.perm)
  permuted = _symmetric(a)[np.ix_(perm, perm)]

  (L, status), (L_unit, d, status_sym), (x_pos, x_sym) = run(K, b)
  assert isinstance(L, sparse.csc_array) and isinstance(L_unit, sparse.csc_array)
  assert status == 0 and status_sym == 0
  # The factor stores the analysis' pattern of L, with its diagonal, in the reordered numbering.
  expected_pattern = np.zeros((n, n), dtype=bool)
  expected_pattern[np.asarray(analysis.l_rows), np.repeat(np.arange(n), np.diff(analysis.l_ptr))] = True
  expected_pattern[np.diag_indices(n)] = True
  for factor in (L, L_unit):
    stored = np.zeros((n, n), dtype=bool)
    coo = factor.tocoo()
    stored[coo.row, coo.col] = True
    np.testing.assert_array_equal(stored, expected_pattern)

  np.testing.assert_allclose(L.toarray(), scipy.linalg.cholesky(permuted, lower=True), rtol=1e-12, atol=1e-13)
  expected_l, expected_d, ldl_perm = scipy.linalg.ldl(permuted, lower=True)
  np.testing.assert_array_equal(ldl_perm, np.arange(n))  # dominant enough that SciPy does not pivot either
  np.testing.assert_allclose(L_unit.toarray(), expected_l, rtol=1e-12, atol=1e-13)
  np.testing.assert_allclose(np.diag(d), expected_d, rtol=1e-12, atol=1e-13)
  np.testing.assert_allclose(x_pos, spsolve(sparse.csc_array(_symmetric(a)), b), rtol=1e-12, atol=1e-13)
  np.testing.assert_allclose(x_sym, spsolve(sparse.csc_array(_symmetric(a)), b[:, 0]), rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("ordering", ORDERINGS)
@pytest.mark.parametrize("name", list(PATTERNS))
def test_quasi_definite_solves_match_scipy(name: str, ordering: Ordering) -> None:
  rng = np.random.default_rng(2)
  mask = PATTERNS[name]()
  n = mask.shape[0]
  a = _values(mask, rng, negative=n // 3)
  K = sparse.csc_array(a)
  K_type = _sparse_type(a)

  @sc.function
  def run(
    K: Annotated[sc.AnyTensor, K_type], b: Annotated[sc.VectorXd, n]
  ) -> sc.Tup[Annotated[sc.VectorXd, n, "x"], Annotated[sc.VectorXd, n, "d"], Annotated[sc.Expr[np.ndarray], STATUS, "status"]]:
    x, status = linalg.solve(K, b, assume="sym", ordering=ordering)
    return sc.tup(x, linalg.ldl(K, ordering=ordering)[1], status)

  b = rng.normal(size=n)
  x, d, status = run(K, b)
  assert status == 0
  assert (d < 0).sum() == n // 3  # Sylvester's law of inertia
  np.testing.assert_allclose(x, spsolve(sparse.csc_array(_symmetric(a)), b), rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("stored", ["upper", "both"])
def test_either_triangle_stands_for_its_mirror(stored: str) -> None:
  """An entry stored only above the diagonal stands for the one below, and of a pair stored in both
  triangles the lower one is read, whatever the upper one holds."""
  rng = np.random.default_rng(3)
  a = _values(PATTERNS["random"](), rng)
  n = a.shape[0]
  if stored == "upper":
    other = a.T
  else:
    garbage = np.where(np.tril(a, -1).T != 0, rng.normal(size=(n, n)), 0.0)
    other = a + garbage
  b = rng.normal(size=n)

  def solve(m: np.ndarray) -> np.ndarray:
    n = m.shape[0]
    K = sparse.csc_array(m)

    @sc.function
    def run(K: Annotated[sc.AnyTensor, _sparse_type(m)], b: Annotated[sc.VectorXd, n]) -> Annotated[sc.VectorXd, n, "x"]:
      return linalg.solve(K, b, assume="sym")[0]

    return run(K, b)

  np.testing.assert_allclose(solve(other), solve(a), rtol=1e-13, atol=1e-14)


def _status_of(m: np.ndarray, routine: str, ordering: Ordering) -> int:
  @sc.function
  def run(K: Annotated[sc.AnyTensor, _sparse_type(m)]) -> Annotated[sc.Expr[np.ndarray], STATUS, "status"]:
    return getattr(linalg, routine)(K, ordering=ordering)[-1]

  return int(np.asarray(run(sparse.csc_array(m))))


@pytest.mark.parametrize("ordering", ORDERINGS)
@pytest.mark.parametrize("routine", ["cholesky", "ldl"])
def test_an_unusable_pivot_sets_the_status_in_the_reordered_numbering(routine: str, ordering: Ordering) -> None:
  rng = np.random.default_rng(4)
  mask = PATTERNS["arrow, hub last"]()
  a = _values(mask, rng)
  n = a.shape[0]
  iperm = symbolic.ldl(_pattern(a), ordering).iperm
  assert _status_of(a, routine, ordering) == 0

  # Column 3 touches only the hub, so its pivot is its own diagonal entry wherever the ordering puts it.
  zero = a.copy()
  zero[3, 3] = 0.0
  assert _status_of(zero, routine, ordering) == iperm[3] + 1

  # Cholesky refuses a negative pivot, which LDL^T accepts.
  negative = a.copy()
  negative[3, 3] = -1.0
  assert _status_of(negative, routine, ordering) == (iperm[3] + 1 if routine == "cholesky" else 0)

  # Two unusable pivots: the status names the first in the reordered numbering.
  both = zero.copy()
  both[5, 5] = 0.0
  assert _status_of(both, routine, ordering) == min(iperm[3], iperm[5]) + 1

  # A diagonal entry the pattern does not store is a zero pivot.
  unstored = np.where(np.eye(n, dtype=bool) & (np.arange(n) == 4)[:, None], 0.0, a)
  assert _pattern(unstored).nnz == _pattern(a).nnz - 1
  assert _status_of(unstored, routine, ordering) == iperm[4] + 1


def test_float32_matrices_factor_and_solve_in_float32() -> None:
  rng = np.random.default_rng(5)
  a = _values(PATTERNS["banded"](), rng)
  n = a.shape[0]
  K = sparse.csc_array(a.astype(np.float32))
  K_type = sc.TensorType((n, n), dtype=sc.dtypes.float32, pattern=_pattern(a))

  @sc.function
  def run(
    K: Annotated[sc.AnyTensor, K_type], b: Annotated[sc.DenseTensor, sc.TensorType((n,), sc.dtypes.float32)]
  ) -> sc.Tup[Annotated[sc.AnyTensor, "x"], Annotated[sc.AnyTensor, "L"], Annotated[sc.Expr[np.ndarray], STATUS, "status"]]:
    x, status = linalg.solve(K, b, assume="pos", ordering="rcm")
    return sc.tup(x, linalg.cholesky(K, ordering="rcm")[0], status)

  b = rng.normal(size=n).astype(np.float32)
  x, L, status = cast(tuple[np.ndarray, Any, np.ndarray], run(K, b))
  assert status == 0 and x.dtype == np.float32 and L.dtype == np.float32
  np.testing.assert_allclose(x, np.linalg.solve(_symmetric(a), b), rtol=1e-5, atol=1e-6)


# Derivatives: the matrix's stored values and the right-hand side packed in one input, so that both
# are active, against central differences and against the dense solve of the same matrix.

DERIVATIVE_MASK = _random(7, 0.3, 7)


def _point(negative: int) -> tuple[CanonicalPattern, np.ndarray]:
  rng = np.random.default_rng(8)
  a = _values(DERIVATIVE_MASK, rng, negative=negative)
  pattern = _pattern(a)
  stored = a[np.asarray(pattern.rows), np.asarray(pattern.cols)]
  return pattern, np.concatenate([stored, rng.normal(size=a.shape[0])])


def _cost(x: sc.Expr) -> sc.Expr:
  return (x * x * x).sum() / 3.0 + x[0] * x[-1]


def _cost_function(pattern: CanonicalPattern, assume: str, ordering: Ordering | None):
  n, nnz = pattern.shape[0], pattern.nnz

  @sc.function
  def cost(p: Annotated[sc.VectorXd, nnz + n]) -> Annotated[sc.Scalar64, "c"]:
    K = sc.pack(p[:nnz], pattern)
    if ordering is None:
      x = linalg.solve(K.to_dense(), p[nnz:], assume=assume)[0]
    else:
      x = linalg.solve(K, p[nnz:], assume=assume, ordering=ordering)[0]
    return _cost(x)

  return cost


def _central(f, p: np.ndarray, h: float) -> np.ndarray:
  steps = np.eye(p.size) * h
  return np.stack([(np.asarray(f(p + e)) - np.asarray(f(p - e))) / (2 * h) for e in steps], axis=-1)


@pytest.mark.parametrize("ordering", ["amd", "natural"])
@pytest.mark.parametrize(("assume", "negative"), [("pos", 0), ("sym", 2)])
def test_solve_derivatives_match_finite_differences(assume: str, negative: int, ordering: Ordering) -> None:
  pattern, p = _point(negative)
  cost = _cost_function(pattern, assume, ordering)
  gradient = sc.gradient(cost, "c", "p")
  forward = sc.jacobian(cost, "c", "p")
  hessian = sc.hessian(cost, "c", "p")

  g = gradient(p)
  np.testing.assert_allclose(g, _central(cost, p, 1e-6), rtol=1e-6, atol=1e-8)
  np.testing.assert_allclose(np.asarray(forward(p)).reshape(-1), g, rtol=1e-12, atol=1e-13)
  np.testing.assert_allclose(hessian(p), _central(gradient, p, 1e-6), rtol=1e-6, atol=1e-8)

  # The dense solve reads the same lower triangle, so it is the same function of p.
  dense = _cost_function(pattern, assume, None)
  np.testing.assert_allclose(g, sc.gradient(dense, "c", "p")(p), rtol=1e-11, atol=1e-13)
  np.testing.assert_allclose(hessian(p), sc.hessian(dense, "c", "p")(p), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("routine", ["cholesky", "ldl"])
def test_the_factor_outputs_are_declared_nondifferentiable(routine: str) -> None:
  """As the dense factors are, so that #477's check reaches them: a derivative goes through ``solve``."""
  a = _values(PATTERNS["random"](), np.random.default_rng(12))
  factor = _factorization(routine, "amd", _sparse_type(a))
  assert factor.outputs is not None
  *factors, status = factor.outputs.decls
  assert factors and all(type_ is not None and not type_.diff for type_ in factors)
  assert status is not None and status.dtype == sc.dtypes.int32


@pytest.mark.parametrize("assume", ["pos", "sym"])
def test_reverse_over_reverse_matches_forward_over_reverse(assume: str) -> None:
  pattern, p = _point(0 if assume == "pos" else 2)
  cost = _cost_function(pattern, assume, "amd")
  gradient = sc.gradient(cost, "c", "p")
  weights = np.random.default_rng(9).normal(size=p.size)

  @sc.function
  def twice(p: Annotated[sc.VectorXd, p.size]) -> Annotated[sc.VectorXd, p.size, "g"]:
    return sc.gradient((gradient(p) * sc.const(weights)).sum(), p)

  np.testing.assert_allclose(twice(p), sc.hessian(cost, "c", "p")(p) @ weights, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(("assume", "kind"), [("pos", "cholesky"), ("sym", "ldl")])
def test_a_value_and_its_gradient_share_one_factorization(assume: str, kind: str) -> None:
  pattern, p = _point(0)
  n = pattern.shape[0]

  @sc.function
  def value_and_gradient(K: Annotated[sc.AnyTensor, sc.TensorType((n, n), pattern=pattern)], b: Annotated[sc.VectorXd, n]):
    value = _cost(linalg.solve(K, b, assume=assume)[0])
    return value, *sc.vjp((value,), (K, b), (sc.const(1.0),))

  found, todo, factorizations = [], [as_concrete(value_and_gradient)], set()
  while todo:
    graph = todo.pop()
    if graph in found:
      continue
    found.append(graph)
    for node in topo(graph.results):
      if node.op in (ExprOp.CALL, ExprOp.LOOP):
        todo.append(node.attrs["callee"])
        if node.attrs["callee"].name.startswith(f"sparse_{kind}_column"):
          factorizations.add((graph.name, node.args))
  assert len(factorizations) == 1


@pytest.mark.parametrize(("assume", "kind"), [("pos", "cholesky"), ("sym", "ldl")])
def test_a_jacobian_with_several_seeds_factors_once(assume: str, kind: str) -> None:
  """One seed per stored entry of ``K``, and the forward rule reads the factorization of the one solve."""
  pattern, p = _point(0 if assume == "pos" else 2)
  n = pattern.shape[0]

  @sc.function
  def value_and_jacobian(K: Annotated[sc.AnyTensor, sc.TensorType((n, n), pattern=pattern)], b: Annotated[sc.VectorXd, n]):
    x = linalg.solve(K, b, assume=assume)[0]
    return x, sc.jacobian(x, K)

  assert _runs(value_and_jacobian, f"sparse_{kind}_column") == 1


def test_ordering_applies_to_sparse_matrices_only() -> None:
  K = _values(PATTERNS["banded"](), np.random.default_rng(10))
  n = K.shape[0]
  ones = sc.const(np.ones(n))
  cases = [
    (sc.TensorType((n, n)), lambda A: linalg.cholesky(A, ordering="amd")[0], TypeError, "ordering applies to a sparse matrix"),
    (sc.TensorType((n, n)), lambda A: linalg.solve(A, ones, assume="pos", ordering="natural")[0], TypeError, "ordering applies to a sparse matrix"),
    (
      _sparse_type(K),
      lambda K: linalg.ldl(K, ordering="metis")[0],  # ty: ignore[invalid-argument-type]
      ValueError,
      "ordering must be one of",
    ),
    (_sparse_type(K), lambda K: linalg.solve(K, ones, assume="gen")[0], ValueError, "assume 'pos' or 'sym'"),
    (_sparse_type(K), lambda K: linalg.solve(K, K, assume="pos")[0], TypeError, "dense right-hand side"),
    (_sparse_type(K), lambda K: linalg.solve(K, sc.const(np.ones(n + 1)), assume="pos")[0], ValueError, "right-hand side has shape"),
  ]
  for type_, body, error, message in cases:
    with pytest.raises(error, match=message):
      as_concrete(sc.Function.build(body, (Annotated[sc.AnyTensor, type_, "A"],)))


@pytest.mark.parametrize(("assume", "kind"), [("pos", "cholesky"), ("sym", "ldl")])
def test_every_loop_updates_its_carries_in_place(assume: str, kind: str, monkeypatch) -> None:
  """The loop structure of a left-looking factorization: one step per column that loads the column,
  updates it from the earlier ones and stores it, every carry in place, so no step copies a vector."""
  a = _values(PATTERNS["block-tridiagonal"](), np.random.default_rng(11))
  n = a.shape[0]

  @sc.function
  def solve(K: Annotated[sc.AnyTensor, _sparse_type(a)], b: Annotated[sc.VectorXd, n]) -> Annotated[sc.VectorXd, n, "x"]:
    return linalg.solve(K, b, assume=assume)[0]

  loops = {f"solve_{assume}_sparse": 8}
  assert _in_place_loop_counts(solve, monkeypatch, loops, scratch_limit=2) == loops, kind


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("assume", ["pos", "sym"])
def test_a_scipy_matrix_takes_any_right_hand_side(assume: str, dtype: type[np.float64] | type[np.float32]) -> None:
  """A SciPy matrix is converted first, so a Python ``b`` takes its dtype, and a NumPy or symbolic one is accepted."""
  K = sparse.eye_array(2, dtype=dtype)
  ones = np.ones(2, dtype=dtype)
  for b in (ones, sc.const(ones), [1, 1]):
    x, status = linalg.solve(K, b, assume=assume)
    assert x.type.dtype == sc.dtypes.from_name(np.dtype(dtype).name) and status.type.dtype == sc.dtypes.int32


def test_a_subnormal_pivot_scales_its_column_without_overflow() -> None:
  """``1 / pivot`` overflows for a subnormal pivot, so the column is divided by the pivot, as dense LDL^T does."""
  a = 1e-310 * np.array([[2.0, 0.0], [1.0, 2.0]])

  @sc.function
  def solve(
    K: Annotated[sc.AnyTensor, _sparse_type(a)], b: sc.Vector2d
  ) -> sc.Tup[Annotated[sc.Vector2d, "x"], Annotated[sc.Expr[np.ndarray], STATUS, "status"]]:
    return sc.tup(*linalg.solve(K, b, assume="sym", ordering="natural"))

  x, status = solve(sparse.csc_array(a), 1e-310 * np.ones(2))
  assert status == 0
  np.testing.assert_allclose(x, [1 / 3, 1 / 3], rtol=1e-12)


def _modified_ldl_shift(a: np.ndarray, floor: float) -> np.ndarray:
  """The amount added to each pivot ``d`` to make it ``max(|d|, floor)``, by dense right-looking elimination."""
  schur, shift = a.copy(), np.zeros(a.shape[0])
  for k in range(a.shape[0]):
    pivot = max(abs(schur[k, k]), floor)
    shift[k] = pivot - schur[k, k]
    schur[k + 1 :, k + 1 :] -= np.outer(schur[k + 1 :, k], schur[k, k + 1 :]) / pivot
  return shift


@pytest.mark.parametrize("ordering", ["natural", "amd"])
def test_positive_shift_makes_an_indefinite_matrix_positive_definite(ordering: Ordering) -> None:
  """The shift is that of a dense elimination in the same order, and a matrix whose pivots are large enough gets none."""
  a = np.where(_random(12, 0.3, 3), np.random.default_rng(4).normal(size=(12, 12)), 0.0)
  full = _symmetric(a)
  perm = linalg.permutation(_pattern(a)) if ordering == "amd" else np.arange(12)

  @sc.function
  def shift(K: Annotated[sc.AnyTensor, _sparse_type(a)]) -> Annotated[sc.VectorXd, 12]:
    return positive_shift(K, 1e-3, ordering)

  expected = np.zeros(12)
  expected[perm] = _modified_ldl_shift(full[np.ix_(perm, perm)], 1e-3)
  got = np.asarray(shift(sparse.csc_array(a)))
  np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-12)
  assert np.linalg.eigvalsh(full)[0] < 0 < np.linalg.eigvalsh(full + np.diag(got))[0]
  assert not np.any(np.asarray(shift(sparse.csc_array(a + 100 * np.eye(12)))))

  # Small matrices whose pivots hit the ``floor`` clamp directly.
  for small in (np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([[1e-5, 1.0], [1.0, 3.0]])):

    @sc.function
    def shift_small(K: Annotated[sc.AnyTensor, _sparse_type(small)]) -> Annotated[sc.VectorXd, 2]:
      return positive_shift(K, 1e-3, ordering)

    p2 = linalg.permutation(_pattern(small)) if ordering == "amd" else np.arange(2)
    exp2 = np.zeros(2)
    exp2[p2] = _modified_ldl_shift(small[np.ix_(p2, p2)], 1e-3)
    np.testing.assert_allclose(np.asarray(shift_small(sparse.csc_array(small))), exp2, rtol=1e-10, atol=1e-12)


TRIANGULAR_CASES = [(lower, trans, unit) for lower in (True, False) for trans in (False, True) for unit in (False, True)]


def _triangular_matrix(rng: np.random.Generator, n: int = 9) -> np.ndarray:
  """Entries in both triangles, so that a solve must read only the one it names, and a dominant diagonal."""
  m = np.where(rng.random((n, n)) < 0.4, rng.normal(size=(n, n)), 0.0)
  m[np.diag_indices(n)] = 3.0 + rng.random(n)
  return m


@pytest.mark.parametrize(("lower", "trans", "unit"), TRIANGULAR_CASES)
def test_sparse_triangular_solves_match_scipy(lower: bool, trans: bool, unit: bool) -> None:
  rng = np.random.default_rng(21)
  m = _triangular_matrix(rng)
  n = m.shape[0]

  @sc.function
  def run(
    T: Annotated[sc.AnyTensor, _sparse_type(m)], b: Annotated[sc.MatrixXd, (n, 2)]
  ) -> sc.Tup[Annotated[sc.MatrixXd, (n, 2), "X"], Annotated[sc.VectorXd, n, "x"]]:
    solve = lambda rhs: linalg.solve_triangular(T, rhs, lower=lower, trans=trans, unit_diagonal=unit)  # noqa: E731
    return sc.tup(solve(b), solve(b[:, 0]))

  b = rng.normal(size=(n, 2))
  X, x = run(sparse.csc_array(m), b)
  expected = scipy.linalg.solve_triangular(m, b, lower=lower, trans=1 if trans else 0, unit_diagonal=unit)
  np.testing.assert_allclose(X, expected, rtol=1e-13, atol=1e-14)
  np.testing.assert_allclose(x, expected[:, 0], rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize(("lower", "trans", "unit"), TRIANGULAR_CASES)
def test_sparse_triangular_derivatives_match_the_dense_solve(lower: bool, trans: bool, unit: bool) -> None:
  """The dense solve reads the same triangle, so with the same stored values it is the same function."""
  rng = np.random.default_rng(22)
  m = _triangular_matrix(rng, 7)
  pattern = _pattern(m)
  n, nnz = m.shape[0], pattern.nnz

  def cost_function(dense: bool):
    type PackedSystem = Annotated[sc.VectorXd, nnz + n]

    @sc.function
    def cost(p: PackedSystem) -> Annotated[sc.Scalar64, "c"]:
      T = sc.pack(p[:nnz], pattern)
      return _cost(linalg.solve_triangular(T.to_dense() if dense else T, p[nnz:], lower=lower, trans=trans, unit_diagonal=unit))

    return cost

  p = np.concatenate([m[np.asarray(pattern.rows), np.asarray(pattern.cols)], rng.normal(size=n)])
  sparse_cost, dense_cost = cost_function(False), cost_function(True)
  g = sc.gradient(sparse_cost, "c", "p")(p)
  np.testing.assert_allclose(g, sc.gradient(dense_cost, "c", "p")(p), rtol=1e-12, atol=1e-13)
  np.testing.assert_allclose(np.asarray(sc.jacobian(sparse_cost, "c", "p")(p)).reshape(-1), g, rtol=1e-12, atol=1e-13)
  np.testing.assert_allclose(g, _central(sparse_cost, p, 1e-6), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("ordering", ORDERINGS)
def test_ldl_factors_solve_through_the_permutation(ordering: Ordering) -> None:
  """``solve`` split into its steps: the factor of ``P K P^T``, ``b[perm]``, two triangular solves and the pivots, and back."""
  rng = np.random.default_rng(23)
  a = _values(PATTERNS["random"](), rng, negative=3)
  n = a.shape[0]
  perm = linalg.permutation(_pattern(a), ordering=ordering)
  assert not perm.flags.writeable
  np.testing.assert_array_equal(perm, symbolic.ldl(_pattern(a), ordering).perm)

  @sc.function
  def run(
    K: Annotated[sc.AnyTensor, _sparse_type(a)], b: Annotated[sc.VectorXd, n]
  ) -> sc.Tup[Annotated[sc.VectorXd, n, "x"], Annotated[sc.VectorXd, n, "x_solve"]]:
    L, d, _ = linalg.ldl(K, ordering=ordering)
    y = linalg.solve_triangular(L, sc.gather(b, sc.const(perm)), lower=True, unit_diagonal=True)
    y = linalg.solve_triangular(L, y / d, lower=True, trans=True, unit_diagonal=True)
    return sc.tup(sc.gather(y, sc.const(np.argsort(perm))), linalg.solve(K, b, assume="sym", ordering=ordering)[0])

  x, x_solve = run(sparse.csc_array(a), rng.normal(size=n))
  np.testing.assert_allclose(x, x_solve, rtol=1e-13, atol=1e-14)


def test_permutation_takes_a_sparse_square_matrix() -> None:
  a = _values(PATTERNS["banded"](), np.random.default_rng(24))
  np.testing.assert_array_equal(linalg.permutation(sparse.csc_array(a)), linalg.permutation(_pattern(a), ordering="amd"))
  with pytest.raises(TypeError, match="sparse matrix"):
    linalg.permutation(sc.const(a))
  with pytest.raises(ValueError, match="ordering must be one of"):
    linalg.permutation(_pattern(a), ordering=cast(Any, "metis"))


def test_triangular_solves_with_one_factor_share_one_kernel() -> None:
  """A factor read by several solves, as an interior-point step's predictor and corrector read theirs, compiles each solve once."""
  a = _values(PATTERNS["random"](), np.random.default_rng(25))
  n = a.shape[0]

  @sc.function
  def run(K: Annotated[sc.AnyTensor, _sparse_type(a)], b: Annotated[sc.VectorXd, n]) -> Annotated[sc.VectorXd, n, "x"]:
    L, d, _ = linalg.ldl(K)
    for _ in range(3):
      b = linalg.solve_triangular(L, linalg.solve_triangular(L, b, lower=True, unit_diagonal=True) / d, lower=True, trans=True, unit_diagonal=True)
    return b

  source = render_c_source(run)
  # Each substitution is defined once, beside at most a wrapper that forwards to it, and every
  # solve calls it.
  forwards = re.compile(r"static inline void \w+\([^)]*\) \{\n  \w+_raw\([^)]*\);\n\}")
  for name in ("sparse_solve_triangular_lnu", "sparse_solve_triangular_ltu"):
    bodies = re.findall(rf"^static inline void {name}\w*_raw\(.*?^}}$", source, re.M | re.S)
    assert len([body for body in bodies if not forwards.fullmatch(body)]) == 1, name
    assert len(re.findall(rf"^  {name}\w*_raw\(", source, re.M)) >= 3, name


@pytest.mark.parametrize(("lower", "trans"), [(True, False), (True, True), (False, False), (False, True)])
def test_triangular_solves_read_the_matrix_where_it_is_stored(lower: bool, trans: bool, monkeypatch) -> None:
  """The row sweeps take ``T``'s values in Scaly's row-major order as they are: no step copies them into another order first."""
  monkeypatch.setattr(range_ir, "ScheduleTarget", partial(range_ir.ScheduleTarget, unroll_budget=0, scalarize_budget=0))
  m = _values(PATTERNS["random"](), np.random.default_rng(26))
  if not lower:
    m = m.T
  n = m.shape[0]

  @sc.function
  def run(T: Annotated[sc.AnyTensor, _sparse_type(m), sc.CSR], b: Annotated[sc.VectorXd, n]) -> Annotated[sc.VectorXd, n, "x"]:
    return linalg.solve_triangular(T, b, lower=lower, trans=trans, unit_diagonal=True)

  def reads_T(node):
    return {n for n in walk_program(node) if n.op == ProgramOp.LOAD and n.args[0].attrs["buffer"] == "T"}

  program = lower_function(run, vector_width=1)
  sweep = next(
    stmt
    for proc in program.args
    if proc.attrs["name"].startswith("sparse_solve_triangular_")
    for stmt in proc.args[proc.attrs["param_count"] :]
    if stmt.op == ProgramOp.FOR and stmt.args[0].attrs.get("carried")
  )
  loads = reads_T(sweep)
  assert loads and loads == reads_T(program), "the sweep reads T directly and no step reorders its values"
  assert program.args[-1].attrs["sz_w"] == 0


@pytest.mark.parametrize("kind", ["cholesky", "ldl"])
@pytest.mark.parametrize("storage", ["sparse", "dense"])
def test_a_transposed_factor_is_the_transpose_and_solves_through_it(kind: str, storage: str) -> None:
  """``transpose=True`` returns ``L^T``: the transpose of ``L`` entry by entry, and the solves with ``L`` then ``L^T`` take it with ``lower=False``."""
  a = _values(PATTERNS["block-tridiagonal"](), np.random.default_rng(27))
  n = a.shape[0]
  b = np.random.default_rng(28).normal(size=n)
  factor = getattr(linalg, kind)
  options = {"ordering": "amd"} if storage == "sparse" else {}
  perm = linalg.permutation(_pattern(a)) if storage == "sparse" else np.arange(n)
  unit = kind == "ldl"

  @sc.function
  def run(
    K: Annotated[sc.AnyTensor, _sparse_type(a) if storage == "sparse" else (n, n)], b: Annotated[sc.VectorXd, n]
  ) -> sc.Tup[Annotated[sc.AnyTensor, "L"], Annotated[sc.AnyTensor, "LT"], Annotated[sc.VectorXd, n, "x"]]:
    L = factor(K, **options)[0]
    LT, *rest = factor(K, **options, transpose=True)
    index = lambda a: sc.const(np.asarray(a, dtype=np.int64), dtype=sc.dtypes.int64)  # noqa: E731
    y = linalg.solve_triangular(LT, sc.gather(b, index(perm)), lower=False, trans=True, unit_diagonal=unit)
    y = y / rest[0] if unit else y
    x = linalg.solve_triangular(LT, y, lower=False, unit_diagonal=unit)
    return sc.tup(L, LT, sc.gather(x, index(np.argsort(perm))))

  L, LT, x = run(sparse.csc_array(a) if storage == "sparse" else _symmetric(a), b)
  dense_of = lambda M: M.toarray() if sparse.issparse(M) else np.asarray(M)  # noqa: E731
  np.testing.assert_array_equal(dense_of(LT), dense_of(L).T)
  np.testing.assert_allclose(np.asarray(x), np.linalg.solve(_symmetric(a), b), rtol=1e-10, atol=1e-12)
