"""``scaly.linalg`` triangular solves and Cholesky against NumPy and SciPy, and their derivatives
against an unrolled reference that Scaly differentiates as ordinary expressions.

Every matrix carries garbage in the entries a routine must not read, so a read of the wrong
triangle, or of a unit diagonal, changes the result.
"""

from __future__ import annotations

from typing import Annotated
from functools import partial
from itertools import product

import numpy as np
import pytest
import scipy.linalg

import scaly as sc
from scaly import linalg
from scaly.function.model import as_concrete
import scaly.passes.range as range_ir
from scaly.ir.program import ProgramOp, walk_program

N = 4
STATUS = sc.TensorType((), sc.dtypes.int32)


def _spd(rng: np.random.Generator, n: int = N) -> np.ndarray:
  m = rng.normal(size=(n, n))
  return m @ m.T + n * np.eye(n) + np.triu(rng.normal(size=(n, n)), 1)


def _triangular(rng: np.random.Generator) -> np.ndarray:
  return rng.normal(size=(N, N)) + 3.0 * np.eye(N)


@pytest.mark.parametrize(
  ("lower", "trans", "unit", "rhs"),
  [(True, False, False, (N,)), (False, True, True, (N, 2)), (True, True, False, (N, 3))],
)
def test_triangular_solve_matches_scipy(lower, trans, unit, rhs) -> None:
  rng = np.random.default_rng(0)
  t, b = _triangular(rng), rng.normal(size=rhs)

  @sc.function
  def solve(T: Annotated[sc.MatrixXd, (N, N)], b: Annotated[sc.Expr[np.ndarray], rhs]):
    return linalg.solve_triangular(T, b, lower=lower, trans=trans, unit_diagonal=unit)

  expected = scipy.linalg.solve_triangular(t, b, lower=lower, trans=1 if trans else 0, unit_diagonal=unit)
  np.testing.assert_allclose(solve(t, b), expected, rtol=1e-13, atol=1e-14)


def test_cholesky_matches_numpy_and_reads_the_lower_triangle() -> None:
  a = _spd(np.random.default_rng(1))

  @sc.function
  def factor(A: Annotated[sc.MatrixXd, (N, N)]) -> sc.Tup[Annotated[sc.MatrixXd, (N, N), "L"], Annotated[sc.Expr[np.ndarray], STATUS, "status"]]:
    return sc.tup(*linalg.cholesky(A))

  factor_l, status = factor(a)
  np.testing.assert_allclose(factor_l, np.linalg.cholesky(np.tril(a) + np.tril(a, -1).T), rtol=1e-13, atol=1e-14)
  assert status == 0


def test_grouped_cholesky_and_triangular_solve_match_numpy(monkeypatch, isolated_cache) -> None:
  from scaly.codegen import jit
  from scaly.codegen.toolchain import BuildRecipe

  n, rhs = 25, 7  # large enough that the solve is not written out

  @sc.function
  def factor_and_solve(A: Annotated[sc.MatrixXd, (n, n)], b: Annotated[sc.MatrixXd, (n, rhs)]):
    L, status = linalg.cholesky(A)
    return sc.tup(L, status, linalg.solve_triangular(L, b, lower=True))

  flags = jit.compile_flags
  monkeypatch.setattr(jit, "compile_flags", lambda recipe=None: (*flags(recipe), "-ffp-contract=off"))
  monkeypatch.setattr(jit, "native_recipe", lambda _: BuildRecipe(cpu="native", vector_width=2))
  rng = np.random.default_rng(710)
  A, b = _spd(rng, n), rng.normal(size=(n, rhs))
  L, status, solved = factor_and_solve(A, b)
  expected = np.linalg.cholesky(np.tril(A) + np.tril(A, -1).T)
  assert status == 0
  np.testing.assert_allclose(L, expected, rtol=1e-13, atol=1e-14)
  np.testing.assert_allclose(solved, np.linalg.solve(expected, b), rtol=1e-13, atol=1e-14)
  procs = range_ir.lower_function(factor_and_solve, vector_width=2).args
  factor, solve = (
    [n for proc in procs if proc.attrs["name"].startswith(name) for n in walk_program(proc) if n.op == ProgramOp.FOR]
    for name in ("cholesky", "solve_triangular")
  )
  assert any(n.args[0].args[2].attrs.get("value") == 4 for n in factor), "the factorization takes four rows at a time"
  assert any(n.attrs.get("vector_registers", 0) * n.attrs["vector_count"] == 4 for n in solve if "vector_count" in n.attrs), (
    "the solve takes four right-hand sides at a time"
  )


EPS = np.finfo(np.float64).eps


@pytest.mark.parametrize(
  ("a", "status"),
  [
    ([[4.0, 2.0], [2.0, 1.0]], 2),  # a zero pivot
    ([[1.0, 1.0 - EPS / 2], [1.0 - EPS / 2, 1.0]], 2),  # the pivot 1 - fl((1 - eps/2)^2) is exactly eps
    ([[4.0, 2.0], [2.0, 1.0 + 2 * EPS]], 0),  # a pivot of twice that is usable
    ([[1.0, 0.0, 0.0], [2.0, -1.0, 0.0], [0.0, 0.0, -1.0]], 2),  # indefinite: the first unusable pivot
  ],
)
def test_cholesky_reports_the_first_unusable_pivot(a, status) -> None:
  a = np.asarray(a)
  n = a.shape[0]

  @sc.function
  def factor(A: Annotated[sc.MatrixXd, (n, n)]) -> sc.Tup[Annotated[sc.MatrixXd, (n, n), "L"], Annotated[sc.Expr[np.ndarray], STATUS, "status"]]:
    return sc.tup(*linalg.cholesky(A))

  factor_l, got = factor(a)
  assert got == status
  np.testing.assert_array_equal(np.triu(factor_l, 1), 0.0)


def test_factorizations_map_over_leading_stage_axes() -> None:
  rng = np.random.default_rng(2)
  a = np.stack([np.stack([_spd(rng) for _ in range(3)]) for _ in range(2)])
  a[1, 2, 0, 0] = -1.0

  @sc.function
  def factor(
    A: Annotated[sc.DenseTensor, sc.TensorType((2, 3, N, N))],
  ) -> sc.Tup[
    Annotated[sc.DenseTensor, sc.TensorType((2, 3, N, N)), "L"], Annotated[sc.DenseTensor, sc.TensorType((2, 3), sc.dtypes.int32), "status"]
  ]:
    return sc.tup(*linalg.cholesky(A))

  factor_l, status = factor(a)
  np.testing.assert_array_equal(status, [[0, 0, 0], [0, 0, 1]])
  np.testing.assert_allclose(factor_l[0], np.linalg.cholesky(np.tril(a[0]) + np.swapaxes(np.tril(a[0], -1), -1, -2)), rtol=1e-13)


# --- derivatives against an unrolled reference -------------------------------------------------


def _unrolled_cholesky(a: sc.Expr) -> list[list[sc.Expr | float]]:
  n = a.shape[0]
  low: list[list[sc.Expr | float]] = [[0.0] * n for _ in range(n)]
  for j in range(n):
    for i in range(j, n):
      s = a[i, j] - sum((low[i][k] * low[j][k] for k in range(j)), sc.const(0.0))
      low[i][j] = s.sqrt() if i == j else s / low[j][j]
  return low


def _unrolled_substitution(t: sc.Expr, b: sc.Expr, lower: bool, trans: bool, unit: bool) -> sc.Expr:
  n = t.shape[0]
  entry = (lambda i, k: t[k, i]) if trans else (lambda i, k: t[i, k])
  order = range(n) if lower != trans else range(n - 1, -1, -1)
  x: dict[int, sc.Expr] = {}
  for i in order:
    s = b[i] - sum((entry(i, k) * x[k] for k in range(n) if k in x), sc.const(0.0))
    x[i] = s if unit else s / entry(i, i)
  return sc.stack([x[i] for i in range(n)])


def _check_derivatives(fn, ref, p: np.ndarray, of: str) -> None:
  """Forward, reverse and second derivatives of ``fn`` against those of ``ref``, all in one packed input."""
  np.testing.assert_allclose(sc.jacobian(fn, of, "p")(p), sc.jacobian(ref, of, "p")(p), rtol=1e-10, atol=1e-12)
  np.testing.assert_allclose(sc.gradient(fn, "c", "p")(p), sc.gradient(ref, "c", "p")(p), rtol=1e-10, atol=1e-12)
  np.testing.assert_allclose(sc.hessian(fn, "c", "p")(p), sc.hessian(ref, "c", "p")(p), rtol=1e-9, atol=1e-11)


def _cost(x: sc.Expr) -> sc.Expr:
  return (x * x * x).sum() / 3.0 + x[0] * x[-1]


def test_cholesky_derivatives_match_the_unrolled_reference() -> None:
  outputs = sc.Tup.of(Annotated[sc.Expr[np.ndarray], (N, N), "L"], Annotated[sc.Scalar64, "c"])

  def factor_body(p):
    low = linalg.cholesky(p.reshape((N, N)))[0]
    return low, _cost(low.reshape((N * N,)))

  factor = sc.Function.build(factor_body, (Annotated[sc.Expr[np.ndarray], N * N, "p"],), outputs=outputs, name="factor")

  def reference_body(p):
    low = sc.stack([sc.stack([sc.const(v) if isinstance(v, float) else v for v in row]) for row in _unrolled_cholesky(p.reshape((N, N)))])
    return low, _cost(low.reshape((N * N,)))

  reference = sc.Function.build(reference_body, (Annotated[sc.Expr[np.ndarray], N * N, "p"],), outputs=outputs, name="reference")

  _check_derivatives(factor, reference, _spd(np.random.default_rng(3)).reshape(-1), "L")


def test_cholesky_hessian_uses_the_factor_tangent_in_the_lowered_program() -> None:
  n = 60
  k = 2.0 * np.eye(n) + 0.1 * np.ones((n, n))

  def logdet(s):
    L, _ = linalg.cholesky(sc.const(k) * s.exp())
    return sc.diag(L).log().sum()

  @sc.function
  def hessian(s: sc.Scalar64):
    return sc.hessian(logdet(s), s)

  program = range_ir.lower_function(hessian)
  forward = [proc for proc in program.args if proc.attrs["name"].startswith(f"cholesky_{n}x{n}_") and "_fwd_" in proc.attrs["name"]]
  assert not [
    proc.attrs["name"] for proc in forward if any(node.op == ProgramOp.FOR and node.args[0].attrs.get("carried") for node in walk_program(proc))
  ]
  assert len(forward) == 1  # the output and saved factor use the same tangent helper
  np.testing.assert_allclose(hessian(np.array(0.7)), 0.0, atol=1e-12)


def _finite_hessian(cost, point: np.ndarray) -> np.ndarray:
  eps = 2e-4
  steps = eps * np.eye(len(point))
  return np.array(
    [[(cost(point + a + b) - cost(point + a - b) - cost(point - a + b) + cost(point - a - b)) / (4 * eps**2) for b in steps] for a in steps]
  )


@pytest.mark.parametrize("routine", ["cholesky", "pos"])
@pytest.mark.parametrize("n", [1, N])
def test_batched_hessians_and_status(routine, n) -> None:
  rng = np.random.default_rng(42)
  k0 = np.stack([_spd(rng, n) for _ in range(3)])
  dk = rng.normal(size=k0.shape)
  b0, db = rng.normal(size=(2, 3, n, 2))
  failing_entry = np.zeros_like(k0)
  failing_entry[0, 0, 0] = 1.0

  @sc.function
  def curvature(p: sc.Vector2d, offset: sc.Scalar64):
    k = sc.const(k0) + p[0] * sc.const(dk) + offset * sc.const(failing_entry)
    b = sc.const(b0) + p.sum() * sc.const(db)
    x, status = linalg.cholesky(k) if routine == "cholesky" else linalg.solve(k, b, assume="pos")
    return sc.tup(status, sc.hessian(0.5 * sc.sumsqr(x + 1.0), p))

  def cost(p):
    k = np.tril(k0 + p[0] * dk)
    k += np.swapaxes(np.tril(k, -1), -1, -2)
    b = b0 + p.sum() * db
    x = np.linalg.cholesky(k) if routine == "cholesky" else np.linalg.solve(k, b)
    return 0.5 * np.sum((x + 1.0) ** 2)

  p = np.array([0.2, -0.3])
  status, hess = curvature(p, np.array(0.0))
  np.testing.assert_array_equal(status, [0, 0, 0])
  np.testing.assert_allclose(hess, _finite_hessian(cost, p), atol=1e-7, rtol=1e-6)
  np.testing.assert_array_equal(curvature(p, np.array(-2.0 * k0[0, 0, 0]))[0], [1, 0, 0])


@pytest.mark.parametrize(("lower", "trans", "unit"), list(product((False, True), repeat=3)))
def test_triangular_hessian_with_matrix_and_rhs_active(lower, trans, unit) -> None:
  rng = np.random.default_rng(28)
  t, b = _triangular(rng), rng.normal(size=(N, 3))
  dt, db = rng.normal(size=t.shape), rng.normal(size=b.shape)

  @sc.function
  def curvature(p: sc.Vector2d):
    T, B = sc.const(t) + p[0] * sc.const(dt), sc.const(b) + p[1] * sc.const(db)
    x = linalg.solve_triangular(T, B, lower=lower, trans=trans, unit_diagonal=unit)
    return sc.hessian(0.5 * sc.sumsqr(x), p)

  def cost(p):
    T = t + p[0] * dt
    T = np.tril(T, -int(unit)) if lower else np.triu(T, int(unit))
    if unit:
      T += np.eye(N)
    x = np.linalg.solve(T.T if trans else T, b + p[1] * db)
    return 0.5 * np.sum(x * x)

  p = np.array([0.2, -0.3])
  np.testing.assert_allclose(curvature(p), _finite_hessian(cost, p), atol=1e-6, rtol=1e-6)


def test_triangular_rhs_tangent_does_not_read_the_original_rhs() -> None:
  @sc.function
  def rhs_tangent(T: Annotated[sc.MatrixXd, (N, N)], B: Annotated[sc.MatrixXd, (N, 3)], dB: Annotated[sc.MatrixXd, (N, 3)]):
    return sc.jvp(linalg.solve_triangular(T, B, lower=True), B, dB)

  fn = as_concrete(rhs_tangent)
  assert fn.inputs[1] not in fn.nodes


@pytest.mark.parametrize(("lower", "trans", "unit"), [(True, False, False), (False, True, True)])
def test_triangular_solve_derivatives_match_the_unrolled_reference(lower, trans, unit) -> None:
  outputs = sc.Tup.of(Annotated[sc.Expr[np.ndarray], N, "x"], Annotated[sc.Scalar64, "c"])
  size = N * N + N

  def solve_body(p):
    x = linalg.solve_triangular(p[: N * N].reshape((N, N)), p[N * N :], lower=lower, trans=trans, unit_diagonal=unit)
    return x, _cost(x)

  solve = sc.Function.build(solve_body, (Annotated[sc.Expr[np.ndarray], size, "p"],), outputs=outputs, name="solve")

  def reference_body(p):
    x = _unrolled_substitution(p[: N * N].reshape((N, N)), p[N * N :], lower, trans, unit)
    return x, _cost(x)

  reference = sc.Function.build(reference_body, (Annotated[sc.Expr[np.ndarray], size, "p"],), outputs=outputs, name="reference")

  rng = np.random.default_rng(4)
  _check_derivatives(solve, reference, np.concatenate([_triangular(rng).reshape(-1), rng.normal(size=N)]), "x")


@pytest.mark.parametrize("routine", ["triangular", "cholesky"])
def test_reverse_over_reverse_matches_forward_over_reverse(routine) -> None:
  """Differentiating a reverse rule in reverse reaches the loops, which then keep their trajectories."""

  @sc.function
  def cost(p: Annotated[sc.VectorXd, N * N + N]) -> Annotated[sc.Scalar64, "c"]:
    a = p[: N * N].reshape((N, N))
    x = linalg.solve_triangular(a, p[N * N :], lower=True) if routine == "triangular" else linalg.cholesky(a)[0].reshape((N * N,))
    return _cost(x)

  gradient = sc.gradient(cost, "c", "p")

  @sc.function
  def twice(p: Annotated[sc.VectorXd, N * N + N]) -> Annotated[sc.VectorXd, N * N + N, "g"]:
    return sc.gradient(gradient(p).sum(), p)

  rng = np.random.default_rng(8)
  p = np.concatenate([_spd(rng).reshape(-1), rng.normal(size=N)])
  np.testing.assert_allclose(twice(p), sc.hessian(cost, "c", "p")(p) @ np.ones(N * N + N), rtol=1e-10, atol=1e-12)


def _offset_nodes(view):
  """The nodes of a view's own offset: an index loaded from another buffer, such as a pivot permutation, is that buffer's."""
  pending, seen = [*view.args], []
  while pending:
    node = pending.pop()
    seen.append(node)
    if node.op != ProgramOp.LOAD:
      pending.extend(node.args)
  return seen


def _in_place_loop_counts(fun, monkeypatch, prefixes, *, scratch_limit=None):
  """Check the rolled Program IR before workspace packing and scalar scheduling rename its buffers."""
  monkeypatch.setattr(range_ir, "ScheduleTarget", partial(range_ir.ScheduleTarget, unroll_budget=0, scalarize_budget=0))
  observed = {}
  range_ir.lower_function(fun, observe=observed.__setitem__, vector_width=1)
  counts = {}
  for proc in observed["lowered"].args:
    carried = [node for node in walk_program(proc) if node.op == ProgramOp.FOR and node.args[0].attrs.get("carried")]
    if not carried:
      continue
    (prefix,) = [prefix for prefix in prefixes if proc.attrs["name"].startswith(prefix + "_")]
    counts[prefix] = counts.get(prefix, 0) + len(carried)
    indices = {loop.args[0].attrs["name"] for loop in carried}
    buffers = {buf.attrs["name"]: buf for buf in walk_program(proc) if buf.op == ProgramOp.BUFFER}
    sizes = {name: int(np.prod(buf.attrs["shape"])) for name, buf in buffers.items()}
    for loop in carried:
      nodes = list(walk_program(loop))
      assert any(node.op == ProgramOp.STORE and node.dtype.is_floating and sizes[node.args[0].attrs["buffer"]] > 1 for node in nodes)
      for view in (node for node in nodes if node.op == ProgramOp.VIEW and node.dtype.is_floating and sizes[node.attrs["buffer"]] > 1):
        assert not any(
          node.op == ProgramOp.MOD
          and node.args[1].attrs.get("value") == 2
          and any(var.op == ProgramOp.VAR and var.attrs["name"] in indices for var in walk_program(node.args[0]))
          for node in _offset_nodes(view)
        ), "a floating-point carry alternates between two slots"
      for copy in (node for node in nodes if node.op == ProgramOp.FOR and not node.args[0].attrs.get("carried")):
        for store in copy.args[1:]:
          if store.op == ProgramOp.STORE and store.dtype.is_floating and store.args[1].op == ProgramOp.LOAD:
            src = store.args[1].args[0].attrs["buffer"]
            dest = store.args[0].attrs["buffer"]
            assert sizes[src] != sizes[dest] or sizes[dest] <= 2, "a loop copies an entire vector"
      if scratch_limit is not None and loop in proc.args:
        inside = {node.attrs["buffer"] for node in nodes if node.op == ProgramOp.VIEW}
        outside = {node.attrs["buffer"] for stmt in proc.args if stmt is not loop for node in walk_program(stmt) if node.op == ProgramOp.VIEW}
        private = {name for name in inside - outside if buffers[name].attrs["address_space"] == "private"}
        assert all(sizes[name] <= scratch_limit for name in private)
  return counts


def test_the_primal_loops_update_their_carries_in_place(monkeypatch) -> None:
  @sc.function
  def solve(K: Annotated[sc.MatrixXd, (N, N)], b: Annotated[sc.VectorXd, N]) -> Annotated[sc.VectorXd, N, "x"]:
    return linalg.solve(K, b, assume="pos")[0]

  loops = {"cholesky": 1, "solve_triangular_lnn": 1, "solve_triangular_ltn": 1}
  assert _in_place_loop_counts(solve, monkeypatch, loops) == loops
