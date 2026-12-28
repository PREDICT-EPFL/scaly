"""A ``.scalar()`` hint that leaves loops is reported once per compilation, with the operation behind them."""

from collections.abc import Callable
from typing import Annotated
import warnings

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
from scaly.codegen import render_c_source
from scaly.ir.program import ProgramOp, walk_program
from scaly.ir.range import is_update, toposort
from scaly.passes.range import lower_function, main_proc

type _Pair = Annotated[sc.VectorXf, 2]
_LEADING, _ = sc.SparsityPattern((2, 3), (0, 1, 1), (0, 0, 1)).canonicalize()

type _Index = Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)]
type _Indices = Annotated[sc.DenseTensor, sc.TensorType((2,), sc.dtypes.int64)]


@sc.function
def halve(x: sc.Vector3d):
  return 0.5 * x


@sc.function
def halve_single(x: _Pair):
  return 0.5 * x


@sc.function
def large(x: sc.Vector3d):
  return x.sum() > 1.0


@sc.function
def squares(x: sc.Vector3d):
  return (x * x.sum()).block()


@sc.function
def squares_sum(x: Annotated[sc.VectorXd, 5000]):
  return x @ x


@sc.function
def halved_sum(x: Annotated[sc.VectorXd, 5000]):
  return 0.5 * x.sum()


@sc.function
def shrink(x: sc.Vector3d):
  return sc.while_loop(large, halve, x, max_iter=20)[0]


@sc.function
def middle(x: sc.Vector3d):
  return x * sc.const([0.0, 1.0, 0.0])


@sc.function
def same_tangent(x: sc.Vector3d, dx: sc.Vector3d):
  return dx


@sc.function
def printed(x: sc.Scalar64):
  return sc.print("{}", x)


@sc.function
def printed_once(x: sc.Vector1d):
  return sc.vmap(printed, 1)(x)


@sc.function
def add_squares(total: sc.Vector3d, x: sc.Vector3d):
  return (total + x * x).block()


def _update_of_a_copy(x: sc.Expr, i: sc.Expr) -> sc.Expr:
  """The copy that the update writes into is dropped later, because the root is read nowhere after it."""
  root = x.sqrt()
  return sc.concat([sc.index_add(root, i, 1.0), 1 / root])


def _halved(x: np.ndarray) -> np.ndarray:
  while x.sum() > 1:
    x = x / 2
  return x


def _sparse_product(x: sc.Expr) -> sc.Expr:
  """A sparse product of values that the result reads again."""
  root = x.sqrt()
  weights = sc.const(sparse.coo_array([[2.0, 0.0, 1.0], [3.0, 1.0, 0.0], [1.0, 0.0, 1.0]]))
  return sc.values(sc.pack(root, _LEADING) @ weights).sum() / root


_REFUSED = {
  "while": (lambda x: 2 * shrink(x), (sc.Vector3d,), "`sc.while_loop` of `halve` (its number of steps is known only at run time)"),
  "narrow_scan": (
    lambda x: sc.scan(halve_single, x, length=3)[0],
    (_Pair,),
    "`sc.scan` of `halve_single` (it computes in a floating type other than float64)",
  ),
  "long_scan": (lambda x: sc.scan(halve, x, length=100_000)[0], (sc.Vector3d,), "`sc.scan` of `halve` (it is too large to write out)"),
  "blocked_map": (
    lambda x: sc.vmap(squares, 2)(x),
    (Annotated[sc.MatrixXd, (2, 3)],),
    "`sc.vmap` of `squares` (a `.block()` hint keeps `squares` as loops)",
  ),
  "blocked_sum": (
    lambda x: sc.scan(add_squares, sc.const(np.zeros(3)), (x,), length=2)[0],
    (Annotated[sc.MatrixXd, (2, 3)],),
    "`sc.scan` of `add_squares` (a `.block()` hint keeps `add_squares` as loops)",
  ),
  "branches": (
    lambda x: sc.cond(x[0] > 0, (squares_sum, halved_sum), x),
    (Annotated[sc.VectorXd, 5000],),
    "`sc.cond` (its selector is known only at run time)",
  ),
  "while_beside_an_update": (
    lambda x, i: sc.concat([_update_of_a_copy(x, i), sc.while_loop(large, halve, x, max_iter=20)[0]]),
    (sc.Vector3d, _Index),
    "`sc.while_loop` of `halve` (its number of steps is known only at run time)",
  ),
  "large_update": (
    lambda x, i: sc.scatter(x, i, sc.const(np.ones(70_000))),
    (sc.Vector3d, Annotated[sc.DenseTensor, sc.TensorType((70_000,), sc.dtypes.int64)]),
    "an indexed update (it is too large to write out)",
  ),
  "large_product": (lambda x: x @ x.T, (Annotated[sc.MatrixXd, (60, 60)],), "a result of size 3600 (it is too large to write out)"),
}

_FOLLOWED = {
  "scan": (lambda x: sc.scan(halve, x, length=300)[0], (sc.Vector3d,)),
  "early_scan": (lambda x: sc.scan(halve, x, length=3, trip=1)[0], (sc.Vector3d,)),
  "block_callee": (lambda x: 2 * squares(x), (sc.Vector3d,)),
  "print_in_a_callee": (lambda x: 2 * printed_once(x), (sc.Vector1d,)),
  "sparse_product": (_sparse_product, (sc.Vector3d,)),
  "update": (lambda x, i: sc.index_set(x, i, 1.0), (sc.Vector3d, _Index)),
  "update_of_a_copy": (_update_of_a_copy, (sc.Vector3d, _Index)),
  "gather": (lambda x, i: sc.gather(x, i), (sc.Vector3d, _Index)),
}


def _hinted(name: str, body: Callable[..., sc.Expr], kinds: tuple) -> sc.Function:
  hinted = (lambda x: body(x).scalar()) if len(kinds) == 1 else (lambda x, i: body(x, i).scalar())
  return sc.Function.build(hinted, tuple(Annotated[kind, label] for kind, label in zip(kinds, "xi")), name=name)


@pytest.mark.parametrize("case", _REFUSED)
def test_a_hint_that_leaves_loops_names_the_operation(case) -> None:
  body, kinds, operation = _REFUSED[case]
  with pytest.warns(UserWarning) as caught:
    source = render_c_source(_hinted(f"refused_{case}", body, kinds), vector_width=1)
  assert "for (long long" in source
  (warning,) = caught
  assert f"'refused_{case}'" in str(warning.message)
  assert str(warning.message).endswith(f" left loops in its code, for {operation}")
  assert warning.filename == __file__


@pytest.mark.parametrize("case", _FOLLOWED)
def test_a_hint_that_is_followed_is_silent(case) -> None:
  with warnings.catch_warnings():
    warnings.simplefilter("error")
    program = lower_function(_hinted(f"followed_{case}", *_FOLLOWED[case]))
  assert not any(n.op == ProgramOp.FOR for n in walk_program(main_proc(program)))


@pytest.mark.parametrize("combine", ["add", "set"])
def test_a_hinted_scatter_writes_out_runtime_updates_in_order(combine, isolated_cache) -> None:
  def make_bump(mode: str) -> sc.Function:
    @sc.function
    def bump(x: Annotated[sc.VectorXd, 4], i: _Indices, u: sc.Vector2d):
      return sc.scatter(x, i, u, combine=combine, mode=mode).scalar()

    return bump

  x = np.array([3.0, 1e16, 5.0, 6.0])
  u = np.array([-1e16, 1.0])
  with warnings.catch_warnings():
    warnings.simplefilter("error")
    for mode, cases in (("promise_in_bounds", ([1, 1], [1, 3])), ("fill", ([1, 1], [-1, 1], [1, 4], [-1, 4]))):
      fn = make_bump(mode)
      assert all(n.op != ProgramOp.FOR for n in walk_program(main_proc(lower_function(fn))))
      for i in np.array(cases, dtype=np.int64):
        valid = (i >= 0) & (i < x.size)
        expected = x.copy()
        if combine == "add":
          np.add.at(expected, i[valid], u[valid])
        else:
          np.put(expected, i[valid], u[valid])
        np.testing.assert_array_equal(fn(x, i, u), expected)


def test_a_hinted_scatter_writes_out_updates_after_a_runtime_loop(isolated_cache) -> None:
  @sc.function
  def bump(x: sc.Vector3d, i: _Indices, u: sc.Vector2d):
    return sc.index_add(shrink(x), i, u).scalar()

  stages = {}
  with pytest.warns(UserWarning, match=r"sc\.while_loop.*halve"):
    lower_function(bump, observe_range=stages.__setitem__)
  assert not any(is_update(n) and n.args[3:] for n in toposort(stages["schedule"]))

  x = np.arange(1.0, 4.0)
  i, u = np.array([1, 1], dtype=np.int64), np.array([2.0, 3.0])
  expected = _halved(x)
  np.add.at(expected, i, u)
  with pytest.warns(UserWarning, match=r"sc\.while_loop.*halve"):
    np.testing.assert_array_equal(bump(x, i, u), expected)


def test_a_hinted_scatter_writes_out_the_reduction_for_one_update(isolated_cache) -> None:
  @sc.function
  def bump(x: sc.Vector3d, i: _Index, u: sc.Vector2d):
    return sc.index_add(x, i, u @ u).scalar()

  with warnings.catch_warnings():
    warnings.simplefilter("error")
    assert all(n.op != ProgramOp.FOR for n in walk_program(main_proc(lower_function(bump))))
    np.testing.assert_array_equal(bump(np.array([1.0, 2.0, 3.0]), np.array(1, dtype=np.int64), np.array([2.0, 3.0])), [1.0, 15.0, 3.0])


def test_a_hinted_scatter_keeps_combined_values_at_indices_folded_during_lowering(isolated_cache) -> None:
  @sc.function
  def bump(x: sc.Vector4d, i: _Indices, u: sc.Vector2d):
    place = sc.const([1, 1], dtype=sc.dtypes.int64)
    j = sc.where(i > 9, place, place)
    return sc.scatter(sc.scatter(x, i, u), j, 2 * u).scalar()

  x, i, u = np.array([3.0, 5.0, 7.0, 9.0]), np.array([1, 3], dtype=np.int64), np.array([2.0, 3.0])
  expected = x.copy()
  np.add.at(expected, i, u)
  np.add.at(expected, [1, 1], 2 * u)
  np.testing.assert_array_equal(bump(x, i, u), expected)


def test_hinted_scatter_code_size_does_not_multiply_base_and_update_sizes() -> None:
  def source_size(size: int) -> int:
    @sc.function
    def bump(x: Annotated[sc.VectorXd, size], i: Annotated[sc.DenseTensor, sc.TensorType((size,), sc.dtypes.int64)], u: Annotated[sc.VectorXd, size]):
      return sc.scatter(x, i, u).scalar()

    with warnings.catch_warnings():
      warnings.simplefilter("error")
      return len(render_c_source(bump, vector_width=1))

  assert source_size(64) <= 10 * source_size(8)


def test_a_block_hint_in_the_same_function_wins_silently() -> None:
  fn = _hinted("block_wins", lambda x: 2 * (x * x.sum()).block(), (sc.Vector3d,))
  with warnings.catch_warnings():
    warnings.simplefilter("error")
    assert "for (long long" in render_c_source(fn, vector_width=1)


def test_a_hint_is_reported_when_compiling_and_not_at_each_call(isolated_cache) -> None:
  fn = _hinted("refused_once", *_REFUSED["while"][:2])
  x = np.array([1.0, 2.0, 3.0])
  with pytest.warns(UserWarning) as caught:
    warnings.simplefilter("always")
    for scale in (1.0, 2.0, 3.0):
      np.testing.assert_array_equal(fn(scale * x), 2 * _halved(scale * x))
  assert len(caught) == 1


@pytest.mark.parametrize("through_sparse", [False, True])
def test_a_hinted_function_whose_merged_loops_leave_gaps_is_written_out(through_sparse, isolated_cache) -> None:
  """The derivative of a mapped call fills blocks of a larger matrix, whose other entries nothing in the body writes."""

  @sc.function(f"gaps_{through_sparse}")
  def rows(q: Annotated[sc.MatrixXd, (2, 3)]):
    y = sc.vmap(sc.custom_derivative(middle, jvp=same_tangent), 2)(q)
    outputs = sc.concat([y.sin().ravel(), (y * q).ravel()])
    jacobian = sc.to_dense(sc.sparse_jacobian(outputs, q)) if through_sparse else sc.jacobian(outputs, q)
    return jacobian.scalar()

  q = np.arange(6.0).reshape(2, 3) / 5 + 0.1
  y = q * np.array([0, 1, 0])
  with warnings.catch_warnings():
    warnings.simplefilter("error")
    assert "for (long long" not in render_c_source(rows, vector_width=1)
  np.testing.assert_allclose(rows(q), np.concatenate([np.diag(np.cos(y).ravel()), np.diag((q + y).ravel())]), rtol=1e-14)
