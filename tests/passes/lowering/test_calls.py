"""Call invocations keep sibling outputs and custom-rule residuals together."""

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
from scaly.function.concrete import ConcreteFunction
from scaly.function.model import as_concrete
from scaly.function.sugar import _loop_node, _mapped_call
from scaly.ir.program import ProgramOp, walk_program
from scaly.ir.types import CanonicalPattern, SparsityPattern
from scaly.passes.lowering import lower_function, main_proc


def _lowered_main(fun):
  stages = {}
  lower_function(fun, observe=lambda phase, program: stages.setdefault(phase, program))
  return main_proc(stages["lowered"])


@pytest.mark.parametrize("length", [0, 5])
def test_multi_output_map_uses_one_loop_and_matches_numpy(length) -> None:
  @sc.function(sc.arg("x", 2), sc.arg("p", ()))
  def pair(x, p):
    return x.sin() + p, x * x, x.sum() * p

  @sc.function(sc.arg("xs", 2 * length + 1), sc.arg("p", ()))
  def outer(xs: sc.Expr, p: sc.Expr):
    a, _, b = sc.vmap(pair, length)(sc.window(xs, 1, 2), sc.broadcast(p))
    return b, a, b

  xs, p = np.linspace(-0.8, 0.9, 2 * length + 1), np.array(1.3)
  b, a, again = outer(xs, p)
  rows = xs[1:].reshape(length, 2)
  np.testing.assert_allclose(a, np.sin(rows) + p)
  np.testing.assert_allclose(b, rows.sum(axis=1) * p)
  np.testing.assert_array_equal(again, b)
  nodes = walk_program(_lowered_main(outer))
  calls = [node for node in nodes if node.op == ProgramOp.CALL]
  assert len(calls) == int(length > 0)
  if calls:
    assert calls[0].attrs["n_out"] == 3
    assert [arg.op for arg in calls[0].args[2:]] == [ProgramOp.VIEW, ProgramOp.BUFFER, ProgramOp.VIEW]


@pytest.mark.parametrize("mapped", [False, True])
def test_custom_rule_residual_shares_its_primal_invocation(mapped) -> None:
  @sc.function(sc.arg("x", ()))
  def square(x):
    return x * x

  @sc.function()
  def fwd(x):
    return x * x, sc.stack([x, 2.0 * x])

  @sc.function()
  def bwd(residual, cotangent):
    return residual[1] * cotangent

  callee = as_concrete(sc.custom_derivative(square, fwd=fwd, bwd=bwd))
  length = 5 if mapped else 1
  x = sc.sym("x", length if mapped else ())
  if mapped:
    primal, residual = (_mapped_call(callee, length, [(x, 0, 1)], i) for i in range(2))
  else:
    primal, residual = callee._call((x,))
  fn = ConcreteFunction._from_exprs("residual_siblings", [x], [primal, residual], ["x"], ["value", "residual"])
  values = np.linspace(-0.7, 1.1, length) if mapped else np.array(0.3)
  y, res = fn(values)
  np.testing.assert_allclose(y, values * values)
  expected = np.stack([values, 2.0 * values], axis=-1)
  np.testing.assert_allclose(res, expected.reshape(res.shape))
  calls = [node for node in walk_program(_lowered_main(fn)) if node.op == ProgramOp.CALL]
  assert len(calls) == 1
  assert calls[0].attrs["n_out"] == 2


@pytest.mark.parametrize("carried", [False, True])
def test_loop_residuals_precede_the_count_and_trajectories(carried) -> None:
  @sc.function(sc.arg("x", ()))
  def square(x):
    return x * x

  @sc.function()
  def fwd(x):
    return x * x, sc.stack([x, 2.0 * x])

  @sc.function()
  def bwd(residual, cotangent):
    return residual[1] * cotangent

  callee = as_concrete(sc.custom_derivative(square, fwd=fwd, bwd=bwd))
  x = sc.sym("x", () if carried else 3)
  attrs = {
    "n_carry": int(carried),
    "length": 3,
    "starts": () if carried else (0,),
    "strides": () if carried else (1,),
    "index": False,
    "reverse": False,
    "in_place": (),
  }
  primal, residual, count = (_loop_node(callee, None, (x,), attrs, i).with_lowering("block") for i in range(3))
  results = [primal, residual, count.cast(sc.dtypes.float64)]
  if carried:
    results.append(_loop_node(callee, None, (x,), attrs, 3))
  else:
    results += [sc.jvp(residual, x, sc.const(np.ones(3))), sc.vjp((residual,), (x,), (sc.const(np.ones(6)),))[0]]
  fn = ConcreteFunction._from_exprs("loop_residuals", [x], results, ["x"], [f"y{i}" for i in range(len(results))])
  entering = np.array([0.7, 0.7**2, 0.7**4]) if carried else np.array([0.7, 0.8, 0.9])
  result = fn(np.array(0.7) if carried else entering)
  np.testing.assert_allclose(result[0], entering[-1] ** 2 if carried else entering**2)
  np.testing.assert_allclose(result[1], np.stack([entering, 2 * entering], axis=-1).reshape(-1))
  assert result[2] == 3
  if carried:
    np.testing.assert_allclose(result[3], entering)

    @sc.function(sc.arg("x", ()), outputs=sc.arg("go", sc.TensorType((), sc.dtypes.bool_)))
    def positive(x):
      return x > 0

    @sc.function(sc.arg("x", ()))
    def counted_custom_loop(x):
      final, count = sc.while_loop(positive, callee, x, max_iter=3)
      return final, count.cast(sc.dtypes.float64)

    final, count = counted_custom_loop(np.array(0.7))
    np.testing.assert_allclose(final, entering[-1] ** 2)
    assert count == 3
  else:
    np.testing.assert_array_equal(result[3], np.tile([1.0, 2.0], 3))
    np.testing.assert_array_equal(result[4], np.full(3, 3.0))
  assert sc.jacobian_sparsity(residual, x).nnz == 6
  assert sum(node.op == ProgramOp.CALL and node.attrs["callee"] == callee.name for node in walk_program(_lowered_main(fn))) == 1


def test_different_map_layouts_are_distinct_invocations() -> None:
  @sc.function(sc.arg("x", 2))
  def pair(x):
    return x.sin(), x.sum()

  @sc.function(sc.arg("xs", 9))
  def outer(xs: sc.Expr):
    a, b = sc.vmap(pair, 3)(sc.window(xs, 0, 2))
    c, d = sc.vmap(pair, 3)(sc.window(xs, 1, 2))
    e, f = sc.vmap(pair, 3)(sc.window(xs, 0, 3))
    g, h = sc.vmap(pair, 2)(sc.window(xs, 0, 2))
    return a, b, c, d, e, f, g, h

  values = np.linspace(-0.8, 1.3, 9)
  got = outer(values)
  for i, (start, stride, length) in enumerate(((0, 2, 3), (1, 2, 3), (0, 3, 3), (0, 2, 2))):
    rows = np.stack([values[start + k * stride : start + k * stride + 2] for k in range(length)])
    np.testing.assert_allclose(got[2 * i], np.sin(rows))
    np.testing.assert_allclose(got[2 * i + 1], rows.sum(axis=1))
  assert sum(node.op == ProgramOp.CALL for node in walk_program(_lowered_main(outer))) == 4


_ROUND_TRIP_PATTERN = CanonicalPattern((2, 3), (0, 0, 1), (0, 2, 1))


@pytest.mark.parametrize(
  "arg_type, round_trip",
  [
    (4, lambda x: x.reshape((2, 2)).reshape(4)),
    (sc.TensorType((2, 3), pattern=_ROUND_TRIP_PATTERN), lambda x: sc.pack(sc.values(x), _ROUND_TRIP_PATTERN)),
    (3, lambda x: sc.values(sc.pack(x, _ROUND_TRIP_PATTERN).reshape((2, 3)))),
  ],
  ids=["reshape", "pack", "values"],
)
def test_round_trip_argument_shares_one_invocation(arg_type, round_trip) -> None:
  @sc.function(sc.arg("x", arg_type))
  def callee(x):
    return (x * x).block()

  @sc.function(sc.arg("x", arg_type))
  def outer(x):
    return callee(x) + callee(round_trip(x))

  assert sum(node.op == ProgramOp.CALL for node in walk_program(_lowered_main(outer))) == 1


@pytest.mark.parametrize("length", [None, 0, 5])
def test_sparse_siblings_preserve_each_declared_layout(length) -> None:
  pattern = CanonicalPattern((3, 4), (0, 0, 1, 2, 2), (0, 3, 1, 0, 2))
  short = CanonicalPattern((2, 4), (0, 0, 1), (0, 3, 1))
  short_layout = SparsityPattern(short.shape, (0, 1, 0), (3, 1, 0))
  wide_type, short_type = sc.TensorType(pattern.shape, pattern=pattern), sc.TensorType(short.shape, pattern=short)

  @sc.function(
    sc.arg("x", wide_type, layout="csc"),
    outputs=sc.group(sc.arg("wide", wide_type, layout="csc"), sc.arg("unused", pattern.shape), sc.arg("short", short_type, layout=short_layout)),
  )
  def stage(x):
    dense = sc.to_dense(x)
    return (2.0 * x).block(), dense, sc.from_dense(dense[:2, :].sin(), short).block()

  shape = pattern.shape if length is None else (length, *pattern.shape)

  @sc.function(sc.arg("xs", sc.TensorType(shape, pattern=pattern), layout="csr"))
  def outer(xs):
    a, _, b = stage(xs) if length is None else sc.vmap(stage, length)(xs)
    return b, a

  count = 1 if length is None else length
  data = np.linspace(-0.9, 1.2, count * pattern.nnz)
  coords = (
    (pattern.rows, pattern.cols)
    if length is None
    else (np.repeat(np.arange(count), pattern.nnz), np.tile(pattern.rows, count), np.tile(pattern.cols, count))
  )
  source = sparse.coo_array((data, coords), shape=shape)
  b, a = outer(source)
  expected = source.toarray()
  np.testing.assert_allclose(a.toarray(), 2.0 * expected)
  np.testing.assert_allclose(b.toarray(), np.sin(expected[..., :2, :]))
  calls = [node for node in walk_program(_lowered_main(outer)) if node.op == ProgramOp.CALL]
  assert len(calls) == int(length != 0)
  if calls:
    assert calls[0].attrs["n_out"] == 3


def _static_scan(step, length, hint="auto", *, reverse=False, trip=None):
  x = sc.sym("x", as_concrete(step).inputs[0].shape)
  c, _ = sc.scan(step, x, length=length, reverse=reverse, trip=trip)
  return ConcreteFunction._from_exprs("static_scan", [x], [c.with_lowering(hint)], ["x"], ["y"])


def _has_carried_loop(fun):
  return any(n.op == ProgramOp.FOR and n.args[0].attrs.get("carried") for n in walk_program(_lowered_main(fun)))


def test_static_loop_budget_boundary_and_scalar_override(monkeypatch) -> None:
  from scaly.passes.lowering import calls

  @sc.function(sc.arg("c", ()))
  def step(c):
    return c * 1.25 + 0.1

  raw = _lowered_main(step)
  work = calls._loop_cost(raw, {})
  assert work is not None and work[0] > 0 and not work[1]
  cost = work[0]
  monkeypatch.setattr(calls, "STATIC_LOOP_BUDGET", 3 * cost)
  assert not _has_carried_loop(_static_scan(step, 3))
  assert _has_carried_loop(_static_scan(step, 4))
  assert not _has_carried_loop(_static_scan(step, 4, "scalar"))
  assert _has_carried_loop(_static_scan(step, 1, "block"))
  assert _has_carried_loop(_static_scan(step, 1, "opaque"))
  assert _has_carried_loop(_static_scan(step, 1, "scalar", trip=sc.const(np.int64(1))))


def test_budget_counts_all_solve_rhs_and_nested_loop_iterations() -> None:
  from scaly.ir import program as p
  from scaly.passes.lowering.calls import _loop_cost

  rhs = p.buffer("rhs", sc.dtypes.float64, (100, 8))
  solve = p.proc("solve", [rhs], [p.for_(p.range_("row", 0, 8), [p.store(p.view(rhs, [p.var("row")]), p.const_float(1.0))])])
  many_rhs = p.proc(
    "many_rhs",
    [rhs],
    [p.for_(p.range_("seed", 0, 100), [p.call("solve", [rhs])])],
  )
  assert _loop_cost(solve, {}) == (8, False)
  assert _loop_cost(many_rhs, {"solve": solve}) == (800, False)


@pytest.mark.parametrize("reverse", [False, True])
def test_unrolling_preserves_reduction_order_bitwise(reverse) -> None:
  @sc.function(sc.arg("c", 3))
  def step(c):
    return sc.stack([c.sum(), c[1] * 0.5, c[2] + 0.125])

  expanded = _static_scan(step, 5, "scalar", reverse=reverse)
  rolled = _static_scan(step, 5, "block", reverse=reverse)
  for x in (np.array([1e16, 1.0, -1e16]), np.array([0.1, -0.2, 0.3]), np.array([-0.0, 0.0, -0.0])):
    assert expanded(x).tobytes() == rolled(x).tobytes()


@pytest.mark.default_lowering("Range IR scalarizes and folds known zeros with #560")
def test_small_static_triangle_folds_masked_terms() -> None:
  from scaly.codegen import render_c_source

  @sc.function(sc.arg("c", 4), sc.arg("j", sc.TensorType((), sc.dtypes.int64)))
  def step(c, j):
    return c + sc.where(sc.const(np.arange(4, dtype=np.int64)) < j, c.sin(), 0.0)

  x = sc.sym("x", 4)
  y, _ = sc.scan(step, x, length=3, index=True)
  expanded = ConcreteFunction._from_exprs("triangle", [x], [y], ["x"], ["y"])
  rolled = ConcreteFunction._from_exprs("triangle", [x], [y.block()], ["x"], ["y"])
  assert not _has_carried_loop(expanded)
  source = render_c_source(expanded)
  assert " ? " not in source and "i_loop" not in source
  assert source.count("sin(") == 3
  for v in (np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.1, 0.2, -0.0, -0.0])):
    assert expanded(v).tobytes() == rolled(v).tobytes()


def test_nested_scan_work_is_included_in_outer_budget() -> None:
  @sc.function(sc.arg("c", 8))
  def rhs(c):
    return c.sin() + c

  @sc.function(sc.arg("c", 8))
  def solve_many(c):
    value, _ = sc.scan(rhs, c, length=100)
    return value

  auto = _static_scan(solve_many, 2)
  assert _has_carried_loop(auto)
  x = np.linspace(-0.1, 0.1, 8)
  np.testing.assert_array_equal(auto(x), _static_scan(solve_many, 2, "block")(x))


def test_condition_and_narrow_store_prevent_expansion() -> None:
  @sc.function(sc.arg("c", ()))
  def step(c):
    return (c.cast(sc.dtypes.float32) + sc.const(np.float32(0.1))).cast(sc.dtypes.float64)

  assert _has_carried_loop(_static_scan(step, 2, "scalar"))

  @sc.function(sc.arg("c", ()))
  def cond(c):
    return c < 2.0

  x = sc.sym("x")
  y, _ = sc.while_loop(cond, step, x, max_iter=2)
  fn = ConcreteFunction._from_exprs("conditional", [x], [y.scalar()], ["x"], ["y"])
  assert _has_carried_loop(fn)


@pytest.mark.parametrize("hints", [("scalar", "block"), ("auto", "scalar")])
def test_duplicate_loop_results_share_storage_and_hints(hints) -> None:
  @sc.function(sc.arg("c", ()))
  def step(c):
    return c * 1.25 + 0.1

  x = sc.sym("x")
  y, _ = sc.scan(step, x, length=3)
  fn = ConcreteFunction._from_exprs("duplicate_loop", [x], [y.with_lowering(h) for h in hints], ["x"], ["a", "b"])
  assert _has_carried_loop(fn) == ("block" in hints)
  a, b = fn(np.array(0.3))
  assert a.tobytes() == b.tobytes()


def test_static_loop_preserves_a_block_callee_boundary() -> None:
  @sc.function(sc.arg("c", ()))
  def blocked(c):
    return (c + 1.0).block()

  assert _has_carried_loop(_static_scan(blocked, 2))
  assert _has_carried_loop(_static_scan(blocked, 2, "scalar"))


def test_static_scan_keeps_cached_sparse_reorders_initialized(tmp_path, monkeypatch) -> None:
  monkeypatch.setenv("SCALY_CACHE_DIR", str(tmp_path))
  type_ = sc.TensorType((2, 2), pattern=CanonicalPattern((2, 2), (0, 0, 1), (0, 1, 0)))

  @sc.function(sc.arg("a", type_, layout="csr"), outputs=sc.arg("an", type_, layout="csr"))
  def double(a):
    return a * 2.0

  @sc.function(sc.arg("a", type_, layout="csc"))
  def f(a):
    y, _ = sc.scan(double, a, length=2)
    return sc.to_dense(y), sc.to_dense(double(a))

  got = f(sparse.csc_array([[1.0, 2.0], [5.0, 0.0]]))
  np.testing.assert_array_equal(got[0], [[4.0, 8.0], [20.0, 0.0]])
  np.testing.assert_array_equal(got[1], [[2.0, 4.0], [10.0, 0.0]])


@pytest.mark.parametrize("size", [1, 3])
@pytest.mark.parametrize("reverse", [False, True])
def test_unrolled_trajectory_writes_its_mutable_storage(size, reverse, tmp_path, monkeypatch) -> None:
  from scaly.function.sugar import _loop_node

  monkeypatch.setenv("SCALY_CACHE_DIR", str(tmp_path))

  @sc.function(sc.arg("c", size))
  def double(c):
    return c * 2.0

  x = sc.sym("x", size)
  attrs = {"n_carry": 1, "length": 3, "starts": (), "strides": (), "index": False, "reverse": reverse, "in_place": ()}
  y = _loop_node(as_concrete(double), None, (x,), attrs, 2)
  fn = ConcreteFunction._from_exprs("odd_trajectory", [x], [y], ["x"], ["trajectory"])
  x0 = np.arange(1.0, size + 1)
  values = np.stack([x0, 2 * x0, 4 * x0])
  np.testing.assert_array_equal(fn(x0).reshape((3, size)), values[::-1] if reverse else values)


def test_unrolled_index_arithmetic_preserves_nan_and_zero_bits(tmp_path, monkeypatch) -> None:
  monkeypatch.setenv("SCALY_CACHE_DIR", str(tmp_path))

  @sc.function(sc.arg("c", 4), sc.arg("j", sc.TensorType((), sc.dtypes.int64)))
  def step(c, j):
    return c * j.cast(sc.dtypes.float64) + 1.0

  x = sc.sym("x", 4)
  y, _ = sc.scan(step, x, length=2, index=True)
  expanded = ConcreteFunction._from_exprs("index_special", [x], [y], ["x"], ["y"])
  rolled = ConcreteFunction._from_exprs("index_special", [x], [y.block()], ["x"], ["y"])
  v = np.array([np.nan, np.inf, -np.inf, -0.0])
  assert expanded(v).tobytes() == rolled(v).tobytes()


def test_static_loop_budget_includes_the_step_index_store(monkeypatch) -> None:
  from scaly.passes.lowering import calls

  @sc.function(sc.arg("c", ()), sc.arg("j", sc.TensorType((), sc.dtypes.int64)))
  def step(c, j):
    return c + j.cast(sc.dtypes.float64)

  work = calls._loop_cost(_lowered_main(step), {})
  assert work is not None
  cost = work[0]
  monkeypatch.setattr(calls, "STATIC_LOOP_BUDGET", 2 * cost)
  x = sc.sym("x")
  y, _ = sc.scan(step, x, length=2, index=True)
  fn = ConcreteFunction._from_exprs("wrapper_budget", [x], [y], ["x"], ["y"])
  assert _has_carried_loop(fn)


def _generated_code(fn) -> str:
  """The generated functions of ``fn``'s C source, without the preamble's lane helpers."""
  from scaly.codegen import render_c_source

  return render_c_source(fn).split('extern "C" {', 1)[1]


def _spd(n):
  rng = np.random.default_rng(n)
  m = rng.standard_normal((n, n))
  return m @ m.T + n * np.eye(n)


@pytest.mark.parametrize("n", [pytest.param(6, marks=pytest.mark.default_lowering("Range IR unrolls within the budget with #560")), 7])
def test_dense_factorization_unrolls_its_triangle_within_the_budget(n, tmp_path, monkeypatch) -> None:
  monkeypatch.setenv("SCALY_CACHE_DIR", str(tmp_path))

  @sc.function(sc.arg("A", (n, n)), sc.arg("b", (n, 1)))
  def factor_and_solve(A, b):
    L, status = sc.linalg.cholesky(A)
    x, solved = sc.linalg.solve(A, b, assume="pos")
    return L, status, x, solved

  A, b = _spd(n), np.linspace(-1.0, 1.0, n)[:, None]
  L, status, x, solved = factor_and_solve(A, b)
  np.testing.assert_allclose(np.tril(L), np.linalg.cholesky(A), rtol=1e-13, atol=1e-13)
  np.testing.assert_allclose(x, np.linalg.solve(A, b), rtol=1e-12)
  assert int(status) == int(solved) == 0
  # The budget charges each operation of the factor once, however often the loops move its values.
  assert ("for (" in _generated_code(factor_and_solve)) == (n > 6)


_COUNTS = np.array([2, 0, 3, 1], dtype=np.int64)
_STARTS = np.array([0, 2, 2, 5], dtype=np.int64)
_ROWS = np.array([3, 1, 0, 2, 3, 0], dtype=np.int64)
_DEST = np.array([1, 0, 3, 3, 2, 1], dtype=np.int64)
_FLIP = np.array([True, False, False, True])


def _table_driven(scale: float = 1.0, flips: np.ndarray = _FLIP):
  """A column loop shaped like a sparse factorization: trip counts, gathers and scatters from constant tables."""

  @sc.function(sc.arg("acc", 4), sc.arg("k", sc.TensorType((), sc.dtypes.int64)), sc.arg("x", 4), sc.arg("start", sc.TensorType((), sc.dtypes.int64)))
  def entry(acc, k, x, start):
    e = start + k
    return sc.scatter(acc, sc.gather(sc.const(_DEST), e), sc.gather(x, sc.gather(sc.const(_ROWS), e)).sin() * scale)

  @sc.function(sc.arg("w", 4))
  def flip(w):
    return -w.cos()

  @sc.function(sc.arg("w", 4))
  def keep(w):
    return w * 0.5

  @sc.function(sc.arg("w", 4), sc.arg("j", sc.TensorType((), sc.dtypes.int64)), sc.arg("x", 4))
  def column(w, j, x):
    trip = sc.gather(sc.const(_COUNTS), j)
    w, _ = sc.scan(entry, w, (sc.broadcast(x), sc.broadcast(sc.gather(sc.const(_STARTS), j))), length=3, trip=trip, index=True)
    return sc.cond(sc.gather(sc.const(flips), j), (keep, flip), w)

  @sc.function(sc.arg("x", 4))
  def columns(x):
    w, _ = sc.scan(column, sc.const(np.zeros(4)), (sc.broadcast(x),), length=4, index=True)
    return w

  return columns


def _table_driven_reference(x, scale=1.0, flips=_FLIP):
  w = np.zeros(4)
  for j in range(4):
    for e in range(_STARTS[j], _STARTS[j] + _COUNTS[j]):
      w[_DEST[e]] += np.sin(x[_ROWS[e]]) * scale
    w = -np.cos(w) if flips[j] else w * 0.5
  return w


@pytest.mark.default_lowering("Range IR unrolls within the budget with #560")
def test_table_driven_nest_goes_straight_line_and_keeps_the_taken_branch(tmp_path, monkeypatch) -> None:
  from scaly.passes.lowering import calls

  monkeypatch.setenv("SCALY_CACHE_DIR", str(tmp_path))
  x = np.array([0.3, -0.7, 1.1, 0.2])
  fn = _table_driven()
  np.testing.assert_allclose(fn(x), _table_driven_reference(x), rtol=1e-14)
  source = _generated_code(fn)
  assert "for (" not in source and "static const" not in source
  assert source.count("sin(") == len(np.unique(_ROWS)) and "cos(" in source
  kept = _table_driven(flips=np.zeros(4, dtype=bool))
  np.testing.assert_allclose(kept(x), _table_driven_reference(x, flips=np.zeros(4, dtype=bool)), rtol=1e-14)
  assert "cos(" not in _generated_code(kept)
  monkeypatch.setattr(calls, "STATIC_LOOP_BUDGET", 8)
  rolled = _table_driven(scale=2.0)
  assert "for (" in _generated_code(rolled)
  np.testing.assert_allclose(rolled(x), _table_driven_reference(x, 2.0), rtol=1e-14)


def test_step_dependent_expansion_charges_trips_and_constant_results() -> None:
  @sc.function(sc.arg("empty", (0,)))
  def noop(empty):
    return empty

  @sc.function(sc.arg("empty", (0,)), sc.arg("j", sc.TensorType((), sc.dtypes.int64)))
  def idle(empty, j):
    (result, _) = sc.scan(noop, empty, length=70_000, trip=sc.gather(sc.const(np.array([69_999, 70_000], dtype=np.int64)), j))
    return result

  # Nothing it computes reaches the C, but its trips exceed the interpreter's work limit.
  x = sc.sym("x", (0,))
  y, _ = sc.scan(idle, x, length=2, index=True)
  assert _has_carried_loop(ConcreteFunction._from_exprs("idle_trips", [x], [y], ["x"], ["y"]))

  @sc.function(sc.arg("i", sc.TensorType((), sc.dtypes.int64)))
  def increment(i):
    return i + 1

  @sc.function(sc.arg("i", sc.TensorType((), sc.dtypes.int64)), sc.arg("j", sc.TensorType((), sc.dtypes.int64)))
  def count(i, j):
    i, _ = sc.scan(increment, i, length=2, trip=j % 2)
    return i, i

  # Every stacked output is a constant, and each still costs a store in the C.
  i = sc.sym("i", dtype=sc.dtypes.int64)
  for length, rolled in ((200, False), (300, True)):
    _, (ys,) = sc.scan(count, sc.const(np.int64(0)) + i * 0, length=length, index=True)
    assert _has_carried_loop(ConcreteFunction._from_exprs("constant_results", [i], [ys], ["i"], ["ys"])) == rolled


@pytest.mark.parametrize("step_dependent", [True, False], ids=["step-dependent", "fixed-trip"])
def test_an_expression_nested_in_one_store_costs_each_operation(step_dependent: bool) -> None:
  """A step that stores one value costs every operation of it: 90 steps of 20 sines each stay a loop."""

  @sc.function(sc.arg("c", ()))
  def keep(c):
    return c

  @sc.function(sc.arg("x", ()), sc.arg("j", sc.TensorType((), sc.dtypes.int64)))
  def step(x, j):
    if step_dependent:
      x, _ = sc.scan(keep, x, length=2, trip=j % 2)
    for _ in range(20):
      x = x.sin()
    return x

  x = sc.sym("x")
  for length, rolled in ((2, False), (90, True)):
    y, _ = sc.scan(step, x, length=length, index=True)
    assert _has_carried_loop(ConcreteFunction._from_exprs("sines", [x], [y], ["x"], ["y"])) == rolled


def test_a_value_stored_into_many_results_costs_each_store() -> None:
  """The budget counts a value once, but each result it reaches is a store in the C."""

  @sc.function(sc.arg("c", ()))
  def keep(c):
    return c

  @sc.function(sc.arg("c", ()), sc.arg("j", sc.TensorType((), sc.dtypes.int64)))
  def step(c, j):
    c, _ = sc.scan(keep, c, length=2, trip=j % 2)
    return c, c

  x = sc.sym("x")
  for length, rolled in ((100, False), (300, True)):
    _, (ys,) = sc.scan(step, x, length=length, index=True)
    assert _has_carried_loop(ConcreteFunction._from_exprs("copies", [x], [ys], ["x"], ["ys"])) == rolled
