"""Demanded entries: a stored node is computed only at the entries its consumers read, against NumPy."""

from __future__ import annotations

from typing import Annotated
import math
from collections.abc import Callable

import numpy as np
import pytest

import scaly as sc
from scaly.ir.expr import _scatter_zero
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.passes.program._common import trip_count
from tests.passes.range.test_fusion import _function, _lowered, _privates, needs_cc

_INDEX = {
  ProgramOp.ADD: lambda a, b: a + b,
  ProgramOp.SUB: lambda a, b: a - b,
  ProgramOp.MUL: lambda a, b: a * b,
  ProgramOp.DIV: lambda a, b: a // b,
  ProgramOp.MOD: lambda a, b: a % b,
  ProgramOp.LT: lambda a, b: a < b,
  ProgramOp.LE: lambda a, b: a <= b,
  ProgramOp.AND: lambda a, b: a and b,
}


def _reads_only_written_entries(proc: ProgramNode) -> None:
  """Run the procedure's index arithmetic and assert that every load from a buffer it declares hits
  an entry an earlier store wrote, including loads a select discards."""
  inputs, written, tables = {b.attrs["name"] for b in proc.args[: proc.attrs["input_count"]]}, {}, {}

  def index(node: ProgramNode, env: dict[str, int]) -> int:
    if node.op == ProgramOp.CONST_INT:
      return node.attrs["value"]
    if node.op == ProgramOp.VAR:
      return env[node.attrs["name"]]
    if node.op == ProgramOp.LOAD:
      return tables[node.args[0].attrs["buffer"]][index(node.args[0].args[0], env)]
    if node.op == ProgramOp.SELECT:
      return index(node.args[1] if index(node.args[0], env) else node.args[2], env)
    return _INDEX[node.op](*(index(arg, env) for arg in node.args))

  def loads(node: ProgramNode, env: dict[str, int]) -> None:
    for n in walk_program(node):
      if n.op == ProgramOp.LOAD and (name := n.args[0].attrs["buffer"]) in written:
        assert written[name][index(n.args[0].args[0], env)], f"{name}[{index(n.args[0].args[0], env)}] is read before it is written"

  def run(statements, env: dict[str, int]) -> None:
    for stmt in statements:
      if stmt.op == ProgramOp.BUFFER and "values" in stmt.attrs:
        tables[stmt.attrs["name"]] = list(stmt.attrs["values"])
      elif stmt.op == ProgramOp.BUFFER and stmt.attrs["name"] not in inputs:
        written[stmt.attrs["name"]] = [False] * math.prod(stmt.attrs["shape"])
      elif stmt.op == ProgramOp.ASSIGN:
        loads(stmt.args[0], env)
        if stmt.dtype.is_integer:
          env[stmt.attrs["target"]] = index(stmt.args[0], env)
      elif stmt.op == ProgramOp.FOR:
        bounds = stmt.args[0].args
        for value in range(*(index(bound, env) for bound in bounds)):
          run(stmt.args[1:], {**env, stmt.args[0].attrs["name"]: value})
      elif stmt.op == ProgramOp.STORE:
        loads(stmt.args[1], env)
        written[stmt.args[0].attrs["buffer"]][index(stmt.args[0].args[0], env)] = True

  run(proc.args, {})


def _lowered_checked(fn: sc.Function) -> ProgramNode:
  proc = _lowered(fn)
  _reads_only_written_entries(proc)
  return proc


def _flops(proc: ProgramNode, op: ProgramOp) -> int:
  """How many floating-point ``op`` the procedure runs, each counted once per trip of its loops."""
  total, stack = 0, [(stmt, 1) for stmt in proc.args]
  while stack:
    node, trips = stack.pop()
    if node.op == ProgramOp.FOR:
      count = trip_count(node.args[0])
      assert count is not None
      stack.extend((arg, trips * count) for arg in node.args[1:])
    else:
      total += trips * sum(n.op == op and n.dtype.is_floating for n in walk_program(node))
  return total


def _check(fn: sc.Function, shapes: tuple[tuple[int, ...], ...], reference: Callable[..., np.ndarray]) -> None:
  rng = np.random.default_rng(75)
  values = tuple(rng.uniform(-1.0, 1.0, s) for s in shapes)
  np.testing.assert_allclose(fn(values), reference(*values), rtol=1e-13, atol=1e-14)


@needs_cc
def test_a_product_read_through_a_gather_computes_only_the_gathered_entries() -> None:
  """A sparse derivative's recovery: products of seed vectors, transposed, gathered at their
  nonzeros. The products are computed at the 527 gathered entries of 984, as in devrush's race-car
  Hessian, and the sines they read only in the rows those entries use."""
  picks = np.sort(np.random.default_rng(984).choice(984, 527, replace=False))
  shapes = ((4, 246, 3), (3,))
  fn = _function("recover", shapes, lambda a, v: sc.gather((a.sin() @ v).T.reshape((984,)), picks))
  _check(fn, shapes, lambda a, v: (np.sin(a) @ v).T.reshape(-1)[picks])
  proc = _lowered_checked(fn)
  assert (_flops(proc, ProgramOp.MUL), _flops(proc, ProgramOp.SIN)) == (527 * 3, 527 * 3)


@needs_cc
@pytest.mark.parametrize(("read", "multiplies"), [(204, 204 * 32), (410, 2048 * 32)])
def test_a_product_of_two_matrices_narrows_through_a_table_at_a_tenth_of_its_entries(read: int, multiplies: int) -> None:
  """#427's measured threshold: a product of two matrices read through a table at a tenth of its
  entries or fewer computes each read entry alone, as one scalar dot, and at a fifth, where the
  study found the table slower, computes every entry."""
  picks = np.sort(np.random.default_rng(427).choice(2048, read, replace=False))
  shapes = ((32, 32), (32, 64))
  fn = _function(f"dots_{read}", shapes, lambda a, b: sc.gather((a @ b).reshape((2048,)), picks))
  _check(fn, shapes, lambda a, b: (a @ b).reshape(-1)[picks])
  proc = _lowered_checked(fn)
  assert _flops(proc, ProgramOp.MUL) == multiplies
  assert read == 410 or any(node.op == ProgramOp.ASSIGN for node in walk_program(proc))


@needs_cc
@pytest.mark.parametrize(("read", "sines"), [(4, 4), (30, 30)])
def test_an_elementwise_value_computes_the_union_of_two_table_reads(read: int, sines: int) -> None:
  """Two readers ask for the same entries in different orders, so each sine runs once."""
  picks = np.sort(np.random.default_rng(read).choice(100, read, replace=False))
  fn = _function(f"sines_{read}", ((100,),), lambda x: sc.gather(x.sin(), picks) + sc.gather(x.sin(), picks[::-1]))
  _check(fn, ((100,),), lambda x: np.sin(x)[picks] + np.sin(x)[picks[::-1]])
  assert _flops(_lowered_checked(fn), ProgramOp.SIN) == sines


_SCATTERED = np.array([1, 4, 5, 8, 9, 11])
_SEEDS = np.zeros((4, 6))
_SEEDS[0, 0], _SEEDS[1, 1], _SEEDS[3, 5] = 1.0, -2.5, 1.0
# Each family reads products of a 4 x 6 x 3 tensor and a 3-vector, 24 entries of three products each,
# through one movement and a gather, and must compute only the entries the gather reaches.
_FAMILIES = {
  "transpose": (
    lambda p, q: sc.gather(p.reshape((2, 2, 6)).transpose((2, 0, 1)), np.array([0, 5, 7, 23, 11])),
    lambda p, q: p.reshape(2, 2, 6).transpose(2, 0, 1).reshape(-1)[[0, 5, 7, 23, 11]],
    5,
  ),
  "slice": (lambda p, q: sc.gather(p[1:4:2, 1:], np.array([[0, 7], [5, 3]])), lambda p, q: p[1:4:2, 1:].reshape(-1)[[[0, 7], [5, 3]]], 4),
  "sum": (lambda p, q: sc.gather(p + q, np.array([2, 13, 21])), lambda p, q: (p + q).reshape(-1)[[2, 13, 21]], 6),
  "concatenation": (
    lambda p, q: sc.gather(sc.concat([p.reshape((24,)), q.T.reshape((24,))]), np.array([3, 30, 47])),
    lambda p, q: np.concatenate([p.reshape(-1), q.T.reshape(-1)])[[3, 30, 47]],
    3,
  ),
  "scatter": (
    lambda p, q: sc.gather(_scatter_zero(p.reshape((24,))[:6], _SCATTERED, 12), np.array([4, 0, 9])),
    lambda p, q: np.bincount(_SCATTERED, p.reshape(-1)[:6], 12)[[4, 0, 9]],
    2,
  ),
  "mostly-zero constant": (
    lambda p, q: sc.gather(sc.const(_SEEDS) * p, np.array([0, 7, 14])),
    lambda p, q: (_SEEDS * p).reshape(-1)[[0, 7, 14]],
    3,
  ),
}


@needs_cc
@pytest.mark.parametrize("family", sorted(_FAMILIES))
def test_a_gather_reaches_a_stored_product_through(family: str) -> None:
  """Devrush's rewrite families as reads: a gather through a transpose, a slice, a sum, a
  concatenation, a scatter or a product with a mostly-zero constant demands of the products only the
  entries it reaches, three multiplies each. The constant keeps one entry in eight, and the gather
  also picks a zero of it, which is still multiplied."""
  body, reference, demanded = _FAMILIES[family]
  shapes = ((4, 6, 3), (3,), (4, 6, 3), (3,))
  fn = _function(f"family_{family.replace(' ', '_').replace('-', '_')}", shapes, lambda a, v, b, w: body(a @ v, b @ w))
  _check(fn, shapes, lambda a, v, b, w: reference(a @ v, b @ w))
  assert _flops(_lowered_checked(fn), ProgramOp.MUL) - (3 if family == "mostly-zero constant" else 0) == 3 * demanded


@pytest.mark.xfail(strict=True, reason="#605: range propagation stages repeated static reads")
@needs_cc
def test_a_gather_that_repeats_entries_reads_a_sum_computed_once_per_entry() -> None:
  """Devrush's first guard: a gather that repeats entries does not distribute over a sum. The sum
  is stored and computed once at each entry read, which the gather then repeats."""
  picks = np.array([1, 1, 2, 3, 3, 3, 17])
  fn = _function("repeats", ((100,),), lambda x: sc.gather(x.sin() + x.cos(), picks))
  _check(fn, ((100,),), lambda x: (np.sin(x) + np.cos(x))[picks])
  proc = _lowered_checked(fn)
  assert (_flops(proc, ProgramOp.SIN), _flops(proc, ProgramOp.COS), _flops(proc, ProgramOp.ADD)) == (4, 4, 4)
  place = np.array([17, 3, 9, 1, 2, 11, 5])
  scattered = _function(
    "repeats_scattered", ((24,),), lambda x: sc.gather(_scatter_zero(x[:7].sin(), place, 24) + _scatter_zero(x[7:14].cos(), place[::-1], 24), picks)
  )
  _check(scattered, ((24,),), lambda x: (np.bincount(place, np.sin(x[:7]), 24) + np.bincount(place[::-1], np.cos(x[7:14]), 24))[picks])
  assert any(math.prod(buffer.attrs["shape"]) == 24 for buffer in _privates(_lowered_checked(scattered)))


@needs_cc
def test_a_computed_part_of_a_concatenation_runs_at_the_entries_read() -> None:
  """A gather of a concatenation computes the sine only at the positions the gather reads."""
  picks = np.array([0, 1, 3, 4, 5, 9, 13])
  fn = _function("joined", ((6,), (12,)), lambda a, b: sc.gather(sc.concat([(a * a).sin(), b]), picks))
  _check(fn, ((6,), (12,)), lambda a, b: np.concatenate([np.sin(a * a), b])[picks])
  proc = _lowered_checked(fn)
  loops = [stmt for stmt in proc.args if stmt.op == ProgramOp.FOR and any(n.op == ProgramOp.SIN for n in walk_program(stmt))]
  assert [trip_count(loop.args[0]) for loop in loops] == [5] and _flops(proc, ProgramOp.SIN) == 5


def _copies(x: sc.Expr) -> dict[str, sc.Expr]:
  s = x.sin()
  return {
    "transpose": s.T,
    "slice": s[1:, ::2],
    "gather": sc.gather(s.reshape((24,)), np.array([5, 3, 17, 0, 9, 2, 22, 11])),
    "concatenation": sc.concat([s.reshape((24,)), x.reshape((24,)) * 2.0]),
    "stack": sc.stack([s, x]),
  }


@needs_cc
@pytest.mark.parametrize("copy", ["transpose", "slice", "gather", "concatenation", "stack"])
def test_a_stored_copy_computes_only_the_entries_two_readers_use(copy: str) -> None:
  """A copy two gathers read is stored. Read along evenly spaced entries, it copies only those, and
  the sine under it is evaluated there alone."""
  first, second = np.array([0, 1, 2]), np.array([4, 5, 6])

  def body(x: sc.Expr) -> sc.Expr:
    stored = _copies(x)[copy]
    return sc.gather(stored, first) + sc.gather(stored, second)

  fn = _function(f"copy_{copy}", ((4, 6),), body)
  reached = {
    "transpose": np.arange(24).reshape(4, 6).T.reshape(-1),
    "slice": np.arange(24).reshape(4, 6)[1:, ::2].reshape(-1),
    "gather": np.array([5, 3, 17, 0, 9, 2, 22, 11]),
    "concatenation": np.arange(24),
    "stack": np.arange(24),
  }[copy][np.concatenate([first, second])]
  _check(fn, ((4, 6),), lambda x: (lambda s: s[first] + s[second])(_reference_copy(copy, x)))
  assert _flops(_lowered_checked(fn), ProgramOp.SIN) == len(np.unique(reached))


def _reference_copy(copy: str, x: np.ndarray) -> np.ndarray:
  s = np.sin(x)
  return {
    "transpose": s.T,
    "slice": s[1:, ::2],
    "gather": s.reshape(-1)[[5, 3, 17, 0, 9, 2, 22, 11]],
    "concatenation": np.concatenate([s.reshape(-1), x.reshape(-1) * 2.0]),
    "stack": np.stack([s, x]),
  }[copy].reshape(-1)


@needs_cc
def test_a_reduction_and_a_sum_of_scatters_compute_only_the_entries_read() -> None:
  """An axis reduction read at three of its rows sums only those rows, and a sum of two scatters
  read at three entries stores only the values landing there, zeroing the one entry the first
  scatter does not write."""
  rows, filled = np.array([1, 4, 6]), np.array([0, 1, 2])

  def body(x: sc.Expr, y: sc.Expr) -> sc.Expr:
    sums = sc.gather(x.sin().sum(axis=1), rows)
    scattered = _scatter_zero(y.cos(), np.arange(0, 12, 2), 12) + _scatter_zero(y.exp(), np.arange(1, 12, 2), 12)
    return sums + sc.gather(scattered, filled)

  fn = _function("reduce_scatter", ((8, 5), (6,)), body)
  _check(fn, ((8, 5), (6,)), lambda x, y: np.sin(x).sum(axis=1)[rows] + np.array([np.cos(y[0]), np.exp(y[0]), np.cos(y[1])]))
  proc = _lowered_checked(fn)
  assert (_flops(proc, ProgramOp.SIN), _flops(proc, ProgramOp.COS), _flops(proc, ProgramOp.EXP)) == (15, 2, 1)


@needs_cc
def test_a_gather_reads_scattered_values_from_their_source() -> None:
  """#427's example: a gather of a sum of two scatters, each read entry receiving one value, reads
  each value where it is computed. No buffer of the sum's size is formed, and only the three sines
  and three cosines that are read are computed."""
  place_a, place_b = np.array([0, 3, 7, 12, 13, 19]), np.array([1, 5, 8, 14, 17, 18])
  read = np.array([3, 14, 0, 13, 8, 1])

  @sc.function("assemble_scattered")
  def assemble(a: Annotated[sc.VectorXd, 6], b: Annotated[sc.VectorXd, 6]) -> Annotated[sc.VectorXd, 6, "out"]:
    dense = sc.scatter(sc.const(np.zeros(20)), place_a, a.sin(), combine="add") + sc.scatter(sc.const(np.zeros(20)), place_b, b.cos(), combine="add")
    return sc.gather(dense, read)

  def reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dense = np.zeros(20)
    dense[place_a] += np.sin(a)
    dense[place_b] += np.cos(b)
    return dense[read]

  rng = np.random.default_rng(427)
  a, b = rng.uniform(-1.0, 1.0, 6), rng.uniform(-1.0, 1.0, 6)
  np.testing.assert_allclose(assemble(a, b), reference(a, b), rtol=1e-13, atol=1e-14)
  proc = _lowered_checked(assemble)
  assert all(math.prod(buffer.attrs["shape"]) < 20 for buffer in _privates(proc))
  assert (_flops(proc, ProgramOp.SIN), _flops(proc, ProgramOp.COS)) == (3, 3)


@needs_cc
def test_a_gathered_scatter_stores_values_computed_only_where_they_are_read() -> None:
  """A product stored under a scatter that a gather reads in place is computed at the rows whose
  values land on a read entry, three of six, as a gather of the product would compute them."""
  place_a, place_b = np.array([0, 3, 7, 12, 13, 19]), np.array([1, 5, 8, 14, 17, 18])
  read, v = np.array([3, 14, 0, 13, 8, 1]), np.arange(1.0, 6.0)
  shapes = ((6, 5), (6, 5))
  fn = _function(
    "stored_values", shapes, lambda a, b: sc.gather(_scatter_zero(a @ sc.const(v), place_a, 20) + _scatter_zero(b.sum(axis=1), place_b, 20), read)
  )
  _check(fn, shapes, lambda a, b: (np.bincount(place_a, a @ v, 20) + np.bincount(place_b, b.sum(axis=1), 20))[read])
  assert _flops(_lowered_checked(fn), ProgramOp.MUL) == 3 * 5


@needs_cc
def test_a_scalar_product_no_entry_of_which_is_read_still_lowers() -> None:
  """A scalar product in a part that two selected concatenations never select is demanded nowhere
  and computed whole."""

  def body(a: sc.Expr, b: sc.Expr, c: sc.Expr) -> sc.Expr:
    joined = sc.concat([sc.stack([a @ b]), c])
    return sc.gather(joined, np.array([1, 2])) + sc.gather(joined, np.array([2, 3]))

  fn = _function("unread_scalar", ((3,), (3,), (4,)), body)
  _check(fn, ((3,), (3,), (4,)), lambda a, b, c: c[[0, 1]] + c[[1, 2]])
  _lowered_checked(fn)


@needs_cc
def test_a_narrowed_scatter_keeps_the_sign_of_zero() -> None:
  """A scatter that repeats an index nobody reads still adds into zeros where it stores one value,
  so a negative zero comes out positive, as from the whole scatter."""
  fn = _function("signed_zero", ((3,),), lambda v: sc.gather(_scatter_zero(v, np.array([0, 2, 2]), 4), np.array([0])))
  assert not np.signbit(fn((np.array([-0.0, 1.0, 2.0]),))).any()
  _lowered_checked(fn)


@pytest.mark.parametrize(
  ("shapes", "body"),
  [
    (((1 << 24, 1), (1, 1 << 24)), lambda a, b: sc.gather(a + b, np.array([0]))),
    (((2, 1), (1, 1 << 40)), lambda a, b: sc.gather((a + b).sum(axis=1), np.array([0]))),
    (((1 << 40,), (1 << 40,)), lambda a, b: sc.gather(sc.concat([a, b]), np.array([0, 1 << 40]))),
    (((2,), (1,)), lambda a, b: sc.gather(_scatter_zero(a, np.array([0, (1 << 40) - 1]), 1 << 40), np.array([(1 << 40) - 1, 0]))),
    (((2,), (1,)), lambda a, b: sc.gather(_scatter_zero(a, np.array([0, (1 << 40) - 1]), 1 << 40).reshape((2, 1 << 39)).T, np.array([1, 0]))),
  ],
  ids=["broadcast", "reduction", "concatenation", "scattered", "scattered_transposed"],
)
def test_a_gather_from_a_huge_value_plans_no_work_in_proportion_to_it(shapes, body) -> None:
  """Demand of a value too large to track is the whole value, so a gather reading one of its entries
  lowers without allocating anything of its size."""
  _lowered(_function("huge", shapes, body))


@needs_cc
@pytest.mark.parametrize("mapped", [False, True])
def test_a_call_demands_only_the_lower_triangle_of_its_argument(mapped: bool) -> None:
  from scaly.passes.range import lower_function
  from tests.passes.range.counting import executed

  size = 8
  matrix = Annotated[sc.MatrixXd, (size, size)]
  triangle = np.tril_indices(size)
  positions = np.ravel_multi_index(triangle, (size, size))

  @sc.function
  def lower(x: matrix):
    return sc.gather(x.reshape((size * size,)), positions).sin().block()

  if mapped:
    fn = _function("mapped_triangle", ((3, size, size),), lambda x: sc.vmap(lower, 3)(x.cos().block()))
    values = np.linspace(-1.0, 1.0, 3 * size * size).reshape(3, size, size)
    expected = np.sin(np.cos(values[:, triangle[0], triangle[1]]))
  else:
    fn = _function("call_triangle", ((size, size),), lambda x: lower(x.cos().block()) + 1.0)
    values = np.linspace(-1.0, 1.0, size * size).reshape(size, size)
    expected = np.sin(np.cos(values[triangle])) + 1.0

  np.testing.assert_allclose(fn((values,)), expected, rtol=1e-14)
  prog = lower_function(fn)
  assert executed(prog)[ProgramOp.COS] == len(positions) * (3 if mapped else 1)
  if not mapped:
    (loop,) = (n for n in walk_program(prog) if n.op == ProgramOp.FOR and n.args[0].args[1].op == ProgramOp.ADD)
    assert loop.args[0].args[1].args[1].attrs["value"] == 1


@needs_cc
def test_an_overwritten_clear_of_a_private_value_is_removed(tmp_path) -> None:
  import ctypes

  from scaly.ir import program as p, range as r
  from scaly.passes.range.bufferize import bufferize
  from scaly.passes.range.demand import InputDemand, write_what_is_read
  from scaly.utils.names import NameScope
  from tests.codegen.test_vectors import _compile
  from tests.passes.range.counting import executed

  dtype = sc.dtypes.float64
  source, private, output = (r.param(name, 8, dtype, kind) for name, kind in (("x", "input"), ("t", "private"), ("y", "output")))
  clear_axis = r.range_(0, r.Dense(8))
  update_axis = r.range_(1, r.Dense(4))
  output_axis = r.range_(2, r.Dense(4))
  clear = r.store(private, clear_axis, r.const(0.0, dtype), (clear_axis,))
  update = r.store(clear, 2 * update_axis, r.index(source, update_axis), (update_axis,))
  result = r.store(output, output_axis, r.alu(ProgramOp.ADD, r.index(update, 2 * output_axis), r.const(1.0, dtype)), (output_axis,))
  params = [p.buffer("x", dtype, (8,)), p.buffer("y", dtype, (8,))]
  names = NameScope(("x", "t", "y"))
  graph = write_what_is_read(r.RangeGraph((source,), (output,), (result,)), InputDemand(lambda _: None))
  body = bufferize(graph.stores, names, {b.attrs["name"]: b for b in params})
  prog = p.program([p.proc("kernel", params, body)])
  assert executed(prog)[ProgramOp.STORE] == 8

  run, _ = _compile(prog, tmp_path)
  x, out = np.linspace(-7.0, 7.0, 8), np.empty(8)
  ptr = ctypes.POINTER(ctypes.c_double)
  run(x.ctypes.data_as(ptr), out.ctypes.data_as(ptr))
  np.testing.assert_equal(out[:4], x[:4] + 1.0)


@needs_cc
def test_shared_reads_keep_live_consumers_and_distinguish_buffer_versions(tmp_path) -> None:
  import ctypes

  from scaly.ir import program as p, range as r
  from scaly.ir.range_spec import verify_range
  from scaly.passes.range.bufferize import bufferize
  from scaly.passes.range.demand import InputDemand, write_what_is_read
  from scaly.passes.range.symbolic import buffer_of
  from scaly.utils.names import NameScope
  from tests.codegen.test_vectors import _compile

  dtype = sc.dtypes.float64
  source = r.param("x", 4, dtype, "input")
  private = r.param("t", 3, dtype, "private")
  output = r.param("y", 3, dtype, "output")
  unused = r.store(private, r.const(2), r.index(source, 2), ())
  first = r.store(unused, r.const(0), r.index(source, 0), ())
  old = r.store(first, r.const(1), r.index(source, 1), ())
  shared = r.alu(ProgramOp.ADD, r.index(old, 0), r.index(old, 1))
  dead = r.store(old, r.const(2), r.alu(ProgramOp.ADD, shared, r.index(old, 2)), ())
  result = r.store(output, r.const(0), shared, ())
  result = r.store(result, r.const(1), r.alu(ProgramOp.MUL, shared, r.const(3.0, dtype)), ())
  new = r.store(dead, r.const(0), r.alu(ProgramOp.ADD, r.index(source, 3), r.index(result, 0)), ())
  result = r.store(result, r.const(2), r.index(new, 0), ())

  graph = r.RangeGraph((source,), (output,), (result,))
  verify_range(graph)
  graph = write_what_is_read(graph, InputDemand(lambda _: None))
  verify_range(graph)
  assert [n.args[1].attrs["value"] for n in r.toposort(graph.roots) if n.op == r.RangeOp.STORE and buffer_of(n) is private] == [0, 1, 0]

  params = [p.buffer("x", dtype, (4,)), p.buffer("y", dtype, (3,))]
  body = bufferize(graph.stores, NameScope(("x", "t", "y")), {b.attrs["name"]: b for b in params})
  run, _ = _compile(p.program([p.proc("kernel", params, body)]), tmp_path)
  x, out = np.array([4.0, -1.0, 100.0, 10.0]), np.empty(3)
  ptr = ctypes.POINTER(ctypes.c_double)
  run(x.ctypes.data_as(ptr), out.ctypes.data_as(ptr))
  reference = x[0] + x[1]
  np.testing.assert_equal(out, [reference, 3.0 * reference, x[3] + reference])


def test_demand_visits_each_read_in_shared_prefixes_once(monkeypatch: pytest.MonkeyPatch) -> None:
  from scaly.ir import range as r
  from scaly.passes.range import demand

  size, dtype = 16, sc.dtypes.float64
  source, output = (r.param(name, size, dtype, kind) for name, kind in (("x", "input"), ("y", "output")))
  prefix = r.index(source, 0)
  result = r.store(output, r.const(0), prefix, ())
  for i in range(1, size):
    prefix = r.alu(ProgramOp.ADD, prefix, r.index(source, i))
    result = r.store(result, r.const(i), prefix, ())

  positions = []
  entries = demand._entries

  def count(at: r.RangeNode) -> demand.Entries:
    positions.append(at.attrs["value"])
    return entries(at)

  monkeypatch.setattr(demand, "_entries", count)
  graph = r.RangeGraph((source,), (output,), (result,))
  reached, _ = demand._read_entries(graph, demand.InputDemand(lambda _: None), cut=True)
  assert reached[source] == frozenset(range(size))
  assert sorted(positions) == list(range(size))


def test_a_store_that_never_meets_a_read_is_removed_when_its_bounds_are_known_only_at_run_time() -> None:
  """One step of a factorization clears its row above the diagonal and reads only the part below."""
  from scaly.ir import range as r
  from scaly.passes.range.demand import InputDemand, write_what_is_read

  n, dtype = 6, sc.dtypes.float64
  source, private, output = (r.param(name, n, dtype, kind) for name, kind in (("x", "input"), ("t", "private"), ("y", "output")))
  step = r.param("k", 1, sc.dtypes.int64, "input", entries=(0, n - 1))
  k = r.index(step, 0)
  above, below, lower = r.range_(1, r.Carried(n, trip=True), n - 1 - k), *(r.range_(j, r.Carried(n, trip=True), k + 1) for j in (2, 3))

  def stores(first: int) -> int:
    clear = r.store(private, k + first + above, r.const(0.0, dtype), (above,))
    update = r.store(clear, below, r.index(source, below), (below,))
    result = r.store(output, lower, r.index(update, lower), (lower,))
    graph = write_what_is_read(r.RangeGraph((source, step), (output,), (result,)), InputDemand(lambda _: None))
    return sum(node.op == r.RangeOp.STORE for node in r.toposort(graph.roots))

  assert stores(1) == 2  # the clear starts right of the diagonal
  assert stores(0) == 3  # the clear reaches the diagonal, which is read


def test_a_long_chain_of_single_entry_stores_takes_little_memory() -> None:
  """A scattered write is one store per entry, and each leaves nearly the whole buffer to the ones before it."""
  import tracemalloc

  from scaly.ir import range as r
  from scaly.passes.range.demand import InputDemand, write_what_is_read

  size, writes, dtype = 8000, 1000, sc.dtypes.float64
  source, private, output = (r.param(name, size, dtype, kind) for name, kind in (("x", "input"), ("t", "private"), ("y", "output")))
  axis = r.range_(0, r.Dense(size))
  chain = r.store(private, axis, r.const(0.0, dtype), (axis,))
  for i in range(writes):
    chain = r.store(chain, r.const(7 * i), r.index(source, r.const(i)), ())
  result = r.store(output, axis, r.index(chain, axis), (axis,))
  tracemalloc.start()
  try:
    write_what_is_read(r.RangeGraph((source,), (output,), (result,)), InputDemand(lambda _: None))
    _, peak = tracemalloc.get_traced_memory()
  finally:
    tracemalloc.stop()
  assert peak < 20e6
