"""Store inlining on the Fatrop paper chain's stage Hessian: views, predicates and cheap products are recomputed, not stored."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from functools import cache

import numpy as np
import pytest

import scaly as sc
import scaly.codegen.aot as aot
import scaly.codegen.jit as jit
from scaly.ir import range as r
from scaly.function.concrete import ConcreteFunction
from scaly.function.model import as_concrete
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.ir.range import RangeNode, RangeOp, toposort
from scaly.passes.lowering import lower_function
from scaly.passes.program._common import trip_count
from scaly.passes.range import lower_function_range
from scaly.passes.range import symbolic
from scaly.passes.range.inline_stores import inline_stores
from scaly.passes.range.symbolic import evaluate
from scaly.solvers._stage import stage_oracles
from tests.passes.range.test_rangeify import needs_cc

DIRECTIONS = 42
STATES = 39


@cache
def _hessian(guard: bool) -> ConcreteFunction:
  """The M = 6 paper chain of the 2026-11 Fatrop study, over two stages; ``guard`` is December's square-root guard."""
  m, n = 6, 2
  nx = 3 * (2 * m + 1)

  @sc.function(sc.arg("left", 3), sc.arg("right", 3))
  def force(left, right):
    d = right - left
    squared = sc.sumsqr(d)
    norm = sc.where(squared > 0, squared.sqrt(), 0.0) if guard else squared.sqrt()
    return 1.6 * (1 - 0.0055 / norm) * d

  @sc.function(sc.arg("x", nx), sc.arg("u", 3))
  def rhs(x, u):
    pos = sc.concat([sc.const(np.zeros(3)), x[: 3 * (m + 1)]])
    f = sc.vmap(force, m + 1)(sc.window(pos, 0, 3), sc.window(pos, 3, 3)).ravel()
    return sc.concat([x[3 * (m + 1) :], u, (f[3:] - f[: 3 * m]) / 0.03 + sc.const(np.tile([0, -9.81, 0], m))])

  @sc.function(sc.arg("x", nx), sc.arg("u", 3))
  def step(x, u):
    h = 2 / n
    k1 = rhs(x, u)
    k2 = rhs(x + h / 2 * k1, u)
    k3 = rhs(x + h / 2 * k2, u)
    k4 = rhs(x + h * k3, u)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

  @sc.function(sc.arg("x", nx), sc.arg("u", 3))
  def cost(x, u):
    return 25 * sc.sumsqr(x[3 * m : 3 * (m + 1)] - sc.const(np.array([1.0, 0, 0]))) + sc.sumsqr(x[3 * (m + 1) :]) + 0.01 * sc.sumsqr(u)

  @sc.function(sc.arg("x", nx), sc.arg("u", 3))
  def controls(x, u):
    return u

  name = f"paper_{'guarded' if guard else 'plain'}"
  if guard:
    ocp = sc.DiscreteOCP(N=n, dynamics=step, stage_cost=cost, name=name, u_bounds=(-1, 1))
  else:
    ocp = sc.DiscreteOCP(N=n, dynamics=step, stage_cost=cost, name=name, path=(sc.StageConstraint(controls, lo=-1, hi=1),))
  return stage_oracles(ocp.stage_problem()).hess


def _graphs(stages: Sequence[RangeNode]) -> Iterator[tuple[RangeNode, ...]]:
  """The stores of a graph and of every graph nested in its calls and loops."""
  stages = tuple(stages)
  yield stages
  for node in toposort(stages):
    if node.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
      for graph in (*node.attrs.get("branches", ()), node.attrs.get("body"), node.attrs.get("cond")):
        if graph is not None:
          yield from _graphs((*graph.hoisted, *graph.stores))


def _private_stores(stages: Sequence[RangeNode]) -> Iterator[tuple[list[RangeNode], set[RangeNode]]]:
  """Each private buffer's chain of stores, last piece first, with the nodes that read it whole."""
  for graph in _graphs(stages):
    nodes = toposort(graph)
    pieces = {n.args[0] for n in nodes if n.op == RangeOp.STORE}
    for last in (n for n in nodes if n.op == RangeOp.STORE and n not in pieces):
      chain = [last]
      while chain[-1].args[0].op == RangeOp.STORE:
        chain.append(chain[-1].args[0])
      if chain[-1].args[0].attrs["kind"] == "private":
        yield chain, {n for n in nodes if n.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP) and last in n.args}


def _after_inline_stores(fn: ConcreteFunction) -> Sequence[RangeNode]:
  seen: dict[str, Sequence[RangeNode]] = {}
  lower_function_range(fn, observe_range=seen.__setitem__)
  return seen["inline_stores"]


def _product_store_loops(prog: ProgramNode) -> int:
  """Loops over the directions and states that store one product of two loads into a private buffer."""
  privates = {n.attrs["name"] for n in walk_program(prog) if n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "private"}
  count = 0
  for loop in (n for n in walk_program(prog) if n.op == ProgramOp.FOR and trip_count(n.args[0]) == DIRECTIONS * STATES):
    for stmt in loop.args[1:]:
      if stmt.op == ProgramOp.STORE and stmt.args[0].attrs["buffer"] in privates and stmt.args[1].op == ProgramOp.MUL:
        count += all(a.op in (ProgramOp.LOAD, ProgramOp.VAR) for a in stmt.args[1].args)
  return count


def test_the_stage_hessian_keeps_its_link_products_fused() -> None:
  fn = _hessian(guard=False)
  assert _product_store_loops(lower_function(fn)) == 24
  assert _product_store_loops(lower_function_range(fn)) == 0
  copies = [chain for chain, whole in _private_stores(_after_inline_stores(fn)) if not whole and all(s.args[2].op == RangeOp.INDEX for s in chain)]
  assert copies == []


def _direction_sized(stages: Sequence[RangeNode]) -> int:
  return sum(chain[-1].args[0].attrs["size"] >= DIRECTIONS * STATES for chain, _ in _private_stores(stages))


def test_guarding_the_link_norm_stores_nothing_over_the_directions() -> None:
  assert _direction_sized(_after_inline_stores(_hessian(guard=True))) <= _direction_sized(_after_inline_stores(_hessian(guard=False)))


def test_piecewise_stores_decode_gapped_strides_before_substitution() -> None:
  outer, inner, output = [r.range_(k, r.Dense(n)) for k, n in enumerate((3, 6, 21), start=1)]
  private = r.param("t", 21, sc.dtypes.float64, "private")
  data = r.table(np.arange(18, dtype=np.float64) * 0.25)
  gaps = r.store(private, outer * 7, r.const(0.0, sc.dtypes.float64), (outer,))
  body = r.alu(ProgramOp.ADD, r.index(data, outer * 6 + inner), r.const(0.5, sc.dtypes.float64))
  filled = r.store(gaps, outer * 7 + inner + 1, body, (outer, inner))
  root = r.store(r.param("y", 21, sc.dtypes.float64, "output"), output, r.index(filled, output), (output,))
  (rewritten,) = inline_stores(r.RangeGraph((), (), (root,))).stores
  assert [n for n in toposort((rewritten,)) if n.op == RangeOp.STORE] == [rewritten]
  expected = np.zeros((3, 7))
  expected[:, 1:] = np.arange(18).reshape(3, 6) * 0.25 + 0.5
  np.testing.assert_array_equal(evaluate(rewritten.args[2], {output: np.arange(21)}), expected.ravel())


def test_inlining_cost_keeps_repeated_expensive_work_and_fuses_cheap_work() -> None:
  source, repeated = r.range_(1, r.Dense(4)), r.range_(2, r.Dense(8))
  x = r.param("x", 4, sc.dtypes.float64, "input")
  loaded = r.index(x, source)
  for value, kept in ((r.alu(ProgramOp.MUL, loaded, loaded), False), (r.alu(ProgramOp.SIN, loaded), True)):
    staged = r.store(r.param("t", 4, sc.dtypes.float64, "private"), source, value, (source,))
    root = r.store(r.param("y", 8, sc.dtypes.float64, "output"), repeated, r.index(staged, repeated % 4), (repeated,))
    assert (staged in toposort(inline_stores(r.RangeGraph((), (), (root,))).stores)) is kept


def test_a_guarded_read_still_clamps_an_untrusted_position() -> None:
  source, output = r.range_(1, r.Dense(3)), r.range_(2, r.Dense(4))
  data = r.table(np.array([0.5, 1.5, 2.5]))
  staged = r.store(r.param("t", 3, sc.dtypes.float64, "private"), source, r.index(data, source), (source,))
  position = r.index(r.table(np.array([-1, 0, 2, 4], dtype=np.int64)), output)
  valid = r.alu(ProgramOp.AND, position >= 0, position < 3)
  value = r.alu(ProgramOp.SELECT, valid, r.index(staged, position), r.const(-7.0, sc.dtypes.float64))
  root = r.store(r.param("y", 4, sc.dtypes.float64, "output"), output, value, (output,))
  (rewritten,) = inline_stores(r.RangeGraph((), (), (root,))).stores
  assert [n for n in toposort((rewritten,)) if n.op == RangeOp.STORE] == [rewritten]
  # Evaluation reads both sides of SELECT, just as hoisting the loads would.
  np.testing.assert_array_equal(evaluate(rewritten.args[2], {output: np.arange(4)}), [-7.0, 0.5, 2.5, -7.0])


def _tree_before_naming(depth: int, different_coords: bool) -> int:
  """Nodes ``name_products`` walks for a chain where every level reads the previous value twice,
  counting a shared subtree once per occurrence, as that pass does."""

  @sc.function(sc.arg("x", 4), name=f"twice_read_{depth}")
  def chain(x):
    for _ in range(depth):
      x = x[::-1] * 1.01 + x if different_coords else (x * 1.01).sin() + x
    return x

  seen: dict[str, ProgramNode] = {}
  lower_function_range(chain, observe=seen.__setitem__)
  sizes: dict[ProgramNode, int] = {}

  def size(node: ProgramNode) -> int:
    if node not in sizes:
      sizes[node] = 1 + sum(size(a) for a in node.args)
    return sizes[node]

  return size(seen["pass:pack_workspace"])


def test_a_chain_reading_each_value_twice_lowers_in_linear_time(monkeypatch: pytest.MonkeyPatch) -> None:
  visits = 0
  rewrite = symbolic.SIMPLIFY.rewrite

  def counted(node: RangeNode) -> RangeNode | None:
    nonlocal visits
    visits += 1
    return rewrite(node)

  monkeypatch.setattr(symbolic.SIMPLIFY, "rewrite", counted)
  # Inlining each value into both readers doubles the tree at every level.
  for different_coords in (False, True):
    visits = 0
    small = _tree_before_naming(200, different_coords)
    small_visits = visits
    visits = 0
    assert _tree_before_naming(2000, different_coords) <= 11 * small
    assert visits <= 11 * small_visits


@needs_cc
@pytest.mark.parametrize("guard", [False, True], ids=["plain", "guarded"])
def test_the_stage_hessian_matches_the_default_lowering(guard: bool, monkeypatch: pytest.MonkeyPatch) -> None:
  rng = np.random.default_rng(452)
  inputs = [rng.normal(size=x.type.shape) * 0.1 + 0.3 for x in as_concrete(_hessian(guard)).inputs]
  monkeypatch.setattr(jit, "_index_key", lambda fun, compiler: None)
  with monkeypatch.context() as default:
    default.setattr(aot, "lower_function", lower_function)
    expected = _hessian.__wrapped__(guard)(*inputs)
  monkeypatch.setattr(aot, "lower_function", lambda fun, *, lanes=1, **kwargs: lower_function_range(fun, vector_width=lanes, **kwargs))
  actual = _hessian.__wrapped__(guard)(*inputs)
  for a, e in zip(actual, expected, strict=True):
    np.testing.assert_allclose(a, e, rtol=1e-12, atol=1e-12)


def _read_over_rows(staged: RangeNode, size: int, rows: int) -> RangeNode:
  row, column = r.range_(8, r.Dense(rows)), r.range_(9, r.Dense(size))
  value = r.alu(ProgramOp.MUL, r.index(staged, column), r.index(r.param("w", rows * size, sc.dtypes.float64, "input"), row * size + column))
  return r.store(r.param("y", rows * size, sc.dtypes.float64, "output"), row * size + column, value, (row, column))


@pytest.mark.parametrize("rows", [2, 16])
def test_a_store_in_pieces_is_never_inlined_across_a_loop(rows: int) -> None:
  first, second = r.range_(1, r.Dense(4)), r.range_(2, r.Dense(4))
  private = r.param("t", 8, sc.dtypes.float64, "private")
  head = r.store(private, first, r.index(r.param("a", 4, sc.dtypes.float64, "input"), first), (first,))
  pieces = r.store(head, second + 4, r.index(r.param("b", 4, sc.dtypes.float64, "input"), second), (second,))
  (rewritten,) = inline_stores(r.RangeGraph((), (), (_read_over_rows(pieces, 8, rows),))).stores
  assert pieces in toposort((rewritten,))


def test_decoding_gapped_store_coordinates_is_not_free() -> None:
  outer, first, second = [r.range_(k, r.Dense(n)) for k, n in enumerate((3, 4, 3), start=1)]
  private = r.param("t", 21, sc.dtypes.float64, "private")
  head = r.store(private, outer * 7 + first, r.index(r.param("a", 4, sc.dtypes.float64, "input"), first), (outer, first))
  pieces = r.store(head, outer * 7 + second + 4, r.index(r.param("b", 3, sc.dtypes.float64, "input"), second), (outer, second))
  (rewritten,) = inline_stores(r.RangeGraph((), (), (_read_over_rows(pieces, 21, 2),))).stores
  assert pieces in toposort((rewritten,))


def test_cheap_work_is_not_recomputed_across_a_large_loop() -> None:
  source = r.range_(1, r.Dense(8))
  loaded = r.index(r.param("x", 8, sc.dtypes.float64, "input"), source)
  value = r.alu(ProgramOp.ADD, r.alu(ProgramOp.MUL, loaded, r.const(2.0, sc.dtypes.float64)), r.const(1.0, sc.dtypes.float64))
  staged = r.store(r.param("t", 8, sc.dtypes.float64, "private"), source, value, (source,))
  (rewritten,) = inline_stores(r.RangeGraph((), (), (_read_over_rows(staged, 8, 16),))).stores
  assert staged in toposort((rewritten,))
