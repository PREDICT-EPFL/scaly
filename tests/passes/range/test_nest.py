"""Loop nests: NumPy differential tests per op and shape class, the access maps the issue pins, and
loop merging under loaded bounds."""

from __future__ import annotations

from typing import Annotated
from collections.abc import Callable

import numpy as np
import pytest

import scaly as sc
from scaly.ad.forward import jvp_many
from scaly.codegen import render_c_module
from scaly.codegen.toolchain import find_c_compiler
from scaly.function.concrete import ConcreteFunction
from scaly.ir import program as p
from scaly.ir.expr import Expr
from scaly.ir.program import ProgramNode, ProgramOp, RangeKind, walk_program
from scaly.ir.types import dtypes
from scaly.passes.program._common import trip_count
from scaly.passes.program.scheduling import remove_trivial_loops
from scaly.passes.range import lower_function, main_proc
from tests.passes.range.counting import executed

_HAVE_CC = find_c_compiler() is not None
needs_cc = pytest.mark.skipif(not _HAVE_CC, reason="no C compiler available for JIT numeric check")


def _compiled(name: str, shapes: tuple[tuple[int, ...], ...], body: Callable[..., Expr]) -> sc.Function:
  def fn_body(inputs):
    return body(*inputs)

  fn = sc.Function.build(
    fn_body,
    (sc.Tup.of(*(Annotated[sc.Expr[np.ndarray], s, f"x{k}"] for k, s in enumerate(shapes))),),
    outputs=Annotated[sc.AnyTensor, "y"],
    name=name,
  )

  return fn


def _check(name: str, shapes: tuple[tuple[int, ...], ...], body: Callable[..., Expr], reference: Callable[..., np.ndarray]) -> None:
  """Integer-valued inputs keep each product and sum exact, so the C must equal NumPy bit for bit."""
  rng = np.random.default_rng(0)
  values = tuple(rng.integers(-8, 9, s).astype(np.float64) for s in shapes)
  fn = _compiled(name, shapes, body)
  fn.recompile()
  np.testing.assert_array_equal(fn(values), reference(*values))


def _lowered(fn: sc.Function | ConcreteFunction) -> ProgramNode:
  """The main procedure as lowering emits it, before any program pass."""
  seen: dict[str, ProgramNode] = {}
  lower_function(fn, observe=seen.__setitem__)
  return main_proc(seen["lowered"])


def _divides(node: ProgramNode) -> bool:
  return any(n.op in (ProgramOp.DIV, ProgramOp.MOD) for v in walk_program(node) if v.op == ProgramOp.VIEW for n in walk_program(v.args[0]))


def _loops(stmt: ProgramNode) -> list[ProgramNode]:
  """The ranges of a nest down to its first statement that is not a lone loop, outermost first."""
  ranges = [stmt.args[0]]
  while len(body := [node for node in stmt.args[1:] if node.op != ProgramOp.ASSIGN]) == 1 and body[0].op == ProgramOp.FOR:
    stmt = body[0]
    ranges.append(stmt.args[0])
  return ranges


def _nests(proc: ProgramNode) -> list[ProgramNode]:
  return [s for s in proc.args[proc.attrs["param_count"] :] if s.op == ProgramOp.FOR]


def _coefficients(index: ProgramNode, names: frozenset[str], assigned: dict[str, ProgramNode]) -> dict[str, int] | None:
  """The coefficient of each variable in ``names`` if ``index`` is affine in them, else None; a constant term is under ``""``."""
  if index.op == ProgramOp.CONST_INT:
    return {"": int(index.attrs["value"])}
  if index.op == ProgramOp.VAR:
    name = index.attrs["name"]
    if name in assigned:
      return _coefficients(assigned[name], names, assigned)
    return {name: 1} if name in names else {}
  if index.op in (ProgramOp.ADD, ProgramOp.SUB):
    left, right = (_coefficients(a, names, assigned) for a in index.args)
    if left is None or right is None:
      return None
    sign = -1 if index.op == ProgramOp.SUB else 1
    return {name: left.get(name, 0) + sign * right.get(name, 0) for name in left.keys() | right.keys()}
  if index.op == ProgramOp.MUL:
    for scale, term in (index.args, index.args[::-1]):
      if scale.op == ProgramOp.CONST_INT and (inner := _coefficients(term, names, assigned)) is not None:
        return {name: c * scale.attrs["value"] for name, c in inner.items()}
  mentioned = any(n.op == ProgramOp.VAR and n.attrs["name"] in names for n in walk_program(index))
  return None if mentioned else {}


def _strides(stmt: ProgramNode, buffer: str, *ranges: ProgramNode) -> list[dict[str, int]]:
  """The coefficients of the given loop variables in each view of ``buffer``."""
  names = frozenset(r.attrs["name"] for r in ranges)
  assigned = {n.attrs["target"]: n.args[0] for n in walk_program(stmt) if n.op == ProgramOp.ASSIGN and n.dtype.is_integer}
  views = [v for v in walk_program(stmt) if v.op == ProgramOp.VIEW and v.attrs["buffer"] == buffer]
  return [{k: c for k, c in (_coefficients(v.args[0], names, assigned) or {}).items() if k} for v in views]


_ELEMENTWISE = {
  "scalar": ((), ()),
  "same": ((3, 4), (3, 4)),
  "scalar_operand": ((3, 4), ()),
  "leading": ((2, 3, 4), (3, 4)),
  "trailing": ((3, 4), (3, 1)),
  "middle": ((2, 3, 4), (2, 1, 4)),
  "outer": ((3, 1), (1, 4)),
  "rank5": ((2, 1, 3, 1, 2), (2, 2, 1, 2, 1)),
  "singleton_output": ((1, 3), (1, 3)),
  "empty_rows": ((0, 3), (3,)),
  "empty_columns": ((2, 0), (2, 0)),
}


@needs_cc
@pytest.mark.parametrize("case", _ELEMENTWISE)
def test_elementwise_matches_numpy(case, isolated_cache) -> None:
  _check(f"nest_ew_{case}", _ELEMENTWISE[case], lambda a, b: a * b - a, lambda a, b: a * b - a)


_MOVEMENT: dict[str, tuple[tuple[tuple[int, ...], ...], Callable[..., Expr], Callable[..., np.ndarray]]] = {
  "transpose2": (((3, 4),), lambda a: a.T, lambda a: a.T),
  "transpose3": (((2, 3, 4),), lambda a: a.transpose((2, 0, 1)), lambda a: a.transpose((2, 0, 1))),
  "transpose5": (((2, 1, 3, 2, 4),), lambda a: a.transpose((4, 2, 0, 3, 1)), lambda a: a.transpose((4, 2, 0, 3, 1))),
  "slice_steps": (((5, 6),), lambda a: a[1:4, ::2], lambda a: a[1:4, ::2]),
  "slice_int": (((4, 5, 3),), lambda a: a[:, 2, 1:], lambda a: a[:, 2, 1:]),
  "slice_last": (((4, 5),), lambda a: a[:, -1], lambda a: a[:, -1]),
  "stack0": (((3, 4), (3, 4)), lambda a, b: sc.stack([a, b], axis=0), lambda a, b: np.stack([a, b], axis=0)),
  "stack1": (((3, 4), (3, 4)), lambda a, b: sc.stack([a, b], axis=1), lambda a, b: np.stack([a, b], axis=1)),
  "stack_last": (((3, 4), (3, 4)), lambda a, b: sc.stack([a, b], axis=2), lambda a, b: np.stack([a, b], axis=2)),
  "concat0": (((2, 4), (3, 4)), lambda a, b: sc.concat([a, b], axis=0), lambda a, b: np.concatenate([a, b], axis=0)),
  "concat1": (((3, 1), (3, 4)), lambda a, b: sc.concat([a, b], axis=1), lambda a, b: np.concatenate([a, b], axis=1)),
  "concat_empty": (((3, 0), (3, 2)), lambda a, b: sc.concat([a, b], axis=1), lambda a, b: np.concatenate([a, b], axis=1)),
  "gather": (((3, 4),), lambda a: sc.gather(a, np.array([[11, 0], [5, 5], [2, 7]])), lambda a: a.reshape(-1)[np.array([[11, 0], [5, 5], [2, 7]])]),
  "transpose_reshape": (((2, 3, 4),), lambda a: a.transpose((2, 0, 1)).reshape((4, 6)), lambda a: a.transpose((2, 0, 1)).reshape((4, 6))),
  "chain": (
    ((2, 3, 4), (3,)),
    lambda a, b: (a.transpose((2, 0, 1)).reshape((4, 6))[:, ::2].T * 2.0).reshape((3, 4)).T * b,
    lambda a, b: (a.transpose((2, 0, 1)).reshape((4, 6))[:, ::2].T * 2.0).reshape((3, 4)).T * b,
  ),
}


@needs_cc
@pytest.mark.parametrize("case", _MOVEMENT)
def test_movement_matches_numpy(case, isolated_cache) -> None:
  shapes, body, reference = _MOVEMENT[case]
  _check(f"nest_mv_{case}", shapes, body, reference)


@pytest.mark.parametrize(
  ("shapes", "body"),
  [
    (((0, 3), (3,)), lambda a, b: a * b),
    (((3, 0),), lambda a: a.T),
    (((4, 0),), lambda a: a[1:3]),
    (((0, 2), (0, 2)), lambda a, b: sc.stack([a, b], axis=1)),
  ],
)
def test_empty_extent_emits_no_store(shapes, body) -> None:
  proc = _lowered(_compiled(f"nest_empty_{len(shapes)}_{shapes[0][0]}", shapes, body))
  assert not [n for n in walk_program(proc) if n.op in (ProgramOp.STORE, ProgramOp.FOR)]


def test_concat_skips_an_empty_piece() -> None:
  fn = _compiled("nest_concat_empty", ((3, 0), (3, 2)), lambda a, b: sc.concat([a, b], axis=1))
  prog = lower_function(fn)
  assert executed(prog)[ProgramOp.STORE] == 6
  (copy,) = [n for n in walk_program(prog) if n.op == ProgramOp.STORE]
  dst, src = copy.args
  assert src.op == ProgramOp.LOAD and src.args[0].attrs["buffer"] == "x1"
  assert dst.args == src.args[0].args


def _leading_seed_matvec() -> ConcreteFunction:
  """Three forward directions of ``sin(A @ x)``: the tangent has a leading seed axis."""
  a, x, s = Expr.sym("A", (4, 5)), Expr.sym("x", (5,)), Expr.sym("S", (3, 5))
  return ConcreteFunction._from_exprs("nest_seeded_matvec", [a, x, s], [jvp_many((a @ x).sin(), x, s)], ["A", "x", "S"], ["t"])


@needs_cc
def test_leading_seed_matvec_matches_numpy(isolated_cache) -> None:
  rng = np.random.default_rng(1)
  av, xv, sv = rng.standard_normal((4, 5)), rng.standard_normal(5), rng.standard_normal((3, 5))
  fn = _leading_seed_matvec()
  fn.recompile()
  np.testing.assert_allclose(fn(av, xv, sv), np.cos(av @ xv)[None, :] * (sv @ av.T), rtol=1e-14, atol=1e-14)


def test_leading_seed_matvec_access_maps() -> None:
  """Seeds are a batch axis and are read directly by the product's reduction."""
  proc = _lowered(_leading_seed_matvec())
  (product,) = [n for n in _nests(proc) if any(v.op == ProgramOp.VIEW and v.attrs["buffer"] == "S" for v in walk_program(n))]
  assert not _divides(product)
  batch = product.args[0]
  (reduction,) = [n for n in product.args[1:] if n.op == ProgramOp.FOR]
  assert reduction.args[0].attrs["kind"] == RangeKind.REDUCE
  assert _strides(product, "S", batch, reduction.args[0]) == [{batch.attrs["name"]: 5, reduction.args[0].attrs["name"]: 1}]
  assert any(n.op == ProgramOp.LOAD and n.args[0].attrs["buffer"] == "A" for n in walk_program(reduction))
  assert batch.args[1].attrs["value"] == 3
  assert _strides(product, "t", batch) == [{batch.attrs["name"]: 4}] * 4  # one store for each of the four rows


@needs_cc
def test_reshape_reads_a_transpose_in_place() -> None:
  """A reshape after a transpose is not affine in the reshape's coordinates. The product reads the
  transpose in place as a 4 x 6 nest: output axis 0 is source axis 2, and output axis 1 merges source
  axes 0 and 1, whose quotient and remainder split that loop into digits. The digits walk every access
  contiguously, so they merge back and no index divides."""
  fn = _compiled("nest_pin_transpose", ((2, 3, 4), (6,)), lambda a, b: a.transpose((2, 0, 1)).reshape((4, 6)) * b)
  (product,) = _nests(_lowered(fn))
  assert not _divides(product)
  outer, inner = (r.attrs["name"] for r in _loops(product))
  assert [int(r.args[1].attrs["value"]) for r in _loops(product)] == [4, 6]
  assert _strides(product, "x0", *_loops(product)) == [{outer: 1, inner: 4}]
  _check(
    "nest_pin_transpose_values",
    ((2, 3, 4), (6,)),
    lambda a, b: a.transpose((2, 0, 1)).reshape((4, 6)) * b,
    lambda a, b: a.transpose((2, 0, 1)).reshape(4, 6) * b,
  )


def test_fusion_reads_a_transpose_and_a_broadcast_in_place() -> None:
  """A transposed operand, a broadcast product and a scalar chain, whose unit loops index by their
  variable, are all evaluated in their consumer's loop."""

  def privates(fn: sc.Function) -> int:
    proc = main_proc(render_c_module(fn, vector_width=1).program)
    return sum(s.op == ProgramOp.BUFFER and s.attrs["address_space"] == "private" for s in proc.args)

  assert privates(_compiled("nest_keep_transpose", ((3, 4),), lambda a: a.T.sin())) == 0
  assert privates(_compiled("nest_inline_broadcast", ((3, 4), (4,)), lambda a, b: (a * b).sin())) == 0
  assert privates(_compiled("nest_inline_scalar", ((), ()), lambda a, b: (a * b).sin() * a)) == 0


def _padded_rows(p: Expr, g: Expr) -> Expr:
  rows = sc.concat([g, sc.const(np.zeros(2))]).reshape((20, 7)).block()
  return sc.concat([p @ rows[0], 2 * rows[1:].ravel()])


def _padded_rows_reference(p: np.ndarray, g: np.ndarray) -> np.ndarray:
  rows = np.concatenate([g, np.zeros(2)]).reshape(20, 7)
  return np.concatenate([p @ rows[0], 2 * rows[1:].ravel()])


_DECIDED = {
  "sum_of_one": (((5,), (2, 5)), lambda a, b: b[:, 0:1] @ a[None, :], lambda a, b: b[:, 0:1] @ a[None, :]),
  # The entry a row reads is within the known entries, whose number of the padded matrix is compared with itself.
  "first_padded_row": (((7, 7), (138,)), _padded_rows, _padded_rows_reference),
  "same_condition": (
    ((9,),),
    lambda x: sc.where(x > 0, sc.where(x > 0, x, 1.0), 2.0).block(),
    lambda x: np.where(x > 0, x, 2.0),
  ),
}


@needs_cc
@pytest.mark.parametrize("lanes", [1, 4])
@pytest.mark.parametrize("case", _DECIDED)
def test_no_loop_of_one_step_and_no_decided_select(case, lanes, isolated_cache) -> None:
  shapes, body, reference = _DECIDED[case]
  for node in walk_program(render_c_module(_compiled(f"nest_{case}", shapes, body), vector_width=lanes).program):
    if node.op == ProgramOp.FOR and not node.attrs.get("exit_var"):
      assert trip_count(node.args[0]) != 1
    if node.op == ProgramOp.EQ and node.args[0].dtype.is_integer:
      assert node.args[0] != node.args[1]
    if node.op == ProgramOp.SELECT:
      condition, yes, no = node.args
      assert not any(arm.op == ProgramOp.SELECT and arm.args[0] == condition for arm in (yes, no))
  _check(f"nest_{case}_values", shapes, body, reference)


def test_a_loop_of_one_step_takes_its_early_exit_with_it() -> None:
  """The exit would otherwise leave the loop around it, or stand outside any loop."""
  flag, y = p.buffer("flag", dtypes.bool_, (3,)), p.buffer("y", dtypes.float64, (3,))
  outer = p.var("i")
  leave = p.break_if(p.load(p.view(flag, [outer])))
  write = p.store(p.view(y, [p.add(outer, p.var("r"))]), p.const_float(1.0))
  inner = p.for_(p.range_("r", 0, 1, carried=True), [write, leave])
  (loop,) = remove_trivial_loops([p.for_(p.range_("i", 0, 3, carried=True), [inner, leave])])
  assert loop.args[1:] == (p.store(p.view(y, [outer]), p.const_float(1.0)), leave)
  # An exit before the end still skips something, so its loop stays.
  early = p.for_(p.range_("r", 0, 1, carried=True), [p.if_(p.load(p.view(flag, [outer])), [leave]), write])
  assert remove_trivial_loops([early]) == [early]


def test_a_loop_of_one_step_still_sets_a_name_declared_outside_it() -> None:
  declare, update = p.assign("x", p.const_int(1), declare=True), p.assign("x", p.const_int(7))
  read = p.store(p.view(p.buffer("y", dtypes.int64, (1,)), [p.const_int(0)]), p.var("x"))
  assert remove_trivial_loops([declare, p.for_(p.range_("i", 0, 1), [update]), read]) == [declare, update, read]


def _unbound(stmt: ProgramNode, bound: frozenset[str] = frozenset()) -> set[str]:
  """Loop variables read below ``stmt`` that no enclosing range binds."""
  if stmt.op == ProgramOp.FOR:
    rng, *body = stmt.args
    inner = bound | {rng.attrs["name"]}
    return _unbound(rng, bound).union(*(_unbound(s, inner) for s in body))
  return {n.attrs["name"] for n in walk_program(stmt) if n.op == ProgramOp.VAR and n.attrs["name"] not in bound}
