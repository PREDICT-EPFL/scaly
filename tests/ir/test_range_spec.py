"""``verify_range``: well-formed Range IR verifies, and each malformed form names its op and rule."""

from __future__ import annotations

from typing import Annotated
from collections.abc import Callable

import numpy as np
import pytest

import scaly as sc
import scaly.ir.range_spec as range_spec
import scaly.passes.range as range_passes
from scaly.ir.layout import sparse_layout
from scaly.ir.program import ProgramOp
from scaly.ir.range import (
  AxisType,
  Carried,
  RangeGraph,
  Compressed,
  Dense,
  RangeNode,
  RangeOp,
  SparseSlot,
  alu,
  const,
  index,
  param,
  range_,
  reduce,
  store,
  table,
)
from scaly.ir.range_spec import spec_expanded, spec_range, verify_range
from scaly.ir.spec import Rule, Spec, VerifyError
from scaly.ir.types import CanonicalPattern, dtypes

f64 = dtypes.float64
_PATTERN = CanonicalPattern((3, 3), (0, 0, 1, 2, 2), (0, 2, 1, 0, 2))


# Interning treats ``"float64"`` as ``dtypes.float64`` and ``"loop"`` as ``AxisType.LOOP``. A forged
# node below that matched a valid one would be returned in its place, in this test or a later lowering, so each
# carries a value no lowering builds and lives only for its test.


def _valid() -> tuple[RangeNode, ...]:
  """Every op and domain of the dialect, in the shapes ``rangeify`` builds them."""
  x = param("x", 12, f64, "input")
  t = param("t", 4, f64, "private")
  y = param("y", 4, f64, "output")
  i = range_(1, Dense(4))
  first = store(t, i, alu(ProgramOp.SIN, index(x, i * 3)), (i,))
  # A chained store: the split pieces of one loop write one buffer in turn.
  second = store(first, const(0), const(0.0, f64), ())
  j = range_(2, Dense(4))
  k = range_(3, Compressed((0, 1, 3, 3, 5)), j, axis_type=AxisType.REDUCE)
  picked = index(table(np.array([0, 2, 1, 3, 0], dtype=np.int64)), k)
  total = reduce("add", index(second, picked), (k,))
  s = range_(4, SparseSlot(sparse_layout(_PATTERN, "csc")))
  masked = alu(ProgramOp.SELECT, alu(ProgramOp.LT, j, const(2)), total, alu(ProgramOp.CAST, j, dtype=f64))
  z = param("z", _PATTERN.nnz, f64, "output")
  return store(y, j, masked, (j,)), store(z, s, alu(ProgramOp.CAST, s, dtype=f64), (s,))


def _rejects(stores: tuple[RangeNode, ...] | RangeNode, op: str, rule: str) -> None:
  with pytest.raises(VerifyError, match=rf"^verify_range: .*op={op}\b.*'{rule}'"):
    verify_range(stores if isinstance(stores, tuple) else (stores,))


_Y = param("y", 4, f64, "output")
_I = range_(1, Dense(4))
_R = range_(2, Dense(4), axis_type=AxisType.REDUCE)


def _write(value: RangeNode, position: RangeNode = _I) -> RangeNode:
  return store(_Y, position, value, (_I,))


@pytest.mark.parametrize(
  ("build", "op", "rule"),
  [
    (lambda: _write(RangeNode(RangeOp.CONST, attrs={"value": -0.125}, dtype="float64")), "const", "dtype-is-DType"),  # ty: ignore[invalid-argument-type]
    (lambda: _write(RangeNode(ProgramOp.VAR, attrs={"name": "v"}, dtype=f64)), "var", "op-in-dialect"),
    (lambda: _write(index(param("x", -1, f64, "input"), _I)), "param", "param-attrs"),
    (lambda: _write(index(param("x", 4, f64, "scratch"), _I)), "param", "param-attrs"),
    (lambda: _write(index(RangeNode(RangeOp.PARAM, attrs={"size": 4, "kind": "input"}, dtype=f64), _I)), "param", "param-attrs"),
    (lambda: _write(RangeNode(RangeOp.CONST, dtype=f64)), "const", "const-attrs"),
    (lambda: _write(RangeNode(RangeOp.CONST, attrs={"value": -7}, dtype=f64)), "const", "const-attrs"),
    (lambda: _write(index(RangeNode(RangeOp.CONST, attrs={"values": b"\0" * 12}, dtype=f64), _I)), "const", "const-attrs"),
    (lambda: store(_Y, _I, const(0.0, f64), (range_(1, Dense(-4)),)), "range", "range-attrs"),
    (lambda: store(_Y, _I, const(0.0, f64), (range_(1, Compressed((0, 2))),)), "range", "range-attrs"),
    (lambda: store(_Y, _I, const(0.0, f64), (_I, range_(3, Compressed((0, 2, 1, 3, 4)), _I))), "range", "range-attrs"),
    (lambda: store(_Y, _I, const(0.0, f64), (_I, range_(3, Compressed((0, 1, 2, 3, 4)), const(1.0, f64)))), "range", "range-attrs"),
    (
      lambda: store(
        _Y, _I, const(0.0, f64), (RangeNode(RangeOp.RANGE, (), {"id": -1, "domain": Dense(4), "axis_type": "loop"}, dtype=dtypes.int64),)
      ),
      "range",
      "range-attrs",
    ),
    (lambda: _write(index(const(1.0, f64), _I)), "index", "index-operands"),
    (lambda: _write(index(param("x", 4, f64, "input"), alu(ProgramOp.CAST, _I, dtype=f64))), "index", "index-operands"),
    (lambda: _write(RangeNode(RangeOp.INDEX, (param("x", 4, dtypes.int64, "input"), _I), dtype=f64)), "index", "index-operands"),
    (lambda: _write(reduce("mul", const(1.0, f64), (_R,))), "reduce", "reduce-operands"),
    (lambda: _write(reduce("add", const(1.0, f64), (_I,))), "reduce", "reduce-operands"),
    (lambda: _write(reduce("add", const(1.0, f64), (_R,), start=const(0))), "reduce", "reduce-operands"),
    (
      lambda: _write(RangeNode(RangeOp.REDUCE, (const(0.0, f64), const(1.0, f64), const(1)), {"kind": "add"}, dtype=f64)),
      "reduce",
      "reduce-operands",
    ),
    (lambda: store(param("x", 4, f64, "input"), _I, const(0.0, f64), (_I,)), "store", "store-operands"),
    (lambda: store(param("y", 4, dtypes.int64, "output"), _I, const(0.0, f64), (_I,)), "store", "store-operands"),
    (lambda: store(_Y, alu(ProgramOp.CAST, _I, dtype=f64), const(0.0, f64), (_I,)), "store", "store-operands"),
    (lambda: store(_Y, _R, const(0.0, f64), (_R,)), "store", "store-operands"),
    (lambda: store(_Y, const(0), const(0.0, f64), (const(0),)), "store", "store-operands"),
    (lambda: _write(RangeNode(ProgramOp.ADD, (const(1.0, f64),), dtype=f64)), "add", "scalar-operands"),
    (lambda: _write(alu(ProgramOp.ADD, const(1.0, f64), const(1))), "add", "scalar-operands"),
    (
      lambda: _write(alu(ProgramOp.SELECT, alu(ProgramOp.LT, _I, const(2), dtype=dtypes.int64), const(1.0, f64), const(0.0, f64))),
      "lt",
      "scalar-operands",
    ),
    (lambda: _write(alu(ProgramOp.ADD, param("x", 4, f64, "input"), const(1.0, f64))), "add", "scalar-operands"),
    (lambda: _write(alu(ProgramOp.MOD, const(1.0, f64), const(2.0, f64))), "mod", "scalar-operands"),
    (lambda: _write(alu(ProgramOp.SELECT, alu(ProgramOp.ISFINITE, const(1)), const(1.0, f64), const(0.0, f64))), "isfinite", "scalar-operands"),
    (lambda: _write(alu(ProgramOp.SELECT, const(1), const(1.0, f64), const(0.0, f64))), "select", "scalar-operands"),
    (lambda: _write(alu(ProgramOp.SELECT, alu(ProgramOp.AND, _I, _I), const(1.0, f64), const(0.0, f64))), "and", "scalar-operands"),
    (lambda: _write(alu(ProgramOp.BIT_SELECT, const(1.0, f64), const(0), const(1.0, f64))), "bit_select", "scalar-operands"),
    (lambda: _write(alu(ProgramOp.FLOORDIV, const(1.0, f64), const(2.0, f64))), "floordiv", "scalar-operands"),
    (lambda: store(_Y, _I, const(0.0, f64), (_I, range_(5, SparseSlot(None)))), "range", "range-attrs"),  # ty: ignore[invalid-argument-type]
    (lambda: store(_Y, _I, const(0.0, f64), (_I, range_(5, Compressed((-1, 2)), _I))), "range", "range-attrs"),
    (lambda: store(_Y, _I, const(0.0, f64), (range_(5, "dense"), _I)), "range", "range-attrs"),  # ty: ignore[invalid-argument-type]
    (lambda: _write(RangeNode(RangeOp.INDEX, (param("x", 4, f64, "input"),), dtype=f64)), "index", "index-operands"),
    (lambda: _write(index(param("o", 4, f64, "output"), _I)), "index", "index-operands"),
    (lambda: RangeNode(RangeOp.STORE, (_Y, _I), dtype=f64), "store", "store-operands"),
    (lambda: store(_Y, _I, alu(ProgramOp.CAST, _I, dtype=f64), (_I, _I)), "store", "store-operands"),
    (lambda: _write(reduce("add", reduce("add", const(1.0, f64), (_R,)), (_R,))), "reduce", "range-scope"),
    (lambda: store(_Y, _I, index(param("y", 8, f64, "input"), _I), (_I,)), "param", "buffer-names"),
    (lambda: store(_Y, _I, reduce("add", const(1.0, f64), (_R,)) + alu(ProgramOp.CAST, _R, dtype=f64), (_I,)), "store", "range-scope"),
    (
      lambda: store(_Y, const(0), reduce("add", const(1.0, f64), (range_(3, Compressed((0, 1, 2, 3, 4)), _I, axis_type=AxisType.REDUCE),)), ()),
      "store",
      "range-scope",
    ),
    (lambda: store(_Y, _I, const(0.0, f64), (range_(3, Compressed((0, 1, 2, 3, 4)), _I), _I)), "store", "range-scope"),
    (lambda: index(param("x", 4, f64, "input"), const(0)), "index", "store-roots"),
  ],
)
def test_a_malformed_node_names_its_op_and_rule(build: Callable[[], RangeNode], op: str, rule: str) -> None:
  _rejects(build(), op, rule)


def test_a_program_store_is_rejected_even_when_its_operands_match_a_range_store() -> None:
  valid = _write(const(0.0, f64))
  verify_range((valid,))
  _rejects(RangeNode(ProgramOp.STORE, valid.args, dtype=valid.dtype), "store", "op-in-dialect")


def test_a_phase_spec_adds_its_own_rules() -> None:
  def no_compressed(n: RangeNode) -> str | None:
    return "a Compressed range remains" if isinstance(n.attrs["domain"], Compressed) else None

  stores = _valid()
  verify_range(stores, spec_range)
  with pytest.raises(VerifyError, match="op=range.*'no-compressed'"):
    verify_range(stores, spec_range.merge(Spec([Rule(RangeOp.RANGE, "no-compressed", no_compressed)])))


def test_scheduled_axes_verify_until_expansion() -> None:
  i, j = range_(1, Dense(4), axis_type=AxisType.VECTOR), range_(2, Dense(4), axis_type=AxisType.UNROLL)
  x = param("x", 16, f64, "input")
  stores = (store(_Y, i, reduce("add", index(x, i * 4 + j), (j,)), (i,)),)
  verify_range(stores)
  with pytest.raises(VerifyError, match="op=range.*'expanded'"):
    verify_range(stores, spec_expanded)


def test_lowering_verifies_the_stores_before_bufferizing(monkeypatch: pytest.MonkeyPatch) -> None:
  def rangeify(*args, **kwargs):
    r = range_(1, Dense(4))
    return RangeGraph((), (), (store(param("y", 4, f64, "output"), r, const(1.0, f64), ()),))

  def bufferize(*args, **kwargs):
    raise AssertionError("bufferize ran on unverified stores")

  monkeypatch.setattr(range_passes, "rangeify", rangeify)
  monkeypatch.setattr(range_passes, "bufferize", bufferize)
  fn = sc.Function.build(lambda x: x.sin(), (Annotated[sc.Vector4d, "x"],), name="unverified")
  with pytest.raises(VerifyError, match="'range-scope'"):
    range_passes.lower_function(fn)


def test_lowering_checks_an_unchanged_graph_once_per_spec(monkeypatch: pytest.MonkeyPatch) -> None:
  checks = []
  sort = range_spec.toposort

  def counted(roots):
    checks.append(tuple(roots))
    return sort(roots)

  monkeypatch.setattr(range_spec, "toposort", counted)
  monkeypatch.setattr(range_passes, "inline_stores", lambda graph: graph)
  monkeypatch.setattr(range_passes, "scalarize", lambda graph, *args, **kwargs: graph)
  monkeypatch.setattr(range_passes, "schedule", lambda graph, *args, **kwargs: graph)
  fn = sc.Function.build(lambda x: x.sin(), (Annotated[sc.Scalar64, "x"],), name="verify_unchanged")
  range_passes.lower_function(fn)
  assert len(checks) == 2


def test_promoted_runtime_sum_accepts_vector_lanes() -> None:
  r = range_(3, Carried(8, trip=True), const(6), const(2), axis_type=AxisType.VECTOR)
  verify_range((_write(reduce("add", const(1.0, f64), (r,))),))


@pytest.mark.parametrize("trip", [True, False])
def test_a_carried_store_loop_needs_a_trip_count(trip: bool) -> None:
  r = range_(3, Carried(4, trip=True), const(3)) if trip else range_(3, Carried(4))
  written = store(_Y, r, const(1.0, f64), (r,))
  if trip:
    verify_range((written,))
  else:
    _rejects(written, "range", "range-attrs")


def test_ordered_runtime_sum_rejects_vector_lanes() -> None:
  r = range_(3, Carried(8, trip=True), const(6), axis_type=AxisType.VECTOR)
  total = RangeNode(RangeOp.REDUCE, (const(0.0, f64), const(1.0, f64), r), {"kind": "add", "ordered": True}, dtype=f64)
  _rejects(_write(total), "reduce", "reduce-operands")


@pytest.mark.parametrize("axis_type", [AxisType.CARRIED, AxisType.VECTOR])
def test_carried_loop_rejects_vector_lanes(axis_type: AxisType) -> None:
  carry = param("carry", 1, f64, "input")
  result = param("next", 1, f64, "output")
  graph = RangeGraph((carry,), (result,), (store(result, const(0), index(carry, 0), ()),))
  output = param("loop_output", 1, f64, "private")
  loop = RangeNode(
    RangeOp.CARRIED_LOOP,
    (carry,),
    {
      "kind": "loop",
      "invocation": "carried",
      "outputs": ((0, output),),
      "output": 0,
      "size": 1,
      "range": range_(3, Carried(8), axis_type=axis_type),
      "body": graph,
      "cond": None,
      "n_carry": 1,
      "starts": (),
      "strides": (),
      "index": False,
      "length": 8,
      "reverse": False,
      "sizes": (1,),
    },
    dtype=f64,
  )
  if axis_type == AxisType.CARRIED:
    verify_range((_write(index(loop, 0)),))
  else:
    with pytest.raises(VerifyError, match="a CARRIED_LOOP never splits"):
      verify_range((_write(index(loop, 0)),))
