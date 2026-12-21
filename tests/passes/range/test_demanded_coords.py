"""Private matrix assembly is restricted only when every reader permits it."""

import ctypes

import scaly as sc
from scaly.function.model import as_concrete

import numpy as np
import pytest

from scaly.ir import program as p
from scaly.ir.match import Pattern, rewrite
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.ir.types import dtypes
from scaly.passes.program import optimize_program
from scaly.passes.program._common import rebuild_program
from scaly.passes.program.vector import LaneBuilder
from scaly.utils.names import NameScope
from tests.codegen.test_float32 import _run_raw
from tests.passes.range.test_rangeify import needs_cc

_SWITCH = "SCALY_EXP_DEMANDED_COORDS"
_N = 4


def _op(op, *args, dtype=dtypes.bool_):
  return ProgramNode(op, args, dtype=dtype)


def _attrs(node, **attrs):
  return ProgramNode(node.op, node.args, {**node.attrs, **attrs}, dtype=node.dtype)


def _matrix(name, space="global"):
  return p.buffer(name, dtypes.float64, (_N, _N), address_space=space)


def _at(buf, index):
  return p.load(p.view(buf, (index,)))


def _put(buf, index, value):
  return p.store(p.view(buf, (index,)), value)


def _loop(name, stop, *body, carried=False):
  return p.for_(p.range_(name, 0, stop, carried=carried), body)


def _index(row, col):
  return p.add(p.mul(row, p.const_int(_N)), col)


def _assembly(extra, *, outlined=True):
  a, b, correction = (_matrix(name) for name in ("a", "b", "correction"))
  result, returned = _matrix("result"), _matrix("returned")
  status = p.buffer("status", dtypes.int32, (1,))
  prod, update = (_matrix(name, "private") for name in ("prod", "update"))
  i, j, k = (p.var(name) for name in ("i", "j", "k"))
  zero, one = p.const_int(0), p.const_int(1)
  dot = p.var("dot", dtypes.float64)
  position = _index(i, j)
  product = _loop(
    "i",
    _N,
    _loop(
      "j",
      _N,
      p.assign("dot", p.const_float(0.0), declare=True),
      _loop("k", _N, p.assign("dot", p.add(dot, p.mul(_at(a, _index(i, k)), _at(b, _index(k, j)))))),
      _put(prod, position, dot),
    ),
  )
  subtract = _loop("i", _N, _loop("j", _N, _put(update, position, p.sub(_at(prod, position), _at(correction, position)))))
  formal = _matrix("matrix") if outlined else update
  # The numerical reader computes a small Cholesky factor. The status reader also needs the pivot.
  residual = p.var("residual", dtypes.float64)
  pivot = _at(formal, _index(i, i))
  minus = p.sub(residual, p.mul(_at(result, _index(i, k)), _at(result, _index(j, k))))
  is_diagonal = _op(ProgramOp.EQ, i, j)
  factor = _op(
    ProgramOp.SELECT,
    is_diagonal,
    _op(ProgramOp.SQRT, residual, dtype=dtypes.float64),
    p.div(residual, _at(result, _index(j, j))),
    dtype=dtypes.float64,
  )
  failure = _op(ProgramOp.LT, pivot, p.const_float(0.0))
  fault = _put(
    status,
    zero,
    _op(ProgramOp.SELECT, failure, ProgramNode(ProgramOp.CONST_INT, attrs={"value": 1}, dtype=dtypes.int32), _at(status, zero), dtype=dtypes.int32),
  )
  lower = _loop(
    "i",
    _N,
    _loop(
      "j",
      p.add(i, one),
      p.assign("residual", _at(formal, position), declare=True),
      _loop("k", j, p.assign("residual", minus)),
      _put(result, position, factor),
    ),
    fault,
  )
  initialize = _loop("i", _N * _N, _put(result, i, p.const_float(0.0)))
  initialize_status = _put(status, zero, ProgramNode(ProgramOp.CONST_INT, attrs={"value": 0}, dtype=dtypes.int32))
  if outlined:
    callee = _attrs(p.proc("factor", (formal, result, status), (initialize, initialize_status, lower)), input_count=1)
    reader = (_attrs(p.call("factor", (update, result, status)), n_in=1, n_out=2),)
  else:
    reader = (initialize, initialize_status, lower)
  more = ()
  if extra == "returned":
    more = (_loop("i", _N * _N, _put(returned, i, _at(update, i))),)
  elif extra == "full":
    more = (_loop("i", _N * _N, _put(returned, zero, p.add(_at(returned, zero), _at(update, i)))),)
  elif extra == "carried":
    # The first iteration writes the upper coordinate read by the next iteration.
    more = (
      _loop(
        "k",
        2,
        _put(returned, zero, _op(ProgramOp.SELECT, _op(ProgramOp.EQ, k, one), _at(update, one), p.const_float(0.0), dtype=dtypes.float64)),
        _put(update, one, p.add(_at(update, one), p.const_float(1.0))),
        carried=True,
      ),
    )
  elif extra == "vector-tail":
    scope = NameScope()
    tail, _ = LaneBuilder(scope).build(p.range_("i", 0, 3), [_put(returned, i, _at(update, i))], 3, dtypes.float64, 2, scope, lambda _: 1)
    more = (tail,)
  elif extra == "runtime-read":
    offset = _op(ProgramOp.CAST, _at(a, zero), dtype=dtypes.int64)
    more = (_put(returned, zero, _at(update, offset)),)
  elif extra == "printed":
    more = (p.print_(("unused by factor: ", "\n"), (_at(update, one),)),)
  clear_update = _loop("i", _N * _N, _put(update, i, p.const_float(0.0)))
  main = _attrs(
    p.proc("entry", (a, b, correction, result, status, returned), (prod, update, clear_update, product, subtract, *reader, *more)), input_count=3
  )
  return p.program((callee, main) if outlined else (main,))


def _narrowed(program):
  return {
    next(n.args[0].attrs["buffer"] for n in walk_program(loop) if n.op == ProgramOp.STORE)
    for loop in walk_program(program.args[-1])
    if loop.op == ProgramOp.FOR and loop.args[0].attrs["name"] == "j" and loop.args[0].args[1].op == ProgramOp.ADD
  } & {"prod", "update"}


@needs_cc
@pytest.mark.parametrize(
  "extra", ["none", "local", "full", "returned", "carried", "printed", "pivot", "upper-nonfinite", "runtime-read", "vector-tail"]
)
def test_matrix_assembly_demand(monkeypatch, tmp_path, extra, capfd):
  program = _assembly(extra, outlined=extra != "local")
  a = np.arange(1, 17, dtype=np.float64).reshape(4, 4)
  b = a.T.copy()
  correction = np.zeros_like(a)
  correction[0, 0] = 100.0 if extra == "pivot" else -100.0
  correction[1:, 1:] -= 100 * np.eye(3)
  if extra == "upper-nonfinite":
    correction[0, 1:3] = [np.nan, np.inf]
  outputs = []
  printed = []
  narrowed = []
  for enabled in (False, True):
    monkeypatch.setenv(_SWITCH, str(int(enabled)))
    stages = {}
    optimized = optimize_program(program, stages.__setitem__)
    dest = [np.zeros((4, 4)), np.zeros(1, dtype=np.int32), np.zeros((4, 4))]
    build = tmp_path / str(enabled)
    build.mkdir()
    _run_raw(optimized, build, [a, b, correction], dest)
    outputs.append(dest)
    ctypes.CDLL(None).fflush(None)
    printed.append(capfd.readouterr().out)
    narrowed.append(_narrowed(stages.get("pass:demanded_coords", program)))
  assert [x.tobytes() for x in outputs[0]] == [x.tobytes() for x in outputs[1]]
  assert printed[0] == printed[1]
  assert bool(printed[0]) == (extra == "printed")
  matrix = a @ b - correction
  if extra == "pivot":
    assert outputs[1][1].item() == 1
    assert np.isnan(outputs[1][0][0, 0])
  else:
    np.testing.assert_allclose(outputs[1][0], np.linalg.cholesky(matrix), rtol=2e-14)
    assert outputs[1][1].item() == 0
  if extra == "returned":
    np.testing.assert_array_equal(outputs[1][2], matrix)
  if extra in {"full", "carried"}:
    assert outputs[1][2][0, 0] == (matrix.sum() if extra == "full" else matrix[0, 1] + 1)

  if extra == "runtime-read":
    assert outputs[1][2][0, 0] == matrix[0, 1]
  if extra == "vector-tail":
    np.testing.assert_array_equal(outputs[1][2][0, :3], matrix[0, :3])
  assert narrowed[0] == set()
  expected = set() if extra in {"full", "returned", "carried", "printed", "runtime-read", "vector-tail"} else {"prod", "update"}
  assert narrowed[1] == expected


@pytest.mark.parametrize("kind", ["alias", "opaque", "producer-effect", "select-hoist"])
def test_unproved_use_keeps_matrix_producer(monkeypatch, kind):
  monkeypatch.setenv(_SWITCH, "1")
  callee, main = _assembly("none").args
  body = list(main.args)
  call = body[-1]
  matrix, _, status = call.args
  if kind == "alias":
    body[-1] = ProgramNode(call.op, (matrix, matrix, status), call.attrs, dtype=call.dtype)
  elif kind == "opaque":
    body.append(_attrs(p.call("unanalysed", (matrix,)), n_in=1, n_out=0, external=True))
  elif kind == "select-hoist":
    # Scalar preparation can eagerly name a shared load from a dead select arm.
    output = main.args[5]
    upper = _at(matrix, p.const_int(1))
    false = _op(ProgramOp.LT, p.const_int(2), p.const_int(1))
    value = _op(ProgramOp.SELECT, false, p.add(upper, upper), p.const_float(0.0), dtype=dtypes.float64)
    body.append(_put(output, p.const_int(0), value))
  else:
    # Preserve a print inside the product, even at otherwise unused coordinates.
    i, j = p.var("i"), p.var("j")
    pos = _index(i, j)
    product = next(n for n in body if n.op == ProgramOp.FOR and n.args[1].op == ProgramOp.FOR)
    row, col = product.args
    body[body.index(product)] = p.for_(
      row,
      (
        p.for_(
          col.args[0],
          (
            *col.args[1:-1],
            p.print_(("position ", "\n"), (pos,)),
            col.args[-1],
          ),
        ),
      ),
    )
  main = ProgramNode(main.op, tuple(body), main.attrs, dtype=main.dtype)
  program = p.program((callee, main))
  stages = {}
  optimize_program(program, stages.__setitem__)
  assert _narrowed(stages["pass:demanded_coords"]) == ({"update"} if kind == "producer-effect" else set())


@needs_cc
def test_switch_partitions_jit_cache(monkeypatch):
  @sc.function("jit_demanded_coords")
  def fn(x: sc.Scalar64):
    return x + 1.0

  fun = as_concrete(fn)
  paths = []
  for value in ("0", "1", "0"):
    monkeypatch.setenv(_SWITCH, value)
    paths.append(fun._compile().lib_path)
  assert paths[0] == paths[2] and paths[0] != paths[1]


@needs_cc
@pytest.mark.parametrize("extra", ["none", "upper", "full", "unclamped-tail"])
def test_vector_coordinate_demand(tmp_path, monkeypatch, extra):
  x, result = _matrix("x"), _matrix("result")
  product = _matrix("product", "private")
  i, j, k = (p.var(name) for name in ("i", "j", "k"))
  scope = NameScope(("i", "j", "k", "x", "product", "result"))
  lanes = LaneBuilder(scope)

  def columns(count, store):
    group, _ = lanes.build(p.range_("j", 0, count), [store], count, dtypes.float64, 2, scope, lambda view: 1 if j in walk_program(view) else 0)
    return group

  at = _index(i, j)
  update = _put(product, at, p.add(_at(product, at), p.mul(_at(x, _index(k, j)), _at(x, _index(k, i)))))
  reduction = p.for_(p.range_("k", 0, _N, kind=p.RangeKind.REDUCE), (columns(_N, update),))
  body = [
    product,
    _loop("i", _N * _N, _put(product, i, p.const_float(0.0))),
    _loop("i", _N * _N, _put(result, i, p.const_float(0.0))),
    _loop("i", _N, reduction),
  ]
  for row in range(_N):
    at = _index(p.const_int(row), j)
    reader = columns(_N if extra == "full" else row + 1, _put(result, at, _at(product, at)))
    if extra == "unclamped-tail" and row == 2:
      outer, lane = reader.args
      ordinal = p.add(p.var(outer.attrs["name"]), p.var(lane.args[0].attrs["name"]))
      reader = rewrite(
        reader, [Pattern(ProgramOp.MINIMUM, lambda n: n.args[0] is ordinal, lambda _: ordinal)], rebuild=rebuild_program, fixpoint=False
      )
    body.append(reader)
  if extra == "upper":
    body.append(columns(1, _put(result, p.add(j, p.const_int(1)), _at(product, p.add(j, p.const_int(1))))))
  prog = p.program((_attrs(p.proc("vector_demand", (x, result), body), input_count=1),))
  values = np.arange(16.0).reshape(_N, _N) - 7
  expected = values.T @ values
  if extra != "full":
    expected = np.tril(expected)
  if extra == "upper":
    expected[0, 1] = values[:, 0] @ values[:, 1]
  monkeypatch.setenv(_SWITCH, "1")
  for enabled in (False, True):
    monkeypatch.setenv("SCALY_EXP_DEMANDED_COORDS_VECTOR", str(int(enabled)))
    folder = tmp_path / str(enabled)
    folder.mkdir()
    optimized = optimize_program(prog)
    actual = np.empty_like(expected)
    _run_raw(optimized, folder, [values], [actual])
    assert actual.tobytes() == expected.tobytes()
    assert bool(optimized.attrs.get("vector_demand_counts")) == (enabled and extra == "none")
