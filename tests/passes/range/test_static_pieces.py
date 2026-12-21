"""Static loop specialization preserves scalar selection and reduction order."""

from __future__ import annotations

import numpy as np
import pytest

import scaly as sc
from scaly.function.model import as_concrete
from scaly.ir import program as p
from scaly.ir.program import ProgramNode, ProgramOp as Op, walk_program
from scaly.ir.types import dtypes
from scaly.passes.program import optimize_program
from tests.codegen.test_float32 import _run_raw
from tests.passes.range.test_rangeify import needs_cc

_SWITCH = "SCALY_EXP_SPLIT_STATIC_PIECES"


def _op(op, *args, dtype=dtypes.bool_):
  return ProgramNode(op, args, dtype=dtype)


def _select(test, first, second):
  return _op(Op.SELECT, test, first, second, dtype=first.dtype)


def _load(buf, index):
  return p.load(p.view(buf, (index,)))


def _put(buf, index, value):
  return p.store(p.view(buf, (index,)), value)


def _proc(params, body, outputs=1):
  proc = p.proc("piece_kernel", params, body)
  return p.program((ProgramNode(proc.op, proc.args, {**proc.attrs, "input_count": len(params) - outputs}, dtype=proc.dtype),))


def _loop(name, stop, *body, kind=p.RangeKind.SERIAL):
  return p.for_(p.range_(name, 0, stop, kind=kind), body)


def _compile(program, enabled, monkeypatch):
  monkeypatch.setenv(_SWITCH, str(int(enabled)))
  stages = {}
  optimized = optimize_program(program, stages.__setitem__)
  return optimized, stages.get("pass:static_pieces", program)


def _dots(bufs, length):
  i, r = p.var("i"), p.var("r")
  zero, one, three, width, last = map(p.const_int, (0, 1, 3, 4, length - 1))
  origin = _op(Op.MAXIMUM, zero, _op(Op.MINIMUM, p.sub(i, one), p.const_int(length - 3), dtype=dtypes.int64), dtype=dtypes.int64)
  block, offset = p.div(origin, three), p.mod(origin, three)
  middle = p.add(p.add(p.mul(block, three), offset), one)
  addresses = (zero, middle, last)
  accumulators = tuple(p.var(f"acc_{k}", dtypes.float64) for k in range(3))
  body = []
  for buf, acc, at in zip(bufs, accumulators, addresses, strict=True):
    name = acc.attrs["name"]
    body.append(p.assign(name, p.const_float(0.0), declare=True))
    term = _load(buf, p.add(p.mul(at, width), r))
    body.append(_loop("r", 4, p.assign(name, p.add(acc, term)), kind=p.RangeKind.REDUCE))
  return body, accumulators, offset


def _scalar_sum(values):
  total = np.float64(0.0)
  for value in values:
    total = total + value
  return total


@needs_cc
@pytest.mark.parametrize("nonfinite", [False, True])
def test_concatenated_blocks(monkeypatch, tmp_path, nonfinite):
  n = 17
  i = p.var("i")
  a, b, c = (p.buffer(name, dtypes.float64, (n, 4)) for name in ("left", "middle", "right"))
  out = p.buffer("out", dtypes.float64, (n,))
  # The middle branch has two offsets of one kind and a one-element last piece.
  mask = p.const_buffer("mask", dtypes.bool_, (3,), [1, 1, 0])
  body, (first, mid, last), offset = _dots((a, b, c), n)
  mid = _select(_load(mask, offset), mid, p.neg(mid))
  value = _select(_op(Op.LT, i, p.const_int(1)), first, _select(_op(Op.EQ, i, p.const_int(n - 1)), last, mid))
  program = _proc((a, b, c, out), (mask, _loop("i", n, *body, _put(out, i, value))))
  rng = np.random.default_rng(42)
  inputs = [rng.integers(-10, 10, (n, 4)).astype(np.float64) for _ in range(3)]
  if nonfinite:
    # Each edge dot executes in the baseline for every row, although only its own row selects it.
    inputs[0][0] = [np.inf, -np.inf, 1.0, 2.0]
    inputs[2][-1] = [np.nan, 2.0, 3.0, 4.0]
    inputs[1][[0, -1]] = np.inf
  results = []
  for enabled in (False, True):
    optimized, pieces = _compile(program, enabled, monkeypatch)
    directory = tmp_path / str(enabled)
    directory.mkdir()
    result = np.empty(n)
    source = _run_raw(optimized, directory, inputs, [result])
    results.append(result)
    if enabled:
      assert not any(node.op in (Op.MOD, Op.DIV) and node.dtype.is_integer for node in walk_program(pieces))
      assert source.count("double acc_0 =") == 1
      assert sum(node.op == Op.FOR and node.args[0].attrs["name"] == "i" for node in walk_program(pieces)) != 1
  with np.errstate(invalid="ignore"):
    expected = [
      _scalar_sum(inputs[0][0]),
      *(_scalar_sum(inputs[1][j]) * (-1 if (j - 1) % 3 == 2 else 1) for j in range(1, n - 1)),
      _scalar_sum(inputs[2][-1]),
    ]
  np.testing.assert_array_equal(results[1], expected)
  assert results[0].tobytes() == results[1].tobytes()


@needs_cc
def test_table_mask_keeps_zero_products_and_both_sums(monkeypatch, tmp_path):
  n = 5
  i, r = p.var("i"), p.var("r")
  matrix = p.buffer("matrix", dtypes.float64, (n, n))
  vector, out = (p.buffer(name, dtypes.float64, (n,)) for name in ("vector", "out"))
  masks = tuple(
    p.const_buffer(f"mask{k}", dtypes.bool_, (n * n,), list(data.ravel()))
    for k, data in enumerate((np.triu(np.ones((n, n), dtype=bool)), np.tril(np.ones((n, n), dtype=bool), -1)))
  )
  addr = p.add(p.mul(r, p.const_int(n)), i)
  accs = tuple(p.var(f"sum{k}", dtypes.float64) for k in range(2))
  body = []
  for mask, acc in zip(masks, accs, strict=True):
    term = p.mul(_select(_load(mask, addr), _load(matrix, addr), p.const_float(0.0)), _load(vector, r))
    name = acc.attrs["name"]
    body.extend((p.assign(name, p.const_float(0.0), declare=True), _loop("r", n, p.assign(name, p.add(acc, term)), kind=p.RangeKind.REDUCE)))
  program = _proc((matrix, vector, out), (*masks, _loop("i", n, *body, _put(out, i, p.add(*accs)))))
  values = np.arange(25, dtype=np.float64).reshape(n, n)
  output = []
  for enabled in (False, True):
    optimized, graph = _compile(program, enabled, monkeypatch)
    assert sum(node.op == Op.SELECT for node in walk_program(graph)) == (0 if enabled else 2)
    assert sum(node.op == Op.FOR and node.args[0].attrs["kind"] == p.RangeKind.REDUCE for node in walk_program(graph)) == (4 if enabled else 2)
    for k, vector_values in enumerate(
      (np.arange(n, dtype=np.float64), np.array([1.0, 2.0, np.inf, 4.0, 5.0]), np.array([1.0, 2.0, np.nan, 4.0, 5.0]))
    ):
      directory = tmp_path / f"{enabled}-{k}"
      directory.mkdir()
      dest = np.empty(n)
      _run_raw(optimized, directory, [values, vector_values], [dest])
      with np.errstate(invalid="ignore"):
        expected = [
          _scalar_sum(np.where(np.arange(n) <= col, values[:, col], 0) * vector_values)
          + _scalar_sum(np.where(np.arange(n) > col, values[:, col], 0) * vector_values)
          for col in range(n)
        ]
      np.testing.assert_array_equal(dest, expected)
      output.append(dest.tobytes())
  assert output[:3] == output[3:]


@needs_cc
def test_reduction_keeps_iteration_order(monkeypatch, tmp_path):
  n = 7
  a, b = (p.buffer(name, dtypes.float64, (n,)) for name in ("a", "b"))
  out = p.buffer("out", dtypes.float64, (1,))
  i, acc = p.var("i"), p.var("acc", dtypes.float64)
  term = _select(_op(Op.LT, i, p.const_int(3)), _load(a, i), _load(b, i))
  program = _proc(
    (a, b, out),
    (
      p.assign("acc", p.const_float(0.0), declare=True),
      _loop("i", n, p.assign("acc", p.add(acc, term)), kind=p.RangeKind.REDUCE),
      _put(out, p.const_int(0), acc),
    ),
  )
  aa = np.array([1e17, -1e17, 1.0, 0.0, 0.0, 0.0, 0.0])
  bb = np.array([0.0, 0.0, 0.0, -1e17, 1e17, 2.0, 3.0])
  for enabled in (False, True):
    optimized, graph = _compile(program, enabled, monkeypatch)
    dest = np.empty(1)
    directory = tmp_path / str(enabled)
    directory.mkdir()
    _run_raw(optimized, directory, [aa, bb], [dest])
    assert dest[0].tobytes() == _scalar_sum(np.concatenate((aa[:3], bb[3:]))).tobytes()
    assert sum(n.op == Op.SELECT for n in walk_program(graph)) == int(not enabled)


@needs_cc
def test_split_keeps_writes_before_a_shadowing_declaration(monkeypatch, tmp_path):
  i, state = p.var("i"), p.var("state", dtypes.float64)
  out = p.buffer("out", dtypes.float64, (6,))
  condition = _op(Op.LT, i, p.const_int(2))
  program = _proc(
    (out,),
    (
      p.assign("state", p.const_float(-1.0), declare=True),
      _loop(
        "i",
        5,
        p.assign("state", _op(Op.CAST, i, dtype=dtypes.float64)),
        p.assign("state", p.const_float(8.0), declare=True),
        _put(out, i, _select(condition, state, p.const_float(0.0))),
      ),
      _put(out, p.const_int(5), state),
    ),
  )
  for enabled in (False, True):
    optimized, graph = _compile(program, enabled, monkeypatch)
    dest = np.empty(6)
    directory = tmp_path / str(enabled)
    directory.mkdir()
    _run_raw(optimized, directory, [], [dest])
    np.testing.assert_array_equal(dest, [8, 8, 0, 0, 0, 4])
    assert sum(n.op == Op.SELECT for n in walk_program(graph)) == int(not enabled)


@pytest.mark.parametrize("kind", ["runtime", "non-affine", "effect", "too-many"])
def test_declines_unproved_or_costly_partitions(monkeypatch, kind):
  n = 30
  i = p.var("i")
  limit = p.buffer("limit", dtypes.int64, (1,))
  out = p.buffer("out", dtypes.float64, (n,))
  table = p.const_buffer("mask", dtypes.bool_, (n,), [k % 3 == 0 for k in range(n)])
  test = {
    "runtime": _op(Op.LT, i, _load(limit, p.const_int(0))),
    "non-affine": _op(Op.LT, p.mul(i, i), p.const_int(6)),
    "effect": _op(Op.LT, i, p.const_int(6)),
    "too-many": _load(table, i),
  }[kind]
  value = _select(test, p.const_float(1.0), p.const_float(-1.0))
  effects = (p.if_(test, (), (p.print_(("index ", "\n"), (i,)),)),) if kind == "effect" else ()
  program = _proc((limit, out), (table, _loop("i", n, *effects, _put(out, i, value))))
  _, graph = _compile(program, True, monkeypatch)
  assert graph.args == program.args
  report = graph.attrs.get("static_pieces", ())
  assert any(index == "i" and (reason == "cost limit" if kind == "too-many" else reason == "proof failed") for _, index, reason, *_ in report)


@needs_cc
def test_switch_partitions_jit_cache(monkeypatch):
  @sc.function("jit_static_pieces")
  def fn(x: sc.Scalar64):
    return x + 1.0

  fun = as_concrete(fn)
  builds = []
  for value in ("0", "1", "0"):
    monkeypatch.setenv(_SWITCH, value)
    builds.append(fun._compile().lib_path)
  assert builds[0] == builds[2] != builds[1]
