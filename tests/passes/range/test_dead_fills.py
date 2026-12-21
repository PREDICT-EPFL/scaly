"""A fill is dead only when its values cannot reach a reader or escape."""

import numpy as np
import pytest

from scaly.ir import program as p
from scaly.ir.program import ProgramNode, ProgramOp as Op, walk_program
from scaly.ir.types import dtypes
from scaly.passes.program import optimize_program
from tests.codegen.test_float32 import _run_raw
from tests.passes.range.test_rangeify import needs_cc
from tests.passes.range.test_restrict_internal import _buffer, _view


def _proc(name, params, body, inputs):
  pr = p.proc(name, params, body)
  return ProgramNode(pr.op, pr.args, {**pr.attrs, "input_count": inputs}, dtype=pr.dtype)


def _call(name, args, inputs):
  call = p.call(name, args)
  return ProgramNode(call.op, call.args, {**call.attrs, "n_in": inputs, "n_out": len(args) - inputs}, dtype=call.dtype)


def _fill(a):
  return p.for_(p.range_("fill", 0, 4), (p.store(_view(a, p.var("fill")), p.const_float(0.0)),))


def _build(case):
  x, flag, out = _buffer("x", 4), p.buffer("flag", dtypes.int32, (1,)), _buffer("out", 4)
  a = _buffer("a", 4, private=True)
  i = p.var("i")
  overwrite = p.for_(p.range_("i", 0, 2), (p.store(_view(a, i), p.load(_view(x, i))),))
  if case == "skipped":
    cond = ProgramNode(Op.LT, (p.const_int(0), p.load(_view(flag))), dtype=dtypes.bool_)
    overwrite = p.if_(cond, [overwrite])
  if case == "returned":
    return p.program((_proc("entry", (x, flag, out), (_fill(out), p.store(_view(out), p.load(_view(x)))), 2),))
  if case == "outlined writer" or case == "overlap":
    dst, src = _buffer("dest", 4), _buffer("src", 4)
    write = p.for_(p.range_("i", 0, 4), (p.store(_view(dst, i), p.load(_view(src, i))),))
    writer = _proc("writer", (src, dst), (_fill(dst), write), 1)
    body = (a, _call("writer", (a if case == "overlap" else x, a), 1), p.store(_view(out), p.load(_view(a))))
    return p.program((writer, _proc("entry", (x, flag, out), body, 2)))
  if case == "outlined reader":
    arg, dst = _buffer("arg", 4), _buffer("dst", 4)
    reader = _proc("reader", (arg, dst), (p.store(_view(dst), p.load(_view(arg, 1))),), 1)
    return p.program((reader, _proc("entry", (x, flag, out), (a, _fill(a), overwrite, _call("reader", (a, out), 1)), 2)))
  reads = 4 if case == "all" else 2
  copy = p.for_(p.range_("j", 0, reads), (p.store(_view(out, p.var("j")), p.load(_view(a, p.var("j")))),))
  return p.program((_proc("entry", (x, flag, out), (a, _fill(a), overwrite, copy), 2),))


@needs_cc
@pytest.mark.parametrize(
  "case,drops",
  [
    ("unread", True),
    ("all", False),
    ("skipped", False),
    ("returned", False),
    ("outlined reader", True),
    ("outlined writer", True),
    ("overlap", False),
  ],
)
def test_drops_only_unobservable_fills(monkeypatch, tmp_path, case, drops):
  prog = _build(case)
  results = []
  for mode in ("0", "1"):
    path = tmp_path / mode
    path.mkdir()
    monkeypatch.setenv("SCALY_EXP_DROP_DEAD_FILLS", mode)
    optimized = optimize_program(prog)
    assert any(n.op == Op.RANGE and n.attrs["name"] == "fill" for n in walk_program(optimized)) == (mode == "0" or not drops)
    out = np.full(4, -7.0)
    source = np.array([3.0, -0.0, np.nan, 8.0])
    _run_raw(optimized, path, [source, np.array([0], dtype=np.int32)], [out])
    results.append(out.tobytes())
  assert results[0] == results[1]
