"""Padding stores can move ahead of Cholesky's pivot check when their storage is independent."""

from collections import Counter

import numpy as np
import pytest

import scaly as sc
from scaly.ir import program as p
from scaly.ir import range as r
from scaly.ir.program import ProgramOp, walk_program
from scaly.passes.program.vector import LaneBuilder
from scaly.passes.range.bufferize import bufferize
from scaly.utils.names import NameScope
from tests.codegen.test_float32 import _run_raw
from tests.passes.range.test_rangeify import needs_cc

_SWITCH = "SCALY_EXP_SHARE_ACROSS_FILLS"
_F64 = sc.dtypes.float64
_I32 = sc.dtypes.int32


def _factor(*, overlap):
  a = r.param("a", 9, _F64, "input")
  b = r.param("b", 6, _F64, "input")
  matrix = r.param("matrix", 9, _F64, "private")
  padded = r.param("padded", 9, _F64, "private")
  status = r.param("status", 1, _I32, "output")
  product = r.param("product", 9, _F64, "output")
  factor = r.param("factor", 9, _F64, "output")
  zero = r.const(0.0, _F64)
  i = r.range_(0, r.Dense(9))
  ready = r.store(matrix, i, r.alu(ProgramOp.ABS, r.index(a, i)), (i,))

  lower = {}
  failure = r.const(0, _I32)
  for row in range(3):
    for col in range(row + 1):
      value = r.index(ready, 3 * row + col)
      for k in range(col):
        value = value - lower[row, k] * lower[col, k]
      if col == row:
        failed = r.alu(ProgramOp.AND, r.alu(ProgramOp.LE, value, zero), r.alu(ProgramOp.EQ, failure, r.const(0, _I32)))
        failure = r.alu(ProgramOp.SELECT, failed, r.const(row + 1, _I32), failure)
        lower[row, col] = r.alu(ProgramOp.SQRT, value)
      else:
        lower[row, col] = r.alu(ProgramOp.DIV, value, lower[col, col])
  checked = r.store(status, r.const(0), failure, ())

  row, col = r.range_(1, r.Dense(2)), r.range_(2, r.Dense(3))
  bottom = r.store(padded, 6 + col, zero, (col,))
  right = r.store(bottom, 3 * row + 2, zero, (row,))
  solved = {}
  for row_number in range(3):
    for rhs in range(2):
      value = r.index(b, 2 * row_number + rhs)
      for k in range(row_number):
        value = value - lower[row_number, k] * solved[k, rhs]
      solved[row_number, rhs] = r.alu(ProgramOp.DIV, value, lower[row_number, row_number])

  update = right
  for left in range(2):
    for rhs in range(2):
      value = sum((solved[k, left] * solved[k, rhs] for k in range(3)), zero)
      update = r.store(update, r.const(3 * left + rhs), value, ())
  exported = r.store(product, i, r.alu(ProgramOp.NEG, r.index(update, i)), (i,))
  factors = factor
  for j in range(9):
    row_number, col_number = divmod(j, 3)
    factors = r.store(factors, r.const(j), lower.get((row_number, col_number), zero), ())

  params = [p.buffer(n.attrs["name"], n.dtype, (n.attrs["size"],)) for n in (a, b, status, product, factor)]
  storage = p.buffer("matrix_storage", _F64, (9,), address_space="private")
  # A separate logical Range parameter can still view the same Program storage.
  pad = storage if overlap else p.buffer("pad_storage", _F64, (9,), address_space="private")
  buffers = {n.attrs["name"]: n for n in (*params, storage, pad)}
  buffers.update(matrix=storage, padded=p.view(pad, [p.const_int(0)]))
  names = NameScope(buffers)
  body = bufferize((checked, update, factors, exported), names, buffers, lanes=LaneBuilder(names))
  locals_ = [storage] if overlap else [storage, pad]
  return p.program([p.proc("factor", params, [*locals_, *body])])


def _operations(program):
  proc = program.args[0]
  return Counter(
    node.op
    for stmt in proc.args[proc.attrs["param_count"] :]
    for node in walk_program(stmt)
    if node.dtype == _F64 and node.op in (ProgramOp.SQRT, ProgramOp.DIV)
  )


@needs_cc
@pytest.mark.parametrize("overlap", [False, True])
def test_share_across_fills(monkeypatch, tmp_path, overlap):
  positive = np.array([[4.0, 1.0, 1.0], [1.0, 3.0, 0.5], [1.0, 0.5, 2.0]])
  indefinite = positive.copy()
  indefinite[2, 2] = 0.0
  b = np.arange(6, dtype=np.float64).reshape(3, 2) / 4
  outputs = []
  counts = []
  for enabled in (False, True):
    monkeypatch.setenv(_SWITCH, str(int(enabled)))
    program = _factor(overlap=overlap)
    counts.append(_operations(program))
    cases = []
    for i, a in enumerate((positive, indefinite)):
      status = np.zeros(1, dtype=np.int32)
      product, factor = np.zeros((3, 3)), np.zeros((3, 3))
      directory = tmp_path / f"{enabled}-{i}"
      directory.mkdir()
      _run_raw(program, directory, (a, b), (status, product, factor))
      assert status[0] == (3 if i else 0)
      if not overlap and not i:
        expected = np.linalg.cholesky(a)
        np.testing.assert_allclose(factor, expected)
        solved = np.linalg.solve(expected, b)
        np.testing.assert_allclose(product, np.pad(-solved.T @ solved, ((0, 1), (0, 1))))
      cases.append((status.tobytes(), product.tobytes(), factor.tobytes()))
    outputs.append(cases)
  assert outputs[0] == outputs[1]
  if overlap:
    assert counts[0] == counts[1]
  else:
    assert (counts[0][ProgramOp.SQRT], counts[0][ProgramOp.DIV]) == (5, 12)
    assert (counts[1][ProgramOp.SQRT], counts[1][ProgramOp.DIV]) == (3, 9)
