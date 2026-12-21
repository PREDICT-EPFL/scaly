"""A guarded ratio may skip a division only when the ordered minimum keeps the same bits."""

from typing import Annotated

import numpy as np
import pytest

import scaly as sc
from scaly.function.model import as_concrete
from scaly.ir import program as p
from scaly.ir import range as r
from scaly.ir.program import ProgramOp as P, walk_program
from scaly.ir.types import dtypes
from scaly.passes.program.vector import LaneBuilder
from scaly.passes.range.bufferize import bufferize
from scaly.utils.names import NameScope
from tests.codegen.test_float32 import _run_raw
from tests.passes.range.test_rangeify import needs_cc

_SWITCH = "SCALY_EXP_GUARD_RATIO_MIN"
_F64 = dtypes.float64
_I64 = dtypes.int64
_BOOL = dtypes.bool_


def _float(value):
  return r.const(value, _F64)


def _lt(a, b):
  return r.alu(P.LT, a, b, dtype=_BOOL)


def _min(a, b):
  return r.alu(P.SELECT, _lt(a, b), a, b)


def _program(lengths, form):
  inputs, reductions = [], []
  for i, size in enumerate(lengths):
    s, d = (r.param(f"{name}{i}", max(size, 1), _F64, "input") for name in ("s", "d"))
    inputs.extend((s, d))
    trip = r.param(f"n{i}", 1, _I64, "input")
    if form == "runtime":
      inputs.append(trip)
      axis = r.range_(i, r.Carried(size, trip=True), r.index(trip, 0), axis_type=r.AxisType.REDUCE)
    else:
      axis = r.range_(i, r.Dense(size), axis_type=r.AxisType.REDUCE)
    s0, d0 = r.index(s, axis), r.index(d, axis)
    sign = r.alu(P.LE if form == "non_strict" else P.LT, d0, _float(0), dtype=_BOOL)
    if form == "negated_numerator":
      quotient = r.alu(P.DIV, r.alu(P.NEG, s0), d0)
    else:
      denom = s0 if form == "other_denominator" else d0
      quotient = r.alu(P.NEG, r.alu(P.DIV, s0, denom))
    term = r.alu(P.SELECT, sign, quotient, _float(np.inf))
    seed = _float({"positive": 1.0, "negative": -1.0, "nan": np.nan}.get(form, np.inf))
    if form == "carried":
      start = r.param(f"seed{i}", 1, _F64, "input")
      inputs.append(start)
      seed = r.index(start, 0)
    reductions.append(r.reduce("max" if form == "maximum" else "min", term, (axis,), seed))

  paired = _min(reductions[0], _min(reductions[1], _float(1))) * _float(0.99)
  output = r.param("result", len(reductions) + 1, _F64, "output")
  store = output
  for i, value in enumerate((*reductions, paired)):
    store = r.store(store, r.const(i), value, ())
  params = [p.buffer(n.attrs["name"], n.dtype, (n.attrs["size"],)) for n in (*inputs, output)]
  buffers = {n.attrs["name"]: n for n in params}
  names = NameScope(buffers)
  body = bufferize((store,), names, buffers, lanes=LaneBuilder(names))
  return p.program([p.proc("ratio_min", params, body)])


def _guards(program):
  return [
    n
    for n in walk_program(program)
    if n.op == P.IF and any(a.op == P.MUL for a in walk_program(n.args[0])) and any(a.op == P.DIV for a in walk_program(n.args[1]))
  ]


def _compare(monkeypatch, tmp_path, arrays, form="identity", *, seed=None, match=True):
  result = []
  lengths = len(arrays[0]), len(arrays[2])
  inputs = []
  for i, source in enumerate(arrays):
    inputs.append(source if len(source) else np.ones(1))
    if i % 2:
      if form == "runtime":
        inputs.append(np.array([lengths[i // 2]], dtype=np.int64))
      elif seed is not None:
        inputs.append(np.array([seed], dtype=np.float64))
  for enabled in (False, True):
    monkeypatch.setenv(_SWITCH, str(int(enabled)))
    program = _program(lengths, form)
    outputs = np.empty(3)
    directory = tmp_path / str(enabled)
    directory.mkdir()
    _run_raw(program, directory, tuple(inputs), (outputs,))
    assert len(_guards(program)) == (sum(n > 0 for n in lengths) if enabled and match else 0)
    result.append(outputs.view(np.uint64).copy())
  np.testing.assert_array_equal(result[0], result[1])
  return result[1]


def _bits(value):
  return np.uint64(value).view(np.float64).item()


_Q1, _Q2, _SNAN = (_bits(k) for k in (0x7FF8000000000111, 0x7FF8000000000222, 0x7FF0000000000055))
_SUB = _bits(1)


@needs_cc
@pytest.mark.parametrize(
  "first,second,other",
  [
    ((0.0, -1.0), (-0.0, -1.0), (1.0, 1.0)),
    ((-0.0, -1.0), (0.0, -1.0), (1.0, 1.0)),
    ((-0.0, -1.0), (1.0, 1.0), (0.0, -1.0)),
    ((0.0, -1.0), (1.0, 1.0), (-0.0, -1.0)),
    ((-2.0, -1.0), (_Q1, -1.0), (1.0, 1.0)),
    ((_Q1, -1.0), (_Q2, -1.0), (_Q2, -1.0)),
    ((_SNAN, -1.0), (1.0, 1.0), (1.0, 1.0)),
    ((0.25, _SNAN), (0.25, _Q1), (0.5, -1.0)),
    ((np.inf, -np.inf), (0.5, -1.0), (1.0, 1.0)),
    ((_bits(3), -_bits(0x7FE0000000000001)), (_SUB, -1.0), (1.0, 1.0)),
    ((-1.0, -1.0), (-np.inf, -np.inf), (1.0, 1.0)),
    ((5.0, -np.inf), (0.5, -1.0), (1.0, 1.0)),
    ((0.5, -1.0), (np.inf, -1.0), (1.0, 1.0)),
    ((-0.0, -1.0), (_SUB, -np.finfo(np.float64).max), (1.0, 1.0)),
    ((0.5, 0.0), (-1.0, -0.0), (1.0, np.inf)),
  ],
  ids=[
    "positive-then-negative-zero",
    "negative-then-positive-zero",
    "pair-positive-zero",
    "pair-negative-zero",
    "negative-then-nan",
    "distinct-nans",
    "signaling-numerator",
    "nan-directions",
    "infinity-over-infinity",
    "subnormal-ratio",
    "negative-then-infinity-over-infinity",
    "infinite-direction",
    "infinite-numerator",
    "zero-then-underflow",
    "no-negative-direction",
  ],
)
def test_edge_cases(monkeypatch, tmp_path, first, second, other):
  s0, d0, s1, d1 = np.ones(7), np.ones(7), np.ones(3), np.ones(3)
  s0[0], d0[0] = first
  s0[5], d0[5] = second
  s1[2], d1[2] = other
  _compare(monkeypatch, tmp_path, (s0, d0, s1, d1))


@needs_cc
@pytest.mark.parametrize("form", ["identity", "positive", "negated_numerator"])
@pytest.mark.parametrize("lengths", [(1, 1), (62, 73)])
def test_random(monkeypatch, tmp_path, form, lengths):
  rng = np.random.default_rng(42)
  a, b = lengths
  arrays = rng.uniform(0, 1, a), rng.normal(size=a), rng.uniform(0, 1, b), rng.normal(size=b)
  _compare(monkeypatch, tmp_path, arrays, form)


@needs_cc
def test_rounded_product_is_not_a_proof(monkeypatch, tmp_path):
  acc, d, s = map(float.fromhex, ("0x1.61955c37516bcp-1", "-0x1.e45a9e15896b2p+4", "0x1.4e7dc59977acfp+4"))
  assert d * -acc == s and -(s / d) < acc
  bits = _compare(monkeypatch, tmp_path, (np.array([acc, s]), np.array([-1.0, d]), np.ones(1), np.ones(1)))
  assert bits[0] == np.float64(-(s / d)).view(np.uint64)


@needs_cc
@pytest.mark.parametrize("seed", [1.0, -1.0, -0.0, _Q1], ids=["positive", "negative", "zero", "nan"])
def test_carried_incumbent(monkeypatch, tmp_path, seed):
  _compare(monkeypatch, tmp_path, (np.array([0.25, np.inf]), np.array([-1.0, -np.inf]), np.ones(1), -np.ones(1)), "carried", seed=seed)


@needs_cc
@pytest.mark.parametrize("form", ["maximum", "non_strict", "other_denominator", "negative", "nan", "runtime", "empty"])
def test_rejections(monkeypatch, tmp_path, form):
  sizes = (0, 0) if form == "empty" else (5, 1)
  a, b = sizes
  _compare(monkeypatch, tmp_path, (np.ones(a), -np.ones(a), np.ones(b), -np.ones(b)), form, match=False)


@needs_cc
def test_switch_partitions_jit_cache(monkeypatch):
  @sc.function("jit_guarded_ratio_min")
  def fn(s: Annotated[sc.VectorXd, 23], d: Annotated[sc.VectorXd, 23]) -> Annotated[sc.Scalar64, "minimum"]:
    return sc.where(d < 0, -(s / d), np.inf).min()

  fun = as_concrete(fn)
  paths = []
  for value in ("0", "1", "0"):
    monkeypatch.setenv(_SWITCH, value)
    paths.append(fun._compile().lib_path)
  assert paths[0] == paths[2] and paths[0] != paths[1]
