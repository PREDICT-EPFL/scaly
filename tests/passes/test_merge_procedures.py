"""Procedures equal up to their local names are defined once and every call uses that definition."""

from __future__ import annotations

import re
from typing import Annotated

import numpy as np

import scaly as sc
from scaly.codegen import render_c_module
from scaly.ir import program as p
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.ir.types import dtypes
from scaly.passes.program.merge_procedures import merge_procedures
from tests.passes.range.test_rangeify import needs_cc

_I64 = sc.TensorType((), sc.dtypes.int64)


def _definitions(source: str, prefix: str) -> list[str]:
  return re.findall(rf"^static [^\n]*void ({prefix}\w*_raw)\(", source, re.M)


def _callees(program) -> list[str]:
  return [n.attrs["callee"] for n in walk_program(program.args[-1]) if n.op == ProgramOp.CALL]


@sc.function("relax_step")
def _relax_step(c: sc.Vector4d, d: Annotated[sc.VectorXd, 6]):
  return (c * 0.5 + (c * d[:4]).sin()).block()


@sc.function("relax")
def _relax(c0: sc.Vector4d, d: Annotated[sc.VectorXd, 6]):
  c, _ = sc.scan(_relax_step, c0, (sc.broadcast(d),), length=5)
  return (c + d[:4].cos()).block()


# The first three masks differ only in entries the callee never reads, and the third keeps every entry, so its call
# goes to the named function after the two others. The last drops an entry the callee reads after the loop.
_MASKS = np.array([[1.0, 1, 1, 1, 1, 0], [1.0, 1, 1, 1, 0, 1], [1.0, 1, 1, 1, 1, 1], [1.0, 1, 0, 1, 1, 1]])


@sc.function("relax_host")
def _relax_host(c: sc.Matrix44d, d: Annotated[sc.VectorXd, 6]):
  return sc.stack([_relax(c[i], d * _MASKS[i]) for i in range(4)]).block()


@needs_cc
def test_two_supports_of_a_carried_loop_call_one_procedure() -> None:
  module = render_c_module(_relax_host, vector_width=1)
  other, named, second, first = _callees(module.program)
  assert first == second == named == "relax" != other
  assert sorted(_definitions(module.body, "relax")) == ["relax_raw", f"{other}_raw"]
  rng = np.random.default_rng(587)
  c0, d = rng.normal(size=(4, 4)), rng.normal(size=6)
  expected = c0.copy()
  for _ in range(5):
    expected = expected * 0.5 + np.sin(expected * (d * _MASKS)[:, :4])
  expected += np.cos(d * _MASKS)[:, :4]
  np.testing.assert_allclose(_relax_host(c0, d), expected, rtol=1e-14)


@sc.function("relax_most")
def _relax_most(c: sc.Vector4d, d: Annotated[sc.VectorXd, 6]):
  return (_relax(c, d * _MASKS[0]) * 2.0).block()


@sc.function("relax_all_then_most")
def _relax_all_then_most(c: sc.Vector4d, d: Annotated[sc.VectorXd, 6]):
  return _relax_most(_relax(c, d), d)


@needs_cc
def test_a_named_procedure_is_defined_before_the_callers_it_gains() -> None:
  module = render_c_module(_relax_all_then_most, vector_width=1)
  assert _definitions(module.body, "relax") == ["relax_raw", "relax_most_raw"]
  rng = np.random.default_rng(706)
  c0, d = rng.normal(size=4), rng.normal(size=6)
  expected = c0
  for scale in (1.0, 2.0):
    for _ in range(5):
      expected = expected * 0.5 + np.sin(expected * d[:4])
    expected = scale * (expected + np.cos(d[:4]))
  np.testing.assert_allclose(_relax_all_then_most(c0, d), expected, rtol=1e-14)


@sc.function("grow")
def _grow(x: Annotated[sc.VectorXd, 16]):
  return (x * x + 1.0).sin().block()


@sc.function("shrink")
def _shrink(x: Annotated[sc.VectorXd, 16]):
  return (x - 2.0).cos().block()


@sc.function("twice")
def _twice(s: Annotated[sc.DenseTensor, _I64], x: Annotated[sc.VectorXd, 16], y: Annotated[sc.VectorXd, 16]):
  return (sc.cond(s, (_grow, _shrink), x) * sc.cond(s, (_grow, _shrink), y.exp())).block()


@needs_cc
def test_identical_branch_procedures_of_one_caller_are_defined_once() -> None:
  module = render_c_module(_twice, vector_width=1)
  callees = _callees(module.program)
  assert len(callees) == 4 and len(set(callees)) == 2
  assert sorted(_definitions(module.body, "(?:grow|shrink)")) == sorted(f"{name}_raw" for name in set(callees))
  x, y = np.linspace(-1.0, 1.0, 16), np.linspace(0.5, -0.5, 16)
  ey = np.exp(y)
  np.testing.assert_allclose(_twice(np.array(0), x, y), np.sin(x * x + 1.0) * np.sin(ey * ey + 1.0), rtol=1e-14)
  np.testing.assert_allclose(_twice(np.array(1), x, y), np.cos(x - 2.0) * np.cos(ey - 2.0), rtol=1e-14)


def test_callers_merge_once_the_procedure_they_call_gives_way_to_a_named_one() -> None:
  def proc(name: str, body) -> ProgramNode:
    out = p.buffer("out", dtypes.float64, (1,))
    return p.proc(name, (out,), (body(out),))

  def write(out: ProgramNode) -> ProgramNode:
    return p.store(p.view(out, (p.const_int(0),)), p.const_float(7.0))

  a, b = p.buffer("a", dtypes.float64, (1,)), p.buffer("b", dtypes.float64, (1,))
  procs = (
    proc("variant", write),
    proc("first", lambda out: p.call("variant", (out,))),
    proc("named", write),
    proc("second", lambda out: p.call("named", (out,))),
    p.proc("entry", (a, b), (p.call("first", (a,)), p.call("second", (b,)))),
  )
  program = ProgramNode(ProgramOp.PROGRAM, procs, {"proc_count": 5, "function_symbols": (("named", "named"),)}, dtype=dtypes.float64)
  merged = merge_procedures(program)
  assert [pr.attrs["name"] for pr in merged.args] == ["named", "first", "entry"]
  assert _callees(merged) == ["first", "first"]
