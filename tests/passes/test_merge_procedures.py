"""Procedures equal up to their local names are defined once and every call uses that definition."""

from __future__ import annotations

import re

import numpy as np

import scaly as sc
from scaly.codegen import render_c_module
from scaly.ir.program import ProgramOp, walk_program
from tests.passes.range.test_rangeify import needs_cc

_I64 = sc.TensorType((), sc.dtypes.int64)


def _definitions(source: str, prefix: str) -> list[str]:
  return re.findall(rf"^static [^\n]*void ({prefix}\w*_raw)\(", source, re.M)


def _callees(program) -> list[str]:
  return [n.attrs["callee"] for n in walk_program(program.args[-1]) if n.op == ProgramOp.CALL]


@sc.function(sc.arg("c", 4), sc.arg("d", 6), name="relax_step")
def _relax_step(c, d):
  return (c * 0.5 + (c * d[:4]).sin()).block()


@sc.function(sc.arg("c0", 4), sc.arg("d", 6), name="relax")
def _relax(c0, d):
  c, _ = sc.scan(_relax_step, c0, (sc.broadcast(d),), length=5)
  return (c + d[:4].cos()).block()


# The first three masks differ only in entries the callee never reads, and the third keeps every entry, so its call
# goes to the named function after the two others. The last drops an entry the callee reads after the loop.
_MASKS = np.array([[1.0, 1, 1, 1, 1, 0], [1.0, 1, 1, 1, 0, 1], [1.0, 1, 1, 1, 1, 1], [1.0, 1, 0, 1, 1, 1]])


@sc.function(sc.arg("c", (4, 4)), sc.arg("d", 6), name="relax_host")
def _relax_host(c, d):
  return sc.stack([_relax(c[i], d * _MASKS[i]) for i in range(4)]).block()


@needs_cc
def test_two_supports_of_a_carried_loop_call_one_procedure() -> None:
  module = render_c_module(_relax_host, vector_width=1)
  first, second, named, other = _callees(module.program)
  assert first == second == named == "relax" != other
  assert sorted(_definitions(module.body, "relax")) == ["relax_raw", f"{other}_raw"]
  rng = np.random.default_rng(587)
  c0, d = rng.normal(size=(4, 4)), rng.normal(size=6)
  expected = c0.copy()
  for _ in range(5):
    expected = expected * 0.5 + np.sin(expected * (d * _MASKS)[:, :4])
  expected += np.cos(d * _MASKS)[:, :4]
  np.testing.assert_allclose(_relax_host(c0, d), expected, rtol=1e-14)


@sc.function(sc.arg("x", 16), name="grow")
def _grow(x):
  return (x * x + 1.0).sin().block()


@sc.function(sc.arg("x", 16), name="shrink")
def _shrink(x):
  return (x - 2.0).cos().block()


@sc.function(sc.arg("s", _I64), sc.arg("x", 16), sc.arg("y", 16), name="twice")
def _twice(s, x, y):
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
