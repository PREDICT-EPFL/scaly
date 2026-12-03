"""Every op and domain Range IR adds for control flow, sparse products and runtime scatters prints and verifies."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

import scaly as sc
from scaly.ir.range import RangeNode
from scaly.ir.text import render_range_assembly
from scaly.ir.types import CanonicalPattern
from scaly.passes.range import lower_function_range

_DIAG = CanonicalPattern((4, 4), (0, 1, 2, 3), (0, 1, 2, 3))


@sc.function(sc.arg("x", 3), name="stage_body")
def _body(x):
  return x.sin() * x


@sc.function(sc.arg("c", 3), sc.arg("x", ()), name="step_body")
def _step(c, x):
  return c * x + 1.0


_FUNCTIONS = {
  "mapped<": lambda: sc.function(sc.arg("z", (6, 3)), name="mapped")(lambda z: sc.vmap(_body, 6)(z).block()),
  "range.carried_loop": lambda: sc.function(sc.arg("c0", 3), sc.arg("xs", 5), name="carried")(lambda c0, xs: sc.scan(_step, c0, (xs,), length=5)[0]),
  "carried<": lambda: sc.function(sc.arg("c0", 3), sc.arg("xs", 5), name="carried_domain")(lambda c0, xs: sc.scan(_step, c0, (xs,), length=5)[0]),
  "range.call": lambda: sc.function(sc.arg("x", 3), name="printed")(lambda x: sc.print("{}", x.sin()).block()),
  "range.sparse_contract": lambda: sc.function(sc.arg("a", sc.TensorType((5, 4, 4), pattern=_DIAG)), sc.arg("v", 4), name="contract")(
    lambda a, v: (a @ v).block()
  ),
  "range.scatter_add": lambda: sc.function(sc.arg("x", 6), sc.arg("i", sc.TensorType((4,), sc.dtypes.int64)), sc.arg("v", 4), name="scattered")(
    lambda x, i, v: sc.scatter(x, i, v).block()
  ),
}


@pytest.mark.parametrize("word", _FUNCTIONS)
def test_each_op_and_domain_prints_after_every_verified_pass(word: str) -> None:
  seen: dict[str, Sequence[RangeNode]] = {}
  lower_function_range(_FUNCTIONS[word](), observe_range=seen.__setitem__)
  assert list(seen) == ["rangeify", "remove_stage"]
  assert word in render_range_assembly(seen["rangeify"])
