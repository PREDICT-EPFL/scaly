"""Every op and domain Range IR adds for control flow, sparse products and runtime scatters prints and verifies."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

import scaly as sc
from scaly.ir.range import RangeNode
from scaly.ir.text import render_range_assembly
from scaly.ir.types import CanonicalPattern
from scaly.passes.range import lower_function

_DIAG = CanonicalPattern((4, 4), (0, 1, 2, 3), (0, 1, 2, 3))


@sc.function("stage_body")
def _body(x: sc.Vector3d):
  return x.sin() * x


@sc.function("step_body")
def _step(c: sc.Vector3d, x: sc.Scalar64):
  return c * x + 1.0


_FUNCTIONS = {
  "mapped<": lambda: sc.Function.from_trees(lambda z: sc.vmap(_body, 6)(z).block(), (sc.arg("z", (6, 3)),), name="mapped"),
  "range.carried_loop carried<": lambda: sc.Function.from_trees(
    lambda c0, xs: sc.scan(_step, c0, (xs,), length=5)[0],
    (
      sc.arg("c0", 3),
      sc.arg("xs", 5),
    ),
    name="carried",
  ),
  "range.call": lambda: sc.Function.from_trees(lambda x: sc.print("{}", x.sin()).block(), (sc.arg("x", 3),), name="printed"),
  "range.sparse_contract": lambda: sc.Function.from_trees(
    lambda a, v: (a @ v).block(),
    (
      sc.arg("a", sc.TensorType((5, 4, 4), pattern=_DIAG)),
      sc.arg("v", 4),
    ),
    name="contract",
  ),
  "range.scatter_add": lambda: sc.Function.from_trees(
    lambda x, i, v: sc.scatter(x, i, v).block(),
    (
      sc.arg("x", 6),
      sc.arg("i", sc.TensorType((4,), sc.dtypes.int64)),
      sc.arg("v", 4),
    ),
    name="scattered",
  ),
}


@pytest.mark.parametrize("word", _FUNCTIONS)
def test_each_op_and_domain_prints_after_every_verified_pass(word: str) -> None:
  seen: dict[str, Sequence[RangeNode]] = {}
  lower_function(_FUNCTIONS[word](), observe_range=seen.__setitem__)
  assert list(seen) == ["rangeify", "inline_stores", "scalarize", "schedule"]
  text = render_range_assembly(seen["rangeify"])
  assert all(w in text for w in word.split())
