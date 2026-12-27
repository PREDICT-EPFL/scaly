"""Every op and domain Range IR adds for control flow, sparse products and runtime scatters prints and verifies."""

from __future__ import annotations

from typing import Annotated
import numpy as np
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
  "mapped<": lambda: sc.Function.build(lambda z: sc.vmap(_body, 6)(z).block(), (Annotated[sc.Expr[np.ndarray], (6, 3), "z"],), name="mapped"),
  "range.carried_loop carried<": lambda: sc.Function.build(
    lambda c0, xs: sc.scan(_step, c0, (xs,), length=5)[0],
    (
      Annotated[sc.Vector3d, "c0"],
      Annotated[sc.Vector5d, "xs"],
    ),
    name="carried",
  ),
  "range.call": lambda: sc.Function.build(lambda x: sc.print("{}", x.sin()).block(), (Annotated[sc.Vector3d, "x"],), name="printed"),
  "range.sparse_contract": lambda: sc.Function.build(
    lambda a, b: (a @ b).to_dense().block(),
    (
      Annotated[sc.AnyTensor, sc.TensorType((4, 4), pattern=_DIAG), "a"],
      Annotated[sc.AnyTensor, sc.TensorType((4, 4), pattern=_DIAG), "b"],
    ),
    name="contract",
  ),
  'range.store combine="add"': lambda: sc.Function.build(
    lambda x, i, v: sc.scatter(x, i, v, combine="add").block(),
    (
      Annotated[sc.Expr[np.ndarray], 6, "x"],
      Annotated[sc.DenseTensor, sc.TensorType((4,), sc.dtypes.int64), "i"],
      Annotated[sc.Vector4d, "v"],
    ),
    name="scattered",
  ),
}


@pytest.mark.parametrize("word", _FUNCTIONS)
def test_each_op_and_domain_prints_after_every_verified_pass(word: str) -> None:
  seen: dict[str, Sequence[RangeNode]] = {}
  lower_function(_FUNCTIONS[word](), observe_range=seen.__setitem__)
  assert list(seen) == ["rangeify", "inline_stores", "stages", "fuse", "scalarize", "schedule"]
  text = render_range_assembly(seen["rangeify"])
  assert all(w in text for w in word.split())
