"""Derived-callee keys and names: one digest-named helper per key, and clashes renamed at lowering."""

from __future__ import annotations

from typing import Annotated
import re

import numpy as np

import scaly as sc
from scaly.codegen.aot import render_c_source
from scaly.passes.range import lower_function


def _stage(name: str, scale: float) -> sc.Function:
  @sc.function(name)
  def stage(inputs: sc.Tup[Annotated[sc.Vector2d, "x"], Annotated[sc.Vector2d, "y"]]) -> Annotated[sc.AnyTensor, "z"]:
    x, y = inputs
    return scale * (x * y).sin()

  return stage


def test_helper_names_are_stable_across_fresh_builds() -> None:
  def render() -> str:
    stage = _stage("named_stage", 1.0)

    @sc.function("named_jacobian")
    def jacobian(inputs: sc.Tup[Annotated[sc.Vector2d, "x"], Annotated[sc.Vector2d, "y"]]) -> Annotated[sc.AnyTensor, "j"]:
      x, y = inputs
      return sc.jacobian(stage((x, y)) + stage((x, 2.0 * y)), x)

    return render_c_source(jacobian, vector_width=1)

  first = render()
  assert re.search(r"\bnamed_stage_fwd_[0-9a-f]{10}", first)
  assert render() == first


def test_same_named_callees_get_distinct_helper_procedures() -> None:
  first, second = _stage("twin", 1.0), _stage("twin", 3.0)

  @sc.function("twins")
  def twins(
    inputs: sc.Tup[Annotated[sc.Vector2d, "x"], Annotated[sc.Vector2d, "y"]],
  ) -> sc.Tup[Annotated[sc.AnyTensor, "a"], Annotated[sc.AnyTensor, "b"]]:
    x, y = inputs
    return sc.tup(first((x, y)) + first((x, 2.0 * y)), second((x, y)) + second((x, 2.0 * y)))

  jac = twins.factory("twins_jac", ["x", "y"], [sc.factory.Jac("a", "x"), sc.factory.Jac("b", "x")])
  procs = [str(proc.attrs["name"]) for proc in lower_function(jac).args[:-1]]
  helpers = [name for name in procs if "_fwd_" in name]
  assert len(helpers) == 2 and helpers[0] != helpers[1]
  x, y = np.array([0.3, -0.7]), np.array([1.1, 0.4])
  ja, jb = jac(x, y)
  np.testing.assert_allclose(ja, np.diag(np.cos(x * y) * y + np.cos(2 * x * y) * 2 * y), rtol=1e-14, atol=1e-14)
  np.testing.assert_allclose(jb, np.diag(3.0 * (np.cos(x * y) * y + np.cos(2 * x * y) * 2 * y)), rtol=1e-14, atol=1e-14)
