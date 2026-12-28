"""Derived Functions built by AD inherit the primal callee's effective lowering hint."""

from __future__ import annotations

from typing import Annotated
import re

import numpy as np
import pytest

from scaly.function.concrete import ConcreteFunction
from scaly.function.model import as_concrete
from scaly.function.sugar import _mapped_call
import scaly as sc
from scaly.ad.forward import jvp, jvp_many
from scaly.ad.reverse import vjp
from scaly.ir.expr import is_map, topo
from scaly.ir.program import ProgramOp, walk_program
from scaly.ir.types import Lowering
from scaly.passes.range import lower_function, main_proc


def test_a_hinted_input_can_still_be_differentiated() -> None:
  x = sc.sym("x", 4)
  hinted = x.scalar()
  grad = sc.gradient(sc.sumsqr(hinted), hinted)
  function = ConcreteFunction._from_exprs("hinted_input_gradient", (hinted,), (grad,), ("x",), ("grad",))
  value = np.arange(4.0)
  np.testing.assert_array_equal(function(value), 2 * value)


def test_differentiation_inside_a_function_keeps_hinted_input_uses() -> None:
  @sc.function
  def derivatives(x: sc.Vector4d):
    hinted = x.scalar()
    product = hinted * x
    loss = sc.sumsqr(product)
    return (
      sc.gradient(sc.sumsqr(hinted), x),
      sc.gradient(loss, x),
      sc.jacobian(product, hinted),
      sc.hessian(loss, hinted),
      jvp(loss, hinted, sc.const(np.ones(4))),
      sc.sparse_jacobian(product, hinted).to_dense(),
      sc.sparse_hessian(loss, hinted).to_dense(),
    )

  value = np.arange(4.0)
  hinted_grad, mixed_grad, jac, hess, tangent, sparse_jac, sparse_hess = derivatives(value)
  np.testing.assert_array_equal(hinted_grad, 2 * value)
  np.testing.assert_array_equal(mixed_grad, 4 * value**3)
  np.testing.assert_array_equal(jac, np.diag(2 * value))
  np.testing.assert_array_equal(hess, np.diag(12 * value**2))
  np.testing.assert_array_equal(tangent, (4 * value**3).sum())
  np.testing.assert_array_equal(sparse_jac, jac)
  np.testing.assert_array_equal(sparse_hess, hess)


@pytest.mark.parametrize("hint", ["scalar", "block"])
def test_derived_procs_inherit_stage_hint(hint: Lowering) -> None:
  @sc.function("hint_stage")
  def stage(x: sc.Vector3d) -> Annotated[sc.AnyTensor, "y"]:
    return (x.sin() * (x @ sc.const(np.ones(3)))).with_lowering(hint)

  length = 4
  inputs = sc.Tup.of(
    Annotated[sc.Expr[np.ndarray], 3 * length, "z"],
    Annotated[sc.Expr[np.ndarray], 3 * length, "lam"],
    Annotated[sc.Expr[np.ndarray], 3 * length, "seed"],
    Annotated[sc.Expr[np.ndarray], (2, 3 * length), "seeds"],
  )
  outputs = sc.Tup.of(
    Annotated[sc.Expr[np.ndarray], "g"], Annotated[sc.Expr[np.ndarray], "h"], Annotated[sc.Expr[np.ndarray], "jm"], Annotated[sc.AnyTensor, "j"]
  )

  def fn_body(inputs):
    z, lam, seed, seeds = inputs
    mapped = _mapped_call(stage, length, [(z, 0, 3)])
    grad = vjp((mapped,), (z,), (lam,))[0]
    return (
      grad,
      jvp_many(grad, z, sc.const(np.tile(np.eye(3), (2, length)))),
      jvp_many(mapped, z, seeds),
      jvp(mapped, z, seed),
    )

  fn = sc.Function.build(fn_body, (inputs,), outputs=outputs, name="hint_chain")

  callees = {node.attrs["callee"] for node in topo(as_concrete(fn).outputs) if is_map(node)}
  names = [callee.name for callee in callees]
  helper = "[0-9a-f]{10}"
  assert sorted(re.sub(helper, "#", n) for n in names) == ["hint_stage_adj_#", "hint_stage_adj_#_fwd_#", "hint_stage_fwd_#", "hint_stage_fwd_#"]
  assert all(callee._effective_lowering == hint for callee in callees)
  procs = [main_proc(lower_function(callee)) for callee in callees]
  assert all(any(node.op == ProgramOp.FOR for node in walk_program(proc)) is (hint == "block") for proc in procs)
  assert not [
    (proc.attrs["name"], node) for proc in procs for node in walk_program(proc) if node.op == ProgramOp.RANGE and node.attrs["name"].startswith("c_")
  ]
