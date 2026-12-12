"""Typed parameters survive lowering through a function call."""

import numpy as np


def test_non_float64_callee_leaves_are_typed_parameters() -> None:
  from scaly.function.concrete import ConcreteFunction
  from scaly.ir.expr import Expr

  x = Expr.sym("x", ())
  z = Expr.sym("z", (), dtype="int64")
  child = ConcreteFunction._from_exprs("typed_child", [z], [z > 2], ["z"], ["y"])
  fn = ConcreteFunction._from_exprs("typed_parent", [x], [child(Expr.const(3, dtype="int64")).cast("float64") + x], ["x"], ["y"])
  assert fn(np.array(1.0)) == 2.0
