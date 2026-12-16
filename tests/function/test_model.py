from __future__ import annotations

from typing import Annotated

import numpy as np
import pytest

import scaly as sc
from scaly.function.concrete import ConcreteFunction
from scaly.function.model import as_concrete
from scaly.function.spec import _Leaf, _Tuple
from scaly.ir.expr import topo
from scaly.solvers.model import SolverDescriptor


def test_function_call_normalizes_raw_constant_args() -> None:
  @sc.function
  def inner(x: sc.Vector2d) -> Annotated[sc.AnyTensor, "y"]:
    return x + 1.0

  inner_const = inner(sc.const([1.0, 2.0]))

  @sc.function
  def outer() -> Annotated[sc.Vector2d, "out"]:
    return inner_const

  np.testing.assert_allclose(outer(), np.array([2.0, 3.0]))
  assert not inner_const.type.diff


def test_parameter_lists_and_inferred_output_nesting() -> None:
  @sc.function
  def nested(x: sc.Vector2d, p: sc.Tup[Annotated[sc.Scalar64, "p"]]):
    return x * p[0], (x.sum(),)

  result = nested(np.array([2.0, 3.0]), (np.array(4.0),))
  np.testing.assert_array_equal(result[0], [8.0, 12.0])
  np.testing.assert_array_equal(result[1][0], 5.0)
  assert as_concrete(nested).output_names == ("out0", "out1")
  assert nested.symbolic_call(sc.sym("x", 2), (sc.sym("p", ()),))[0].op == sc.ExprOp.CALL


def test_declaration_rejects_wrong_body_arity() -> None:
  import pytest

  with pytest.raises(TypeError, match="one annotation per positional parameter"):
    sc.Function.build(
      lambda x: x,
      (
        Annotated[sc.Vector2d, "x"],
        Annotated[sc.Vector2d, "y"],
      ),
    )
  with pytest.raises(TypeError, match="one annotation per positional parameter"):
    sc.Function.build(lambda *, x: x, (Annotated[sc.Vector2d, "x"],))


def test_build_validates_signature_and_records_descriptor_and_role() -> None:
  x = sc.sym("x", 2)
  input_spec, output_spec = _Tuple((_Leaf("x", sc.TensorType((2,))),)), _Leaf("y", sc.TensorType((2,)))
  descriptor = SolverDescriptor("built", "sqp", 2, 0, 0, (), (), (), 1)
  fn = ConcreteFunction.build("built", input_spec, [x], output_spec, [x.cos()], descriptor=descriptor, role="forward")
  assert (fn.descriptor, fn.role, fn.input_names, fn.output_names) == (descriptor, "forward", ("x",), ("y",))
  assert fn._replace(name="renamed").descriptor is descriptor
  np.testing.assert_allclose(fn._replace(descriptor=None)(np.array([0.1, 0.2])), np.cos([0.1, 0.2]))
  with pytest.raises(ValueError, match="output spec"):
    ConcreteFunction.build("bad", input_spec, [x], _Leaf("y", sc.TensorType((3,))), [x])
  with pytest.raises(ValueError, match="non-input"):
    ConcreteFunction.build("bad", _Leaf("c", sc.TensorType(())), [sc.const(2.0)], _Leaf("y", sc.TensorType(())), [sc.const(2.0)])
  with pytest.raises(TypeError, match="build"):
    ConcreteFunction("bad", input_spec, [x], output_spec, [x], (None,), (None,), fn.device)  # ty: ignore[invalid-argument-type]
  with pytest.raises(AttributeError):
    output_spec.names = ("renamed",)
  with pytest.raises(AttributeError):
    del output_spec.names


def test_call_helpers_record_their_role() -> None:
  @sc.function
  def inner(x: sc.Vector2d) -> Annotated[sc.AnyTensor, "y"]:
    return (x * x).sum()

  @sc.function
  def outer(z: Annotated[sc.MatrixXd, (3, 2)]) -> Annotated[sc.AnyTensor, "out"]:
    return sc.vmap(inner, 3)(z).sum()

  def roles(derived) -> set[str | None]:
    return {expr.attrs["callee"].role for expr in topo(as_concrete(derived).outputs) if expr.op in (sc.ExprOp.CALL, sc.ExprOp.LOOP)}

  assert roles(outer) == {None}
  assert roles(sc.forward(outer, "out", "z")) == {"forward"}
  assert roles(sc.adjoint(outer, "out", "z")) == {"adjoint"}
