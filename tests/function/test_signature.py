"""Function signatures, argument validation and result nesting."""

from __future__ import annotations

from typing import Annotated, Any, cast

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
from scaly.codegen import render_c_api_header
from scaly.function.model import as_concrete
from scaly.function.spec import _Leaf, _Spec, _Tuple


@sc.function
def duplicate(x: sc.Vector3d) -> sc.Tup[Annotated[sc.Vector3d, "first"], Annotated[sc.Vector3d, "second"]]:
  return sc.tup(x, x)


@sc.function
def multiply(inputs: sc.Tup[Annotated[sc.Vector3d, "x"], Annotated[sc.Vector3d, "y"]]) -> Annotated[sc.Vector3d, "prod"]:
  x, y = inputs
  return x * y


@sc.function
def square(x: sc.Vector3d) -> sc.AnyTensor:
  return multiply.symbolic_call(duplicate.symbolic_call(x))


@sc.function
def cost(inputs: sc.Tup[Annotated[sc.Vector3d, "x"], Annotated[sc.Scalar64, "p"]]) -> Annotated[sc.Scalar64, "f"]:
  x, p = inputs
  return (x * x).sum() * p


@sc.function
def step(
  inputs: sc.Tup[
    sc.Tup[Annotated[sc.Vector4d, "state"], Annotated[sc.Vector2d, "u"]],
    sc.Tup[Annotated[sc.VectorXd, 10, "pw"], Annotated[sc.Vector3d, "physics"], Annotated[sc.Scalar64, "dt"]],
  ],
) -> Annotated[sc.Vector4d, "next"]:
  (state, _u), (_pw, _physics, _dt) = inputs
  return state


@sc.function
def step_flat(
  inputs: sc.Tup[
    Annotated[sc.Vector4d, "state"],
    Annotated[sc.Vector2d, "u"],
    Annotated[sc.VectorXd, 10, "pw"],
    Annotated[sc.Vector3d, "physics"],
    Annotated[sc.Scalar64, "dt"],
  ],
) -> Annotated[sc.Vector4d, "next"]:
  state, _u, _pw, _physics, _dt = inputs
  return state


def test_tensor_shapes_and_tuple_sizes() -> None:
  assert _Leaf("x", 3).shapes == ((3,),)
  assert _Leaf("P", (2, 2)).shapes == ((2, 2),)
  assert _Leaf("s", ()).shapes == ((),)
  with pytest.raises(TypeError, match="inferred"):
    _ = _Leaf("f").shapes

  assert _Tuple(
    (
      _Leaf("a", 1),
      _Leaf("b", 1),
    )
  ).names == ("a", "b")
  eight = _Tuple((*(_Leaf(f"x{i}", 1) for i in range(8)),))
  assert eight.size == 8
  assert _Tuple((_Leaf("a", 1),)).symbols()[0].shape == (1,)
  with pytest.raises(TypeError, match="nest for more"):
    sc.Function.build(lambda xs: xs, inputs=(sc.Tup.of(*([sc.Vector1d] * 9)),))

  nested = _Tuple(
    (
      _Tuple(
        (
          _Leaf("a", 1),
          _Leaf("b", 1),
        )
      ),
      _Leaf("c", 1),
    )
  )
  assert nested.names == ("a", "b", "c")
  assert nested.size == 3


def test_parameter_names_are_unique_and_symbols_follow_structure() -> None:
  with pytest.raises(ValueError, match="duplicate"):
    _Tuple(
      (
        _Leaf("x", 3),
        _Leaf("x", 3),
      )
    )
  with pytest.raises(ValueError, match="duplicate"):
    _Tuple(
      (
        _Tuple(
          (
            _Leaf("x", 3),
            _Leaf("y", 3),
          )
        ),
        _Leaf("x", 1),
      )
    )

  symbols = _Tuple(
    (
      _Tuple(
        (
          _Leaf("a", 1),
          _Leaf("b", 2),
        )
      ),
      _Leaf("c", ()),
    )
  ).symbols()
  assert isinstance(symbols, tuple)
  assert isinstance(symbols[0], tuple)
  assert symbols[0][1].name == "b"
  assert symbols[0][1].shape == (2,)
  assert symbols[1].shape == ()

  spec = _Tuple(
    (
      _Leaf("u", 2),
      _Leaf("s"),
    )
  )
  assert spec.relabel("lam:").names == ("lam:u", "lam:s")
  resolved = spec.with_types((sc.TensorType((2,)), sc.TensorType((1,))))
  assert resolved.shapes == ((2,), (1,))
  assert isinstance(resolved, _Spec)


def test_function_declarations_own_names_shapes_and_structure() -> None:
  assert as_concrete(duplicate).input_names == ("x",)
  assert as_concrete(duplicate).output_names == ("first", "second")
  assert as_concrete(duplicate).output_shapes == ((3,), (3,))
  assert as_concrete(multiply).output_shapes == ((3,),)
  assert as_concrete(step).input_names == as_concrete(step_flat).input_names == ("state", "u", "pw", "physics", "dt")
  assert as_concrete(step).input_shapes == as_concrete(step_flat).input_shapes

  duplicated = duplicate.numerical_call(np.arange(3.0))
  assert isinstance(duplicated, tuple)
  assert len(duplicated) == 2
  np.testing.assert_array_equal(duplicated[0], np.arange(3.0))

  stepped = step.numerical_call(
    (
      (np.arange(4.0), np.arange(2.0)),
      (np.arange(10.0), np.arange(3.0), np.array(0.1)),
    )
  )
  np.testing.assert_array_equal(stepped, np.arange(4.0))
  assert as_concrete(square).output_shapes == ((3,),)

  assert render_c_api_header(step) == render_c_api_header(step_flat).replace("step_flat", "step")


def test_function_call_validation_uses_signature() -> None:
  with pytest.raises(ValueError, match="expected shape"):
    duplicate.numerical_call(np.zeros(4))
  with pytest.raises(ValueError, match="expected shape"):
    multiply.symbolic_call((sc.sym("x", 3), sc.sym("y", 2)))
  with pytest.raises(ValueError, match="declared structure"):
    step.numerical_call(cast(Any, (np.zeros(4), np.zeros(2), np.zeros(10), np.zeros(3), np.array(0.1))))
  with pytest.raises(ValueError, match="declared structure"):
    step_flat.numerical_call(cast(Any, ((np.zeros(4), np.zeros(2)), (np.zeros(10), np.zeros(3), np.array(0.1)))))

  with pytest.raises(TypeError, match="expected shape"):
    sc.Function.build(lambda x: x, (Annotated[sc.Vector3d, "x"],), outputs=Annotated[sc.Vector2d, "y"])
  with pytest.raises((TypeError, ValueError), match="declared 2 outputs|declared structure"):
    sc.Function.build(
      cast(Any, lambda x: x), (Annotated[sc.Vector3d, "x"],), outputs=sc.Tup.of(Annotated[sc.AnyTensor, "a"], Annotated[sc.AnyTensor, "b"])
    )


def test_derivatives_preserve_source_nesting() -> None:
  grad = sc.gradient(cost, "f", "x")
  hess = sc.hessian(cost, "f", "x")
  jac = sc.jacobian(square, "square", "x")
  fwd = sc.forward(cost, "f", "x")
  adj = sc.adjoint(square, "square", "x")
  hess_l = sc.lagrangian_hessian(duplicate, "x")

  assert as_concrete(grad).input_names == ("x", "p")
  assert as_concrete(grad).output_names == ("grad_f_x",)
  assert as_concrete(grad).output_shapes == ((3,),)
  assert as_concrete(hess).output_names == ("hess_f_x_x",)
  assert as_concrete(hess).output_shapes == ((3, 3),)
  assert as_concrete(jac).output_shapes == ((3, 3),)
  assert as_concrete(fwd).input_names == ("x", "p", "fwd:x")
  assert as_concrete(fwd).output_shapes == ((),)
  assert as_concrete(adj).input_names == ("x", "lam:square")
  assert as_concrete(adj).output_shapes == ((3,),)
  assert as_concrete(hess_l).input_names == ("x", "lam:first", "lam:second")
  assert as_concrete(hess_l).output_shapes == ((3, 3),)

  np.testing.assert_allclose(
    fwd.numerical_call(*((np.arange(3.0), np.array(2.0)), np.ones(3))),
    12.0,
  )

  with pytest.raises(ValueError, match=r"declared \('x', 'p'\)"):
    sc.gradient(cost, "f", "z")
  with pytest.raises(ValueError, match=r"declared \('f',\)"):
    sc.gradient(cost, "h", "x")
  with pytest.raises(ValueError, match="scalar"):
    sc.gradient(duplicate, "first", "x")
  with pytest.raises(ValueError, match="scalar"):
    sc.hessian(duplicate, "first", "x")
  with pytest.raises(ValueError, match="unknown name 'z'"):
    sc.forward(cost, "f", "z")
  with pytest.raises(ValueError, match="unknown name 'y'"):
    sc.lagrangian_hessian(duplicate, "y")


def test_seeded_derivatives_accept_nondifferentiable_leaves() -> None:
  @sc.function
  def frozen_square(x: Annotated[sc.DenseTensor, sc.TensorType((2,), diff=False)]) -> Annotated[sc.AnyTensor, "y"]:
    return x * x

  fwd = sc.forward(frozen_square, "y", "x")
  adj = sc.adjoint(frozen_square, "y", "x")
  x = np.array([2.0, 3.0])

  assert not as_concrete(fwd).input_spec.types[-1].diff
  assert not as_concrete(adj).input_spec.types[-1].diff
  np.testing.assert_array_equal(fwd(*(x, np.ones(2))), 2.0 * x)
  np.testing.assert_array_equal(adj(*(x, np.ones(2))), 2.0 * x)


def test_lagrangian_hessians_accept_constant_output_leaves() -> None:
  @sc.function
  def objective(x: sc.Vector2d) -> sc.Tup[Annotated[sc.AnyTensor, "cost"], Annotated[sc.AnyTensor, "constant"]]:
    return sc.tup((x * x).sum(), sc.const(1.0))

  dense = sc.lagrangian_hessian(objective, "x")
  compact = sc.sparse_lagrangian_hessian(objective, "x")
  inputs = (np.array([2.0, 3.0]), (np.array(1.5), np.array(7.0)))

  assert not as_concrete(dense).input_spec.types[-1].diff
  assert not as_concrete(compact).input_spec.types[-1].diff
  np.testing.assert_array_equal(dense(*inputs), 3.0 * np.eye(2))
  np.testing.assert_array_equal(sparse.coo_array(compact(*inputs)).toarray(), 3.0 * np.eye(2))


def test_call_dispatches_on_leaf_kind() -> None:
  """``__call__`` routes to ``symbolic_call`` or ``numerical_call`` by the leaves it is given."""
  xv, yv = np.arange(3.0), np.ones(3)

  np.testing.assert_allclose(multiply((xv, yv)), multiply.numerical_call((xv, yv)))
  assert multiply((sc.sym("a", 3), sc.sym("b", 3))).op == sc.ExprOp.CALL

  # A single tensor is passed and returned directly.
  assert not isinstance(multiply((xv, yv)), tuple)
  first, second = duplicate(xv)
  assert isinstance(first, np.ndarray)
  np.testing.assert_allclose(first, xv)
  np.testing.assert_allclose(second, xv)

  with pytest.raises(TypeError, match="mix Expr and numerical leaves"):
    multiply(cast(Any, (sc.sym("a", 3), yv)))

  # A constant leaf has to be lifted for the symbolic reading; the dispatch never guesses.
  assert multiply((sc.const(xv), sc.sym("b", 3))).op == sc.ExprOp.CALL


def test_call_dispatch_predicates_ignore_structure() -> None:
  """Incorrect nesting is reported against the declared names, not as a kind mismatch."""
  spec = _Tuple(
    (
      _Leaf("x", 3),
      _Leaf("y", 3),
    )
  )
  assert spec.is_symbolic((sc.sym("a", 3), sc.sym("b", 3)))
  assert not spec.is_numerical((sc.sym("a", 3), sc.sym("b", 3)))
  assert spec.is_numerical((np.zeros(3), np.zeros(3)))
  assert not spec.is_symbolic((np.zeros(3), np.zeros(3)))
  # Neither predicate consults the structure, so the flattener owns that message.
  assert spec.is_symbolic(cast(Any, (sc.sym("a", 3),)))
  with pytest.raises(ValueError, match="does not have the declared structure"):
    multiply(cast(Any, (np.zeros(3),)))
