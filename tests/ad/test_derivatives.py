from __future__ import annotations

from collections.abc import Callable

from tests.matmul_cases import SHAPES

from scaly.ir.expr import _scatter_zero

from typing import Annotated

import numpy as np
import pytest

from scaly.function.model import as_concrete
from scaly.function.sugar import _mapped_call
import scaly as sc
from scaly.ad import finite_difference
from scaly.ir.expr import substitute, topo
from scaly.passes.expr import simplify_cse_fixpoint


def _vmap_vjp_piece(name: str, nargs: int = 1) -> sc.Function:
  leaves = [Annotated[sc.Vector2d, f"x{i}"] for i in range(nargs)]

  def piece_body(inputs):
    first, *rest = (inputs,) if nargs == 1 else inputs
    out = first * first + first.sin()
    for inp in rest:
      out = out + first * inp + inp.sin()
    return out

  piece = sc.Function.build(piece_body, (leaves[0] if nargs == 1 else sc.Tup.of(*leaves),), outputs=Annotated[sc.AnyTensor, "y"], name=name)

  return piece


def _assert_vmap_vjp_matches_unrolled_and_fd(
  name: str, callee: sc.Function, length: int, specs: Callable[[sc.Expr], list[tuple[sc.Expr, int, int]]], zv: np.ndarray
) -> None:
  def objectives(z: sc.Expr, lam: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    bound = specs(z)
    mapped = _mapped_call(callee, length, bound)
    unrolled = sc.concat(
      [
        callee(
          *as_concrete(callee).input_spec.unflatten(
            tuple(
              outer[start + it * stride : start + it * stride + formal.size]
              for formal, (outer, start, stride) in zip(as_concrete(callee).inputs, bound, strict=True)
            )
          )
        )
        for it in range(length)
      ]
    )
    return sc.dot(lam, mapped), sc.dot(lam, unrolled)

  lam_size = length * as_concrete(callee).outputs[0].size
  inputs = sc.Tup.of(Annotated[sc.Expr[np.ndarray], zv.size, "z"], Annotated[sc.Expr[np.ndarray], lam_size, "lam"])

  def grad_fn_body(inputs):
    z, lam = inputs
    mapped_obj, unrolled_obj = objectives(z, lam)
    (mapped_grad,) = sc.vjp((mapped_obj,), (z,), (sc.const(1.0),))
    (unrolled_grad,) = sc.vjp((unrolled_obj,), (z,), (sc.const(1.0),))
    return mapped_grad, unrolled_grad

  grad_fn = sc.Function.build(
    grad_fn_body,
    (inputs,),
    outputs=sc.Tup.of(Annotated[sc.Expr[np.ndarray], zv.shape, "mapped"], Annotated[sc.Expr[np.ndarray], zv.shape, "unrolled"]),
    name=f"{name}_grads",
  )

  def obj_fn_body(inputs):
    return objectives(*inputs)[0]

  obj_fn = sc.Function.build(obj_fn_body, (inputs,), outputs=Annotated[sc.AnyTensor, "objective"], name=f"{name}_objective")

  lamv = np.random.default_rng(10).normal(size=lam_size)

  mapped_value, unrolled_value = grad_fn((zv, lamv))
  fd = finite_difference(lambda value: obj_fn((value, lamv)), zv).reshape(-1)
  np.testing.assert_allclose(mapped_value, unrolled_value, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(mapped_value, fd, rtol=1e-6, atol=1e-7)


def test_vjp_broadcast_and_multi_output_accumulates_adjoint() -> None:
  @sc.function("vjp")
  def f(
    inputs: sc.Tup[Annotated[sc.MatrixXd, (2, 3), "x"], Annotated[sc.Vector3d, "b"]],
  ) -> sc.Tup[Annotated[sc.MatrixXd, (2, 3), "grad_x"], Annotated[sc.Vector3d, "grad_b"]]:
    x, b = inputs
    y0 = (x + b).sum()
    y1 = (x * b).sum()
    (grad_x, grad_b) = sc.vjp((y0, y1), (x, b), (sc.const(2.0), sc.const(-0.5)))
    return sc.tup(grad_x, grad_b)

  xv = np.arange(6.0).reshape(2, 3)
  bv = np.array([0.5, 1.5, 2.5])

  gx, gb = f((xv, bv))
  np.testing.assert_allclose(gx, np.broadcast_to(2.0 - 0.5 * bv, xv.shape))
  np.testing.assert_allclose(gb, np.full(3, 4.0) - 0.5 * xv.sum(axis=0))


def test_vjp_nested_calls_shared_symbol_matches_fd_and_jvp() -> None:
  # The CALL VJP inlines the callee adjoint and substitutes formals with actuals. The caller here
  # reuses the callee's formal symbol `x`, so the substitution must not rewrite occurrences of `x`
  # inside the incoming cotangent (which the second call's adjoint injects into the first call's).
  @sc.function("sq")
  def f(x: sc.Vector1d) -> Annotated[sc.AnyTensor, "y"]:
    return x * x

  @sc.function("nested_sq")
  def fn(x: sc.Vector1d) -> sc.Tup[Annotated[sc.Vector1d, "rev"], Annotated[sc.Vector1d, "fwd"]]:
    k1 = f(2 * x)
    k2 = f(x + k1)
    (grad_rev,) = sc.vjp((k2,), (x,), (sc.const(np.ones(1)),))
    return sc.tup(grad_rev, sc.jacobian(k2, x).reshape((1,)))

  assert as_concrete(fn).inputs == as_concrete(f).inputs

  rev, fwd = fn(np.array([1.0]))
  np.testing.assert_allclose(rev, [90.0], rtol=1e-12)  # d/dx (x + 4x^2)^2 at x=1
  np.testing.assert_allclose(rev, fwd, rtol=1e-12)


def test_vjp_nested_call_rk4_matches_jvp_transpose_and_fd() -> None:
  # RK4 body calling an inner Function 4x with shared symbols: reverse must equal J^T lam and FD,
  # and the exact Hessian of lam^T rk4(x) must come out symmetric.
  from scaly.ad import hessian  # noqa: PLC0415

  rng = np.random.default_rng(7)

  @sc.function("ode2")
  def ode(inputs: sc.Tup[Annotated[sc.Vector2d, "x"], Annotated[sc.Vector1d, "u"]]) -> Annotated[sc.AnyTensor, "f"]:
    x, u = inputs
    return sc.stack([x[0] * x[1] + u[0], x[0].tanh() - x[1] * x[1]])

  def rk4(x: sc.Expr, u: sc.Expr) -> sc.Expr:
    dt = 0.1
    k1 = ode((x, u))
    k2 = ode((x + (dt / 2) * k1, u))
    k3 = ode((x + (dt / 2) * k2, u))
    k4 = ode((x + dt * k3, u))
    return x + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

  inputs = sc.Tup.of(Annotated[sc.Vector2d, "x"], Annotated[sc.Vector1d, "u"], Annotated[sc.Vector2d, "lam"])

  def fn_body(inputs):
    x, u, lam = inputs
    xnext = rk4(x, u)
    (grad_rev,) = sc.vjp((xnext,), (x,), (lam,))
    jac_t_lam = sc.jacobian(xnext, x).transpose((1, 0)) @ lam
    return grad_rev, jac_t_lam, hessian(sc.dot(lam, xnext), x)

  fn = sc.Function.build(
    fn_body,
    (inputs,),
    outputs=sc.Tup.of(Annotated[sc.Vector2d, "rev"], Annotated[sc.Vector2d, "fwd"], Annotated[sc.Expr[np.ndarray], (2, 2), "hess"]),
    name="rk4_adj",
  )

  def obj_body(inputs):
    x, u, lam = inputs
    return sc.dot(lam, rk4(x, u))

  obj = sc.Function.build(obj_body, (inputs,), outputs=Annotated[sc.AnyTensor, "obj"], name="rk4_obj")

  xv, uv, lamv = rng.normal(size=2), rng.normal(size=1), rng.normal(size=2)

  rev, fwd, hv = fn((xv, uv, lamv))
  fd = finite_difference(lambda v: obj((v, uv, lamv)), xv).reshape(-1)
  np.testing.assert_allclose(rev, fwd, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(rev, fd, rtol=1e-6, atol=1e-8)
  np.testing.assert_allclose(hv, hv.T, rtol=1e-12, atol=1e-12)


def test_erf_forward_reverse_jacobian_and_sparse_hessian() -> None:

  @sc.function("erf_seed_ad")
  def ad(
    inputs: sc.Tup[Annotated[sc.Vector3d, "x"], Annotated[sc.Vector3d, "seed"]],
  ) -> sc.Tup[Annotated[sc.Vector3d, "jvp"], Annotated[sc.Vector3d, "vjp"]]:
    x, seed = inputs
    y = x.erf()
    (vjp,) = sc.vjp((y,), (x,), (seed,))
    return sc.tup(sc.jvp(y, x, seed), vjp)

  weights = np.array([0.5, -1.25, 2.0])

  @sc.function("erf_derivatives")
  def base(x: sc.Vector3d) -> sc.Tup[Annotated[sc.AnyTensor, "y"], Annotated[sc.AnyTensor, "cost"]]:
    y = x.erf()
    return sc.tup(y, (sc.const(weights) * y).sum())

  derivatives = base.factory("erf_jac_sphess", ["x"], [sc.factory.Jac("y", "x"), sc.factory.SpHess("cost", "x")])

  xv = np.array([-1.2, 0.25, 2.1])
  seedv = np.array([0.3, -0.7, 1.4])
  first = 2 / np.sqrt(np.pi) * np.exp(-(xv**2))
  jvp_value, vjp_value = ad((xv, seedv))
  jac_value, sphess_value = derivatives(xv)

  np.testing.assert_allclose(jvp_value, seedv * first, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(vjp_value, seedv * first, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(jac_value, np.diag(first), rtol=1e-12, atol=1e-12)
  sparsity = as_concrete(derivatives).outputs[1].type.pattern
  assert sparsity is not None
  assert sparsity.rows == (0, 1, 2)
  assert sparsity.cols == (0, 1, 2)
  second = weights * (-4 * xv / np.sqrt(np.pi)) * np.exp(-(xv**2))
  np.testing.assert_allclose(sphess_value.toarray(), np.diag(second), rtol=1e-12, atol=1e-12)


def test_jvp_many_sum_batches_seeds_without_unrolling() -> None:
  @sc.function("jvp_many_sum")
  def fn(
    inputs: sc.Tup[Annotated[sc.MatrixXd, (2, 3), "x"], Annotated[sc.DenseTensor, sc.TensorType((4, 2, 3)), "seeds"]],
  ) -> Annotated[sc.Vector4d, "tangent"]:
    x, seeds = inputs
    return sc.jvp_many(x.sum(), x, seeds)

  x, _ = as_concrete(fn).inputs
  (structural,) = as_concrete(fn).outputs
  expr = x.sum()
  one_seed = sc.jvp_many(expr, x, sc.sym("one_seed", (1, 2, 3)))

  assert structural.shape == (4,)
  nodes = topo((structural,))
  assert len(nodes) == len(topo((one_seed,)))
  assert sum(node.op == sc.ExprOp.REDUCE for node in nodes) == 1
  assert not any(node.op in {sc.ExprOp.STACK, sc.ExprOp.MATMUL, sc.ExprOp.SCATTER} for node in nodes)

  xv = np.random.default_rng(16).normal(size=(2, 3))
  seedv = np.random.default_rng(17).normal(size=(4, 2, 3))
  np.testing.assert_allclose(fn((xv, seedv)), seedv.sum(axis=(1, 2)), rtol=1e-12, atol=1e-12)


def test_float32_reduction_derivative_paths() -> None:
  x = sc.sym("float32_x", 3, dtype=sc.dtypes.float32)
  expr = x.sum()
  seeds = sc.sym("float32_seeds", (2, 3), dtype=sc.dtypes.float32)

  jvp_many = sc.jvp_many(expr, x, seeds)
  jacobian = sc.jacobian(expr, x)
  hessian = sc.hessian(expr, x)
  sparse_jacobian = sc.sparse_jacobian(expr, x)
  sparse_hessian = sc.sparse_hessian(expr, x)

  assert jvp_many.shape == (2,)
  assert jvp_many.type.dtype == sc.dtypes.float32
  assert jacobian.shape == (1, 3)
  assert hessian.shape == (3, 3)
  assert sparse_jacobian.shape == (1, 3) and sparse_jacobian.type.dtype == sc.dtypes.float32
  assert sparse_hessian.shape == (3, 3) and sparse_hessian.type.dtype == sc.dtypes.float32


@pytest.mark.parametrize(
  "case",
  [
    "sum",
    "dot",
    "matvec",
    "vecmat",
    "matmat",
    "self_dot",
    "self_matmul",
    "print",
    "print_repeated",
    "unreached",
    "call",
    "mapped",
    "broadcast",
    "custom",
  ],
)
@pytest.mark.parametrize("mode", ["jvp", "jvp_many", "vjp", "gradient", "jacobian", "hessian"])
def test_float32_structural_derivatives_stay_float32(case, mode):
  f32 = sc.dtypes.float32
  x, y = (sc.sym(name, (2, 2), dtype=f32) for name in ("structural_x", "structural_y"))
  if case.startswith("print"):
    # Public float32 printing belongs to lowering support; exercise its AD rule directly.
    first = x * x
    other = first if case == "print_repeated" else y * y
    out = sc.Expr(sc.ExprOp.PRINT, (first, other), first.type, attrs={"format": "{} {}"}).sum()
  elif case == "custom":

    @sc.function
    def body(value: Annotated[sc.DenseTensor, sc.TensorType(x.shape, dtype=f32), "structural_custom_x"]):
      return value.sin(), value * value

    @sc.function
    def forward(value: Annotated[sc.DenseTensor, sc.TensorType(x.shape, dtype=f32), "structural_custom_x"]):
      return (value.sin(), value * value), value

    @sc.function(bare=True)
    def backward(value, cotangents):
      sine_cot, square_cot = cotangents
      return sine_cot * value.cos() + 2 * square_cot * value

    out = sc.custom_derivative(body, fwd=forward, bwd=backward)(x)[0].sum()
  elif case in {"call", "mapped", "broadcast"}:

    @sc.function("structural_body")
    def body(value: Annotated[sc.DenseTensor, sc.TensorType((2,), dtype=f32), "structural_body_x"]) -> Annotated[sc.AnyTensor, "y"]:
      return value * value

    out = (body(x.ravel()[:2]) if case == "call" else _mapped_call(body, 2, [(x.ravel(), 0, 2 if case == "mapped" else 0)])).sum()
  else:
    out = {
      "sum": lambda: (x * x).sum(),
      "dot": lambda: x.ravel() @ y.ravel(),
      "matvec": lambda: (x @ y[0]).sum(),
      "vecmat": lambda: (x[0] @ y).sum(),
      "matmat": lambda: (x @ y).sum(),
      "self_dot": lambda: x.ravel() @ x.ravel(),
      "self_matmul": lambda: (x @ x).sum(),
      "unreached": lambda: (y * y).sum(),
    }[case]()
  for wrt in (x, y):
    derivative = {
      "jvp": lambda: sc.jvp(out, wrt, sc.sym("structural_seed", wrt.shape, dtype=f32)),
      "jvp_many": lambda: sc.jvp_many(out, wrt, sc.sym("structural_seeds", (3, *wrt.shape), dtype=f32)),
      "vjp": lambda: sc.vjp((out,), (wrt,), (sc.sym("structural_cot", out.shape, dtype=f32),))[0],
      "gradient": lambda: sc.gradient(out, wrt),
      "jacobian": lambda: sc.jacobian(out, wrt),
      "hessian": lambda: sc.hessian(out, wrt),
    }[mode]()
    pending, seen = [derivative], set()
    while pending:
      nodes = topo((pending.pop(),))
      assert {node.type.dtype for node in nodes if node.type.dtype.is_floating} == {f32}
      assert all(node.value.dtype == np.float32 for node in nodes if node.value is not None and node.type.dtype.is_floating)
      for node in nodes:
        if node.op in {sc.ExprOp.CALL, sc.ExprOp.LOOP} and (callee := node.attrs["callee"]) not in seen:
          seen.add(callee)
          pending.extend(callee.results)


@pytest.mark.parametrize("case", ["sum", "self_dot", "print"])
def test_float32_structural_derivatives_match_numpy(case):
  f32 = sc.dtypes.float32
  x, diagnostic, unused = (sc.sym(name, 3, dtype=f32) for name in ("numeric_x", "numeric_diagnostic", "numeric_unused"))
  squared = x * x
  if case == "print":
    squared = sc.Expr(sc.ExprOp.PRINT, (squared, diagnostic * diagnostic), squared.type, attrs={"format": "{} {}"})
  out = x @ x if case == "self_dot" else squared.sum()
  values = np.array([0.25, -0.5, 1.5], dtype=np.float32)
  seeds = np.array([[0.5, -1.0, 0.25], [-0.5, 0.75, 1.0]], dtype=np.float32)
  grad = 2 * values
  derivatives = (
    sc.jvp(out, x, sc.const(seeds[0])),
    sc.jvp_many(out, x, sc.const(seeds)),
    *sc.vjp((out,), (x, diagnostic, unused), (sc.const(np.float32(3)),)),
    sc.gradient(out, x),
    sc.jacobian(out, x),
    sc.hessian(out, x),
  )
  expected = (grad @ seeds[0], seeds @ grad, 3 * grad, np.zeros(3), np.zeros(3), grad, grad.reshape(1, 3), 2 * np.eye(3))
  replacements = {expr: sc.const(values) for expr in (x, diagnostic, unused)}
  for derivative, reference in zip(derivatives, expected, strict=True):
    result = simplify_cse_fixpoint(substitute(derivative, replacements))
    assert result.op == sc.ExprOp.CONST
    assert result.value is not None and result.value.dtype == np.float32
    np.testing.assert_allclose(result.value, reference, rtol=1e-6, atol=1e-7)


def test_jvp_many_scatter_and_gather_stays_structural() -> None:
  @sc.function("jvp_many_scatter_gather")
  def fn(
    inputs: sc.Tup[Annotated[sc.VectorXd, 6, "x"], Annotated[sc.MatrixXd, (3, 6), "seeds"]],
  ) -> Annotated[sc.DenseTensor, sc.TensorType((3, 3, 3)), "tangent"]:
    x, seeds = inputs
    expr = _scatter_zero(sc.gather(x, np.array([[5, 1], [4, 0]])), np.array([[0, 4], [7, 8]]), (3, 3))
    return sc.jvp_many(expr, x, seeds)

  (structural,) = as_concrete(fn).outputs
  assert structural.shape == (3, 3, 3)
  nodes = topo((structural,))
  assert sum(node.op == sc.ExprOp.GATHER for node in nodes) == 1
  assert sum(node.op == sc.ExprOp.SCATTER for node in nodes) == 1
  xv = np.random.default_rng(12).normal(size=6)
  seedv = np.random.default_rng(13).normal(size=(3, 6))
  expected = np.zeros((3, 9))
  expected[:, [0, 4, 7, 8]] = seedv[:, [5, 1, 4, 0]]
  np.testing.assert_allclose(fn((xv, seedv)), expected.reshape(3, 3, 3), rtol=1e-12, atol=1e-12)


def test_jvp_many_transpose_stays_structural() -> None:
  @sc.function("jvp_many_transpose")
  def fn(
    inputs: sc.Tup[Annotated[sc.VectorXd, 12, "x"], Annotated[sc.MatrixXd, (4, 12), "seeds"]],
  ) -> Annotated[sc.DenseTensor, sc.TensorType((4, 2, 2, 3)), "tangent"]:
    x, seeds = inputs
    expr = x.reshape((2, 3, 2)).transpose((2, 0, 1))
    return sc.jvp_many(expr, x, seeds)

  (structural,) = as_concrete(fn).outputs
  assert structural.shape == (4, 2, 2, 3)
  assert sum(node.op == sc.ExprOp.TRANSPOSE for node in topo((structural,))) == 1
  xv = np.random.default_rng(14).normal(size=12)
  seedv = np.random.default_rng(15).normal(size=(4, 12))
  expected = seedv.reshape(4, 2, 3, 2).transpose(0, 3, 1, 2)
  np.testing.assert_allclose(fn((xv, seedv)), expected, rtol=1e-12, atol=1e-12)


def test_matrix_vector_vjp_graph_uses_tensor_ops() -> None:
  x, y, cot = sc.sym("x", (17, 19)), sc.sym("y", 19), sc.sym("cot", 17)
  gx, gy = sc.vjp((x @ y,), (x, y), (cot,))
  nodes = topo((gx, gy))

  assert sum(node.op == sc.ExprOp.MATMUL for node in nodes) == 2
  assert sum(node.op == sc.ExprOp.TRANSPOSE for node in nodes) == 1
  assert all(node.op != sc.ExprOp.STACK for node in nodes)
  assert len(nodes) <= 10


def test_sparse_jacobian_colored_scalar_plus_vector() -> None:
  @sc.function("spjac_scalar_plus_vec")
  def f(z: Annotated[sc.VectorXd, 6]) -> Annotated[sc.MatrixXd, (5, 6), "dense"]:
    return sc.to_dense(sc.sparse_jacobian_colored(z[5] + z[:5] * z[:5], z))

  zv = np.random.default_rng(5).normal(size=6)
  dense = np.zeros((5, 6))
  dense[:, 5] = 1.0
  dense[np.arange(5), np.arange(5)] += 2 * zv[:5]
  np.testing.assert_allclose(f(zv), dense)


def test_multi_seed_shape_errors() -> None:
  x = sc.sym("x", 2)
  y = x * x

  try:
    _ = sc.jvp_many(y, x, sc.sym("bad", 2))
  except ValueError as e:
    assert "multi-seed JVP expects seeds shape" in str(e)
  else:  # pragma: no cover
    raise AssertionError("bad multi-seed JVP shape should fail")


def test_vjp_through_vmap_partitioned_stride_with_offset_and_zero_fill() -> None:
  piece = _vmap_vjp_piece("vmap_vjp_partitioned_piece")
  _assert_vmap_vjp_matches_unrolled_and_fd("vmap_vjp_partitioned", piece, 3, lambda z: [(z, 2, 2)], np.linspace(-0.7, 0.8, 10))


def test_vjp_through_vmap_broadcast_stride_accumulates() -> None:
  piece = _vmap_vjp_piece("vmap_vjp_broadcast_piece")
  _assert_vmap_vjp_matches_unrolled_and_fd("vmap_vjp_broadcast", piece, 4, lambda z: [(z, 1, 0)], np.linspace(-0.4, 0.6, 5))


def test_vjp_through_vmap_cross_formal_overlap_accumulates() -> None:
  piece = _vmap_vjp_piece("vmap_vjp_cross_formal_piece", nargs=2)
  _assert_vmap_vjp_matches_unrolled_and_fd("vmap_vjp_cross_formal", piece, 3, lambda z: [(z, 0, 2), (z, 2, 2)], np.linspace(-0.5, 0.9, 8))


def test_vjp_through_vmap_single_formal_overlap_uses_grouped_scatter() -> None:
  @sc.function("vmap_vjp_grouped_piece")
  def piece(x: sc.Vector3d) -> Annotated[sc.AnyTensor, "y"]:
    return x * x + x.sin()

  _assert_vmap_vjp_matches_unrolled_and_fd("vmap_vjp_grouped", piece, 3, lambda z: [(z, 0, 2)], np.linspace(-0.8, 0.7, 7))


def test_vjp_through_vmap_outer_slice_of_wrt() -> None:
  piece = _vmap_vjp_piece("vmap_vjp_outer_slice_piece")
  _assert_vmap_vjp_matches_unrolled_and_fd("vmap_vjp_outer_slice", piece, 3, lambda z: [(z[1:9], 1, 2)], np.linspace(-0.6, 0.75, 10))


def test_vjp_through_vmap_duplicate_outer_expr_bound_to_two_formals() -> None:
  piece = _vmap_vjp_piece("vmap_vjp_duplicate_piece", nargs=2)
  _assert_vmap_vjp_matches_unrolled_and_fd("vmap_vjp_duplicate", piece, 3, lambda z: [(z, 0, 2), (z, 0, 2)], np.linspace(-0.5, 0.5, 6))


def test_vjp_through_vmap_broadcast_full_outer_skips_scatter() -> None:
  piece = _vmap_vjp_piece("vmap_vjp_broadcast_full_piece")
  _assert_vmap_vjp_matches_unrolled_and_fd("vmap_vjp_broadcast_full", piece, 3, lambda z: [(z, 0, 0)], np.array([-0.3, 0.55]))


def test_vjp_through_vmap_adjoint_names_disambiguate_active_formal_sets() -> None:
  # {a_b} and {a, b} would both suffix to "a_b" if adjoints were named by joined formal names;
  # lowering dedupes callees by name, so the two maps would silently share one proc body.
  @sc.function("vmap_vjp_collision_piece")
  def piece(inputs: sc.Tup[Annotated[sc.Vector2d, "a"], Annotated[sc.Vector2d, "a_b"], Annotated[sc.Vector2d, "b"]]) -> Annotated[sc.AnyTensor, "y"]:
    a, a_b, b = inputs
    return a * a_b.sin() + b * a_b + a * b

  c0, c1 = sc.const(np.array([0.3, -0.7, 1.1, 0.2])), sc.const(np.array([0.9, 0.4, -0.5, 1.3]))

  @sc.function("vmap_vjp_collision_obj")
  def obj_fn(z: Annotated[sc.VectorXd, 8]) -> Annotated[sc.AnyTensor, "objective"]:
    m1 = _mapped_call(piece, 2, [(c0, 0, 2), (z[0:4], 0, 2), (c1, 0, 2)])
    m2 = _mapped_call(piece, 2, [(z[0:4], 0, 2), (c0, 0, 2), (z[4:8], 0, 2)])
    return m1.sum() + m2.sum()

  @sc.function("vmap_vjp_collision_grads")
  def grad_fn(z: Annotated[sc.VectorXd, 8]) -> Annotated[sc.VectorXd, 8, "grad_z"]:
    (grad_z,) = sc.vjp((obj_fn(z),), (z,), (sc.const(1.0),))
    return grad_z

  zv = np.random.default_rng(3).normal(size=8)

  fd = finite_difference(obj_fn, zv).reshape(-1)
  np.testing.assert_allclose(grad_fn(zv), fd, rtol=1e-6, atol=1e-7)


def test_ad_skips_nonsmooth_parameter_terms_independent_of_wrt() -> None:
  @sc.function("smooth_wrt_x")
  def f(
    inputs: sc.Tup[Annotated[sc.Vector2d, "x"], Annotated[sc.DenseTensor, sc.TensorType((2,), diff=False), "p"], Annotated[sc.Vector2d, "seed"]],
  ) -> sc.Tup[Annotated[sc.Scalar64, "dy"], Annotated[sc.Vector2d, "grad"]]:
    x, p, seed = inputs
    y = (x * x + p.floor()).sum()
    return sc.tup(sc.jvp(y, x, seed), sc.gradient(y, x))

  xv = np.array([0.3, 1.2])
  pv = np.array([1.1, 2.9])
  sv = np.array([1.5, -0.25])

  dyv, gradv = f((xv, pv, sv))
  np.testing.assert_allclose(dyv, np.dot(2 * xv, sv))
  np.testing.assert_allclose(gradv, 2 * xv)


@pytest.mark.parametrize("shapes", SHAPES)
def test_batched_matmul_derivatives(shapes):
  from scaly.ad.reverse import vjp

  a, b = shapes
  rng = np.random.default_rng(68)
  x, y = rng.normal(size=a), rng.normal(size=b)
  dx, dy = rng.normal(size=(3, *a)), rng.normal(size=(3, *b))
  cot = rng.normal(size=np.matmul(x, y).shape)

  Dense = sc.Expr[np.ndarray]

  @sc.function
  def f(inputs: sc.Tup[Annotated[Dense, a, "a"], Annotated[Dense, b, "b"]]) -> sc.Tup[Dense, Dense, Dense, Dense]:
    a, b = inputs
    out = a @ b
    ra, rb = vjp([out], [a, b], [sc.const(cot)])
    return sc.tup(sc.jvp_many(out, a, sc.const(dx)), sc.jvp_many(out, b, sc.const(dy)), ra, rb)

  da, db, ra, rb = f((x, y))
  expected_a = np.stack([np.matmul(seed, y) for seed in dx])
  expected_b = np.stack([np.matmul(x, seed) for seed in dy])
  np.testing.assert_allclose(da, expected_a, atol=1e-12)
  np.testing.assert_allclose(db, expected_b, atol=1e-12)
  for i in range(3):
    np.testing.assert_allclose(np.sum(ra * dx[i]), np.sum(cot * expected_a[i]), atol=1e-10)
    np.testing.assert_allclose(np.sum(rb * dy[i]), np.sum(cot * expected_b[i]), atol=1e-10)
  eps = 1e-5
  finite = (np.matmul(x + eps * dx[0], y + eps * dy[0]) - np.matmul(x - eps * dx[0], y - eps * dy[0])) / (2 * eps)
  np.testing.assert_allclose(da[0] + db[0], finite, atol=1e-9)


def test_reverse_broadcast_reduces_batch_axes():
  from scaly.ad.reverse import vjp
  from scaly.ir.expr import ExprOp, topo

  x, y = sc.sym("x", (1, 2, 3)), sc.sym("y", (4, 3, 2))
  out = x @ y
  (dx,) = vjp([out], [x], [sc.sym("cot", out.shape)])
  nodes = topo([dx])
  assert any(e.op == ExprOp.REDUCE and e.attrs["axes"] == (0,) for e in nodes)
  assert all(e.op != ExprOp.SCATTER for e in nodes)
