from __future__ import annotations

from typing import Annotated
import numpy as np
import pytest

from scaly.ad.derivatives import forward_jacobian
from scaly.function.concrete import ConcreteFunction
from scaly.function.model import as_concrete
from scaly.function.sugar import _mapped_call
import scaly as sc
from scaly.ir.expr import invocation_key, is_map


def test_forward_groups_used_map_outputs_in_one_invocation() -> None:
  @sc.function
  def pair(x: sc.Vector2d) -> sc.Tup[Annotated[sc.Vector2d, "vector"], Annotated[sc.Scalar64, "total"]]:
    return sc.tup(x.sin().block(), (x.cos() * x).sum().block())

  @sc.function
  def scalar(xs: Annotated[sc.MatrixXd, (5, 2)]) -> sc.Scalar64:
    a, b = sc.vmap(pair, 5)(xs)
    return a.sum() + (b * b).sum()

  forward = sc.forward(scalar)
  xs = np.linspace(-0.9, 0.8, 10).reshape(5, 2)
  seed = np.linspace(0.7, -0.5, 10).reshape(5, 2)

  def reference(x):
    return np.sin(x).sum() + np.square((np.cos(x) * x).sum(axis=1)).sum()

  step = 1e-5
  expected = (reference(xs + step * seed) - reference(xs - step * seed)) / (2 * step)
  np.testing.assert_allclose(forward(xs, seed), expected, atol=1e-8, rtol=1e-8)

  primal = as_concrete(pair)
  helpers = [node for node in as_concrete(forward).nodes if is_map(node) and node.attrs["callee"] is not primal]
  assert len({invocation_key(node) for node in helpers}) == 1, [(node.attrs["callee"].name, node.attrs["output"]) for node in helpers]


def test_forward_skips_a_mapped_output_with_no_active_direction() -> None:
  @sc.function
  def pair(x: sc.Scalar64, p: sc.Scalar64):
    return x.sin(), p.sqrt()

  @sc.function(bare=True)
  def pair_jvp(x, p, dx, dp):
    return x.cos() * dx, sc.where(p > 0, dp / (2 * p.sqrt()), sc.const(np.nan))

  ruled = sc.custom_derivative(pair, jvp=pair_jvp)

  @sc.function
  def scalar(x: sc.Vector4d, p: sc.Vector4d):
    a, b = sc.vmap(ruled, 4)(x, p)
    return a.sum() + b.sum()

  x = np.linspace(0.2, 0.8, 4)
  np.testing.assert_allclose(sc.forward(scalar, wrt="x")(x, np.zeros(4), np.ones(4)), np.cos(x).sum())


@pytest.mark.parametrize("boundary", ["body", "cond", "jvp", "tangent", "masked"])
def test_forward_mapped_outputs_preserve_inactive_seed_windows(boundary: str) -> None:
  @sc.function
  def pair(x: sc.Scalar64):
    root = sc.cond(x >= 0, (lambda v: v, lambda v: v.sqrt()), x) if boundary == "cond" else x.sqrt()
    return x.sin(), root

  @sc.function(bare=True)
  def rule(x, dx):
    return x.cos() * dx, dx / (2 * x.sqrt())

  @sc.function(bare=True)
  def save_input(x):
    return pair(x), x

  if boundary in ("jvp", "masked"):
    stage = sc.custom_derivative(pair, jvp=rule)
  elif boundary == "tangent":
    stage = sc.custom_derivative(pair, fwd=save_input, tangent=rule)
  else:
    stage = pair

  @sc.function
  def derivative(x: Annotated[sc.VectorXd, 6]):
    a, b = sc.vmap(stage, 6)(x)
    if boundary == "masked":
      return sc.jvp_many(a.sum() + b.sum(), x, sc.where(x > 0, sc.const(np.ones((2, 6))), 0.0))
    return sc.jvp(a.sum() + b.sum(), x, sc.const([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]))

  x = np.array([0.0, 0.7, 0.0, 1.2, 0.0, 2.8])
  active = x[1::2]
  np.testing.assert_allclose(derivative(x), (np.cos(active) + 0.5 / np.sqrt(active)).sum())


def test_joint_mapped_forward_specializes_periodic_seed_components() -> None:
  @sc.function
  def pair(x: sc.Vector2d):
    return (x * x).sum(), x.sqrt().sum()

  @sc.function(bare=True)
  def rule(x, dx):
    return (2 * x * dx).sum(), (dx / (2 * x.sqrt())).sum()

  ruled = sc.custom_derivative(pair, jvp=rule)

  @sc.function
  def derivative(x: Annotated[sc.MatrixXd, (4, 2)]):
    a, b = sc.vmap(ruled, 4)(x)
    return sc.jvp(a.sum() + b.sum(), x, sc.const(np.tile([[0.0, 1.0], [1.0, 0.0]], (2, 1))))

  x = np.array([[0.0, 0.1], [0.3, 0.0], [0.0, 0.5], [0.7, 0.0]])
  active = x[x != 0]
  np.testing.assert_allclose(derivative(x), (2 * active + 0.5 / np.sqrt(active)).sum())
  primal = as_concrete(ruled)
  helpers = [node for node in as_concrete(derivative).nodes if is_map(node) and node.attrs["callee"] is not primal]
  assert len({invocation_key(node) for node in helpers}) == 1
  assert all(len(node.attrs["branches"]) <= 2 for node in helpers[0].attrs["callee"].nodes if node.op == sc.ExprOp.COND)


def _extern_identity():
  library = sc.CLibrary(
    "mapped_identity",
    sources={"identity.c": "void mapped_identity(const double *x, double *y, double *w) { *y = *x; (void)w; }"},
  )
  return sc.extern(library, "mapped_identity", inputs=(sc.Scalar64,), outputs=sc.Scalar64)


def test_joint_mapped_forward_skips_a_seed_outside_the_window() -> None:
  identity = _extern_identity()

  @sc.function
  def stage(a: sc.Scalar64, b: sc.Scalar64):
    return a.sin(), identity(b)

  @sc.function
  def derivative(x: sc.Vector4d):
    a, b = sc.vmap(stage, 3)(sc.broadcast(x[0]), sc.window(x, 1, 1))
    return sc.jvp(a.sum() + b.sum(), x, sc.const([1.0, 0.0, 0.0, 0.0]))

  np.testing.assert_allclose(derivative(np.zeros(4)), 3.0)


@pytest.mark.parametrize("nseed", [1, 2])
@pytest.mark.parametrize("nested", [False, True])
def test_higher_derivative_reads_only_the_selected_helper_result(nseed: int, nested: bool) -> None:
  identity = _extern_identity()

  @sc.function
  def stage(x: sc.Scalar64, p: sc.Scalar64):
    return x * x, x * p

  @sc.function
  def layer(xs: sc.Vector2d, p: sc.Scalar64):
    a, b = sc.vmap(stage, 2)(xs, sc.broadcast(p))
    return a.sum(), b.sum()

  p = sc.sym("p")
  if nested:
    x = sc.sym("x", (4, 2))
    a, b = sc.vmap(layer, 4)(x, x[:, 0] + identity(p))
  else:
    x = sc.sym("x", 4)
    a, b = sc.vmap(stage, 4)(x, x + identity(p))
  tangent = sc.jvp_many(a.sum() + 0.0 * b.sum(), x, sc.sym("seed", (nseed, *x.shape)))
  second = sc.jvp(sc.simplify(tangent), p, sc.const(1.0))
  np.testing.assert_array_equal(sc.simplify(second).value, np.zeros(nseed))


def test_joint_mapped_jacobian_keeps_local_seed_width() -> None:
  length = 128

  @sc.function
  def pair(x: sc.Scalar64):
    return x.sin().block(), x.cos().block()

  @sc.function
  def scalar(xs: Annotated[sc.VectorXd, length]):
    a, b = sc.vmap(pair, length)(xs)
    return (a + b).sum()

  fn, xs = as_concrete(scalar), np.linspace(-0.9, 0.8, length)
  jac = ConcreteFunction._from_exprs("scalar_jac", fn.inputs, [forward_jacobian(fn.outputs[0], fn.inputs[0])], ["xs"], ["jac"])
  np.testing.assert_allclose(np.asarray(jac(xs)).ravel(), np.cos(xs) - np.sin(xs))

  helpers = [node for node in jac.nodes if is_map(node) and node.attrs["callee"] is not as_concrete(pair)]
  assert len({invocation_key(node) for node in helpers}) == 1
  assert max(node.size for node in helpers) <= length


@pytest.mark.parametrize("sparse", [False, True])
def test_joint_mapped_jacobian_keeps_constant_seeds_inside_the_helper(sparse: bool) -> None:
  @sc.function
  def pair(x: sc.Vector2d):
    return x.sin().block(), (x.cos() * x).sum().block()

  @sc.function
  def rows(xs: Annotated[sc.MatrixXd, (5, 2)]):
    a, b = sc.vmap(pair, 5)(xs)
    return a.sum(axis=1) + b

  jac = sc.sparse_jacobian(rows) if sparse else sc.jacobian(rows)
  xs = np.linspace(-0.9, 0.8, 10).reshape(5, 2)
  expected = np.zeros((5, 10))
  for i, x in enumerate(xs):
    expected[i, 2 * i : 2 * i + 2] = 2 * np.cos(x) - x * np.sin(x)
  actual = jac(xs)
  np.testing.assert_allclose(actual if isinstance(actual, np.ndarray) else actual.toarray(), expected)

  primal = as_concrete(pair)
  helpers = [node for node in as_concrete(jac).nodes if is_map(node) and node.attrs["callee"] is not primal]
  assert len({invocation_key(node) for node in helpers}) == 1
  assert all(node.attrs["callee"].input_names == primal.input_names for node in helpers)


def test_joint_mapped_sparse_jacobian_restores_inactive_seed_rows_outside_the_helper() -> None:
  @sc.function
  def stage(x: sc.Vector2d, u: sc.Vector2d):
    return (x.sin() + u.exp()).block(), (x * x + u).sum().block()

  @sc.function
  def rows(z: Annotated[sc.VectorXd, 20]):
    a, b = sc.vmap(stage, 5)(sc.window(z, 0, 4), sc.window(z, 2, 4))
    return a.sum(axis=1) + b

  jac = sc.sparse_jacobian(rows)
  z = np.linspace(-0.5, 0.7, 20)
  expected = np.zeros((5, 20))
  for i, row in enumerate(z.reshape(5, 4)):
    x, u = row[:2], row[2:]
    expected[i, 4 * i : 4 * i + 4] = np.concatenate((np.cos(x) + 2 * x, np.exp(u) + 1))
  actual = jac(z)
  np.testing.assert_allclose(actual if isinstance(actual, np.ndarray) else actual.toarray(), expected)

  primal = as_concrete(stage)
  helpers = [node for node in as_concrete(jac).nodes if is_map(node) and node.attrs["callee"] is not primal]
  assert len({invocation_key(node) for node in helpers}) == 1
  assert all(set(node.attrs["callee"].input_names) == set(primal.input_names) for node in helpers)


def test_grad_factory_over_vmap_matches_unrolled_and_finite_difference() -> None:
  from scaly.ad import finite_difference
  from scaly.ir.expr import topo

  @sc.function("vmap_grad_piece")
  def piece(x: sc.Vector2d) -> Annotated[sc.AnyTensor, "y"]:
    return x * x + x.sin()

  N = 4

  @sc.function("vmap_grad_factory")
  def mapped_fn(z: Annotated[sc.VectorXd, 2 * N]) -> Annotated[sc.AnyTensor, "y"]:
    return _mapped_call(piece, N, [(z, 0, 2)])

  @sc.function("vmap_grad_unrolled")
  def unrolled_fn(z: Annotated[sc.VectorXd, 2 * N]) -> Annotated[sc.AnyTensor, "y"]:
    return sc.concat([piece(z[2 * it : 2 * (it + 1)]) for it in range(N)])

  mapped_grad = mapped_fn.factory("vmap_grad_factory_grad", ["z", "lam:y"], [sc.factory.Grad("gamma", "z")], aux={"gamma": ["y"]})
  unrolled_grad = unrolled_fn.factory("vmap_grad_unrolled_grad", ["z", "lam:y"], [sc.factory.Grad("gamma", "z")], aux={"gamma": ["y"]})
  vmap_nodes = [node for node in topo(as_concrete(mapped_grad).outputs) if is_map(node)]
  assert len(vmap_nodes) == 1
  assert "_adj_" in vmap_nodes[0].attrs["callee"].name

  zv = np.random.default_rng(7).normal(size=2 * N)
  lamv = np.random.default_rng(8).normal(size=2 * N)
  np.testing.assert_allclose(mapped_grad(*(zv, lamv)), unrolled_grad(*(zv, lamv)), rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(
    mapped_grad(*(zv, lamv)), finite_difference(lambda value: np.dot(lamv, np.asarray(mapped_fn(value))), zv).reshape(-1), rtol=1e-6, atol=1e-7
  )


@sc.function("vmap_duality_piece")
def duality_piece(inputs: sc.Tup[Annotated[sc.Vector3d, "x"], Annotated[sc.Vector2d, "q"]]) -> Annotated[sc.AnyTensor, "y"]:
  x, q = inputs
  return sc.stack([x[0] * x[1] * q[0].sin() + x[2].exp(), (1.0 + sc.dot(x, x)).sqrt() * q[1] + x[0] * x[2]])


def test_forward_and_adjoint_of_vmap_match_unrolled_and_are_dual() -> None:
  N = 5

  @sc.function("duality_vmap")
  def fn_vmap(inputs: sc.Tup[Annotated[sc.VectorXd, 3 * N, "z"], Annotated[sc.VectorXd, 2 * N, "q"]]) -> Annotated[sc.AnyTensor, "y"]:
    z, q = inputs
    return _mapped_call(duality_piece, N, [(z, 0, 3), (q, 0, 2)])

  @sc.function("duality_unroll")
  def fn_unroll(inputs: sc.Tup[Annotated[sc.VectorXd, 3 * N, "z"], Annotated[sc.VectorXd, 2 * N, "q"]]) -> Annotated[sc.AnyTensor, "y"]:
    z, q = inputs
    return sc.concat([duality_piece((z[3 * k : 3 * (k + 1)], q[2 * k : 2 * (k + 1)])) for k in range(N)])

  rng = np.random.default_rng(5)
  zv, qv = rng.normal(size=3 * N), rng.normal(size=2 * N)
  v, w = rng.normal(size=3 * N), rng.normal(size=2 * N)
  # Inputs are unit normal and the callee holds exp and products of three, so |y|, |J| stay around 1.
  fwd = {name: np.asarray(sc.forward(fn, "y", "z")(*((zv, qv), v))) for name, fn in (("vmap", fn_vmap), ("unroll", fn_unroll))}
  adj = {name: np.asarray(sc.adjoint(fn, "y", "z")(*((zv, qv), w))) for name, fn in (("vmap", fn_vmap), ("unroll", fn_unroll))}
  jac = np.asarray(sc.jacobian(fn_unroll, "y", "z")((zv, qv)))
  np.testing.assert_allclose(fwd["vmap"], fwd["unroll"], rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(adj["vmap"], adj["unroll"], rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(fwd["vmap"], jac @ v, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(adj["vmap"], jac.T @ w, rtol=1e-10, atol=1e-10)
  # Forward/reverse duality: <J v, w> == <v, J^T w>.
  np.testing.assert_allclose(w @ fwd["vmap"], v @ adj["vmap"], rtol=1e-12)


@pytest.mark.parametrize("length", [0, 1, 4])
@pytest.mark.parametrize("stride", [0, 1, 2])
@pytest.mark.parametrize(("seed_kind", "nseed"), [("runtime", 4), ("runtime", 1), ("periodic", 3)], ids=["local", "generic", "periodic"])
def test_mapped_windows_and_broadcast_formals_against_numpy(length, stride, seed_kind, nseed):

  @sc.function("window_stage")
  def stage(inputs: sc.Tup[Annotated[sc.Vector3d, "window"], Annotated[sc.Vector2d, "bias"]]) -> Annotated[sc.AnyTensor, "out"]:
    x, p = inputs
    return sc.stack([x[0] * x[1] + p[0].sin(), x[1] * x[2] + p[1] * x[0]])

  size = 4 + max(0, length - 1) * stride

  rng = np.random.default_rng(12)
  z, seed_values, cot = rng.normal(size=size), rng.normal(size=(nseed, size)), rng.normal(size=2 * length)
  if seed_kind == "periodic":
    seed_values = np.tile([1.0, -0.4], (nseed, (size + 1) // 2))[:, :size] * np.arange(1, nseed + 1)[:, None]
  if nseed > 1:
    seed_values[1] = 0

  @sc.function("window_products")
  def products(
    inputs: sc.Tup[
      Annotated[sc.VectorXd, size, "windows_z"],
      Annotated[sc.MatrixXd, (nseed, size), "windows_seeds"],
      Annotated[sc.VectorXd, 2 * length, "windows_cot"],
    ],
  ) -> sc.Tup[
    Annotated[sc.VectorXd, 2 * length, "value"],
    Annotated[sc.MatrixXd, (nseed, 2 * length), "many"],
    Annotated[sc.MatrixXd, (nseed, 2 * length), "single"],
    Annotated[sc.VectorXd, size, "adj"],
  ]:
    z, seeds, cot = inputs
    seeds = sc.const(seed_values) if seed_kind == "periodic" else seeds
    mapped = _mapped_call(stage, length, [(z, 1, stride), (z, 0, 0)])
    return sc.tup(
      mapped, sc.jvp_many(mapped, z, seeds), sc.stack([sc.jvp(mapped, z, seeds[i]) for i in range(nseed)]), sc.vjp((mapped,), (z,), (cot,))[0]
    )

  def reference(z):
    blocks = []
    for it in range(length):
      x = z[1 + it * stride : 4 + it * stride]
      p = z[:2]
      blocks.extend([x[0] * x[1] + np.sin(p[0]), x[1] * x[2] + p[1] * x[0]])
    return np.asarray(blocks)

  value, many, single, adj = products((z, seed_values, cot))
  expected = np.stack([(reference(z + 1e-5 * seed) - reference(z - 1e-5 * seed)) / 2e-5 for seed in seed_values])
  np.testing.assert_allclose(value, reference(z), atol=1e-12, rtol=1e-12)
  np.testing.assert_allclose(many, expected, atol=1e-9, rtol=1e-8)
  np.testing.assert_allclose(single, expected, atol=1e-9, rtol=1e-8)
  np.testing.assert_allclose(many @ cot, seed_values @ adj, atol=1e-11, rtol=1e-11)


def test_the_integers_a_map_reads_have_no_derivative() -> None:
  @sc.function
  def floor(x: sc.Scalar64):
    return x.floor().cast("int64")

  @sc.function
  def scale(x: sc.Scalar64, n: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)]):
    return x * n.cast("float64")

  @sc.function
  def scaled_sum(x: sc.Vector4d):
    return sc.vmap(scale, 4)(x, sc.vmap(floor, 4)(x)).sum()

  x = np.array([0.5, 1.5, -2.5, 3.5])
  np.testing.assert_array_equal(sc.gradient(scaled_sum)(x), np.floor(x))


@pytest.mark.parametrize("wrt", ["x", "y"])
def test_the_hessian_through_a_map_of_two_float_types(wrt: str) -> None:
  Single = Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.float32)]

  @sc.function
  def product(a: Single, b: sc.Scalar64) -> Single:
    return a * b.cast("float32")

  @sc.function
  def cost(x: Annotated[sc.DenseTensor, sc.TensorType((3,), sc.dtypes.float32)], y: sc.Vector3d):
    return sc.sumsqr(sc.vmap(product, 3)(x, y).cast("float64"))

  x, y = np.array([1.0, 2.0, 3.0], np.float32), np.array([0.5, 1.5, -2.0])
  np.testing.assert_allclose(sc.hessian(cost, wrt=wrt)(x, y), np.diag(2 * (y if wrt == "x" else x) ** 2))
