"""Constant ``jvp_many`` seeds over a VMAP bake their per-iteration tiles into const-seed callees when the tiles repeat."""

from __future__ import annotations

from typing import Annotated
import numpy as np
import pytest

from scaly.function.model import as_concrete
from scaly.function.sugar import _mapped_call
import scaly as sc
from scaly.ir.expr import is_map, ExprOp, topo

TILES = [
  np.eye(3),
  np.eye(3)[[1, 2, 0]],
  np.eye(3)[[2, 0, 1]],
  np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]),
  *(np.eye(3) * scale for scale in range(2, 7)),
]


def _stage() -> sc.Function:
  @sc.function("bake_stage")
  def stage(x: sc.Vector3d) -> Annotated[sc.AnyTensor, "y"]:
    return x.sin() * (x @ sc.const(np.ones(3)))

  return stage


def _jac_np(x: np.ndarray) -> np.ndarray:
  return np.diag(np.cos(x) * x.sum()) + np.sin(x)[:, None]


def _seeds(pattern: list[int]) -> np.ndarray:
  seeds = np.zeros((3, 3 * len(pattern)))
  for it, tile in enumerate(pattern):
    seeds[:, 3 * it : 3 * it + 3] = TILES[tile]
  return seeds


@pytest.mark.parametrize(
  ("pattern", "baked"),
  [
    ([0] * 5, True),
    ([3] * 4, True),
    ([0, 1] * 3, True),
    ([0, 1, 2] * 3, True),
    (list(range(8)) * 2, True),
    (list(range(9)) * 2, False),
    ([0, 1] * 4 + [2], False),
    ([0, 1, 2], False),
  ],
  ids=["equal", "equal_with_zero_row", "period2", "period3", "period8", "period9", "aperiodic", "distinct_short"],
)
def test_constant_seed_tiles(pattern: list[int], baked: bool) -> None:
  stage = _stage()
  length = len(pattern)
  seeds = _seeds(pattern)

  @sc.function("bake")
  def fn(z: Annotated[sc.VectorXd, 3 * length]) -> Annotated[sc.MatrixXd, (3, 3 * length), "dy"]:
    return sc.jvp_many(_mapped_call(stage, length, [(z, 0, 3)]), z, sc.const(seeds))

  @sc.function("bake_ref")
  def ref(z: Annotated[sc.VectorXd, 3 * length]) -> Annotated[sc.MatrixXd, (3, 3 * length), "dy"]:
    mapped = _mapped_call(stage, length, [(z, 0, 3)])
    return sc.stack([sc.jvp(mapped, z, sc.const(seed)) for seed in seeds])

  @sc.function("bake_runtime")
  def runtime(
    inputs: sc.Tup[Annotated[sc.VectorXd, 3 * length, "z"], Annotated[sc.DenseTensor, sc.TensorType(seeds.shape), "runtime_seed"]],
  ) -> Annotated[sc.MatrixXd, (3, 3 * length), "dy"]:
    z, seed = inputs
    return sc.jvp_many(_mapped_call(stage, length, [(z, 0, 3)]), z, seed)

  (structural,) = as_concrete(fn).outputs
  zv = np.random.default_rng(1).normal(size=3 * length)
  expected = np.zeros((3, 3 * length))
  for it in range(length):
    block = slice(3 * it, 3 * it + 3)
    expected[:, block] = seeds[:, block] @ _jac_np(zv[block]).T
  np.testing.assert_allclose(fn(zv), ref(zv), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(fn(zv), expected, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(runtime((zv, seeds)), expected, rtol=1e-12, atol=1e-12)
  permutation = [2, 0, 1]
  np.testing.assert_allclose(runtime((zv, seeds[permutation])), expected[permutation], rtol=1e-12, atol=1e-12)

  nodes = topo([structural])
  has_seed_input = any(name.startswith("fwd:") for n in nodes if is_map(n) for name in n.attrs["callee"].input_names)
  has_gather = any(n.op == ExprOp.GATHER for n in nodes)
  assert has_seed_input is (not baked)
  assert has_gather is (not baked)


def test_local_coloring_and_packed_contributions_keep_seed_order():

  @sc.function("local_dense_stage")
  def stage(inputs: sc.Tup[Annotated[sc.Vector2d, "local_x"], Annotated[sc.Vector2d, "dense_y"]]) -> Annotated[sc.AnyTensor, "out"]:
    x, y = inputs
    return x.sin() + sc.stack([y[0] * y[1], y[0] / (y[1] + 2)])

  @sc.function("local_dense_products")
  def products(
    inputs: sc.Tup[Annotated[sc.VectorXd, 12, "local_z"], Annotated[sc.MatrixXd, (2, 12), "local_seeds"]],
  ) -> Annotated[sc.MatrixXd, (2, 6), "dy"]:
    z, seeds = inputs
    return sc.jvp_many(_mapped_call(stage, 3, [(z, 0, 4), (z, 2, 4)]), z, seeds)

  z = np.linspace(-0.4, 0.7, 12)
  seeds = np.random.default_rng(14).normal(size=(2, 12))
  expected = np.empty((2, 6))
  for it in range(3):
    x, y = z[4 * it : 4 * it + 2], z[4 * it + 2 : 4 * it + 4]
    dx, dy = seeds[:, 4 * it : 4 * it + 2], seeds[:, 4 * it + 2 : 4 * it + 4]
    expected[:, 2 * it : 2 * it + 2] = dx * np.cos(x) + np.column_stack(
      [
        dy[:, 0] * y[1] + y[0] * dy[:, 1],
        dy[:, 0] / (y[1] + 2) - y[0] * dy[:, 1] / (y[1] + 2) ** 2,
      ]
    )
  np.testing.assert_allclose(products((z, seeds)), expected, atol=1e-12, rtol=1e-12)
  np.testing.assert_allclose(products((z, seeds[::-1])), expected[::-1], atol=1e-12, rtol=1e-12)
  maps = [node for node in topo(as_concrete(products).outputs) if is_map(node)]
  assert len(maps) == 1 and "_fwd_pack_" in maps[0].attrs["callee"].name
  helpers = []
  for key, entry in stage.instantiate()._memo.helpers.items():
    if key.nseed:
      assert isinstance(entry, tuple)
      helpers.append(entry[0])
  assert {helper.outputs[0].shape for helper in helpers} == {(1, 2), (2, 2)}
  assert sum(name.startswith("fwd:") for name in maps[0].attrs["callee"].input_names) == 1


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_disjoint_constant_colors_select_typed_partials_without_zero_products(dtype):
  @sc.function("selected_stage")
  def stage(
    x: Annotated[sc.DenseTensor, sc.TensorType((4,), sc.dtypes.float32 if dtype == np.float32 else sc.dtypes.float64)],
  ) -> Annotated[sc.AnyTensor, "y"]:
    return sc.stack([x[0].sin() + x[1].cos(), x[2].sin() + x[3].cos()])

  permutations = [[0, 1, 2, 3], [1, 3, 0, 2], [2, 0, 3, 1], [3, 2, 1, 0], [1, 0, 3, 2]]
  seeds = np.concatenate([np.eye(4, dtype=dtype)[order] for order in permutations], axis=1)

  @sc.function("selected_colors")
  def products(
    z: Annotated[sc.DenseTensor, sc.TensorType((20,), sc.dtypes.float32 if dtype == np.float32 else sc.dtypes.float64)],
  ) -> Annotated[sc.AnyTensor, "dy"]:
    return sc.jvp_many(_mapped_call(stage, 5, [(z, 0, 4)]), z, sc.const(seeds, dtype=z.type.dtype))

  assert not any(node.op == ExprOp.MUL for node in topo(as_concrete(products).outputs))
  z = np.linspace(-0.4, 0.7, 20, dtype=dtype)
  expected = np.empty((4, 10), dtype=dtype)
  for it in range(5):
    x = z[4 * it : 4 * it + 4]
    direction = seeds[:, 4 * it : 4 * it + 4]
    expected[:, 2 * it] = direction[:, 0] * np.cos(x[0]) - direction[:, 1] * np.sin(x[1])
    expected[:, 2 * it + 1] = direction[:, 2] * np.cos(x[2]) - direction[:, 3] * np.sin(x[3])
  assert as_concrete(products).outputs[0].type.dtype.numpy() == np.dtype(dtype)
  if dtype == np.float32:
    return
  actual = products(z)
  assert isinstance(actual, np.ndarray)
  assert actual.dtype == dtype
  np.testing.assert_allclose(actual, expected, rtol=1e-6 if dtype == np.float32 else 1e-14, atol=1e-7 if dtype == np.float32 else 1e-14)


def test_empty_constant_color_selection_drops_the_mapped_derivative():
  @sc.function
  def stage(x: sc.Vector4d) -> Annotated[sc.AnyTensor, "y"]:
    return sc.stack([x[0].sin() + x[1].cos(), x[2].sin()])

  seeds = np.zeros((3, 20))
  seeds[:, 3::4] = np.arange(1, 6)

  @sc.function
  def products(z: Annotated[sc.VectorXd, 20]) -> Annotated[sc.AnyTensor, "dy"]:
    return sc.jvp_many(_mapped_call(stage, 5, [(z, 0, 4)]), z, sc.const(seeds))

  assert not any(is_map(node) for node in topo(as_concrete(products).outputs))
  np.testing.assert_array_equal(products(np.linspace(-0.4, 0.7, 20)), np.zeros((3, 10)))
