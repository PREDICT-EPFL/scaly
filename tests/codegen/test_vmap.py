from __future__ import annotations

from typing import Annotated
import re

import numpy as np
import pytest

from scaly.function.model import as_concrete
from scaly.function.sugar import _mapped_call
import scaly as sc
from scaly.ir.expr import is_map
from scaly.codegen.toolchain import VectorWidth


@sc.function("vmap_sphess_codegen_piece")
def _sphess_piece(x: sc.Vector2d) -> Annotated[sc.AnyTensor, "g"]:
  hidden = sc.stack([x[0] * x[1], x[0] - 0.4 * x[1]])
  return sc.stack([(hidden.tanh() ** 2).sum()])


def _render_sphess(length: int, lanes: VectorWidth) -> tuple[str, tuple[str, ...], int, dict[str, int]]:
  """The mapped sparse Hessian's C source, its second-order callees, map count, and inlined callee copies."""
  from scaly.codegen import render_c_source
  from scaly.ir.expr import topo

  @sc.function(f"vmap_sphess_codegen_base_{length}")
  def base(z: Annotated[sc.VectorXd, 2 * length]) -> sc.Tup[Annotated[sc.AnyTensor, "f"], Annotated[sc.AnyTensor, "g"]]:
    return sc.tup((z * z).sum(), _mapped_call(_sphess_piece, length, [(z, 0, 2)]))

  sphess = base.factory(f"vmap_sphess_codegen_{length}", ["z", "lam:f", "lam:g"], [sc.factory.SpHess("gamma", "z")], aux={"gamma": ["f", "g"]})
  vmap_nodes = [node for node in topo(as_concrete(sphess).outputs) if is_map(node)]
  mapped_callees = sorted({node.attrs["callee"].name for node in vmap_nodes})
  second_order = tuple(name for name in mapped_callees if "_adj" in name and "_fwd" in name)
  source = render_c_source(sphess, vector_width=lanes)
  copies = {name: source.count(f"{name.replace(':', '_')}_raw(") for name in mapped_callees}
  return source, second_order, len(vmap_nodes), copies


@pytest.mark.parametrize("lanes", [1, "auto"])
def test_vmap_sparse_hessian_c_source_is_constant_in_length(lanes: VectorWidth) -> None:
  # Two items take two lanes, and so vector types of their own.
  rendered = [_render_sphess(length, lanes) for length in (8, 16, 32)]
  assert len({source.count("\n") for source, _, _, _ in rendered}) == 1
  assert all(names for _, names, _, _ in rendered)
  assert len({names for _, names, _, _ in rendered}) == 1
  assert len({vmap_count for _, _, vmap_count, _ in rendered}) == 1
  for _, _, _, copies in rendered:
    assert all(count == 0 for count in copies.values())
  assert len({source.count("for (") for source, _, _, _ in rendered}) == 1


@pytest.mark.parametrize(
  "lanes", [pytest.param(1, marks=pytest.mark.xfail(strict=True, reason="#619: the stage writes the packed Hessian directly")), "auto"]
)
def test_vmap_sparse_hessian_c_source_is_one_mapped_loop(lanes: VectorWidth) -> None:
  for length in (2, 8, 32):
    source = _render_sphess(length, lanes)[0]
    if lanes == 1:
      assert source.count("for (long long") == 1
    else:
      assert "SCALY_VECTOR_WIDTH" in source


def test_sparse_hessian_triangle_c_source_has_no_full_nnz_buffer() -> None:
  from scaly.codegen import render_c_source
  from scaly.ir.expr import topo

  @sc.function("triangle_shared_piece")
  def piece(inputs: sc.Tup[Annotated[sc.Vector2d, "x"], Annotated[sc.Vector1d, "shared"]]) -> Annotated[sc.AnyTensor, "g"]:
    piece_x, shared = inputs
    hidden = sc.stack([piece_x[0] * piece_x[1] + shared[0] * piece_x[0], piece_x[0] - 0.4 * piece_x[1] + shared[0] * piece_x[1]])
    return sc.stack([(hidden.tanh() ** 2).sum()])

  length = 3

  @sc.function("triangle_shared_vmap_base")
  def base(z: Annotated[sc.VectorXd, 2 * length + 1]) -> sc.Tup[Annotated[sc.AnyTensor, "f"], Annotated[sc.AnyTensor, "g"]]:
    return sc.tup((z * z).sum(), _mapped_call(piece, length, [(z, 0, 2), (z, 2 * length, 0)]))

  full = base.factory(
    "triangle_shared_vmap_full",
    ["z", "lam:f", "lam:g"],
    [sc.factory.SpHess("gamma", "z")],
    aux={"gamma": ["f", "g"]},
  )
  lower = base.factory(
    "triangle_shared_vmap_lower",
    ["z", "lam:f", "lam:g"],
    [sc.factory.SpHess("gamma", "z", triangle="lower")],
    aux={"gamma": ["f", "g"]},
  )
  full_sp, lower_sp = as_concrete(full).outputs[0].type.pattern, as_concrete(lower).outputs[0].type.pattern
  assert full_sp is not None and lower_sp is not None
  assert lower_sp.nnz < full_sp.nnz
  shared_index = 2 * length
  assert any(row == shared_index and col < shared_index for row, col in zip(full_sp.rows, full_sp.cols, strict=True))
  assert any(is_map(node) for node in topo(as_concrete(lower).outputs))

  source = render_c_source(lower)
  declaration_lengths = {
    int(match[1]) for match in re.finditer(r"^\s*(?:static\s+)?(?:const\s+)?(?:double|int64_t)\s+\w+\[(\d+)\]", source, re.MULTILINE)
  }
  assert full_sp.nnz not in declaration_lengths


def test_callee_formal_named_w_avoids_workspace_collision() -> None:
  # The rendered callee signature appends the `double* w` workspace tail; a formal named `w` used
  # to redefine that parameter and fail to compile.
  @sc.function("w_name_piece")
  def piece(inputs: sc.Tup[Annotated[sc.Vector3d, "x"], Annotated[sc.Vector3d, "w"]]) -> Annotated[sc.AnyTensor, "y"]:
    x, w = inputs
    return x * w + w.sin()

  @sc.function("w_name_vmap")
  def fn(inputs: sc.Tup[Annotated[sc.VectorXd, 6, "z"], Annotated[sc.Vector3d, "w"]]) -> Annotated[sc.VectorXd, 6, "y"]:
    z, wv = inputs
    return _mapped_call(piece, 2, [(z, 0, 3), (wv, 0, 0)])

  zval = np.arange(6.0)
  wval = np.array([0.3, -0.2, 0.8])
  expected = np.concatenate([zval[3 * i : 3 * i + 3] * wval + np.sin(wval) for i in range(2)])
  np.testing.assert_allclose(fn((zval, wval)), expected)


RK4_NX, RK4_NU, RK4_NZ, RK4_N_PARAMS = 4, 2, 6, 7


def _rk4_bicycle_eq_vmap(horizon: int) -> sc.Function:
  """VMAP-based RK4 bicycle stage transcription with a symbolic parameter tail in ``p``.

  Self-contained on purpose: this is the realistic shape that produces a piece-ordered
  (non-row-major) COO sparsity and exercises the transposed-concat peephole, and the tests
  below must keep covering it whether or not any benchmark problem still uses it.
  """
  n_param = RK4_NX * (horizon + 1) + RK4_N_PARAMS

  def ode(x: sc.Expr, u: sc.Expr, params: sc.Expr) -> sc.Expr:
    wheelbase, _, mass, c_m0, c_r0, c_r1, c_r2 = [params[i] for i in range(RK4_N_PARAMS)]
    beta = 0.5 * u[1]
    vx = x[3] * beta.cos()
    return sc.stack(
      [
        x[3] * (x[2] + beta).cos(),
        x[3] * (x[2] + beta).sin(),
        x[3] * beta.sin() / (0.5 * wheelbase),
        (c_m0 * u[0] - (c_r0 + c_r1 * vx + c_r2 * vx * vx) * (10 * vx).tanh()) / mass,
      ]
    )

  def rk4(x: sc.Expr, u: sc.Expr, params: sc.Expr) -> sc.Expr:
    dt = params[1]
    k1 = ode(x, u, params)
    k2 = ode(x + dt / 2 * k1, u, params)
    k3 = ode(x + dt / 2 * k2, u, params)
    k4 = ode(x + dt * k3, u, params)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

  @sc.function("rk4_bicycle_initial")
  def eq_initial(
    inputs: sc.Tup[Annotated[sc.Expr[np.ndarray], RK4_NZ, "z"], Annotated[sc.Expr[np.ndarray], RK4_NX, "p"]],
  ) -> Annotated[sc.AnyTensor, "eq"]:
    z, p = inputs
    return z[:RK4_NX] - p[:RK4_NX]

  @sc.function("rk4_bicycle_interstage")
  def eq_interstage(
    inputs: sc.Tup[
      Annotated[sc.Expr[np.ndarray], RK4_NZ, "z"],
      Annotated[sc.Expr[np.ndarray], RK4_NZ, "znext"],
      Annotated[sc.Expr[np.ndarray], RK4_N_PARAMS, "params"],
    ],
  ) -> Annotated[sc.AnyTensor, "eq"]:
    z, znext, params = inputs
    return rk4(z[:RK4_NX], z[RK4_NX : RK4_NX + RK4_NU], params) - znext[:RK4_NX]

  @sc.function(f"rk4_bicycle_eq_vmap_N{horizon}")
  def eq(
    inputs: sc.Tup[Annotated[sc.VectorXd, RK4_NZ * (horizon + 1), "z"], Annotated[sc.DenseTensor, sc.TensorType((n_param,), diff=False), "p"]],
  ) -> Annotated[sc.AnyTensor, "eq"]:
    z, p = inputs
    initial = eq_initial((z[:RK4_NZ], p[:RK4_NX]))
    mapped = _mapped_call(
      eq_interstage,
      length=horizon,
      inputs=[(z, 0, RK4_NZ), (z, RK4_NZ, RK4_NZ), (p, RK4_NX * (horizon + 1), 0)],
    )
    return sc.concat([initial, mapped])

  return eq


def test_mapped_spjac_values_follow_the_header_tables_of_their_layout() -> None:
  """On the merged map path the values come straight out in the declared layout, so walking the
  header's compressed tables over the value buffer rebuilds the dense Jacobian with no permutation."""

  import re

  from scaly.codegen.aot import render_c_module
  from scaly.ir.expr import topo

  N = 3
  fn = _rk4_bicycle_eq_vmap(N)
  spjf = fn.factory(f"trk_vmap_csc_N{N}", ["z", "p"], [sc.factory.SpJac("eq", "z")])
  dense_fn = fn.factory(f"trk_vmap_dense_N{N}", ["z", "p"], [sc.factory.Jac("eq", "z")])
  assert any(is_map(node) for node in topo(as_concrete(spjf).outputs))
  module = render_c_module(spjf, header_name="t.h", source_name="t.c")

  def table(name: str) -> np.ndarray:
    m = re.search(rf"_{name}\[\d+\] = \{{([^}}]*)\}};", module.header)
    assert m is not None, f"header table {name} missing"
    return np.array([int(x) for x in m.group(1).split(",")], dtype=np.int64)

  rng = np.random.default_rng(3)
  zv, pv = rng.normal(size=RK4_NZ * (N + 1)), rng.normal(size=RK4_NX * (N + 1) + RK4_N_PARAMS)
  result = spjf(*(zv, pv))
  dense_ref = np.asarray(dense_fn(*(zv, pv)))
  ptr, ind = table("csc_col_ptr"), table("csc_row_ind")
  rebuilt = np.zeros(dense_ref.shape)
  for outer in range(len(ptr) - 1):
    for k in range(ptr[outer], ptr[outer + 1]):
      rebuilt[ind[k], outer] = result.data[k]
  np.testing.assert_allclose(rebuilt, dense_ref, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(result.toarray(), dense_ref, rtol=1e-12, atol=1e-12)


def test_spjac_keeps_constant_loc_on_rk4_race_car_vmap() -> None:
  """End-to-end: even on the realistic RK4 race-car case (no periodic coloring), the rendered spjac
  C source stays at constant LOC across horizons because the transposed-concat peephole now emits
  per-block loops with a static `idx[]` table when the per-block group is large."""

  from scaly.codegen import render_c_source

  def loc(N: int) -> int:
    fn = _rk4_bicycle_eq_vmap(N)
    spj = fn.factory(f"rk4_bicycle_eq_vmap_N{N}_spjac_eq_z", ["z", "p"], [sc.factory.SpJac("eq", "z")])
    return render_c_source(spj).count("\n")

  loc_a = loc(10)
  loc_b = loc(50)
  # The line count can change when spilling adds the SZ_W null check to the wrapper.
  assert abs(loc_a - loc_b) <= 2, f"expected constant RK4 race-car-vmap LOC, got {loc_a} -> {loc_b}"
