from __future__ import annotations

from typing import Annotated

import numpy as np
from scipy import sparse

from scaly.function.model import as_concrete
import scaly as sc
from scaly.function import Tree
from scaly.function.tree import NumericalArray
from scaly.ad import finite_difference

Dense = sc.Expr[np.ndarray]
type _Transcription = sc.Function[sc.Tup[sc.Tup[Dense, Dense]], Dense]


@sc.function("scale_add")
def scale_add(inputs: sc.Tup[Annotated[sc.Vector3d, "x"], Annotated[sc.Vector3d, "p"]]) -> Annotated[sc.AnyTensor, "y"]:
  x, p = inputs
  return 2.0 * x + p


def test_race_car_eq_primal_source_is_constant_in_horizon() -> None:
  """Rewriting the race-car fixture with `sc.vmap` yields C source whose size does not grow with N."""

  import re

  from scaly.codegen import render_c_source

  NX = 4
  NU = 2
  NZ = NX + NU
  WHEELBASE = 0.3
  DT = 0.05
  M = 3.47
  C_M0 = 11.0
  C_R0 = 0.1
  C_R1 = 0.01
  C_R2 = 0.001

  def cont(x: sc.Expr, u: sc.Expr) -> sc.Expr:
    phi, v = x[2], x[3]
    throttle, delta = u[0], u[1]
    beta = 0.5 * delta
    vx = v * beta.cos()
    lr = 0.5 * WHEELBASE
    return sc.stack(
      [
        v * (phi + beta).cos(),
        v * (phi + beta).sin(),
        v * beta.sin() / lr,
        (C_M0 * throttle - (C_R0 + C_R1 * vx + C_R2 * vx * vx) * (10 * vx).tanh()) / M,
      ]
    )

  def rk4(x: sc.Expr, u: sc.Expr) -> sc.Expr:
    k1 = cont(x, u)
    k2 = cont(x + DT / 2 * k1, u)
    k3 = cont(x + DT / 2 * k2, u)
    k4 = cont(x + DT * k3, u)
    return x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

  @sc.function("race_car_eq_initial")
  def eq_initial(inputs: sc.Tup[Annotated[sc.AnyTensor, sc.arg("z", NZ)], Annotated[sc.AnyTensor, sc.arg("p", NX)]]) -> Annotated[sc.AnyTensor, "eq"]:
    z, p = inputs
    return z[:NX] - p[:NX]

  @sc.function("race_car_eq_interstage")
  def eq_interstage(
    inputs: sc.Tup[Annotated[sc.AnyTensor, sc.arg("z", NZ)], Annotated[sc.AnyTensor, sc.arg("znext", NZ)], Annotated[sc.AnyTensor, sc.arg("p", NX)]],
  ) -> Annotated[sc.AnyTensor, "eq"]:
    z, znext, p = inputs
    return rk4(z[:NX], z[NX : NX + NU]) - znext[:NX]

  def inputs_tree(N: int) -> Tree[tuple[sc.Expr, sc.Expr], tuple[np.ndarray, NumericalArray]]:
    p = sc.arg("p", sc.TensorType((NX * (N + 1),), diff=False))
    return sc.group(sc.arg("z", NZ * (N + 1)), p)

  def build(N: int) -> _Transcription:
    Z = Annotated[Dense, NZ * (N + 1), "z"]
    P = Annotated[Dense, sc.TensorType((NX * (N + 1),), diff=False), "p"]

    @sc.function(f"race_car_eq_vmap_N{N}")
    def fn(inputs: sc.Tup[Z, P]) -> Annotated[Dense, NX * (N + 1), "eq"]:
      z, p = inputs
      initial = eq_initial((z[:NZ], p[:NX]))
      mapped = sc.vmap(eq_interstage, N)((sc.window(z, 0, NZ), sc.window(z, NZ, NZ), sc.window(p, NX, NX))).ravel()
      return sc.concat([initial, mapped])

    return fn

  fn_a = build(50)
  fn_b = build(100)

  rng = np.random.default_rng(0)
  for fn in (fn_a, fn_b):
    N = (as_concrete(fn).inputs[0].size // NZ) - 1
    zv = rng.normal(size=NZ * (N + 1))
    pv = rng.normal(size=NX * (N + 1))

    # Sanity: the primal numerically matches the unrolled concat-of-call equivalent.
    def ref_body(inputs: tuple[sc.Expr, sc.Expr]) -> sc.Expr:
      z, p = inputs
      parts = [eq_initial((z[:NZ], p[:NX]))]
      for i in range(N):
        parts.append(eq_interstage((z[i * NZ : (i + 1) * NZ], z[(i + 1) * NZ : (i + 2) * NZ], p[(i + 1) * NX : (i + 2) * NX])))
      return sc.concat(parts)

    ref = sc.Function.from_trees(ref_body, (inputs_tree(N),), outputs=sc.arg("eq", NX * (N + 1)), name=f"race_car_eq_ref_N{N}")

    np.testing.assert_allclose(fn((zv, pv)), ref((zv, pv)), rtol=1e-12, atol=1e-12)

  # Ignore changing numeric literals and generated identifiers, but require the same C structure.
  for lanes in (1, "auto"):
    src_a = render_c_source(fn_a, vector_width=lanes)
    src_b = render_c_source(fn_b, vector_width=lanes)
    assert re.sub(r"\d+", "N", src_a) == re.sub(r"\d+", "N", src_b)


def test_sparse_jacobian_of_race_car_vmap_matches_unrolled_concat() -> None:
  """End-to-end: sparse_jacobian on a VMAP-based race-car fixture matches the unrolled-concat fixture
  numerically and structurally."""

  NX, NU, NZ = 4, 2, 6
  WHEELBASE, DT, M = 0.3, 0.05, 3.47
  C_M0, C_R0, C_R1, C_R2 = 11.0, 0.1, 0.01, 0.001

  def cont(x: sc.Expr, u: sc.Expr) -> sc.Expr:
    phi, v = x[2], x[3]
    throttle, delta = u[0], u[1]
    beta = 0.5 * delta
    vx = v * beta.cos()
    lr = 0.5 * WHEELBASE
    return sc.stack(
      [
        v * (phi + beta).cos(),
        v * (phi + beta).sin(),
        v * beta.sin() / lr,
        (C_M0 * throttle - (C_R0 + C_R1 * vx + C_R2 * vx * vx) * (10 * vx).tanh()) / M,
      ]
    )

  def rk4(x: sc.Expr, u: sc.Expr) -> sc.Expr:
    k1 = cont(x, u)
    k2 = cont(x + DT / 2 * k1, u)
    k3 = cont(x + DT / 2 * k2, u)
    k4 = cont(x + DT * k3, u)
    return x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

  @sc.function("race_car_eq_initial2")
  def eq_initial(inputs: sc.Tup[Annotated[sc.AnyTensor, sc.arg("z", NZ)], Annotated[sc.AnyTensor, sc.arg("p", NX)]]) -> Annotated[sc.AnyTensor, "eq"]:
    z, p = inputs
    return z[:NX] - p[:NX]

  @sc.function("race_car_eq_interstage2")
  def eq_interstage(
    inputs: sc.Tup[Annotated[sc.AnyTensor, sc.arg("z", NZ)], Annotated[sc.AnyTensor, sc.arg("znext", NZ)], Annotated[sc.AnyTensor, sc.arg("p", NX)]],
  ) -> Annotated[sc.AnyTensor, "eq"]:
    z, znext, p = inputs
    return rk4(z[:NX], z[NX : NX + NU]) - znext[:NX]

  def inputs_tree(N: int) -> Tree[tuple[sc.Expr, sc.Expr], tuple[np.ndarray, NumericalArray]]:
    p = sc.arg("p", sc.TensorType((NX * (N + 1),), diff=False))
    return sc.group(sc.arg("z", NZ * (N + 1)), p)

  def build_vmap(N: int) -> _Transcription:
    Z = Annotated[Dense, NZ * (N + 1), "z"]
    P = Annotated[Dense, sc.TensorType((NX * (N + 1),), diff=False), "p"]

    @sc.function(f"tr_vmap_N{N}")
    def fn(inputs: sc.Tup[Z, P]) -> Annotated[Dense, NX * (N + 1), "eq"]:
      z, p = inputs
      initial = eq_initial((z[:NZ], p[:NX]))
      mapped = sc.vmap(eq_interstage, N)((sc.window(z, 0, NZ), sc.window(z, NZ, NZ), sc.window(p, NX, NX))).ravel()
      return sc.concat([initial, mapped])

    return fn

  def build_unroll(N: int) -> _Transcription:
    Z = Annotated[Dense, NZ * (N + 1), "z"]
    P = Annotated[Dense, sc.TensorType((NX * (N + 1),), diff=False), "p"]

    @sc.function(f"tr_unroll_N{N}")
    def fn(inputs: sc.Tup[Z, P]) -> Annotated[Dense, NX * (N + 1), "eq"]:
      z, p = inputs
      parts = [eq_initial((z[:NZ], p[:NX]))]
      for i in range(N):
        parts.append(eq_interstage((z[i * NZ : (i + 1) * NZ], z[(i + 1) * NZ : (i + 2) * NZ], p[(i + 1) * NX : (i + 2) * NX])))
      return sc.concat(parts)

    return fn

  N = 4
  fn_vmap = build_vmap(N)
  fn_unroll = build_unroll(N)

  spj_vmap = sc.sparse_jacobian(fn_vmap, "eq", "z")
  spj_unroll = sc.sparse_jacobian(fn_unroll, "eq", "z")

  # Both paths store the same canonical pattern, so their CSC value buffers line up entry by entry.
  assert spj_vmap.sparsity() is spj_unroll.sparsity()

  rng = np.random.default_rng(2)
  zv = rng.normal(size=NZ * (N + 1))
  pv = rng.normal(size=NX * (N + 1))
  vmap_values, unroll_values = spj_vmap((zv, pv)), spj_unroll((zv, pv))
  assert isinstance(vmap_values, sparse.csc_array) and isinstance(unroll_values, sparse.csc_array)
  np.testing.assert_allclose(vmap_values.data, unroll_values.data, rtol=1e-10, atol=1e-10)


# --- pairwise-barrier composition: gather-fed VMAP, VMAP -> gather -> VMAP, concat of two VMAPs ------
# Shape of a centralized one-step barrier filter: one VMAP advances every body, index tables gather
# the (i, j) pair operands out of that VMAP's output, a second VMAP evaluates the pairwise rows, and a
# third VMAP evaluates the per-body rows. `slack` rides along as a stride-0 broadcast argument.

NB, NS, NU = 3, 3, 2
PAIRS = [(i, j) for i in range(NB) for j in range(i + 1, NB)]


@sc.function("pairs_step")
def pairs_step(inputs: sc.Tup[Annotated[sc.AnyTensor, sc.arg("s", NS)], Annotated[sc.AnyTensor, sc.arg("u", NU)]]) -> Annotated[sc.AnyTensor, "next"]:
  s, u = inputs
  return sc.stack([s[0] + 0.1 * s[2].cos() * u[0], s[1] + 0.1 * s[2].sin() * u[1], s[2] + 0.1 * (u[0] - u[1])])


@sc.function("pairs_barrier")
def pairs_barrier(
  inputs: sc.Tup[
    Annotated[sc.AnyTensor, sc.arg("prev_i", NS)],
    Annotated[sc.AnyTensor, sc.arg("prev_j", NS)],
    Annotated[sc.AnyTensor, sc.arg("si", NS)],
    Annotated[sc.AnyTensor, sc.arg("sj", NS)],
    Annotated[sc.Vector1d, "slack"],
  ],
) -> Annotated[sc.AnyTensor, "h"]:
  # The trailing p-norm term mirrors the smooth-max a velocity-margin barrier uses; it is what
  # brings integer POW, a *non-integer* POW (the shape of such a barrier's braking envelope,
  # `c * d^q`) and a nested sqrt into the second-order path through the VMAP. As in the real
  # barrier, the non-integer power's base is bounded away from zero, where its slope diverges.
  prev_i, prev_j, si, sj, slack = inputs
  d, dprev = si[:2] - sj[:2], prev_i[:2] - prev_j[:2]
  envelope = 1.1 * (1.0 + sc.dot(dprev, dprev)) ** 0.84
  soft_max = (sc.dot(d, d) ** 2 + envelope**4).sqrt().sqrt()
  return sc.stack([(sc.dot(d, d).sqrt() - 0.5 * (1.0 + sc.dot(dprev, dprev)).log() + soft_max + slack[0])])


@sc.function("pairs_wall")
def pairs_wall(
  inputs: sc.Tup[Annotated[sc.AnyTensor, sc.arg("s", NS)], Annotated[sc.AnyTensor, sc.arg("snext", NS)], Annotated[sc.Vector1d, "slack"]],
) -> Annotated[sc.AnyTensor, "h"]:
  s, snext, slack = inputs
  return sc.stack([(snext[0] - 0.5 * s[0] + slack[0]), (1.0 - snext[1].exp() + slack[0])])


def _pair_index_table(bodies: list[int]) -> np.ndarray:
  return np.concatenate([np.arange(NS, dtype=np.int64) + k * NS for k in bodies])


def _build_pairs_fn(mapped: bool) -> _Transcription:
  U = Annotated[Dense, NU * NB + 1, "u"]
  P = Annotated[Dense, sc.TensorType((NS * NB,), diff=False), "p"]

  @sc.function(f"pairs_{'vmap' if mapped else 'unroll'}")
  def fn(inputs: sc.Tup[U, P]) -> Annotated[Dense, len(PAIRS) + 2 * NB, "h"]:
    u, p = inputs
    uu, slack = u[: NU * NB], u[NU * NB : NU * NB + 1]
    if mapped:
      nxt = sc.vmap(pairs_step, NB)((sc.window(p, 0, NS), sc.window(uu, 0, NU))).ravel()
      idx_i, idx_j = _pair_index_table([i for i, _ in PAIRS]), _pair_index_table([j for _, j in PAIRS])
      pair_rows = sc.vmap(pairs_barrier, len(PAIRS))(
        (
          sc.window(sc.gather(p, idx_i), 0, NS),
          sc.window(sc.gather(p, idx_j), 0, NS),
          sc.window(sc.gather(nxt, idx_i), 0, NS),
          sc.window(sc.gather(nxt, idx_j), 0, NS),
          sc.window(slack, 0, 0),
        )
      ).ravel()
      body_rows = sc.vmap(pairs_wall, NB)((sc.window(p, 0, NS), sc.window(nxt, 0, NS), sc.window(slack, 0, 0))).ravel()
      return sc.concat([pair_rows, body_rows])
    nxt = sc.concat([pairs_step((p[NS * k : NS * (k + 1)], uu[NU * k : NU * (k + 1)])) for k in range(NB)])

    def sl(e: sc.Expr, k: int) -> sc.Expr:
      return e[NS * k : NS * (k + 1)]

    rows = [pairs_barrier((sl(p, i), sl(p, j), sl(nxt, i), sl(nxt, j), slack)) for i, j in PAIRS]
    rows += [pairs_wall((sl(p, k), sl(nxt, k), slack)) for k in range(NB)]
    return sc.concat(rows)

  return fn


def _pairs_sample() -> tuple[np.ndarray, np.ndarray]:
  rng = np.random.default_rng(11)
  uv = rng.normal(scale=0.3, size=NU * NB + 1)
  uv[-1] = 0.05
  return uv, rng.normal(scale=0.5, size=NS * NB) + np.tile([1.0, 2.0, 0.3], NB)


def test_gather_fed_chained_vmaps_match_unrolled_calls() -> None:
  fn_vmap, fn_unroll = _build_pairs_fn(True), _build_pairs_fn(False)
  uv, pv = _pairs_sample()
  np.testing.assert_allclose(fn_vmap((uv, pv)), fn_unroll((uv, pv)), rtol=1e-12, atol=1e-12)

  jac_vmap = fn_vmap.factory("pairs_vmap_jac", ["u", "p"], [sc.factory.Jac("h", "u")])(*(uv, pv))
  jac_unroll = fn_unroll.factory("pairs_unroll_jac", ["u", "p"], [sc.factory.Jac("h", "u")])(*(uv, pv))
  np.testing.assert_allclose(jac_vmap, jac_unroll, rtol=1e-10, atol=1e-10)


def test_gather_fed_chained_vmaps_spjac_and_sphess_match_dense() -> None:
  fn = _build_pairs_fn(True)
  uv, pv = _pairs_sample()
  dense = fn.factory("pairs_vmap_jac2", ["u", "p"], [sc.factory.Jac("h", "u")])(*(uv, pv))
  assert isinstance(dense, np.ndarray)
  spjf = fn.factory("pairs_vmap_spjac", ["u", "p"], [sc.factory.SpJac("h", "u")])
  # Coloring must not claim structural zeros that the dense Jacobian disagrees with.
  np.testing.assert_allclose(spjf(*(uv, pv)).toarray(), dense, rtol=1e-10, atol=1e-10)

  # Second order through the same composition, against the unrolled reference.
  lam = np.arange(1.0, as_concrete(fn).outputs[0].shape[0] + 1.0)
  hess = {
    name: fn_.factory(f"pairs_{name}_sphess", ["u", "p", "lam:h"], [sc.factory.SpHess("gamma", "u")], aux={"gamma": ["h"]})
    for name, fn_ in (("vmap", fn), ("unroll", _build_pairs_fn(False)))
  }
  dense_hess = {}
  for name, hf in hess.items():
    dense_hess[name] = hf(uv, pv, lam).toarray()
  np.testing.assert_allclose(dense_hess["vmap"], dense_hess["unroll"], rtol=1e-9, atol=1e-9)

  # The mapped Hessian must also be the derivative of the mapped Lagrangian gradient, so a wrong
  # entry shared by both forms cannot hide behind their agreement. Entries are below 0.2 and the
  # barrier is smooth at this sample, so central differences at 1e-6 land within 1e-9 of them.
  grad_l = sc.adjoint(fn, "h", "u")
  fd_hess = finite_difference(lambda value: np.asarray(grad_l(*((value, pv), lam))), uv)
  np.testing.assert_allclose(dense_hess["vmap"], fd_hess, rtol=1e-7, atol=1e-7)


def test_matmul_inside_vmap_callee_differentiates() -> None:
  """Differentiate a dense layer inside a mapped callee against a NumPy reference."""
  w = np.array([[0.4, -0.2, 0.7], [0.1, 0.9, -0.3]])
  b = np.array([0.05, -0.15])

  @sc.function("vmap_dense_layer")
  def layer(s: sc.Vector3d) -> Annotated[sc.Vector1d, "y"]:
    phi = sc.stack([s[0], s[1], s[2]])
    h = sc.const(w) @ phi + sc.const(b)
    return sc.stack([(h * h).sum()])

  N = 4

  @sc.function("vmap_dense")
  def fn(z: Annotated[sc.VectorXd, 3 * N]) -> Annotated[sc.VectorXd, N, "y"]:
    return sc.vmap(layer, N)(sc.window(z, 0, 3)).ravel()

  zv = np.random.default_rng(3).normal(size=3 * N)
  expected = np.zeros((N, 3 * N))
  for k in range(N):
    h = w @ zv[3 * k : 3 * k + 3] + b
    expected[k, 3 * k : 3 * k + 3] = 2.0 * h @ w
  np.testing.assert_allclose(fn.factory("vmap_dense_jac", ["z"], [sc.factory.Jac("y", "z")])(zv), expected, rtol=1e-10, atol=1e-10)


def test_weighted_mapped_residual_cost_matches_unrolled_derivatives() -> None:
  @sc.function
  def residual(
    inputs: sc.Tup[Annotated[sc.Vector2d, "x"], Annotated[sc.Vector2d, "ref"], Annotated[sc.Vector1d, "scale"]],
  ) -> Annotated[sc.AnyTensor, "r"]:
    x, ref, scale = inputs
    return sc.stack([x[0] - ref[0], ref[1].cos() * x[1] - scale[0].tanh()])

  n = 4
  weights = sc.const(np.array([0.0, 0.3, 1.2, 0.3, 1.2, 0.3, 5.0, 0.3]))
  rng = np.random.default_rng(21)
  inputs = rng.normal(size=2 * n), rng.normal(size=2 * n + 1)
  values = []
  for name in ("mapped", "unrolled"):

    @sc.function(name)
    def fn(
      inputs: sc.Tup[Annotated[sc.VectorXd, 2 * n, "x"], Annotated[sc.DenseTensor, sc.TensorType((2 * n + 1,), diff=False), "p"]],
    ) -> Annotated[sc.AnyTensor, "f"]:
      x, p = inputs
      if name == "mapped":
        r = sc.vmap(residual, n)((sc.window(x, 0, 2), sc.window(p, 0, 2), sc.window(p, 2 * n, 0))).ravel()
      else:
        r = sc.concat([residual((x[2 * i : 2 * i + 2], p[2 * i : 2 * i + 2], p[-1:])) for i in range(n)])
      return sc.dot(weights, r**2)

    derivatives = fn.factory(name + "_derivatives", ["x", "p"], ["f", sc.factory.Grad("f", "x"), sc.factory.SpHess("f", "x")])
    values.append(derivatives(*inputs))
  for actual, expected in zip(values[0], values[1], strict=True):
    np.testing.assert_allclose(getattr(actual, "data", actual), getattr(expected, "data", expected), rtol=1e-12, atol=1e-12)
