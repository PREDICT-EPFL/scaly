"""Runtime tests for ``@sc.function(symbolic_only=True)`` and ``NamedTuple`` records."""

from __future__ import annotations

from typing import Annotated, Any, NamedTuple, cast

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
from scaly.ir.layout import SparseLayout


class Pair(NamedTuple):
  mu: sc.Expr
  x: sc.Expr


class TypedPair(NamedTuple):
  mu: sc.Scalar64
  x: sc.Vector2d


class OtherPair(NamedTuple):
  mu: sc.Expr
  x: sc.Expr


class Outer(NamedTuple):
  inner: Pair
  scale: sc.Expr


class Deep(NamedTuple):
  outer: Outer
  mat: sc.SparseTensor


class BlockFactor(NamedTuple):
  diag: tuple[sc.Expr, ...]
  corner: sc.Expr


def test_symbolic_only_record_calls_and_mixed_args() -> None:
  @sc.function(symbolic_only=True)
  def step(s: Pair, alpha: sc.Scalar64, offset: tuple[sc.Expr, sc.Expr]) -> tuple[Pair, sc.Expr]:
    dx, dy = offset
    nxt = Pair(alpha * s.mu, s.x + dx + dy)
    return nxt, nxt.x.sum()

  @sc.function
  def entry(mu: sc.Scalar64, x: sc.Vector2d, alpha: sc.Scalar64) -> sc.Tup[sc.Scalar64, sc.Vector2d, sc.Scalar64]:
    out, total = step(Pair(mu, x), alpha, (sc.const(np.array([1.0, 2.0])), sc.const(np.array([3.0, 4.0]))))
    assert type(out) is Pair
    return sc.tup(out.mu, out.x, total)

  mu_out, x_out, total = entry(np.array(0.5), np.array([10.0, 20.0]), np.array(0.2))
  np.testing.assert_allclose(mu_out, 0.1)
  np.testing.assert_allclose(x_out, [14.0, 26.0])
  np.testing.assert_allclose(total, 40.0)

  # Check leaf names derived from parameter and NamedTuple field names.
  inst = next(iter(step.instances.values()))
  assert inst.input_names == ("s_mu", "s_x", "alpha", "offset_0", "offset_1")
  assert inst.output_names == ("out0_mu", "out0_x", "out2")


def test_symbolic_only_named_label_zero_arg_and_omitted_return() -> None:
  @sc.function("make_seed", symbolic_only=True)
  def seed() -> Pair:
    return Pair(sc.const(2.0), sc.const(np.array([1.0, 3.0])))

  @sc.function("bump_pair", symbolic_only=True)
  def bump(s: Pair):
    return s._replace(mu=s.mu + 1.0)

  @sc.function
  def run(k: sc.Scalar64) -> sc.Tup[sc.Scalar64, sc.Vector2d]:
    p = bump(seed())
    assert type(p) is Pair
    return sc.tup(k * p.mu, p.x)

  mu_out, x_out = run(np.array(4.0))
  np.testing.assert_allclose(mu_out, 12.0)
  np.testing.assert_allclose(x_out, [1.0, 3.0])

  seed_inst = seed.instantiate()
  assert seed_inst.name == "make_seed"
  assert seed_inst.output_names == ("mu", "x")
  bump_inst = next(iter(bump.instances.values()))
  assert bump_inst.name.startswith("bump_pair_")
  assert bump_inst.output_names == ("mu", "x")


def test_symbolic_only_unannotated_and_wide_signature() -> None:
  @sc.function(symbolic_only=True)
  def unannotated(s, k):
    return s._replace(mu=s.mu * k)

  @sc.function(symbolic_only=True)
  def ten_args(
    a: sc.Expr,
    b: sc.Expr,
    c: sc.Expr,
    d: sc.Expr,
    e: sc.Expr,
    f: sc.Expr,
    g: sc.Expr,
    h: sc.Expr,
    i: sc.Expr,
    j: sc.Expr,
  ) -> sc.Expr:
    return a + b + c + d + e + f + g + h + i + j

  @sc.function
  def entry(x: sc.Scalar64) -> sc.Tup[sc.Scalar64, sc.Scalar64]:
    p = unannotated(Pair(x, sc.stack([x, x])), sc.const(3.0))
    assert type(p) is Pair
    total = ten_args(*(x for _ in range(10)))
    return sc.tup(p.mu, total)

  mu_out, total = entry(np.array(2.0))
  np.testing.assert_allclose(mu_out, 6.0)
  np.testing.assert_allclose(total, 20.0)
  inst = next(iter(unannotated.instances.values()))
  assert inst.input_names == ("s_mu", "s_x", "k")
  assert inst.output_names == ("mu", "x")


def test_symbolic_only_variadic_tuple_and_block_factor() -> None:
  @sc.function(symbolic_only=True)
  def scale_blocks(f: BlockFactor, extra: tuple[sc.Expr, ...]) -> BlockFactor:
    scaled = tuple(d + e for d, e in zip(f.diag, extra, strict=True))
    return BlockFactor(scaled, f.corner * 2.0)

  @sc.function
  def entry(a: sc.Vector2d, b: sc.Vector2d, c: sc.Scalar64) -> sc.Tup[sc.Vector2d, sc.Vector2d, sc.Scalar64]:
    res = scale_blocks(BlockFactor((a, b), c), (b, a))
    assert type(res) is BlockFactor
    return sc.tup(res.diag[0], res.diag[1], res.corner)

  d0, d1, corner = entry(np.array([1.0, 2.0]), np.array([10.0, 20.0]), np.array(3.0))
  np.testing.assert_allclose(d0, [11.0, 22.0])
  np.testing.assert_allclose(d1, [11.0, 22.0])
  np.testing.assert_allclose(corner, 6.0)

  # Same function called with a different tuple length gets its own cached specialization.
  @sc.function
  def entry3(a: sc.Scalar64) -> sc.Scalar64:
    res = scale_blocks(BlockFactor((a, a, a), a), (a, a, a))
    return res.diag[0] + res.diag[1] + res.diag[2] + res.corner

  np.testing.assert_allclose(entry3(np.array(2.0)), 16.0)
  assert len(scale_blocks.instances) == 2


def test_nesting_sparse_fields_and_canonical_csr() -> None:
  pattern, _ = sc.SparsityPattern((2, 2), rows=(0, 1), cols=(0, 1)).canonicalize()
  A_sp = sparse.csc_array(([3.0, 5.0], ([0, 1], [0, 1])), shape=(2, 2))

  @sc.function(symbolic_only=True)
  def transform(d: Deep) -> Deep:
    scaled = d.outer.inner.x * d.outer.scale
    return Deep(Outer(Pair(d.outer.inner.mu + 1.0, d.mat @ scaled), d.outer.scale), d.mat)

  @sc.function
  def entry(
    mu: sc.Scalar64, x: sc.Vector2d, scale: sc.Scalar64, mat: Annotated[sc.SparseTensor, sc.TensorType((2, 2), pattern=pattern)]
  ) -> sc.Tup[sc.Scalar64, sc.Vector2d]:
    out = transform(Deep(Outer(Pair(mu, x), scale), mat))
    assert type(out) is Deep and type(out.outer) is Outer and type(out.outer.inner) is Pair
    return sc.tup(out.outer.inner.mu, out.outer.inner.x)

  mu_out, x_out = entry(np.array(1.0), np.array([2.0, 4.0]), np.array(0.5), A_sp)
  np.testing.assert_allclose(mu_out, 2.0)
  np.testing.assert_allclose(x_out, [3.0, 10.0])

  # Sparse leaves in symbolic_only functions always use canonical CSR order.
  inst = next(iter(transform.instances.values()))
  mat_idx = inst.input_spec.index("d_mat")
  out_idx = inst.output_spec.index("mat")
  in_layout, out_layout = inst.input_spec.layouts[mat_idx], inst.output_spec.layouts[out_idx]
  assert isinstance(in_layout, SparseLayout) and in_layout.format == "csr"
  assert isinstance(out_layout, SparseLayout) and out_layout.format == "csr"


def test_while_loop_scan_cond_vmap_where_and_derivatives() -> None:
  @sc.function(symbolic_only=True)
  def running(s: Pair, factor: sc.Expr) -> sc.Expr:
    return s.mu > 0.1

  @sc.function(symbolic_only=True)
  def lower(s: Pair, factor: sc.Expr) -> Pair:
    return Pair(factor * s.mu, s.x + s.mu)

  @sc.function(symbolic_only=True)
  def scan_step(s: Pair, u: sc.Expr) -> tuple[Pair, sc.Expr]:
    nxt = Pair(s.mu + u, s.x + u)
    return nxt, nxt.mu

  @sc.function(symbolic_only=True)
  def branch_lo(s: Pair) -> Pair:
    return Pair(s.mu * 2.0, s.x - 1.0)

  @sc.function(symbolic_only=True)
  def branch_hi(s: Pair) -> Pair:
    return Pair(s.mu * 3.0, s.x + 1.0)

  @sc.function(symbolic_only=True)
  def mapped_step(s: Pair, scale: sc.Expr) -> Pair:
    return Pair(s.mu * scale, s.x * scale)

  @sc.function
  def pipeline(mu0: sc.Scalar64, x0: sc.Vector2d, factor: sc.Scalar64, us: sc.Vector3d) -> sc.Tup[sc.Scalar64, sc.Vector2d, sc.Vector3d]:
    start = Pair(mu0, x0)
    final, steps = sc.while_loop(running, lower, start, max_iter=10, params=(factor,))
    assert type(final) is Pair
    picked = sc.where(steps > 0, final, start)
    assert type(picked) is Pair
    chosen = sc.cond(picked.mu > 0.05, (branch_lo, branch_hi), picked)
    assert type(chosen) is Pair
    end, (mus,) = sc.scan(scan_step, chosen, (us,), length=3)
    assert type(end) is Pair
    stacked = Pair(mus, sc.stack([end.x, end.x, end.x]))
    vmapped = sc.vmap(mapped_step, 3)(stacked, sc.broadcast(factor))
    assert type(vmapped) is Pair
    return sc.tup(end.mu, end.x, vmapped.mu)

  mu0 = np.array(1.0)
  x0 = np.array([1.0, 2.0])
  factor = np.array(0.5)
  us = np.array([0.1, 0.2, 0.3])

  # NumPy reference
  mu, x = float(mu0), x0.copy()
  steps = 0
  while mu > 0.1 and steps < 10:
    x = x + mu
    mu = float(factor) * mu
    steps += 1
  if mu > 0.05:
    mu, x = mu * 3.0, x + 1.0
  else:
    mu, x = mu * 2.0, x - 1.0
  ref_mus = []
  for u in us:
    mu = mu + u
    x = x + u
    ref_mus.append(mu)
  ref_mus_arr = np.array(ref_mus)

  got_mu, got_x, got_vm = pipeline(mu0, x0, factor, us)
  np.testing.assert_allclose(got_mu, mu)
  np.testing.assert_allclose(got_x, x)
  np.testing.assert_allclose(got_vm, ref_mus_arr * factor)

  # Differentiate through the whole symbolic-only pipeline (forward & reverse).
  grad_mu0 = sc.gradient(pipeline, of="out0", wrt="mu0")
  jac_x0 = sc.jacobian(pipeline, of="out1", wrt="x0")
  eps = 1e-6
  fd = (pipeline(mu0 + eps, x0, factor, us)[0] - pipeline(mu0 - eps, x0, factor, us)[0]) / (2 * eps)
  np.testing.assert_allclose(grad_mu0(mu0, x0, factor, us), fd, rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(jac_x0(mu0, x0, factor, us), np.eye(2))


def test_vmap_window_on_record_and_direct_derivative_of_symbolic_only() -> None:
  @sc.function(symbolic_only=True)
  def win_fn(s: TypedPair) -> sc.Scalar64:
    return s.mu + s.x.sum()

  @sc.function
  def run_window(mus: sc.Vector3d, xs: Annotated[sc.VectorXd, 4]) -> sc.Vector3d:
    return sc.vmap(win_fn, 3)(TypedPair(sc.window(mus, 0, 1), sc.window(xs, 0, 1)))

  out = run_window(np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0, 40.0]))
  np.testing.assert_allclose(out, [31.0, 52.0, 73.0])

  # Direct derivative of a symbolic-only function works symbolically and refuses numerical calls.
  d_win = sc.gradient(win_fn, of="win_fn", wrt="s_x")

  @sc.function
  def use_deriv(mu: sc.Scalar64, x: sc.Vector2d) -> sc.Vector2d:
    return d_win(TypedPair(mu, x)).to_dense()

  np.testing.assert_allclose(use_deriv(np.array(1.0), np.array([2.0, 3.0])), [1.0, 1.0])
  with pytest.raises(TypeError, match="symbolic-only"):
    cast(Any, d_win)(TypedPair(cast(Any, np.array(1.0)), cast(Any, np.array([2.0, 3.0]))))

  # ConcreteFunction from instantiate(), vmap(instantiate()), and factory() all stay symbolic-only.
  @sc.function(symbolic_only=True)
  def zero_rec() -> TypedPair:
    return TypedPair(sc.const(1.0), sc.const(np.array([2.0, 3.0])))

  inst_zero = zero_rec.instantiate()
  assert type(inst_zero()) is TypedPair
  with pytest.raises(TypeError, match="symbolic-only"):
    cast(Any, inst_zero).numerical_call()
  with pytest.raises(TypeError, match="symbolic-only"):
    cast(Any, sc.vmap(win_fn.instantiate(), 2))(TypedPair(cast(Any, np.ones(2)), cast(Any, np.ones((2, 2)))))
  with pytest.raises(TypeError, match="symbolic-only"):
    cast(Any, win_fn.factory("repacked", ["s_mu", "s_x"], ["win_fn"]))(np.asarray(1.0), np.ones(2))


def test_barrier_loop_matches_numpy() -> None:
  nx, ne, ns, nbounds, tol = 12, 5, 8, 11, 1e-8
  rng = np.random.default_rng(0)
  low, upp = np.r_[np.zeros(3), np.ones(5)], np.r_[np.ones(6), np.zeros(2)]
  floor = min(tol, 1e-4) / 11

  class Duals(NamedTuple):
    zl: sc.Expr
    zu: sc.Expr
    y: sc.Expr
    yi: sc.Expr
    cinf: sc.Expr

  class Residuals(NamedTuple):
    a: Duals
    sl: sc.Expr
    su: sc.Expr
    dfx: sc.Expr
    dfs: sc.Expr

  class Barrier(NamedTuple):
    mu: sc.Expr
    go: sc.Expr
    changed: sc.Expr

  def optimality(mu: sc.Expr, r: Residuals) -> sc.Expr:
    a = r.a
    zl1 = a.zl.sum() + a.zu.sum()
    lam, zm = (zl1 + a.y.abs().sum() + a.yi.abs().sum()) / (nbounds + ne + ns), zl1 / nbounds
    du = sc.maximum(sc.norm_inf(r.dfx), sc.norm_inf(r.dfs)) / sc.maximum(1.0, lam / 100)
    co = sc.maximum(sc.norm_inf(a.zl * r.sl - mu * sc.const(low)), sc.norm_inf(a.zu * r.su - mu * sc.const(upp))) / sc.maximum(1.0, zm / 100)
    return sc.maximum(a.cinf, sc.maximum(du, co))

  @sc.function(symbolic_only=True)
  def running(s: Barrier, r: Residuals) -> sc.Expr:
    return s.go

  @sc.function(symbolic_only=True)
  def lower(s: Barrier, r: Residuals) -> Barrier:
    mu = sc.maximum(sc.minimum(0.2 * s.mu, s.mu**1.5), floor)
    moved = sc.not_equal(mu, s.mu)
    return Barrier(mu, go=moved & (optimality(mu, r) < 10 * mu), changed=s.changed | moved)

  type Slack = Annotated[sc.VectorXd, ns]
  type VecE = Annotated[sc.VectorXd, ne]
  type VecX = Annotated[sc.VectorXd, nx]
  type Bool = Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.bool_)]

  @sc.function
  def lower_mu(
    mu: sc.Scalar64,
    duals: sc.Tup[Slack, Slack, VecE, Slack, sc.Scalar64],
    rest: sc.Tup[Slack, Slack, VecX, Slack],
  ) -> sc.Tup[sc.Scalar64, Bool]:
    r = Residuals(Duals(*duals), *rest)
    start = Barrier(mu, go=optimality(mu, r) < 10 * mu, changed=sc.const(False))
    final, _ = sc.while_loop(running, lower, start, max_iter=30, params=(r,))
    return sc.tup(final.mu, final.changed)

  for _ in range(40):
    scale = 10.0 ** rng.uniform(-9, -1)
    mu0 = np.array(10.0 ** rng.uniform(-8, 0))
    zl, zu, yi, sl, su, dfs = (np.abs(rng.normal(size=ns)) * s for s in (1, 1, 1, scale, scale, scale))
    y, dfx, cinf = rng.normal(size=ne), rng.normal(size=nx) * scale, np.array(abs(rng.normal()) * scale)

    got_mu, got_changed = lower_mu(mu0, (zl, zu, y, yi, cinf), (sl, su, dfx, dfs))

    def opt_np(m: float) -> float:
      zl1 = float(zl.sum() + zu.sum())
      lam, zm = (zl1 + float(np.abs(y).sum() + np.abs(yi).sum())) / (nbounds + ne + ns), zl1 / nbounds
      du = max(float(np.abs(dfx).max()), float(np.abs(dfs).max())) / max(1.0, lam / 100)
      co = max(float(np.abs(zl * sl - m * low).max()), float(np.abs(zu * su - m * upp).max())) / max(1.0, zm / 100)
      return max(float(cinf), du, co)

    m = float(mu0)
    go, changed = opt_np(m) < 10 * m, False
    for _ in range(30):
      if not go:
        break
      nw = max(min(0.2 * m, m**1.5), floor)
      ch = nw != m
      m, go, changed = nw, ch and opt_np(nw) < 10 * nw, changed or ch

    assert bool(got_changed) == changed
    np.testing.assert_allclose(got_mu, m, rtol=1e-12, atol=1e-15)


def test_refusals_and_edge_cases() -> None:
  # bare=True and symbolic_only=True cannot be combined.
  with pytest.raises(TypeError, match="choose bare=True or symbolic_only=True"):
    sc.function(bare=True, symbolic_only=True)  # ty: ignore[no-matching-overload]

  # NamedTuple is refused in normal @sc.function.
  with pytest.raises(TypeError, match="symbolic-only"):

    @sc.function
    def bad_normal(s: TypedPair) -> sc.Scalar64:
      return s.mu

  # CStruct is refused in symbolic_only=True.
  with pytest.raises(TypeError, match="do not export C structs"):

    @sc.function(symbolic_only=True)
    def bad_cstruct(s: Annotated[Pair, sc.CStruct]) -> sc.Expr:
      return s.mu

  # Empty NamedTuple, defaults, and overridden tuple methods are refused.
  class Empty(NamedTuple):
    pass

  class WithDefault(NamedTuple):
    x: sc.Expr = sc.const(0.0)

  class BadIter(NamedTuple):
    a: sc.Expr
    b: sc.Expr

    def __iter__(self):
      return iter((self.b, self.a))

  class BadEq(NamedTuple):
    a: sc.Expr

    def __eq__(self, other: object) -> bool:
      return True

    def __hash__(self) -> int:
      return 0

  for cls, pattern in (
    (Empty, "has no fields"),
    (WithDefault, "defaults"),
    (BadIter, "overrides __iter__"),
    (BadEq, "overrides __eq__"),
  ):
    with pytest.raises(TypeError, match=pattern):
      bad_fn: Any = lambda s: s
      bad_fn.__annotations__ = {"s": cls, "return": sc.Expr}
      sc.function(symbolic_only=True)(bad_fn)

  # Non-Expr annotations and bare tuple are refused at decoration time.
  with pytest.raises(TypeError, match="tensor type"):

    @sc.function(symbolic_only=True)
    def bad_arr(x: np.ndarray) -> sc.Expr:
      return sc.const(0.0)

  with pytest.raises(TypeError, match="tensor type"):

    @sc.function(symbolic_only=True)
    def bad_var(xs: tuple[int, ...]) -> sc.Expr:
      return sc.const(0.0)

  with pytest.raises(TypeError, match="sc.Tup|element"):

    @sc.function(symbolic_only=True)
    def bad_bare_tuple(xs: tuple) -> sc.Expr:
      return sc.const(0.0)

  # Numerical calls and standalone compilation are refused on symbolic_only functions.
  @sc.function(symbolic_only=True)
  def sym_only(s: TypedPair) -> sc.Scalar64:
    return s.mu

  with pytest.raises(TypeError, match="symbolic-only"):
    cast(Any, sym_only)(TypedPair(cast(Any, np.array(1.0)), cast(Any, np.zeros(2))))
  with pytest.raises(TypeError, match="symbolic-only"):
    cast(Any, sym_only).numerical_call(TypedPair(cast(Any, np.array(1.0)), cast(Any, np.zeros(2))))
  with pytest.raises(TypeError, match="symbolic-only"):
    sym_only.compile()
  with pytest.raises(TypeError, match="symbolic-only"):
    sym_only.recompile()
  with pytest.raises(TypeError, match="symbolic-only"):
    sym_only.with_device("cpu")
  with pytest.raises(TypeError, match="symbolic-only"):
    sym_only.solver_stats()
  with pytest.raises(TypeError, match="symbolic-only"):
    cast(Any, sc.vmap(sym_only, 2))(Pair(cast(Any, np.ones(2)), cast(Any, np.ones((2, 2)))))

  # Mismatched NamedTuple classes and plain tuples are refused for a NamedTuple parameter.
  with pytest.raises(ValueError, match="expected TypedPair"):
    sym_only(OtherPair(sc.sym("m", ()), sc.sym("x", 2)))  # ty: ignore[invalid-argument-type]
  with pytest.raises(ValueError, match="expected TypedPair"):
    sym_only((sc.sym("m", ()), sc.sym("x", 2)))  # ty: ignore[invalid-argument-type]

  with pytest.raises(TypeError, match="one class"):
    sc.where(sc.const(True), Pair(sc.const(1.0), sc.const(2.0)), OtherPair(sc.const(1.0), sc.const(2.0)))

  class Flags(NamedTuple):
    i: int
    b: bool

  with pytest.raises(TypeError, match="expects Expr fields"):
    sc.where(sc.const(True), Flags(1, True), Flags(2, False))

  @sc.function(symbolic_only=True)
  def ret_pair(s: Pair) -> Pair:
    return s

  @sc.function(symbolic_only=True)
  def ret_other(s: Pair) -> OtherPair:
    return OtherPair(s.mu, s.x)

  with pytest.raises(ValueError, match="one named tuple class"):
    sc.cond(sc.const(True), (ret_pair, ret_other), Pair(sc.sym("m", ()), sc.sym("x", 2)))

  @sc.function(symbolic_only=True)
  def always_go(s: Pair) -> sc.Expr:
    return sc.const(True)

  with pytest.raises(ValueError, match="named tuple class it carries"):
    sc.while_loop(always_go, ret_other, Pair(sc.sym("m", ()), sc.sym("x", 2)), max_iter=2)  # ty: ignore[no-matching-overload]

  # BadIter is also refused in where and inferred results.
  with pytest.raises(TypeError, match="overrides __iter__"):
    sc.where(sc.const(True), BadIter(sc.const(1.0), sc.const(2.0)), BadIter(sc.const(3.0), sc.const(4.0)))

  @sc.function(symbolic_only=True)
  def returns_bad_iter(a: sc.Expr, b: sc.Expr):
    return BadIter(a, b)

  with pytest.raises(TypeError, match="overrides __iter__"):
    returns_bad_iter(sc.sym("a", ()), sc.sym("b", ()))


def test_same_named_classes_do_not_collide_and_plain_tuple_subclasses_preserved() -> None:
  def make_pair_class():
    class Local(NamedTuple):
      a: sc.Expr
      b: sc.Expr

    return Local

  LocalA = make_pair_class()
  LocalB = make_pair_class()

  @sc.function(symbolic_only=True)
  def swap_first(s):
    return s._replace(a=s.a + 1.0)

  @sc.function
  def entry(x: sc.Scalar64, y: sc.Scalar64) -> sc.Tup[sc.Scalar64, sc.Scalar64]:
    ra = swap_first(LocalA(x, y))
    rb = swap_first(LocalB(x, y))
    assert type(ra) is LocalA
    assert type(rb) is LocalB
    return sc.tup(ra.a, rb.a)

  a_out, b_out = entry(np.array(3.0), np.array(4.0))
  np.testing.assert_allclose(a_out, 4.0)
  np.testing.assert_allclose(b_out, 4.0)
  assert len(swap_first.instances) == 2

  # Plain tuple subclass with unrelated _fields is NOT treated as a NamedTuple.
  class FakeFields(tuple):
    _fields = ("x", "y")

  @sc.function(bare=True)
  def bare_id(t):
    return t[0] + t[1]

  @sc.function
  def use_fake(x: sc.Scalar64, y: sc.Scalar64) -> sc.Scalar64:
    return bare_id(FakeFields((x, y)))

  np.testing.assert_allclose(use_fake(np.array(2.0), np.array(5.0)), 7.0)

  # Plain tuple broadcast still treats (1.0, 2.0) as a single tensor, not a record.
  @sc.function
  def add_vec(x: sc.Vector2d, bias: sc.Vector2d) -> sc.Vector2d:
    return x + bias

  np.testing.assert_allclose(cast(Any, sc.vmap(add_vec, 2))(np.zeros((2, 2)), sc.broadcast((1.0, 2.0))), [[1.0, 2.0], [1.0, 2.0]])


def test_future_annotations_scope_isolation() -> None:
  def make_a():
    type LocalVec = sc.Vector2d

    class Scoped(NamedTuple):
      x: LocalVec

    return Scoped

  Scoped = make_a()

  def make_b():
    type LocalVec = sc.Vector3d  # noqa: F841 - must NOT leak into Scoped from make_a

    with pytest.raises(TypeError, match="cannot resolve annotation"):

      @sc.function(symbolic_only=True)
      def use_scoped(s: Scoped) -> sc.Expr:
        return s.x

  make_b()


def test_variadic_custom_derivative_named_grad_and_while_validation() -> None:
  # Direct calls to variadic functions preserve custom derivative rules.
  @sc.function(symbolic_only=True)
  def square(xs: tuple[sc.Expr, ...]) -> sc.Expr:
    return xs[0] ** 2

  @sc.function(symbolic_only=True)
  def rule(xs: tuple[sc.Expr, ...], ds: tuple[sc.Expr, ...]) -> sc.Expr:
    return 7.0 * ds[0]

  custom = sc.custom_derivative(square, jvp=rule)

  @sc.function
  def entry(x: sc.Scalar64) -> sc.Scalar64:
    return custom((x,))

  np.testing.assert_allclose(sc.forward(entry)(np.asarray(3.0), np.asarray(1.0)), 7.0)

  # Explicitly named derivative of a variadic source mangles across arities without collision.
  df = sc.gradient(square, wrt="xs_0", name="df")
  x = sc.sym("x")
  assert df((x,)).shape == ()
  assert df((x, x)).shape == ()

  # while_loop condition validates variadic element declarations and fixed record classes.
  @sc.function(symbolic_only=True)
  def bad_shape_cond(c: sc.Expr, xs: tuple[sc.Vector2d, ...]) -> sc.Expr:
    return c < 1.0

  @sc.function(symbolic_only=True)
  def inc(c: sc.Expr, xs: tuple[sc.Expr, ...]) -> sc.Expr:
    return c + 1.0

  with pytest.raises(TypeError, match="contradicts declaration"):

    @sc.function
    def shape_case(c: sc.Scalar64, p: sc.Vector1d) -> sc.Scalar64:
      return sc.while_loop(bad_shape_cond, inc, c, max_iter=2, params=((p,),))[0]

  class Swapped(NamedTuple):
    x: sc.Expr
    mu: sc.Expr

  @sc.function(symbolic_only=True)
  def wrong_record_cond(r: Swapped) -> sc.Expr:
    return r.x.sum() > 0

  @sc.function(symbolic_only=True)
  def keep_pair(r: Pair) -> Pair:
    return r

  with pytest.raises(ValueError, match="expected Swapped"):

    @sc.function
    def record_case(mu: sc.Scalar64, x: sc.Vector2d) -> sc.Scalar64:
      return sc.while_loop(wrong_record_cond, keep_pair, Pair(mu, x), max_iter=1)[0].mu  # ty: ignore[no-matching-overload]


def test_where_on_record_with_tuple_field_and_deterministic_local_record_names() -> None:
  @sc.function
  def pick_blocks(
    flag: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.bool_)], a: sc.Vector2d, b: sc.Vector2d
  ) -> sc.Tup[sc.Vector2d, sc.Vector2d]:
    out = sc.where(flag, BlockFactor((a, b), a.sum()), BlockFactor((b, a), b.sum()))
    assert type(out) is BlockFactor
    return sc.tup(out.diag[0], out.diag[1])

  d0, d1 = pick_blocks(np.array(False), np.array([1.0, 2.0]), np.array([3.0, 4.0]))
  np.testing.assert_allclose(d0, [3.0, 4.0])
  np.testing.assert_allclose(d1, [1.0, 2.0])

  # Rebuilding a factory with a local NamedTuple yields identical C symbol names (no global counter leak).
  def build_factory() -> sc.Function:
    class LocalState(NamedTuple):
      mu: sc.Expr
      x: sc.Expr

    @sc.function(symbolic_only=True)
    def stage(s: LocalState) -> LocalState:
      return LocalState(s.mu * 0.5, s.x + s.mu)

    @sc.function
    def solve(mu: sc.Scalar64, x: sc.Vector2d) -> sc.Vector2d:
      return stage(LocalState(mu, x)).x

    return solve

  from scaly.codegen import render_c_source

  assert render_c_source(build_factory()) == render_c_source(build_factory())
