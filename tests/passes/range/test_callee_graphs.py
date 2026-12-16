"""Range IR builds each callee graph once, inlines shared graphs with private buffers of their own, and keeps lowering hints off stores."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Annotated

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
import scaly.ir.range_spec as range_spec
import scaly.passes.range as range_package
from scaly.ir.program import ProgramNode
from scaly.ir.range import RangeGraph, RangeNode, RangeOp, toposort
from scaly.ir.types import CanonicalPattern
from scaly.passes.range import lower_function
from scaly.passes.range.rangeify import _Rangeify
from tests.codegen.test_float32 import _run_raw
from tests.passes.range.test_rangeify import needs_cc

_HINTS = frozenset({"lowering", "sparse", "auto_scalarize", "scalar_kernel"})


def _graph_builds(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str | None, object, object, object, object]]:
  """Each Range graph built from a whole function: its name, role, outputs, argument support, varying inputs and carry links.

  Normalizing one callee twice gives the same output expressions, while two callees that share a name do not.
  """
  builds = []
  supports = {}
  init, run = _Rangeify.__init__, _Rangeify.run

  def construct(self, *args, **kwargs):
    supports[id(self)] = kwargs.get("argument_support"), kwargs.get("varying"), kwargs.get("links", frozenset())
    init(self, *args, **kwargs)

  def spy(self, names, exprs=None, layouts=None):
    if exprs is None:
      builds.append((self.fun.name, self.fun.role, tuple(self.fun.outputs), *supports[id(self)]))
    return run(self, names, exprs, layouts)

  monkeypatch.setattr(_Rangeify, "__init__", construct)
  monkeypatch.setattr(_Rangeify, "run", spy)
  return builds


def _verified(monkeypatch: pytest.MonkeyPatch) -> list[tuple[RangeNode, ...]]:
  """The stores of every graph ``verify_range`` checks, nested graphs included."""
  seen = []
  verify = range_spec.verify_range

  def spy(stores, *args, **kwargs):
    seen.append((*stores.hoisted, *stores.stores) if isinstance(stores, RangeGraph) else tuple(stores))
    return verify(stores, *args, **kwargs)

  monkeypatch.setattr(range_spec, "verify_range", spy)
  monkeypatch.setattr(range_package, "verify_range", spy)
  return seen


def _nested(node: RangeNode) -> Iterator[RangeGraph]:
  for value in node.attrs.values():
    for graph in value if isinstance(value, tuple) else (value,):
      if isinstance(graph, RangeGraph):
        yield graph


def _gram_hessian() -> sc.Function:
  n, nx, nu = 3, 2, 1
  a, b = np.array([[1.0, 0.1], [0.0, 1.0]]), np.array([[0.01], [0.1]])
  g = np.zeros((n * nx, n * (nx + nu)))
  for k in range(n):
    g[k * nx : (k + 1) * nx, k * (nx + nu) : k * (nx + nu) + nu] = -b
    g[k * nx : (k + 1) * nx, k * (nx + nu) + nu : (k + 1) * (nx + nu)] = np.eye(nx)
    if k:
      g[k * nx : (k + 1) * nx, (k - 1) * (nx + nu) + nu : k * (nx + nu)] = -a
  g = sparse.coo_array(g)
  pg = CanonicalPattern(g.shape, tuple(map(int, g.row)), tuple(map(int, g.col)))
  pc = CanonicalPattern(pg.shape[::-1], pg.cols, pg.rows).matmul(pg)
  order = sc.SparsityPattern(pc.shape, pc.rows[::-1], pc.cols[::-1])

  @sc.function("graph_gram")
  def gram(
    v: Annotated[sc.VectorXd, pg.nnz],
  ) -> Annotated[sc.AnyTensor, sc.TensorType(pc.shape, pattern=pc), "c", sc.Layout(order)]:
    m = sc.pack(v, pg)
    return m.T @ m

  @sc.function("graph_gram_loss")
  def loss(v: Annotated[sc.VectorXd, pg.nnz]):
    return sc.values(gram(v)).sin().sum()

  return sc.hessian(loss)


def test_the_forward_helper_is_rangeified_once(monkeypatch: pytest.MonkeyPatch) -> None:
  builds = _graph_builds(monkeypatch)
  lower_function(_gram_hessian(), vector_width=4)
  assert len([build for build in builds if build[1] == "forward"]) == 1


@dataclass(frozen=True)
class _Lowering:
  builds: list = field(repr=False)
  verified: list = field(repr=False)
  program: ProgramNode = field(repr=False)


@pytest.fixture(scope="module")
def solver_lowering() -> _Lowering:
  """The graphs built and verified while lowering the chain-mass solve of ``piqp_scaly``'s sparse backend, and the program."""
  from tests.integration.test_piqp_multistage import Settings, build_solver, chain_mass
  from tests.integration.test_piqp_sparse import SPARSE

  problem = dict(chain_mass.ChainMassScenarioProblem(M=2, Ns=1, N=15).matrices)
  solve = build_solver(problem, Settings(eps_abs=1e-6, eps_rel=1e-6), SPARSE, "graphs_once").solve
  with pytest.MonkeyPatch.context() as monkeypatch:
    builds, verified = _graph_builds(monkeypatch), _verified(monkeypatch)
    program = lower_function(solve, vector_width=4)
  return _Lowering(builds, verified, program)


def test_lowering_builds_one_graph_per_callee_support_and_varying_inputs(solver_lowering) -> None:
  builds = solver_lowering.builds
  rebuilt = [build[0] for build, count in Counter(builds).items() if count > 1]
  assert builds
  assert not rebuilt


def test_the_kkt_solves_refine_with_one_procedure_per_operand_support(solver_lowering) -> None:
  # Each KKT solve traces the refinement again. Only the first, whose operands have another support, stays apart.
  names = [proc.attrs["name"] for proc in solver_lowering.program.args]
  assert len([name for name in names if name.startswith("solve_refine")]) == 2


_I64 = sc.TensorType((), sc.dtypes.int64)
_KS = sc.TensorType((5,), sc.dtypes.int64)


def _branches(scale: float) -> tuple[sc.Function, sc.Function]:
  @sc.function("reuse_low")
  def low(x: sc.Vector4d):
    return x * scale

  @sc.function("reuse_high")
  def high(x: sc.Vector4d):
    return (x * scale).sin()

  return low, high


def _step() -> sc.Function:
  @sc.function("reuse_step")
  def step(c: Annotated[sc.VectorXd, 8], k: Annotated[sc.DenseTensor, _I64]):
    return sc.index_set(c, sc.stack([k]), sc.take(c, sc.stack([k])).sin())

  return step


def _mixed() -> sc.Function:
  @sc.function("reuse_mixed")
  def mixed(u: sc.Scalar64, v: sc.Scalar64):
    return u.exp() * v.sin()

  return mixed


@sc.function("reuse_loss")
def _loss(x: Annotated[sc.VectorXd, 8], ks: Annotated[sc.DenseTensor, _KS]):
  return sc.scan(_step(), x, (ks,), length=5)[0].sum()


def _separate_call_sites() -> sc.Function:
  """Callees built afresh at each call site: two identical pairs of branches, a pair with other bodies under the same
  names, a pair specialized to a sparse operand, one mapped body over each of its inputs in turn, and one loop body
  whose carry updates in place except where the gradient stores its trajectory."""
  grad = sc.gradient(_loss, wrt="x")

  @sc.function("reuse_sites")
  def sites(
    x: Annotated[sc.VectorXd, 8], p: sc.Scalar64, ks: Annotated[sc.DenseTensor, _KS]
  ) -> sc.Tup[Annotated[sc.VectorXd, 16, "y"], Annotated[sc.VectorXd, 16, "m"], Annotated[sc.VectorXd, 8, "c"], Annotated[sc.VectorXd, 8, "g"]]:
    v, w = x[:4], x[4:]
    sparse_v = v * sc.const(np.array([1.0, 0.0, 1.0, 0.0]))
    y = [
      sc.cond(p > 0, _branches(2.0), v),
      sc.cond(p > 0, _branches(2.0), w),
      sc.cond(p > 0, _branches(3.0), v),
      sc.cond(p > 0, _branches(2.0), sparse_v),
    ]
    m = sc.concat([sc.vmap(_mixed(), 8)(x, sc.broadcast(p)), sc.vmap(_mixed(), 8)(sc.broadcast(p), x)])
    return sc.tup(sc.concat(y), m, sc.scan(_step(), x, (ks,), length=5)[0], grad(x, ks))

  return sites


def test_callees_built_at_separate_call_sites_share_a_graph_only_when_equivalent(monkeypatch: pytest.MonkeyPatch) -> None:
  builds = _graph_builds(monkeypatch)
  lower_function(_separate_call_sites(), vector_width=4)
  assert [build[0] for build, count in Counter(builds).items() if count > 1] == []
  names = Counter(build[0] for build in builds)
  assert (names["reuse_low"], names["reuse_high"], names["reuse_mixed"], names["reuse_step"]) == (3, 3, 2, 2)


def _scanned(update: Callable[[sc.Expr], sc.Expr]) -> tuple[sc.Function, sc.Function]:
  @sc.function("reuse_step")
  def step(c: Annotated[sc.VectorXd, 8], k: Annotated[sc.DenseTensor, _I64]):
    return sc.index_set(c, sc.stack([k]), update(sc.take(c, sc.stack([k]))))

  @sc.function("reuse_scanned")
  def scanned(x: Annotated[sc.VectorXd, 8], ks: Annotated[sc.DenseTensor, _KS]):
    return sc.scan(step, x, (ks,), length=5)[0]

  @sc.function("reuse_kept")
  def kept(x: Annotated[sc.VectorXd, 8], ks: Annotated[sc.DenseTensor, _KS]):
    return x

  return scanned, kept


def test_a_callee_traced_again_shares_a_graph_only_when_its_loop_bodies_are_equal(monkeypatch: pytest.MonkeyPatch) -> None:
  @sc.function("reuse_retraced")
  def thrice(x: Annotated[sc.VectorXd, 8], p: sc.Scalar64, ks: Annotated[sc.DenseTensor, _KS]):
    sites = (_scanned(sc.Expr.sin), _scanned(sc.Expr.sin), _scanned(sc.Expr.cos))
    return sum(sc.cond(p > 0, branches, v, ks) for branches, v in zip(sites, (x, x.sin(), x), strict=True))

  builds = _graph_builds(monkeypatch)
  lower_function(thrice, vector_width=4)
  assert Counter(build[0] for build in builds)["reuse_scanned"] == 2


@needs_cc
def test_branches_that_differ_only_in_which_output_repeats_keep_their_own_graphs() -> None:
  @sc.function("repeat_sin")
  def repeat_sin(x: sc.Scalar64):
    return x.sin(), x.cos(), x.sin()

  @sc.function("repeat_cos")
  def repeat_cos(x: sc.Scalar64):
    return x.sin(), x.cos(), x.cos()

  @sc.function("repeat_select")
  def select(s: Annotated[sc.DenseTensor, _I64], x: sc.Scalar64):
    return sc.cond(s, (repeat_sin, repeat_cos), x)

  x = 0.4
  for s, third in ((0, np.sin(x)), (1, np.cos(x))):
    np.testing.assert_allclose(select(np.array(s), np.array(x)), (np.sin(x), np.cos(x), third), rtol=1e-15)


@needs_cc
def test_callees_sharing_a_graph_compute_their_own_values() -> None:
  x, ks = np.linspace(-1.0, 1.0, 8), np.array([0, 3, 3, 7, 1])
  c, g = x.copy(), np.ones(8)
  for k in ks:
    g[k] *= np.cos(c[k])
    c[k] = np.sin(c[k])
  v, w, mask = x[:4], x[4:], np.array([1.0, 0.0, 1.0, 0.0])
  sites = _separate_call_sites()
  for p, branch in ((-1.0, lambda u, s: u * s), (1.0, lambda u, s: np.sin(u * s))):
    y, m, c_out, g_out = sites(x, np.array(p), ks)
    np.testing.assert_allclose(y, np.concatenate([branch(v, 2.0), branch(w, 2.0), branch(v, 3.0), branch(v * mask, 2.0)]), rtol=1e-15)
    np.testing.assert_allclose(m, np.concatenate([np.exp(x) * np.sin(p), np.exp(p) * np.sin(x)]), rtol=1e-15)
    np.testing.assert_allclose(c_out, c, rtol=1e-15)
    np.testing.assert_allclose(g_out, g, rtol=1e-14)


def test_lowering_verifies_every_graph_and_keeps_hints_off_stores(solver_lowering) -> None:
  verified = solver_lowering.verified
  checked = set(verified)
  for stores in verified:
    for node in toposort(stores):
      assert "scalar_body" not in node.attrs
      assert node.op != RangeOp.STORE or not _HINTS & set(node.attrs)
      for graph in _nested(node):
        assert (*graph.hoisted, *graph.stores) in checked


@needs_cc
@pytest.mark.parametrize("dialect", ["gnu", "c"])
def test_inlined_calls_of_one_graph_hoist_their_own_invariants(tmp_path, dialect: str) -> None:
  @sc.function("hoisting_body")
  def body(x: sc.Scalar64, p: sc.Scalar64):
    return x * (p * p).exp()

  @sc.function("hoisting_twice")
  def twice(x: Annotated[sc.VectorXd, 8], p: sc.Scalar64, q: sc.Scalar64) -> Annotated[sc.VectorXd, 16, "y"]:
    return sc.concat([sc.vmap(body, 8)(x, sc.broadcast(p)), sc.vmap(body, 8)(x, sc.broadcast(q))])

  x, p, q = np.linspace(-1.0, 1.0, 8), np.array(0.3), np.array(-1.2)
  for lanes in (1, 4):
    out = np.full(16, np.nan)
    directory = tmp_path / str(lanes)
    directory.mkdir()
    _run_raw(lower_function(twice, vector_width=lanes), directory, [x, p, q], [out], dialect=dialect)
    np.testing.assert_allclose(out, np.concatenate([x * np.exp(p * p), x * np.exp(q * q)]), rtol=1e-15)
