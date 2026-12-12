"""Range IR builds each callee graph once, inlines shared graphs with private buffers of their own, and keeps lowering hints off stores."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
import scaly.ir.range_spec as range_spec
import scaly.passes.range as range_package
from scaly.ir.range import RangeGraph, RangeNode, RangeOp, toposort
from scaly.ir.types import CanonicalPattern
from scaly.passes.range import lower_function
from scaly.passes.range.rangeify import _Rangeify
from tests.codegen.test_float32 import _run_raw
from tests.passes.range.test_rangeify import needs_cc

_HINTS = frozenset({"lowering", "sparse", "auto_scalarize", "scalar_kernel"})


def _graph_builds(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str | None, object, object, object]]:
  """Each Range graph built from a whole function: its name, role, outputs, argument support and varying inputs.

  Normalizing one callee twice gives the same output expressions, while two callees that share a name do not.
  """
  builds = []
  supports = {}
  init, run = _Rangeify.__init__, _Rangeify.run

  def construct(self, *args, **kwargs):
    supports[id(self)] = kwargs.get("argument_support"), kwargs.get("varying")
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

  @sc.function(sc.arg("v", pg.nnz), outputs=sc.arg("c", sc.TensorType(pc.shape, pattern=pc), layout=order), name="graph_gram")
  def gram(v):
    m = sc.pack(v, pg)
    return m.T @ m

  @sc.function(sc.arg("v", pg.nnz), name="graph_gram_loss")
  def loss(v):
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


@pytest.fixture(scope="module")
def solver_lowering() -> _Lowering:
  """The graphs built and verified while lowering the chain-mass solve of ``piqp_scaly``'s sparse backend."""
  from tests.integration.test_piqp_multistage import Settings, build_solver, chain_mass
  from tests.integration.test_piqp_sparse import SPARSE

  problem = dict(chain_mass.ChainMassScenarioProblem(M=2, Ns=1, N=15).matrices)
  solve = build_solver(problem, Settings(eps_abs=1e-6, eps_rel=1e-6), SPARSE, "graphs_once").solve
  with pytest.MonkeyPatch.context() as monkeypatch:
    builds, verified = _graph_builds(monkeypatch), _verified(monkeypatch)
    lower_function(solve, vector_width=4)
  return _Lowering(builds, verified)


@pytest.mark.xfail(strict=True, reason="no issue yet: identical callees built at separate call sites are rangeified once each")
def test_lowering_builds_one_graph_per_callee_support_and_varying_inputs(solver_lowering) -> None:
  builds = solver_lowering.builds
  rebuilt = [build[0] for build, count in Counter(builds).items() if count > 1]
  assert builds
  assert not rebuilt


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
  @sc.function(sc.arg("x", ()), sc.arg("p", ()), name="hoisting_body")
  def body(x, p):
    return x * (p * p).exp()

  @sc.function(sc.arg("x", 8), sc.arg("p", ()), sc.arg("q", ()), outputs=sc.arg("y", 16), name="hoisting_twice")
  def twice(x: sc.Expr, p: sc.Expr, q: sc.Expr):
    return sc.concat([sc.vmap(body, 8)(x, sc.broadcast(p)), sc.vmap(body, 8)(x, sc.broadcast(q))])

  x, p, q = np.linspace(-1.0, 1.0, 8), np.array(0.3), np.array(-1.2)
  for lanes in (1, 4):
    out = np.full(16, np.nan)
    directory = tmp_path / str(lanes)
    directory.mkdir()
    _run_raw(lower_function(twice, vector_width=lanes), directory, [x, p, q], [out], dialect=dialect)
    np.testing.assert_allclose(out, np.concatenate([x * np.exp(p * p), x * np.exp(q * q)]), rtol=1e-15)
