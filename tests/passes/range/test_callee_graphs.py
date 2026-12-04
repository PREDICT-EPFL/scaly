"""Range IR builds each callee graph once, inlines shared graphs with private buffers of their own, and keeps lowering hints off stores."""

from __future__ import annotations

import importlib
from collections.abc import Iterator

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
import scaly.ir.range_spec as range_spec
import scaly.passes.range as range_package
from scaly.ir.range import RangeGraph, RangeNode, RangeOp, toposort
from scaly.ir.types import CanonicalPattern
from scaly.passes.range import lower_function_range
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

  def construct(self, *args, argument_support=None, varying=None, **kwargs):
    supports[id(self)] = argument_support, varying
    init(self, *args, argument_support=argument_support, varying=varying, **kwargs)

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
  lower_function_range(_gram_hessian(), vector_width=4)
  assert len([build for build in builds if build[1] == "forward"]) == 1


def test_lowering_builds_one_graph_per_callee_support_and_varying_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
  from tests.integration.test_piqp_multistage import chain_mass

  backends = importlib.import_module("piqp_multistage.backends")
  settings = importlib.import_module("piqp_sparse").Settings(eps_abs=1e-6, eps_rel=1e-6)
  matrices = chain_mass.ChainMassScenarioProblem(M=2, Ns=1, N=15).matrices
  _, solve, _ = backends.build_solver(matrices["P"], matrices["A"], matrices["G"], settings, backend="sparse", name="graphs_once")
  builds = _graph_builds(monkeypatch)
  verified = _verified(monkeypatch)
  lower_function_range(solve, vector_width=4)
  assert builds and len(builds) == len(set(builds))
  checked = set(verified)
  for stores in verified:
    for node in toposort(stores):
      assert "scalar_body" not in node.attrs
      for graph in _nested(node):
        assert (*graph.hoisted, *graph.stores) in checked


def test_hints_travel_on_graphs_not_stores(monkeypatch: pytest.MonkeyPatch) -> None:
  verified = _verified(monkeypatch)
  lower_function_range(_gram_hessian(), vector_width=4)
  stores = [node for graph in verified for node in toposort(graph) if node.op == RangeOp.STORE]
  assert stores and not any(_HINTS & set(node.attrs) for node in stores)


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
    _run_raw(lower_function_range(twice, vector_width=lanes), tmp_path, [x, p, q], [out], dialect=dialect)
    np.testing.assert_allclose(out, np.concatenate([x * np.exp(p * p), x * np.exp(q * q)]), rtol=1e-15)
