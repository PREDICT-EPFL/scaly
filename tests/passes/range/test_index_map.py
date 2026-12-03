"""Static index maps through Range IR: periodic and piecewise-affine maps become loops, not tables."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
import scaly.codegen.aot as aot
from scaly.codegen.aot import render_c_source
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.passes.lowering import lower_function
from scaly.passes.range import lower_function_range
from scaly.passes.range.index_map import periodic, runs
from tests.integration.test_sparse_kkt import FAST_PROBLEMS, PROBLEMS, kkt_assembly
from tests.passes.range.counting import executed
from tests.passes.range.test_rangeify import needs_cc


def test_an_affine_map_needs_no_periodic_split() -> None:
  points = np.arange(79)
  assert periodic(np.stack((points, 3 * points + 2))) is None


def test_affine_runs_compare_differences_without_integer_overflow() -> None:
  limits = np.iinfo(np.int64)
  with np.errstate(over="raise"):
    assert runs(np.array([limits.min, limits.max, limits.max - 1])) == [(0, 2), (2, 3)]


def _table_entries(prog: ProgramNode) -> list[int]:
  return [len(n.attrs["values"]) for n in walk_program(prog) if n.op == ProgramOp.BUFFER and n.attrs.get("index_table")]


def _kkt(name: str, upper: bool) -> tuple[sc.Function, np.ndarray, np.ndarray]:
  """The assembly, a packed vector of values, and SciPy's matrix from them."""
  (P, A, G), offsets, _, assemble = kkt_assembly(name)
  n, m = P.shape[0], G.shape[0]
  fn = sc.function(sc.arg("v", int(offsets[-1])), name=f"{'upper' if upper else 'kkt'}_{name}")(lambda v: assemble(v, upper).block())
  v = np.concatenate((sparse.triu(P).tocsc().data, A.data, G.data, np.linspace(0.1, 0.3, n), np.linspace(0.2, 0.4, m), [0.03]))
  reference = sparse.block_array(
    [
      [P + sparse.diags_array(v[offsets[3] : offsets[4]]), A.T, G.T],
      [A, -0.03 * sparse.eye_array(A.shape[0]), None],
      [G, None, -sparse.diags_array(v[offsets[4] : offsets[5]])],
    ]
  ).toarray()
  return fn, v, np.triu(reference) if upper else reference


def test_primalc5_assembly_needs_no_index_table() -> None:
  fn, _, _ = _kkt("PRIMALC5", upper=False)
  prog = lower_function_range(fn)
  assert _table_entries(prog) == []
  counts = executed(prog)
  assert (counts[ProgramOp.ADD], counts[ProgramOp.NEG]) == (286, 8)


@needs_cc
@pytest.mark.parametrize("upper", [False, True], ids=["kkt", "upper"])
@pytest.mark.parametrize("name", [pytest.param(name, marks=() if name in FAST_PROBLEMS else pytest.mark.slow) for name in PROBLEMS])
def test_assemblies_match_scipy_without_growing_the_source(name: str, upper: bool, range_ir, monkeypatch: pytest.MonkeyPatch) -> None:
  fn, v, reference = _kkt(name, upper)
  with monkeypatch.context() as default:
    default.setattr(aot, "lower_function", lower_function)
    before = len(render_c_source(fn, lanes=1))
  assert len(render_c_source(fn, lanes=1)) <= before
  np.testing.assert_allclose(sparse.coo_array(fn(v)).toarray(), reference, atol=1e-11)


def _periodic(stages: int) -> tuple[np.ndarray, int]:
  """A multistage map: an irregular first stage, ``stages`` copies of one irregular stage shifted by
  nine entries each, and an irregular last stage, read from a source of ``size`` entries."""
  inner = np.array([3, 0, 7, 2, 5, 8, 1])
  body = (np.arange(stages)[:, None] * 9 + 4 + inner).reshape(-1)
  last = 4 + 9 * stages
  return np.concatenate(([2, 0, 3, 1], body, [last + 2, last, last + 1])), last + 3


def _gather(stages: int) -> sc.Function:
  table, size = _periodic(stages)
  return sc.function(sc.arg("x", size), name=f"periodic_{stages}")(lambda x: (sc.gather(x, table) * 2.0).block())


@pytest.mark.parametrize("stages", [12, 48])
def test_a_periodic_multistage_map_loops_over_stages(stages: int) -> None:
  tables = _table_entries(lower_function_range(_gather(stages)))
  assert max(tables, default=0) <= 7
  assert tables == _table_entries(lower_function_range(_gather(5)))


@needs_cc
def test_a_periodic_multistage_map_reads_the_right_entries(range_ir) -> None:
  table, size = _periodic(12)
  x = np.random.default_rng(446).normal(size=size)
  np.testing.assert_array_equal(_gather(12)(x), x[table] * 2.0)
