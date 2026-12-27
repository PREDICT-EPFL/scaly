"""Static index maps through Range IR: periodic and piecewise-affine maps become loops, not tables."""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Sequence
from typing import Annotated

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
import scaly.codegen.aot as aot
from scaly.codegen.aot import render_c_source
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.ir.range import (
  AxisType,
  Compressed,
  Dense,
  RangeGraph,
  RangeNode,
  RangeOp,
  alu,
  const,
  domain_of,
  index,
  length,
  param,
  range_,
  reduce,
  store,
  table,
  toposort,
)
from scaly.ir.types import dtypes
from scaly.passes.range import lower_function
from scaly.passes.range.index_map import periodic, runs
from scaly.passes.range.inline_stores import inline_stores
from scaly.passes.range.split_stores import split_stores
from scaly.passes.range.scalarize import _Budget, _Evaluator
from scaly.passes.range.symbolic import _EVAL, evaluate, from_box, is_table, scalar_args, simplify, values
from tests.integration.test_sparse_kkt import FAST_PROBLEMS, PROBLEMS, kkt_assembly
from tests.passes.range.counting import executed
from tests.passes.range.test_rangeify import needs_cc


def _split(root: RangeNode) -> RangeNode:
  return split_stores(RangeGraph((), (), (root,))).roots[0]


def test_affine_runs_compare_differences_without_integer_overflow() -> None:
  limits = np.iinfo(np.int64)
  with np.errstate(over="raise"):
    assert runs(np.array([limits.min, limits.max, limits.max - 1])) == [(0, 2), (2, 3)]


def _periodic_reference(data: np.ndarray, minimum: int) -> tuple[int, int, int] | None:
  size = data.shape[1]
  window = min(64, size // 16)
  if window < 2 or not (np.diff(data, n=2, axis=1) != 0).any():
    return None
  best, covered = None, minimum - 1
  for at in dict.fromkeys((size // 3, size // 2, size // 4, size // 6, size // 8)):
    for w in range(1, (size - at - window) // 2 + 1):
      if not np.array_equal(
        data[:, at + 2 * w : at + 2 * w + window] - data[:, at + w : at + w + window], data[:, at + w : at + w + window] - data[:, at : at + window]
      ):
        continue
      matches = ((data[:, 2 * w :] - data[:, w:-w]) == (data[:, w:-w] - data[:, : -2 * w])).all(axis=0)
      breaks = np.flatnonzero(~matches)
      start = int(breaks[breaks < at].max(initial=-1)) + 1
      end = int(breaks[breaks >= at].min(initial=len(matches))) + 2 * w
      length = (end - start) // w * w
      if length >= 3 * w and length > covered:
        best, covered = (start, start + length, w), length
        if covered >= size * 0.9:
          return best
  return best


def test_periodic_search_matches_full_verification() -> None:
  for size in range(8):
    for entries in itertools.product((0, 1), repeat=size):
      row = np.array([entries], dtype=np.int64)
      for data in (row, np.tile(row, (1, 41 // max(1, size) + 1))):
        minimum = (3 * data.shape[1] + 3) // 4
        assert periodic(data, minimum) == _periodic_reference(data, minimum)

  rng = np.random.default_rng(763)
  for _ in range(64):
    width = int(rng.integers(1, 38))
    tile = rng.integers(-16, 17, (2, width))
    repeats = int(rng.integers(3, 18))
    body = (tile[:, None, :] + np.array([-3, 4])[:, None, None] * np.arange(repeats)[None, :, None]).reshape(2, -1)
    prefix, tail = (rng.integers(-16, 17, (2, int(rng.integers(0, body.shape[1] // 4 + 1)))) for _ in range(2))
    data = np.concatenate((prefix, body, tail), axis=1)
    minimum = int(rng.integers(data.shape[1] // 2, data.shape[1] + 1))
    assert periodic(data, minimum) == _periodic_reference(data, minimum)
    data[1, prefix.shape[1] + body.shape[1] // 2] += 1
    assert periodic(data[:, ::-1], minimum) == _periodic_reference(data[:, ::-1], minimum)

  body = np.tile(rng.integers(-16, 17, (2, 64)), (1, 3))
  prefix, tail = (rng.integers(-16, 17, (2, 32)) for _ in range(2))
  data = np.concatenate((prefix, body, tail), axis=1)
  assert periodic(data, 192) == (32, 224, 64)
  assert periodic(data, 193) is None

  late_tile = np.zeros(257, dtype=np.int64)
  late_tile[-1] = 1
  data = np.tile(late_tile, (1, 12))
  assert periodic(data, data.shape[1]) == (0, data.shape[1], 257)


def test_short_periodic_region_does_not_trigger_a_scan_per_width(monkeypatch: pytest.MonkeyPatch) -> None:
  n = 2048
  ramp = np.arange(n)
  pairs = np.repeat(ramp, 2)
  data = np.stack((np.concatenate((ramp, pairs)), np.concatenate((ramp, pairs + np.tile([0, n], n)))))
  inspected = 0
  flatnonzero = np.flatnonzero

  def count_entries(mask: np.ndarray) -> np.ndarray:
    nonlocal inspected
    inspected += mask.size
    return flatnonzero(mask)

  monkeypatch.setattr(np, "flatnonzero", count_entries)
  tile = periodic(data, 3 * data.shape[1] // 4)
  assert inspected <= 4 * data.shape[1]
  assert tile is None


def test_a_static_predicate_can_be_constant_without_pinned_bounds() -> None:
  r = range_(0, Dense(12))
  mask = alu(ProgramOp.OR, r % 2 < 1, r % 2 >= 1)
  source = param("x", 12, dtypes.float64, "input")
  body = alu(ProgramOp.SELECT, mask, index(source, r), const(0.0, dtypes.float64))
  result = _split(store(param("y", 12, dtypes.float64, "output"), r, body, (r,)))
  assert result.args[2] is index(source, r)
  assert result.args[3:] == (r,)


def test_splitting_a_consumer_leaves_its_producers_ranges_bound() -> None:
  r = range_(0, Dense(40))
  source = param("x", 40, dtypes.float64, "input")
  producer = store(param("t", 40, dtypes.float64, "private"), r, index(source, r % 7), (r,))
  consumer = store(param("y", 40, dtypes.float64, "output"), r, index(producer, r), (r,))
  assert _split(consumer) is simplify(consumer)


@pytest.mark.parametrize("empty_axis", [0, 1])
def test_an_empty_loop_keeps_its_store_binding(empty_axis: int) -> None:
  loops = [range_(0, Dense(0 if axis == empty_axis else 12)) for axis in range(2)]
  r = loops[1 - empty_axis]
  source = param("x", 12, dtypes.float64, "input")
  body = alu(ProgramOp.SELECT, r % 2 < 1, index(source, r), const(0.0, dtypes.float64))
  producer = store(param("t", 1, dtypes.float64, "private"), r, body, loops)
  assert _split(producer) is producer
  np.testing.assert_array_equal(_run_stores(_split(producer), {"x": np.arange(12.0)}), np.full(1, np.nan))


def test_a_boolean_store_keeps_an_invertible_write_domain() -> None:
  r = range_(0, Dense(40))
  mask = index(table(np.random.default_rng(559).integers(0, 2, 40).astype(bool)), r)
  source = param("x", 40, dtypes.bool_, "input")
  body = alu(ProgramOp.SELECT, mask, index(source, r), const(False, dtypes.bool_))
  producer = _split(store(param("t", 40, dtypes.bool_, "private"), r, body, (r,)))
  root = store(param("y", 40, dtypes.bool_, "output"), r, index(producer, r), (r,))
  (result,) = inline_stores(RangeGraph((), (), (root,))).stores
  assert [n for n in toposort((result,)) if n.op == RangeOp.STORE] == [result]


def test_a_private_copy_drops_its_unit_loop_before_store_inlining() -> None:
  r = range_(0, Dense(1))
  source = param("x", 1, dtypes.float64, "input")
  producer = _split(store(param("t", 1, dtypes.float64, "private"), r, index(source, r), (r,)))
  root = store(param("y", 1, dtypes.float64, "output"), const(0), index(producer, 0), ())
  (result,) = inline_stores(RangeGraph((), (), (root,))).stores
  assert [n for n in toposort((result,)) if n.op == RangeOp.STORE] == [result]


def test_a_tiled_table_composes_over_a_larger_coordinate_box() -> None:
  row, col = range_(0, Dense(16)), range_(1, Dense(16))
  entries = (8 * np.arange(16)[:, None] + np.arange(4)).reshape(-1)
  at = (row * 16 + col) % len(entries)
  result = simplify(index(table(entries), at))
  assert not any(is_table(n) for n in toposort((result,)))
  grid = np.indices((16, 16))
  np.testing.assert_array_equal(evaluate(result, {row: grid[0], col: grid[1]}), entries[(grid[0] * 16 + grid[1]) % len(entries)])


@pytest.mark.parametrize("boolean", [False, True])
def test_diagonal_blocks_compress_without_a_table_over_both_axes(boolean: bool) -> None:
  row, col = range_(0, Dense(16)), range_(1, Dense(16))
  grid = np.indices((16, 16))
  hit = grid[0] // 2 == grid[1] // 2
  data = hit if boolean else np.where(hit, 8 * (grid[0] // 2) + grid[0] % 2 + 2 * (grid[1] % 2), 0)
  result = simplify(from_box(data, (row, col)))
  assert not any(is_table(n) for n in toposort((result,)))
  np.testing.assert_array_equal(evaluate(result, {row: grid[0], col: grid[1]}), data)


def test_composing_seed_tables_preserves_float_bits() -> None:
  r = range_(0, Dense(32))
  bits = np.tile(np.array([0, 1 << 63, 0x7FF8000000000001, 0x7FF8000000000002], dtype=np.uint64), 8)
  original = index(table(bits.view(np.float64)), (r * 3) % 32)
  result = simplify(original)
  assert max((len(values(n)) for n in toposort((result,)) if is_table(n)), default=0) <= 4
  actual = evaluate(result, {r: np.arange(32)})
  np.testing.assert_array_equal(actual.view(np.uint64), bits[np.arange(32) * 3 % 32])


def _table_entries(prog: ProgramNode) -> list[int]:
  return [len(n.attrs["values"]) for n in walk_program(prog) if n.op == ProgramOp.BUFFER and n.attrs.get("index_table")]


def _kkt(name: str, upper: bool) -> tuple[sc.Function, np.ndarray, np.ndarray]:
  """The assembly, a packed vector of values, and SciPy's matrix from them."""
  (P, A, G), offsets, _, assemble = kkt_assembly(name)
  n, m = P.shape[0], G.shape[0]
  fn = sc.Function.build(
    lambda v: assemble(v, upper).block(), (Annotated[sc.Expr[np.ndarray], int(offsets[-1]), "v"],), name=f"{'upper' if upper else 'kkt'}_{name}"
  )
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
  prog = lower_function(fn)
  assert _table_entries(prog) == []
  counts = executed(prog)
  assert (counts[ProgramOp.ADD], counts[ProgramOp.NEG]) == (286, 8)


@needs_cc
@pytest.mark.parametrize("upper", [False, True], ids=["kkt", "upper"])
@pytest.mark.parametrize("name", [pytest.param(name, marks=() if name in FAST_PROBLEMS else pytest.mark.nightly) for name in PROBLEMS])
def test_assemblies_match_scipy_without_growing_the_source(name: str, upper: bool, monkeypatch: pytest.MonkeyPatch) -> None:
  fn, v, reference = _kkt(name, upper)
  with monkeypatch.context() as default:
    default.setattr(aot, "lower_function", lower_function)
    before = len(render_c_source(fn, vector_width=1))
  assert len(render_c_source(fn, vector_width=1)) <= before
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
  return sc.Function.build(lambda x: (sc.gather(x, table) * 2.0).block(), (Annotated[sc.Expr[np.ndarray], size, "x"],), name=f"periodic_{stages}")


@pytest.mark.parametrize("stages", [48])
def test_a_periodic_multistage_map_loops_over_stages(stages: int) -> None:
  tables = _table_entries(lower_function(_gather(stages)))
  assert max(tables, default=0) <= 7
  assert tables == _table_entries(lower_function(_gather(5)))


@needs_cc
def test_a_periodic_multistage_map_reads_the_right_entries() -> None:
  table, size = _periodic(12)
  x = np.random.default_rng(446).normal(size=size)
  np.testing.assert_array_equal(_gather(12)(x), x[table] * 2.0)


@needs_cc
def test_a_long_affine_gather_tables_only_its_short_tail() -> None:
  sizes = []
  for stages in (15, 40, 80):
    interior = np.arange(75 * stages)
    tail = (75 * stages + np.arange(14)[:, None] * 10 + np.arange(9)).reshape(-1)
    entries = np.concatenate((interior, tail))
    size = int(entries.max()) + 2
    fn = sc.Function.build(lambda x: (sc.gather(x, entries) * 2.0).block(), (Annotated[sc.Expr[np.ndarray], size, "x"],))
    sizes.append(max(_table_entries(lower_function(fn)), default=0))
    x = np.random.default_rng(559).normal(size=size)
    np.testing.assert_array_equal(fn(x), x[entries] * 2.0)
  assert sizes[0] == sizes[1] == sizes[2] <= len(tail)


def _between_scans(size: int, places: np.ndarray, combine: str) -> tuple[sc.Function, np.ndarray, np.ndarray, np.ndarray]:
  """A static scatter at ``places`` between two scans that carry its target, its inputs, and NumPy's result."""
  index = lambda values: sc.const(np.asarray(values, dtype=np.int64), dtype=dtypes.int64)  # noqa: E731

  @sc.function
  def step(t: sc.DenseTensor, i: Annotated[sc.DenseTensor, sc.TensorType((), dtypes.int64)]):
    return (sc.scatter(t, i * 2 + index([0, 1]), sc.const(np.ones(2)), combine="max"),)

  @sc.function
  def between(b: Annotated[sc.Expr[np.ndarray], size], v: Annotated[sc.VectorXd, len(places)]):
    (out,), _ = sc.scan(step, (b,), (), length=5, index=True)
    out = sc.scatter(out, index(places), v, combine=combine)
    (out,), _ = sc.scan(step, (out,), (), length=6, index=True)
    return out

  rng = np.random.default_rng(0)
  b, v = rng.standard_normal(size), 4.0 * rng.standard_normal(len(places))
  expected = b.copy()
  for k in range(5):
    np.maximum.at(expected, k * 2 + np.arange(2), 1.0)
  {"max": np.maximum, "add": np.add}[combine].at(expected, places, v)
  for k in range(6):
    np.maximum.at(expected, k * 2 + np.arange(2), 1.0)
  return between, b, v, expected


@needs_cc
@pytest.mark.parametrize("size", [139, 364, 724])
def test_short_scatter_between_two_scans_keeps_its_tables_short(size: int) -> None:
  """A four-entry max scatter with a repeated destination, between two scans carrying its target: the multistage Ruiz column maxima's head and tail scatters on the chain mass."""
  between, b, v, expected = _between_scans(size, np.array([0, 0, 2, 3]), "max")
  np.testing.assert_array_equal(np.asarray(between(b, v)), expected)
  assert max(_table_entries(lower_function(between)), default=0) <= 4


@needs_cc
@pytest.mark.parametrize("combine", ["max", "add"])
def test_scatter_repeating_only_after_its_stages_tables_one_stage(combine: str) -> None:
  """One source per stage, then a tail with a repeated destination: the mirrored off-diagonal of ``P`` in the same column maxima at short horizons."""
  sizes = []
  for stages in (38, 78):
    places = np.concatenate((5 * np.arange(stages) + 4, 5 * stages + np.array([0, 0, 1, 3])))
    between, b, v, expected = _between_scans(9 * stages + 20, places, combine)
    np.testing.assert_array_equal(np.asarray(between(b, v)), expected)
    sizes.append(max(_table_entries(lower_function(between)), default=0))
  assert sizes[0] == sizes[1] <= 5


@pytest.mark.parametrize("kind", ["sub", "max"])
def test_splitting_a_row_pointer_reduction_keeps_its_kind_and_its_valid_reads(kind: str) -> None:
  """Rows with at most one source: a subtraction stays one, and a body that also reads its row is not evaluated at a row without a source."""
  r = range_(0, Dense(6))
  q = range_(1, Compressed((0, 1, 1, 1, 1, 1, 2)), r, axis_type=AxisType.REDUCE)
  entries = np.array([3.0, 0.25, 7.0, 2.0, 1.5, 4.0])
  # 10 q - 2 r is in the table only at the two rows with a source, 0 and 5.
  body = index(table(entries), q * 5 if kind == "sub" else q * 10 - r * 2)
  root = store(param("y", 6, dtypes.float64, "output"), r, reduce(kind, body, (q,), const(1.0, dtypes.float64)), (r,))
  array = _Evaluator(_Budget(None)).array(_split(root))
  expected = [1.0 - 3.0, 1.0, 1.0, 1.0, 1.0, 1.0 - 4.0] if kind == "sub" else [3.0, 1.0, 1.0, 1.0, 1.0, 3.0]
  assert [array[i].attrs["value"] for i in range(6)] == expected


@pytest.mark.slow
def test_multistage_solver_keeps_index_tables_independent_of_the_horizon() -> None:
  from tests.integration.test_piqp_multistage import SPARSE_MULTISTAGE, Settings, chain_mass, piqp_scaly

  sizes = []
  for horizon in (15, 40, 80):
    m = chain_mass.ChainMassScenarioProblem(M=2, Ns=1, N=horizon).matrices
    solver = piqp_scaly.build_solver(
      m["P"], m["A"], m["G"], settings=Settings(eps_abs=1e-6, eps_rel=1e-6), backend=SPARSE_MULTISTAGE, name=f"tables_{horizon}"
    )
    sizes.append([max(_table_entries(lower_function(fn)), default=0) for fn in (solver.setup, solver.solve, solver.update)])
  assert sizes[0] == sizes[1] == sizes[2]


def _run_stores(root: RangeNode, buffers: dict[str, np.ndarray]) -> np.ndarray:
  """A store chain's output, evaluated point by point over NumPy ``buffers``."""

  def points(loops: Sequence[RangeNode]) -> Iterator[dict[RangeNode, int]]:
    for point in itertools.product(*(range(length(domain_of(q)) or 0) for q in loops)):
      yield dict(zip(loops, point, strict=True))

  def value(n: RangeNode, at: dict[RangeNode, int]) -> float:
    if n.op == RangeOp.RANGE:
      return at[n]
    if n.op == RangeOp.CONST:
      return n.attrs["value"]
    if n.op == RangeOp.INDEX:
      source, position = n.args
      data = _run_stores(source, buffers) if source.op == RangeOp.STORE else values(source) if is_table(source) else buffers[source.attrs["name"]]
      return float(data[int(value(position, at))])
    if n.op == RangeOp.REDUCE:
      start, body, k = n.args
      return value(start, at) + sum(value(body, {**at, **inner}) for inner in points((k,)))
    return float(_EVAL[ProgramOp(n.op)](*(value(a, at) for a in n.args)))

  pieces = []
  while root.op == RangeOp.STORE:
    pieces.append(root)
    root = root.args[0]
  out = np.full(root.attrs["size"], np.nan)
  for piece in reversed(pieces):
    _, position, body, *loops = piece.args
    for at in points(loops):
      out[int(value(position, at))] = value(body, at)
  return out


def test_splitting_fixes_a_condition_only_where_a_reduction_body_agrees() -> None:
  r, k = range_(0, Dense(8)), range_(1, Dense(3), axis_type=AxisType.REDUCE)
  f64 = dtypes.float64
  x, w = index(param("x", 8, f64, "input"), r), index(param("w", 3, f64, "input"), k)
  high, low, below = alu(ProgramOp.LT, const(3), r), alu(ProgramOp.LT, r, const(2)), alu(ProgramOp.LT, r, const(3))
  value = (
    alu(ProgramOp.SELECT, high, alu(ProgramOp.SELECT, below, x * const(2.0, f64), x * const(3.0, f64)), const(5.0, f64))
    + alu(ProgramOp.SELECT, low, alu(ProgramOp.SELECT, below, x + const(1.0, f64), x + const(2.0, f64)), const(7.0, f64))
    + reduce("add", alu(ProgramOp.SELECT, below, w, w * const(10.0, f64)), (k,))
  )
  root = store(param("y", 8, f64, "output"), r, value, (r,))
  buffers = {"x": np.arange(8.0), "w": np.array([1.0, 2.0, 3.0])}
  np.testing.assert_array_equal(_run_stores(_split(root), buffers), _run_stores(root, buffers))


@pytest.mark.parametrize("cut", [0, 7, 8])
def test_nested_cuts_keep_one_producer(cut: int) -> None:
  r = range_(0, Dense(8))
  dtype = dtypes.float64
  source = param("x", 8, dtype, "input")
  producer = store(param("t", 8, dtype, "private"), r, index(source, r) * const(2.0, dtype), (r,))
  read = index(producer, r)
  nested = alu(ProgramOp.SELECT, r < 3, read, alu(ProgramOp.NEG, read))
  body = alu(ProgramOp.SELECT, r < cut, nested, read + const(1.0, dtype))
  root = store(param("y", 8, dtype, "output"), r, body, (r,))
  split = _split(root)
  points = np.arange(8)
  x = np.arange(8.0) + 2.0
  scaled = 2.0 * x
  np.testing.assert_array_equal(_run_stores(split, {"x": x}), np.where(points < cut, np.where(points < 3, scaled, -scaled), scaled + 1.0))
  while split.op == RangeOp.STORE:
    nodes = toposort(split.args[1:3], scalar_args)
    assert not any(n.op == ProgramOp.SELECT for n in nodes)
    assert {n.args[0] for n in nodes if n.op == RangeOp.INDEX} == {producer}
    split = split.args[0]


def test_an_all_zero_mask_drops_its_named_read() -> None:
  r = range_(0, Dense(8))
  dtype = dtypes.float64
  source = param("x", 8, dtype, "input")
  mask = index(table(np.zeros(8, dtype=bool)), r)
  body = alu(ProgramOp.SELECT, mask, index(source, r), const(-0.0, dtype))
  root = _split(store(param("y", 8, dtype, "output"), r, body, (r,)))
  assert source not in toposort((root,))
  np.testing.assert_array_equal(_run_stores(root, {}).view(np.uint64), np.full(8, -0.0).view(np.uint64))


def test_a_mask_around_a_reduction_splits_its_loop() -> None:
  r, k = range_(0, Dense(8)), range_(1, Dense(3), axis_type=AxisType.REDUCE)
  dtype = dtypes.float64
  x, out = param("x", 24, dtype, "input"), param("y", 8, dtype, "output")
  mask = np.array([False, False, True, True, True, True, True, False])
  value = reduce("add", index(x, r * 3 + k), (k,))
  root = store(out, r, alu(ProgramOp.SELECT, index(table(mask), r), value, const(0.0, dtype)), (r,))
  split = _split(root)
  assert not any(n.op == ProgramOp.SELECT for n in toposort((split,)))
  data = np.arange(24.0).reshape(8, 3)
  np.testing.assert_array_equal(_run_stores(split, {"x": data.ravel()}), np.where(mask, data.sum(axis=1), 0.0))
