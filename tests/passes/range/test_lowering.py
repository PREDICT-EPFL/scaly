"""Lowering to Program IR: exact matrix products and reductions, and normalization of hinted functions."""

from __future__ import annotations

from typing import Annotated
import numpy as np
import pytest

from scaly.function.model import as_concrete
from scaly.function.concrete import ConcreteFunction
import scaly as sc
from scaly.codegen.aot import render_c_source
from scaly.codegen.toolchain import find_c_compiler
from scaly.passes.range import lower_function, main_proc
from scaly.ir.expr import topo
from scaly.ir.program import ProgramOp

_HAVE_CC = find_c_compiler() is not None


def test_a_runtime_scatter_into_zeros_drops_a_negative_index() -> None:
  @sc.function
  def indexed(indices: sc.Vector3d, updates: sc.Vector3d) -> Annotated[sc.AnyTensor, "out"]:
    return sc.scatter(sc.const(np.zeros(8)), indices.cast(sc.dtypes.int64), updates, mode="fill")

  np.testing.assert_array_equal(indexed(np.array([1.0, 1.0, -1.0]), np.array([2.0, 3.0, 99.0])), [0, 5, 0, 0, 0, 0, 0, 0])


def test_large_uniform_constants_lower_without_expanding_initializers() -> None:
  from scaly.ir.expr import _uniform
  from scaly.ir.program import walk_program

  value = _uniform(2.5, (2048,))
  fn = ConcreteFunction._from_exprs("uniform_lowering", [], [value], [], ["out"])
  program = lower_function(fn)
  tables = [node.attrs["values"] for node in walk_program(program) if node.op == ProgramOp.BUFFER and "values" in node.attrs]
  assert sum(map(len, tables)) <= 1
  np.testing.assert_array_equal(fn(), np.full(2048, 2.5))


def test_static_scatters_too_large_to_tabulate_push_their_sources(monkeypatch, isolated_cache) -> None:
  """Targets too many to tabulate take each source to its place in order, as NumPy does."""
  import sys

  from scipy import sparse

  from scaly.ir.expr import _scatter_zero
  from scaly.ir.types import CanonicalPattern

  monkeypatch.setattr(sys.modules["scaly.passes.range.rangeify"], "TABULATE_LIMIT", 4)
  x, base = sc.sym("push_x", 4), sc.sym("push_base", (3, 4))
  first, second = [0, 5, 5, 11], [5, 1, 11, 2]
  summed = _scatter_zero(x * x, first, (3, 4)) + _scatter_zero(x, second, (3, 4))
  placed = sc.scatter(base, sc.const(np.array(second)), x, combine="set")
  fn = ConcreteFunction._from_exprs("push_scatter", [x, base], [summed, placed], ["x", "base"], ["summed", "placed"])
  values, initial = np.array([0.5, -1.25, 2.0, 3.5]), np.arange(12.0).reshape(3, 4)
  expected = np.zeros(12)
  np.add.at(expected, first, values * values)
  other = np.zeros(12)
  np.add.at(other, second, values)
  replaced = initial.reshape(-1).copy()
  replaced[second] = values
  got = fn(values, initial)
  np.testing.assert_array_equal(got[0], (expected + other).reshape(3, 4))
  np.testing.assert_array_equal(got[1], replaced.reshape(3, 4))

  pattern = CanonicalPattern((1, 3), (0, 0, 0), (0, 1, 2))
  spread = sc.Function.build(
    lambda x: _scatter_zero(x, [0, 4, 8], (3, 1, 3)), (Annotated[sc.AnyTensor, sc.TensorType((1, 3), pattern=pattern), "x"],), name="push_sparse"
  )
  np.testing.assert_array_equal(sparse.coo_array(spread(sparse.csc_array([[1.5, -2.0, 3.0]]))).toarray(), np.diag([1.5, -2.0, 3.0]).reshape(3, 1, 3))


# One entry per matmul loop shape: the serial dot, a blocked mat@vec (two four-row blocks, a block plus
# a tail of rows, a tail only), the reduction-outermost vec@mat and mat@mat, and the two transpose folds.
_MATMUL_CASES = {
  "dot": ((5,), (5,), lambda a, b: a @ b),
  "matvec_two_blocks": ((8, 5), (5,), lambda a, b: a @ b),
  "matvec_block_and_tail": ((6, 5), (5,), lambda a, b: a @ b),
  "matvec_tail_only": ((3, 5), (5,), lambda a, b: a @ b),
  "vecmat": ((6,), (6, 5), lambda a, b: a @ b),
  "matmat": ((6, 5), (5, 7), lambda a, b: a @ b),
  "transposed_mat_vec": ((5, 6), (5,), lambda a, b: a.T @ b),
  "vec_transposed_mat": ((6,), (5, 6), lambda a, b: a @ b.T),
}


@pytest.mark.skipif(not _HAVE_CC, reason="no C compiler available for JIT numeric check")
@pytest.mark.parametrize("name", _MATMUL_CASES)
def test_matmul_lowering_matches_numpy_exactly(name, isolated_cache) -> None:
  """Integer-valued inputs keep every product and partial sum exact, so the check is exact in any summation order."""
  sa, sb, product = _MATMUL_CASES[name]

  @sc.function(f"mm_{name}")
  def fn(inputs: sc.Tup[Annotated[sc.Expr[np.ndarray], sa, "a"], Annotated[sc.Expr[np.ndarray], sb, "b"]]) -> Annotated[sc.AnyTensor, "y"]:
    a, b = inputs
    return sc.simplify(product(a, b))

  assert all(e.op != sc.ExprOp.TRANSPOSE for e in topo(as_concrete(fn).outputs)), "the transpose was not folded into the product"
  rng = np.random.default_rng(0)
  av, bv = (rng.integers(-8, 9, shape).astype(np.float64) for shape in (sa, sb))
  fn.recompile()
  np.testing.assert_array_equal(fn((av, bv)), product(av, bv))


@pytest.mark.skipif(not _HAVE_CC, reason="no C compiler available for JIT numeric check")
def test_transpose_fold_is_bit_identical_to_the_transposed_product(isolated_cache) -> None:
  """Both forms sum each output's terms in the same k order, so folding the transpose changes no bit."""
  rng = np.random.default_rng(1)
  av, vv, wv = rng.standard_normal((32, 12)), rng.standard_normal(32), rng.standard_normal(12)
  for tag, shape, xv, product in (("v", 32, vv, lambda m, x: m.T @ x), ("w", 12, wv, lambda m, x: x @ m.T)):

    @sc.function(f"mm_transposed_{tag}")
    def transposed(
      inputs: sc.Tup[Annotated[sc.MatrixXd, (32, 12), "a"], Annotated[sc.Expr[np.ndarray], shape, tag]],
    ) -> Annotated[sc.AnyTensor, "y"]:
      a, x = inputs
      return product(a, x)

    @sc.function(f"mm_folded_{tag}")
    def folded(inputs: sc.Tup[Annotated[sc.MatrixXd, (32, 12), "a"], Annotated[sc.Expr[np.ndarray], shape, tag]]) -> Annotated[sc.AnyTensor, "y"]:
      a, x = inputs
      return sc.simplify(product(a, x))

    for fn in (transposed, folded):
      fn.recompile()
    np.testing.assert_array_equal(folded((av, xv)), transposed((av, xv)))


@pytest.mark.skipif(not _HAVE_CC, reason="no C compiler available for JIT numeric check")
def test_empty_reduction_and_output_leave_adjacent_memory_untouched() -> None:
  import ctypes

  from scaly.codegen.jit import get_compiled

  @sc.function
  def fn(x: sc.Vector3d) -> sc.Tup[Annotated[sc.AnyTensor, "cost"], Annotated[sc.AnyTensor, "empty"]]:
    return sc.tup(x[:2].sum() + 1000.0 * x[2:2].sum(), sc.const(np.zeros(0)))

  compiled = get_compiled(fn)
  values = np.array([2.0, 3.0, 17.0])
  cost = np.array([-1.0])
  untouched = np.array([23.0])
  args = (ctypes.c_void_p * 1)(values.ctypes.data)
  outputs = (ctypes.c_void_p * 2)(cost.ctypes.data, untouched.ctypes.data)
  work = (ctypes.c_char * compiled._w_bytes)()
  assert compiled._entry(args, outputs, None, work, 0) == 0
  np.testing.assert_array_equal(cost, [values[:2].sum() + 1000.0 * values[2:2].sum()])
  np.testing.assert_array_equal(untouched, [23.0])


def test_lowering_normalizes_a_private_function_and_preserves_metadata() -> None:
  matrix = sc.sym("matrix", (3, 2))
  vector = sc.sym("vector", 3)
  output = (matrix.T @ vector).block()
  fn = ConcreteFunction._from_exprs("normalized_metadata", [matrix, vector], [output], ["matrix", "vector"], ["product"], output_coloring_widths=[2])
  observed: list[tuple[str, ConcreteFunction]] = []

  lower_function(fn, observe_expr=lambda name, normalized: observed.append((name, normalized)))

  assert fn.outputs == (output,)
  assert fn.outputs[0].args[0].op == sc.ExprOp.TRANSPOSE
  assert len(observed) == 1
  name, normalized = observed[0]
  assert name == "normalized"
  assert normalized is not fn
  assert normalized.inputs == fn.inputs
  assert normalized.input_spec is fn.input_spec
  assert normalized.output_spec is fn.output_spec
  assert normalized.output_coloring_widths == (2,)
  assert normalized.outputs[0].op == sc.ExprOp.MATMUL
  assert normalized._effective_lowering == "block"


@pytest.mark.parametrize("identity", ["none", "compile", "simplify"])
def test_normalization_preserves_shared_work_across_hinted_outputs(identity: str) -> None:
  @sc.function(f"shared_outputs_{identity}")
  def fn(x: Annotated[sc.VectorXd, 64]) -> sc.Tup[Annotated[sc.VectorXd, 64, "cos"], Annotated[sc.VectorXd, 64, "sin"]]:
    a = x.sin()
    outputs = [a.cos().block(), a] if identity == "none" else [a.cos(), (a * 1.0).block()]
    first, second = outputs
    return sc.tup(sc.simplify(first), sc.simplify(second)) if identity == "simplify" else sc.tup(first, second)

  assert render_c_source(fn, vector_width=1).count("sin(") == 1
  values = np.linspace(-2.0, 2.0, 64)
  cosine, sine = fn(values)
  np.testing.assert_allclose(cosine, np.cos(np.sin(values)))
  np.testing.assert_allclose(sine, np.sin(values))


def test_normalization_keeps_constant_and_conflicting_function_hints() -> None:
  x = sc.sym("x", 2, lowering="block")
  fn = ConcreteFunction._from_exprs("normalized_hints", [x], [(x * 1.0).scalar(), sc.const([2.0, 3.0]).scalar()], ["x"], ["identity", "constant"])
  observed: list[ConcreteFunction] = []

  lower_function(fn, observe_expr=lambda _name, normalized: observed.append(normalized))

  normalized = observed[0]
  assert normalized._effective_lowering == "block"
  assert normalized.outputs[0] is x
  assert normalized.outputs[1].op == sc.ExprOp.CONST
  assert normalized.outputs[1] is fn.outputs[1]
  assert main_proc(lower_function(fn)).attrs["lowering"] == "block"


@pytest.mark.parametrize("reverse", [False, True])
def test_normalization_keeps_replacement_hints_local_to_each_result(reverse: bool) -> None:
  matrix = sc.sym("matrix", (3, 2))
  x, y = sc.sym("x", 3), sc.sym("y", 3)
  plain = x @ matrix
  hinted = (matrix.T @ x).opaque()
  distinct = (matrix.T @ y).scalar()
  cancelled = (-(-plain)).scalar()
  outputs = [plain, hinted, distinct, cancelled]
  names = ["plain", "hinted", "distinct", "cancelled"]
  fn = ConcreteFunction._from_exprs(
    "local_hints", [matrix, x, y], outputs[::-1] if reverse else outputs, ["matrix", "x", "y"], names[::-1] if reverse else names
  )
  observed: list[ConcreteFunction] = []

  lower_function(fn, observe_expr=lambda _name, normalized: observed.append(normalized))

  normalized = observed[0].output_map()
  assert normalized["plain"] is plain
  assert normalized["hinted"] is plain.opaque()
  assert normalized["distinct"] is (y @ matrix).scalar()
  assert normalized["cancelled"].lowering == "scalar"
  assert normalized["cancelled"].args == (plain,)
  a = np.arange(6.0).reshape(3, 2)
  u, v = np.array([1.0, 2.0, 3.0]), np.array([-1.0, 1.0, 2.0])
  expected = [u @ a, u @ a, v @ a, u @ a]
  np.testing.assert_array_equal(fn(a, u, v), expected[::-1] if reverse else expected)


def test_normalization_keeps_distinct_signed_zeros_and_nan_payloads() -> None:
  bits = np.array([0, 0x8000000000000000, 0x7FF8000000000001, 0x7FF8000000000002], dtype=np.uint64)
  shared = sc.const(bits.view(np.float64))
  fn = ConcreteFunction._from_exprs("constant_bits", [], [shared[i] for i in range(len(bits))], [], ["pos", "neg", "nan1", "nan2"])
  observed: list[ConcreteFunction] = []

  lower_function(fn, observe_expr=lambda _name, normalized: observed.append(normalized))

  values = np.array([out.value for out in observed[0].outputs], dtype=np.float64)
  np.testing.assert_array_equal(values.view(np.uint64), bits)


@pytest.mark.skipif(not _HAVE_CC, reason="no C compiler available for JIT numeric check")
def test_automatic_transpose_normalization_preserves_cancellation_order_and_empty_reduction() -> None:
  @sc.function("normalized_cancel")
  def product(inputs: sc.Tup[Annotated[sc.MatrixXd, (3, 2), "matrix"], Annotated[sc.Vector3d, "vector"]]) -> Annotated[sc.AnyTensor, "y"]:
    matrix, vector = inputs
    return matrix.T @ vector

  matrix_value = np.array([[1e16, -1e16], [1.0, 1.0], [-1e16, 1e16]])
  vector_value = np.ones(3)
  # summed row by row, (1e16 + 1) - 1e16 rounds to 0; NumPy's BLAS product may sum in another order
  np.testing.assert_array_equal(product((matrix_value, vector_value)), np.zeros(2))

  @sc.function("normalized_empty_product")
  def empty(inputs: sc.Tup[Annotated[sc.MatrixXd, (2, 0), "matrix"], Annotated[sc.VectorXd, 0, "vector"]]) -> Annotated[sc.AnyTensor, "y"]:
    matrix, vector = inputs
    return matrix @ vector

  np.testing.assert_array_equal(empty((np.empty((2, 0)), np.empty(0))), np.zeros(2))


@pytest.mark.parametrize("shape", [(5, 9, 4), (2, 32, 1), (3, 0, 4), (5, 9, 7), (32, 12, 8), (5, 9, 2), (4, 9, 2), (2, 9, 9), (2, 9, 17)])
def test_matrix_contractions_keep_reference_order(shape, monkeypatch):
  from scaly.ir.program import walk_program
  from scaly.codegen import jit

  flags = jit.compile_flags
  monkeypatch.setattr(jit, "compile_flags", lambda recipe=None: (*flags(recipe), "-ffp-contract=off"))

  m, k, n = shape

  @sc.function("private_product")
  def product(inputs: sc.Tup[Annotated[sc.MatrixXd, (m, k), "a"], Annotated[sc.MatrixXd, (k, n), "b"]]) -> Annotated[sc.AnyTensor, "out"]:
    a, b = inputs
    return a @ b

  observed = {}
  lower_function(product, observe=lambda phase, program: observed.__setitem__(phase, program))
  reductions = [node for node in walk_program(observed["lowered"]) if node.op == ProgramOp.FOR and node.args[0].attrs["kind"].value == "reduce"]
  assert bool(reductions) == bool(k)
  rng = np.random.default_rng(184)
  a, b = rng.normal(size=(m, k)), rng.normal(size=(k, n))
  expected = np.zeros((m, n))
  for index in range(k):
    expected += a[:, index, None] * b[index, None, :]
  np.testing.assert_array_equal(product((a, b)), expected)


def test_concat_seed_mass_component_axes_match_numpy_after_index_folding():
  from scaly.ir.program import walk_program

  @sc.function("concat_coordinates")
  def joined(
    inputs: sc.Tup[Annotated[sc.DenseTensor, sc.TensorType((5, 31, 3)), "a"], Annotated[sc.DenseTensor, sc.TensorType((5, 1, 3)), "b"]],
  ) -> Annotated[sc.MatrixXd, (5, 99), "out"]:
    a, b = inputs
    return sc.concat([b.reshape((5, 3)), (a.sin() * b).reshape((5, 93)), (b * b).reshape((5, 3))], axis=1)

  observed = {}
  lower_function(joined, observe=lambda phase, program: observed.__setitem__(phase, program))
  assert not any(node.op in (ProgramOp.DIV, ProgramOp.MOD) for node in walk_program(observed["lowered"]))
  rng = np.random.default_rng(19)
  a, b = rng.normal(size=(5, 31, 3)), rng.normal(size=(5, 1, 3))
  np.testing.assert_allclose(
    joined((a, b)), np.concatenate([b.reshape(5, 3), (np.sin(a) * b).reshape(5, 93), (b * b).reshape(5, 3)], axis=1), rtol=1e-14, atol=1e-14
  )
