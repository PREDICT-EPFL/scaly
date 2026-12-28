"""Typed entry points and workspace storage checked against NumPy."""

from __future__ import annotations

from typing import Annotated
import ctypes
import re
import subprocess
from typing import Any

from typing_extensions import TypeForm

import numpy as np
import pytest

import scaly as sc
from scaly.ad.rules import ELEMENTWISE
from scaly.codegen import render_c_api_header, render_c_module
from scaly.codegen.abi import buffer_idents, c_api_signature, c_ident
from scaly.function.model import as_concrete
from scaly.ir.expr import OP_INFO
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.ir.types import CanonicalPattern
from scaly.passes.range import LoweringError, lower_function
from tests.codegen.test_float32 import _elementwise, _reference
from tests.compilers import c_compiler, cxx_compiler

ITEMSIZE = {"float64": 8, "float32": 4, "int32": 4, "int64": 8, "bool": 1}
# A frame budget small enough that every large temporary spills, while scalars stay local.
SPILL_BUDGET = 4200


def leaf(name: str, shape: int | tuple[int, ...], dtype: str) -> TypeForm[sc.DenseTensor]:
  return Annotated[sc.DenseTensor, sc.TensorType(shape if isinstance(shape, tuple) else (shape,), dtype=sc.dtypes.from_name(dtype)), name]


def _unary(dtype: str, n: int = 5) -> sc.Function:
  def fn_body(x: sc.Expr) -> sc.Expr:
    if dtype == "bool":
      return ~x
    if dtype in ("int32", "int64"):
      return (x * 3 - 7) // 2 + x % 4
    return (x.sin() * 2.0 + 1.0).with_lowering("block")

  fn = sc.Function.build(fn_body, (leaf("x", n, dtype),), outputs=Annotated[sc.AnyTensor, "y"], name=f"typed_{dtype}")

  return fn


def _mixed() -> sc.Function:
  def fn_body(inputs: tuple[sc.Expr, sc.Expr, sc.Expr]) -> tuple[sc.Expr, sc.Expr, sc.Expr]:
    x, i, m = inputs
    y = sc.where(m, sc.cast(x, "float64") * 2.0, sc.cast(i, "float64"))
    return y, sc.cast(i // 3, "int32"), m | (x > 0.5)

  fn = sc.Function.build(
    fn_body,
    (sc.Tup.of(leaf("x", 4, "float32"), leaf("i", 4, "int64"), leaf("m", 4, "bool")),),
    outputs=sc.Tup.of(Annotated[sc.AnyTensor, "y"], Annotated[sc.AnyTensor, "k"], Annotated[sc.AnyTensor, "b"]),
    name="typed_mixed",
  )

  return fn


def _mixed_inputs() -> list[np.ndarray]:
  return [np.array([0.25, 0.75, -1.5, 2.0], np.float32), np.array([-7, 5, 9, -2], np.int64), np.array([True, False, True, False])]


def _mixed_reference(x: np.ndarray, i: np.ndarray, m: np.ndarray) -> list[np.ndarray]:
  return [np.where(m, x.astype(np.float64) * 2.0, i.astype(np.float64)), (i // 3).astype(np.int32), m | (x > 0.5)]


def _assert_match(got: np.ndarray, expected: np.ndarray) -> None:
  assert got.dtype == expected.dtype
  if expected.dtype.kind == "f":
    np.testing.assert_array_max_ulp(got, expected, maxulp=4)
  else:
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize(
  "fn,expected",
  [
    (_unary("float64"), "void {0}(const {0}_x_t* x, {0}_y_t* y, {0}_workspace_t* w)"),
    (_unary("float32"), "void {0}(const {0}_x_t* x, {0}_y_t* y, {0}_workspace_t* w)"),
    (_mixed(), "void {0}(const {0}_x_t* x, const {0}_i_t* i, const {0}_m_t* m, {0}_y_t* y, {0}_k_t* k, {0}_b_t* b, {0}_workspace_t* w)"),
  ],
)
def test_signature_takes_one_typed_pointer_per_leaf_and_workspace(fn, expected):
  symbol = c_ident(as_concrete(fn).name)
  assert c_api_signature(fn) == expected.format(symbol)
  assert expected.format(symbol) + ";" in render_c_api_header(fn)
  assert expected.format(symbol) + ";" in render_c_api_header(fn, lang="cpp")
  assert expected.format(symbol) + " {" in render_c_module(fn).body


def test_mixed_leaves_match_numpy_through_the_jit():
  for got, expected in zip(_mixed()(tuple(_mixed_inputs())), _mixed_reference(*_mixed_inputs()), strict=True):
    _assert_match(np.asarray(got), expected)


def test_jit_casts_inputs_within_their_kind_and_refuses_across_kinds():
  np.testing.assert_array_equal(_unary("float32")(np.zeros(5)), np.ones(5, np.float32))
  with pytest.raises(TypeError, match="float64.*int64"):
    _unary("int64")(np.zeros(5))


_C_DRIVER = """
#include <stdlib.h>
#include <string.h>
#include "{header}"

int run({params}) {{
{copy_in}
  static {symbol}_workspace_t scratch;
  {symbol}_workspace_t* ws = &scratch;
  {symbol}({call});
{copy_out}
  return 0;
}}
"""

_CPP_DRIVER = """
#include <cstring>
#include <memory>
#include "{header}"

extern "C" int run({params}) {{
{copy_in}
  auto ws = std::make_unique<{symbol}::workspace_t>();
  int status = {symbol}::call({call});
{copy_out}
  return status;
}}
"""


def _build_driver(tmp_path, fun: sc.Function, lang: str, flags: tuple[str, ...] = (), frame_budget: int = 65536) -> ctypes.CDLL:
  """Call the typed entry or C++ wrapper and copy the outputs back to flat arrays."""
  module = render_c_module(fun, lang=lang, frame_budget=frame_budget)
  concrete = as_concrete(fun)
  symbol = c_ident(concrete.name)
  (tmp_path / module.header_name).write_text(module.header)
  (tmp_path / module.source_name).write_text(module.source)
  inputs, outputs = buffer_idents(concrete)
  prefix = f"{symbol}::" if lang == "cpp" else f"{symbol}_"
  params = ", ".join(f"const void* p_{n}" for n in inputs) + ", " + ", ".join(f"void* p_{n}" for n in outputs)
  copy_in = "\n".join(f"  {prefix}{n}_t {n}; memcpy({n}.data, p_{n}, sizeof {n}.data);" for n in inputs)
  copy_in += "\n" + "\n".join(f"  {prefix}{n}_t {n};" for n in outputs)
  copy_out = "\n".join(f"  memcpy(p_{n}, {n}.data, sizeof {n}.data);" for n in outputs)
  if lang == "cpp":
    call = ", ".join([*inputs, *outputs, "*ws"])
  else:
    call = ", ".join([*(f"&{n}" for n in (*inputs, *outputs)), "ws"])
  driver = (_CPP_DRIVER if lang == "cpp" else _C_DRIVER).format(
    header=module.header_name, params=params, copy_in=copy_in, copy_out=copy_out, symbol=symbol, call=call
  )
  driver_path = tmp_path / f"driver.{'cpp' if lang == 'cpp' else 'c'}"
  driver_path.write_text(driver)
  kernel, library = tmp_path / "kernel.o", tmp_path / "driver.so"
  subprocess.run([*c_compiler(), "-O2", *flags, "-fPIC", "-c", str(tmp_path / module.source_name), "-o", str(kernel)], check=True)
  compiler = [*cxx_compiler(), "-std=c++17"] if lang == "cpp" else [*c_compiler(), "-std=c11"]
  subprocess.run(
    [*compiler, "-O2", *flags, "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared", str(driver_path), str(kernel), "-lm", "-o", str(library)],
    check=True,
    capture_output=True,
    text=True,
  )
  return ctypes.CDLL(str(library))


def _run_driver(library: ctypes.CDLL, fun: sc.Function, inputs: list[np.ndarray]) -> list[np.ndarray]:
  concrete = as_concrete(fun)
  outputs = [np.empty(e.type.storage_shape, dtype=e.type.dtype.numpy()) for e in concrete.outputs]
  arrays = [np.ascontiguousarray(a) for a in inputs]
  assert library.run(*(ctypes.c_void_p(a.ctypes.data) for a in (*arrays, *outputs))) == 0
  return outputs


@pytest.mark.parametrize("lang", ["c", "cpp"])
@pytest.mark.parametrize("dtype", ["float64", "float32", "int32", "int64", "bool"])
def test_each_leaf_dtype_matches_numpy_through_the_typed_headers(tmp_path, lang, dtype):
  fun = _unary(dtype)
  x = _values(dtype)
  header = render_c_api_header(fun, lang=lang)
  c_type = {"float64": "double", "float32": "float", "int32": "int32_t", "int64": "int64_t", "bool": "bool"}[dtype]
  assert (f"Buffer<{c_type}, 5>" if lang == "cpp" else f"{c_type} data[5];") in header
  (got,) = _run_driver(_build_driver(tmp_path, fun, lang), fun, [x])
  _assert_match(got, _unary_reference(dtype, x))


@pytest.mark.parametrize("lang", ["c", "cpp"])
def test_mixed_leaves_match_numpy_through_the_typed_headers(tmp_path, lang):
  fun = _mixed()
  got = _run_driver(_build_driver(tmp_path, fun, lang), fun, _mixed_inputs())
  for value, expected in zip(got, _mixed_reference(*_mixed_inputs()), strict=True):
    _assert_match(value, expected)


def _spilling(n: int = 1100) -> sc.Function:
  """Large float32, int64 and bool temporaries, each read twice in different orders so each owns a slot."""
  perm = np.arange(n)[::-1].copy()

  def above_threshold_body(a: sc.Expr) -> sc.Expr:
    return (a > 0.25).block()

  above_threshold = sc.Function.build(above_threshold_body, (leaf("a", n, "float32"),), name="above_threshold")

  def total_body(a: sc.Expr) -> sc.Expr:
    return a.sum().block()

  total = sc.Function.build(total_body, (leaf("a", n, "float32"),), name="total")

  def fn_body(inputs: tuple[sc.Expr, sc.Expr]) -> tuple[sc.Expr, sc.Expr, sc.Expr]:
    x, i = inputs
    a, j = x.sin(), (i * 3) // 7
    m = above_threshold(a)
    count = sc.cast(m, "int32")
    return total(a) + a.gather(perm).sum(), j.sum() + j.gather(perm).sum(), count.sum() + sc.cast(m.gather(perm), "int32").sum()

  fn = sc.Function.build(
    fn_body,
    (sc.Tup.of(leaf("x", n, "float32"), leaf("i", n, "int64")),),
    outputs=sc.Tup.of(Annotated[sc.AnyTensor, "y"], Annotated[sc.AnyTensor, "k"], Annotated[sc.AnyTensor, "c"]),
    name="typed_spill",
  )

  return fn


def _slots(prog) -> list:
  return [n for n in walk_program(prog) if n.op == ProgramOp.BUFFER and "workspace_offset" in n.attrs]


def test_spilled_slots_of_mixed_dtypes_start_at_64_byte_offsets():
  prog = lower_function(_spilling(), vector_width=1, frame_budget=SPILL_BUDGET)
  slots = {(n.attrs["name"], n.attrs["workspace_offset"], n.dtype.name, n.attrs["shape"][0]) for n in _slots(prog)}
  assert {dtype for _, _, dtype, _ in slots} >= {"float32", "int64", "bool"}
  for _, offset, dtype, _ in slots:
    assert offset * ITEMSIZE[dtype] % 64 == 0
  sz_w = int(prog.args[-1].attrs["sz_w"])
  assert 4096 < int(prog.args[-1].attrs["frame_bytes"]) <= SPILL_BUDGET
  layout = dict(prog.args[-1].attrs["workspace_layout"])
  assert all(layout[sc.dtypes.from_name(dtype)] >= offset + size for _, offset, dtype, size in slots)
  assert sz_w % 64 == 0
  for dtype in layout:
    ends = sorted((offset, offset + size) for _, offset, name, size in slots if name == dtype.name)
    assert all(a_end <= b_start for (_, a_end), (b_start, _) in zip(ends, ends[1:], strict=False))
  x, i = np.linspace(0.1, 2, 1100, dtype=np.float32), np.arange(-500, 600, dtype=np.int64)
  y, k, c = _spilling()((x, i))
  assert y.dtype == np.float32 and k.dtype == np.int64 and c.dtype == np.int32
  np.testing.assert_allclose(y, 2 * np.sin(x).sum(dtype=np.float32), rtol=1e-5)
  assert k == 2 * ((i * 3) // 7).sum() and c == 2 * (np.sin(x) > 0.25).sum()


def test_float32_workspace_counts_floats_at_64_byte_offsets():
  def fn_body(x: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    a = x.sin().block()
    b = x[:1025].cos().block()
    return a.sum() + b.sum(), (a[:1025] * b).sum()

  fn = sc.Function.build(
    fn_body, (leaf("x", 1030, "float32"),), outputs=sc.Tup.of(Annotated[sc.AnyTensor, "s"], Annotated[sc.AnyTensor, "t"]), name="float32_spill"
  )

  prog = lower_function(fn, vector_width=1, frame_budget=SPILL_BUDGET)
  slots = _slots(prog)
  assert len(slots) == 2 and all(n.dtype == sc.dtypes.float32 for n in slots)
  assert sorted(n.attrs["workspace_offset"] for n in slots) == [0, 1040]
  assert prog.args[-1].attrs["workspace_layout"] == ((sc.dtypes.float32, 2080),)
  body = render_c_module(fn, frame_budget=SPILL_BUDGET).body
  assert re.search(r"float\* s\d+ = \(SCALY_W_f32 \+ 1040\);", body)
  x = np.linspace(0.1, 1, 1030, dtype=np.float32)
  s, t = fn(x)
  np.testing.assert_allclose([s, t], [np.sin(x).sum() + np.cos(x[:1025]).sum(), (np.sin(x[:1025]) * np.cos(x[:1025])).sum()], rtol=1e-4)


def _siblings() -> sc.Function:
  """Two noinline-free block callees of different dtypes, each spilling, called one after the other."""
  n = 1100

  def float_stage_body(x: sc.Expr) -> sc.Expr:
    a = x.cos().block()
    return (a * a + a[::-1]).block()

  float_stage = sc.Function.build(float_stage_body, (leaf("x", n, "float32"),), outputs=Annotated[sc.AnyTensor, "y"], name="float_stage")

  def scale_body(i: sc.Expr) -> sc.Expr:
    return (i * 5).block()

  scale = sc.Function.build(scale_body, (leaf("i", n, "int64"),), name="scale")

  def int_stage_body(i: sc.Expr) -> sc.Expr:
    a = scale(i)
    return (a // 3 + a[::-1]).block()

  int_stage = sc.Function.build(int_stage_body, (leaf("i", n, "int64"),), outputs=Annotated[sc.AnyTensor, "j"], name="int_stage")

  def fn_body(inputs: tuple[sc.Expr, sc.Expr]) -> tuple[sc.Expr, sc.Expr]:
    x, i = inputs
    y = float_stage(x)
    j = int_stage(i + sc.cast(y, "int64"))
    return y + float_stage(y), j

  fn = sc.Function.build(
    fn_body,
    (sc.Tup.of(leaf("x", n, "float32"), leaf("i", n, "int64")),),
    outputs=sc.Tup.of(Annotated[sc.AnyTensor, "y"], Annotated[sc.AnyTensor, "j"]),
    name="typed_siblings",
  )

  return fn


def _siblings_reference(x: np.ndarray, i: np.ndarray) -> list[np.ndarray]:
  def float_stage(v):
    a = np.cos(v)
    return a * a + a[::-1]

  def int_stage(v):
    a = v * 5
    return a // 3 + a[::-1]

  y = float_stage(x)
  return [y + float_stage(y), int_stage(i + y.astype(np.int64))]


def test_sibling_callees_share_their_caller_array_by_dtype():
  prog = lower_function(_siblings(), vector_width=1, frame_budget=SPILL_BUDGET)
  calls = [n for n in walk_program(prog.args[-1]) if n.op == ProgramOp.CALL and n.attrs["workspace_offsets"]]
  layouts = {pr.attrs["name"]: dict(pr.attrs["workspace_layout"]) for pr in prog.args}
  root = layouts[prog.args[-1].attrs["name"]]
  assert len(calls) == 3
  assert {dtype for call in calls for dtype, _ in call.attrs["workspace_offsets"]} == {sc.dtypes.float32, sc.dtypes.int64}
  for call in calls:
    callee = layouts[call.attrs["callee"]]
    assert dict(call.attrs["workspace_offsets"]).keys() == callee.keys()
    for dtype, offset in call.attrs["workspace_offsets"]:
      assert offset * dtype.itemsize % 64 == 0
      assert offset + callee[dtype] == root[dtype]


@pytest.mark.parametrize("lang", ["c", "cpp"])
def test_workspace_is_correct_under_strict_aliasing(tmp_path, lang):
  fun = _siblings()
  x = np.linspace(-3, 3, 1100, dtype=np.float32)
  i = np.arange(-550, 550, dtype=np.int64)
  library = _build_driver(tmp_path, fun, lang, flags=("-O3", "-fstrict-aliasing", "-Wstrict-aliasing"), frame_budget=SPILL_BUDGET)
  for got, expected in zip(_run_driver(library, fun, [x, i]), _siblings_reference(x, i), strict=True):
    _assert_match(got, expected)
  for got, expected in zip(fun((x, i)), _siblings_reference(x, i), strict=True):
    _assert_match(np.asarray(got), expected)


_OPS = list(ELEMENTWISE)


def test_every_elementwise_op_runs_with_float32_leaves():
  """The float32 parity gate: every row of the elementwise table, with float32 leaves and a
  float32 output, through the JIT."""
  values = np.linspace(0.125, 0.875, 17, dtype=np.float32)
  other = values[::-1].copy()

  def fn_body(x: sc.Expr, y: sc.Expr) -> sc.Expr:
    rows = [_elementwise(op, x, y) for op in _OPS]
    return sc.stack([r if r.type.dtype == sc.dtypes.float32 else sc.cast(r, "float32") for r in rows]).with_lowering("block")

  fn = sc.Function.build(
    fn_body,
    (
      leaf("x", 17, "float32"),
      leaf("y", 17, "float32"),
    ),
    outputs=Annotated[sc.AnyTensor, "out"],
    name="float32_leaf_ops_block",
  )

  results = np.asarray(fn(values, other))
  assert results.dtype == np.float32
  for op, got in zip(_OPS, results, strict=True):
    expected = np.asarray(_reference(op, values, other), dtype=np.float32)
    np.testing.assert_array_max_ulp(got, expected, maxulp=4)


_SMOOTH = [op for op in _OPS if OP_INFO[op].differentiable and op not in {sc.ExprOp.CAST}]


@pytest.mark.slow
@pytest.mark.parametrize("op", _SMOOTH, ids=lambda op: op.name)
def test_float32_derivatives_match_float64_with_float32_leaves(op):
  values = np.linspace(0.125, 0.875, 6, dtype=np.float32)
  other = values[::-1].copy()

  def build(dtype: str) -> sc.Function:
    def fn_body(x: sc.Expr, y: sc.Expr) -> sc.Expr:
      return _elementwise(op, x, y).sum()

    fn = sc.Function.build(
      fn_body,
      (
        leaf("x", 6, dtype),
        leaf("y", 6, dtype),
      ),
      outputs=Annotated[sc.AnyTensor, "out"],
      name=f"derivative_{op.name.lower()}_{dtype}",
    )

    return fn

  jac32 = sc.jacobian(build("float32"), "out", "x")
  jac64 = sc.jacobian(build("float64"), "out", "x")
  symbol = c_ident(as_concrete(jac32).name)
  header = render_c_api_header(jac32)
  for name in ("x", "y", "jac_out_x"):
    assert f"float data[6]; }} {symbol}_{name}_t;" in header
  got = np.asarray(jac32(values, other))
  assert got.dtype == np.float32
  np.testing.assert_allclose(got, np.asarray(jac64(values.astype(float), other.astype(float))), rtol=1e-5, atol=1e-6)


def test_casadi_layer_stays_float64():
  with pytest.raises(ValueError, match="casadi=True.*float32"):
    render_c_module(_unary("float32"), casadi=True)


@pytest.mark.solver("piqp")
def test_solver_graphs_stay_float64():
  from tests.solvers.problem_helpers import build_qp

  qp = build_qp(P=sc.const(np.eye(2)), c=-sc.Expr.sym("mu", (2,)), name="float64_qp")

  def host_body(mu: sc.Expr) -> sc.Expr:
    return sc.cast(sc.sumsqr(qp(sc.cast(mu, "float64"))[0]), "float32")

  host = sc.Function.build(host_body, (leaf("mu", 2, "float32"),), outputs=Annotated[sc.AnyTensor, "cost"], name="float32_qp_host")

  with pytest.raises(LoweringError, match="solver.*float64"):
    render_c_module(host)


@pytest.mark.parametrize("layout", ["csc", "csr"])
def test_sparse_float32_leaves_keep_their_dtype_through_the_jit(layout):
  from scipy import sparse

  dense = np.array([[1.5, 0.0, -2.0], [0.0, 3.0, 0.0]], dtype=np.float32)
  pattern = CanonicalPattern((2, 3), (0, 0, 1), (0, 2, 1))
  type_ = sc.TensorType((2, 3), dtype=sc.dtypes.float32, pattern=pattern)

  @sc.function(f"sparse_float32_{layout}")
  def fn(a: Annotated[sc.AnyTensor, type_, sc.Layout(layout)]) -> Annotated[sc.AnyTensor, type_, "b", sc.Layout(layout)]:
    return a * 2.0

  out = sparse.coo_array(fn(sparse.csc_array(dense.astype(np.float64))))
  assert out.data.dtype == np.float32
  np.testing.assert_array_equal(out.toarray(), 2 * dense)


@pytest.mark.parametrize(
  "dtype,name", [("int32", "int32_t"), ("int64", "int64_t"), ("bool", "uint8_t"), ("int64", "scaly_floordiv"), ("int32", "scaly_floormod")]
)
def test_leaf_names_never_shadow_c_names(dtype, name):
  def fn_body(x: sc.Expr) -> sc.Expr:
    return x if dtype == "bool" else x // 2 + x % 3

  fn = sc.Function.build(fn_body, (leaf(name, 2, dtype),), outputs=Annotated[sc.AnyTensor, "y"], name=f"shadow_{dtype}_{name}")

  values = np.array([0, 1], dtype=dtype) if dtype == "bool" else np.array([-7, 5], dtype=dtype)
  np.testing.assert_array_equal(fn(values), values if dtype == "bool" else values // 2 + values % 3)


@pytest.mark.parametrize("dtype", ["float32", "int64", "bool"])
def test_mapped_calls_keep_the_leaf_dtype(dtype):
  pattern = CanonicalPattern((1, 1), (0,), (0,))
  type_ = sc.TensorType((1, 1), dtype=sc.dtypes.from_name(dtype), pattern=pattern)

  @sc.function(f"sparse_map_{dtype}")
  def fn(x: Annotated[sc.AnyTensor, type_]) -> Annotated[sc.AnyTensor, type_, "y"]:
    return x

  from scipy import sparse

  # An integer input rounds once to float32, as in an unmapped call.
  value = (1 << 62) + (1 << 38) + 1 if dtype == "float32" else 1
  values = sparse.csc_array(np.array([[value]], dtype="int64" if dtype == "float32" else dtype))
  direct = sparse.coo_array(fn(values))
  mapped = sparse.coo_array(sc.vmap(fn, 2)(sc.broadcast(values)))
  np.testing.assert_array_equal(mapped.data, np.repeat(direct.data, 2))
  assert mapped.data.dtype == direct.data.dtype == np.dtype(dtype)

  def dense_body(x: sc.Expr) -> sc.Expr:
    return x

  dense = sc.Function.build(dense_body, (leaf("x", 2, dtype),), outputs=Annotated[sc.AnyTensor, "y"], name=f"empty_map_{dtype}")

  empty = sc.vmap(dense, 0)(np.empty((0, 2), dtype=dtype))
  assert empty.shape == (0, 2) and empty.dtype == np.dtype(dtype)


def test_float32_broadcast_map_gradient():
  def stage_body(x: sc.Expr, p: sc.Expr) -> sc.Expr:
    return x * p

  stage = sc.Function.build(
    stage_body,
    (
      leaf("x", 2, "float32"),
      leaf("p", 2, "float32"),
    ),
    outputs=Annotated[sc.AnyTensor, "y"],
    name="broadcast_float32_stage",
  )

  def host_body(x: sc.Expr, p: sc.Expr) -> sc.Expr:
    return sc.vmap(stage, 3)(x, sc.broadcast(p)).sum()

  host = sc.Function.build(
    host_body,
    (
      leaf("x", (3, 2), "float32"),
      leaf("p", 2, "float32"),
    ),
    outputs=Annotated[sc.AnyTensor, "out"],
    name="broadcast_float32_host",
  )

  values = np.arange(6, dtype=np.float32).reshape(3, 2)
  got = np.asarray(sc.gradient(host, "out", "p")(values, np.ones(2, np.float32)))
  assert got.dtype == np.float32
  np.testing.assert_array_equal(got, values.sum(axis=0))


def test_mapped_gradients_of_mixed_dtype_formals():
  def stage_body(a: sc.Expr, b: sc.Expr) -> sc.Expr:
    return sc.cast(a, "float64") * b * b

  stage = sc.Function.build(
    stage_body,
    (
      leaf("a", 2, "float32"),
      Annotated[sc.Vector2d, "b"],
    ),
    outputs=Annotated[sc.AnyTensor, "y"],
    name="mixed_active_stage",
  )

  @sc.function("mixed_active_host")
  def host(x: Annotated[sc.MatrixXd, (3, 2)]) -> Annotated[sc.AnyTensor, "out"]:
    return sc.vmap(stage, 3)(sc.cast(x, "float32"), x).sum()

  # The float32 formal's cotangent rounds to float32, the float64 one must not.
  x = np.arange(6, dtype=np.float64).reshape(3, 2) / 3 + 0.1
  expected = (x * x).astype(np.float32).astype(np.float64) + 2 * x.astype(np.float32).astype(np.float64) * x
  np.testing.assert_allclose(sc.gradient(host, "out", "x")(x), expected, rtol=1e-14)


def test_verifier_rejects_a_call_whose_argument_dtype_differs_from_the_callee():
  from scaly.ir import program as p
  from scaly.ir.program_spec import verify_program
  from scaly.ir.spec import VerifyError
  from scaly.ir.types import dtypes

  formal = p.buffer("x", dtypes.float32, (2,))
  callee = p.proc("stage", [formal], [])
  actual = p.buffer("y", dtypes.float64, (2,))
  call = ProgramNode(ProgramOp.CALL, (actual,), {"callee": "stage", "n_in": 1, "n_out": 0}, dtype=dtypes.float64)
  with pytest.raises(VerifyError, match="passes float64 for its float32 parameter 'x'"):
    verify_program(p.program([callee, p.proc("host", [actual], [call])]))


def test_float32_column_major_and_pattern_hole_leaves_round_once():
  from scipy import sparse

  value = (1 << 62) + (1 << 38) + 1
  rounded = np.asarray(value).astype(np.float32).item()

  @sc.function("float32_column_major")
  def columns(a: Annotated[sc.AnyTensor, sc.TensorType((2, 3), sc.dtypes.float32), sc.ColumnMajor]) -> Annotated[sc.AnyTensor, "b"]:
    return a.T * 2.0

  dense = np.arange(6, dtype=np.int64).reshape(2, 3) + value
  out = np.asarray(columns(dense))
  assert out.dtype == np.float32
  np.testing.assert_array_equal(out, (dense.astype(np.float32) * np.float32(2)).T)

  hole: Any = sc.Function.build(
    lambda x: x * 2.0, (Annotated[sc.Expr[sc.NumericalArray], sc.TensorType((2, 2), dtype=sc.dtypes.float32), "x"],), name="float32_hole"
  )
  source = sparse.coo_array((np.array([value], dtype=np.int64), ([0], [1])), shape=(2, 2))
  got = sparse.coo_array(hole(source))
  assert got.data.dtype == np.float32 and got.data[0] == np.float32(rounded) * 2


def test_external_functions_take_the_double_workspace_member():
  from tests.function.test_extern import pair

  external = pair()

  def host_body(x: sc.Expr, k: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr]:
    squared, total = external(x)
    return squared, total, k * 2

  host = sc.Function.build(
    host_body,
    (
      Annotated[sc.Vector3d, "x"],
      leaf("k", 3, "int64"),
    ),
    outputs=sc.Tup.of(Annotated[sc.AnyTensor, "squared"], Annotated[sc.AnyTensor, "total"], Annotated[sc.AnyTensor, "doubled"]),
    name="typed_extern_host",
  )

  assert "double f64[8];" in render_c_module(host).header
  x, k = np.array([1.0, 2.0, 3.0]), np.array([4, 5, 6])
  squared, total, doubled = host(x, k)
  np.testing.assert_array_equal(squared, x * x)
  assert total == x.sum() + 0.75
  _assert_match(np.asarray(doubled), 2 * k)

  def float_host_body(x: sc.Expr) -> sc.Expr:
    return sc.cast(external(sc.cast(x, "float64"))[1], "float32")

  float_host = sc.Function.build(float_host_body, (leaf("x", 3, "float32"),), outputs=Annotated[sc.AnyTensor, "total"], name="float32_extern_host")

  assert "double f64[8];" in render_c_module(float_host).header
  assert float_host(x.astype(np.float32)) == np.float32(x.sum() + 0.75)

  narrow = sc.extern(external.library, "scaly_ext_narrow", inputs=(leaf("x", 3, "float32"),), outputs=Annotated[sc.Vector3d, "y"])

  def narrow_host_body(x: sc.Expr) -> sc.Expr:
    return narrow(x)

  narrow_host = sc.Function.build(narrow_host_body, (leaf("x", 3, "float32"),), outputs=Annotated[sc.AnyTensor, "y"], name="narrow_extern_host")

  with pytest.raises(LoweringError, match="external C function needs float64 leaves"):
    lower_function(narrow_host)


def _unary_reference(dtype: str, x: np.ndarray) -> np.ndarray:
  if dtype == "bool":
    return ~x
  if dtype in ("int32", "int64"):
    return (x * 3 - 7) // 2 + x % 4
  return np.sin(x) * x.dtype.type(2) + x.dtype.type(1)


def _values(dtype: str, n: int = 5) -> np.ndarray:
  if dtype == "bool":
    return np.array([True, False, True, True, False][:n])
  if dtype in ("int32", "int64"):
    return np.array([-9, -2, 0, 5, 2**30 if dtype == "int64" else 11][:n], dtype=dtype)
  return np.linspace(-1.25, 1.5, n, dtype=dtype)


def test_grouped_entry_nests_named_tuples_and_shares_input_and_output_types(tmp_path):
  from scaly.codegen import write_module

  type Motion = Annotated[sc.Tup[Annotated[sc.Vector2d, "p"], Annotated[sc.Vector2d, "v"]], "motion", sc.CStruct]
  type State = Annotated[sc.Tup[Motion, sc.Tup[Annotated[sc.Scalar64, "time_s"]]], "state", sc.CStruct]

  @sc.function
  def step(state: State, dt: sc.Scalar64) -> State:
    (p, v), (time,) = state
    return sc.tup(sc.tup(p + dt * v, v), sc.tup(time + dt))

  module = write_module(step, tmp_path)
  assert module.header == render_c_api_header(step)
  assert "_grouped(" not in module.body
  assert "step_grouped(" not in render_c_api_header(step, lang="cpp")
  assert "step_grouped(" not in render_c_api_header(step, casadi=True)
  assert "step_vmap2_grouped(" in render_c_api_header(sc.vmap(step, 2))
  driver = tmp_path / "driver.c"
  driver.write_text("""
#include "step.h"
#include <stdio.h>
int main(void) {
  step_state_t state = {.motion.p.data = {1., 3.}, .motion.v.data = {4., -2.}, .time_s.data = {2.}};
  step_dt_t dt = {.data = {0.5}};
  step_state_t next;
  step_workspace_t workspace;
  if (step_grouped(NULL, &dt, &next, &workspace) != SCALY_ERR_NULL_INPUT) return 1;
  if (step_grouped(&state, &dt, NULL, &workspace) != SCALY_ERR_NULL_RESULT) return 2;
  int status = step_grouped(&state, &dt, &next, &workspace);
  if (status) return status;
  printf("%g %g %g %g %g", next.motion.p.data[0], next.motion.p.data[1],
         next.motion.v.data[0], next.motion.v.data[1], next.time_s.data[0]);
  return 0;
}
""")
  exe = tmp_path / "step.exe"
  subprocess.run([*c_compiler(), "-std=c11", "-O2", str(driver), str(tmp_path / module.source_name), "-lm", "-o", str(exe)], check=True)
  actual = np.fromstring(subprocess.check_output([str(exe)], text=True), sep=" ")
  p, v = np.array([1.0, 3.0]), np.array([4.0, -2.0])
  np.testing.assert_allclose(actual, np.r_[p + 0.5 * v, v, 2.5])


def test_grouped_entry_allocates_distinct_fields(tmp_path):
  from scaly.codegen import write_module

  fields = [Annotated[sc.Scalar64, name] for name in ("a-b", "a_b", "double", "NULL")]
  group = sc.Tup.of(*fields, name="workspace", c_struct=True)
  fn = sc.Function.build(lambda copy_values_workspace_t_2, xs: xs, inputs=(sc.Scalar64, group), outputs=group, name="copy_values")
  module = write_module(fn, tmp_path)
  assert "copy_values_grouped(" in module.header
  subprocess.run([*c_compiler(), "-std=c11", "-c", str(tmp_path / module.source_name), "-o", str(tmp_path / "copy_values.o")], check=True)

  @sc.function
  def ordinary(xs: sc.Tup[sc.Vector2d, sc.Vector2d]) -> sc.Vector2d:
    return xs[0] + xs[1]

  assert "ordinary_grouped" not in render_c_api_header(ordinary)


def test_grouped_sparse_buffers_keep_independent_value_orders(tmp_path):
  from scaly.codegen import write_module

  pattern, _ = sc.SparsityPattern((2, 2), (0, 1), (1, 0)).canonicalize()
  matrix = sc.TensorType((2, 2), pattern=pattern)
  type Rows = Annotated[sc.Tup[Annotated[sc.SparseTensor, matrix, "A", sc.CSR]], "block", sc.CStruct]
  type Columns = Annotated[sc.Tup[Annotated[sc.SparseTensor, matrix, "A", sc.CSC]], "block", sc.CStruct]

  @sc.function
  def reorder(x: Rows) -> Columns:
    return sc.tup(x[0])

  module = write_module(reorder, tmp_path)
  driver = tmp_path / "reorder_main.c"
  driver.write_text("""
#include "reorder.h"
int main(void) {
  reorder_rows_t input = {.A.data = {7., 11.}};
  reorder_columns_t output;
  reorder_workspace_t workspace;
  int status = reorder_grouped(&input, &output, &workspace);
  return status || output.A.data[0] != 11. || output.A.data[1] != 7.;
}
""")
  exe = tmp_path / "reorder.exe"
  subprocess.run([*c_compiler(), "-std=c11", str(driver), str(tmp_path / module.source_name), "-lm", "-o", str(exe)], check=True)
  subprocess.run([str(exe)], check=True)


def test_c_struct_is_independent_of_argument_names():
  type JointPosition = sc.Vector2d
  type Velocity = sc.Vector2d
  type Pair = sc.Tup[JointPosition, Velocity]
  type State = Annotated[sc.Tup[Pair, sc.Scalar64], sc.CStruct]

  @sc.function
  def advance(s: State) -> State:
    return s

  assert advance.instantiate().input_names == ("s_0_0", "s_0_1", "s_1")
  assert advance.instantiate().output_names == ("out0", "out1", "out2")
  header = render_c_api_header(advance)
  assert "advance_grouped(const advance_state_t *s, advance_state_t *result" in header
  assert "s->joint_position.data" in header and "s->velocity.data" in header

  @sc.function
  def blend(current: State, goal: Annotated[State, "target"]) -> State:
    return current

  assert "blend_grouped(const blend_state_t *current, const blend_state_t *target, blend_state_t *result" in render_c_api_header(blend)

  type NamedState = Annotated[State, "initial"]
  copy = sc.Function.build(lambda s: s, (NamedState,), NamedState, "copy").instantiate()
  assert copy.input_names == copy.output_names == ("initial_0_0", "initial_0_1", "initial_1")

  type NamedPair = Annotated[Pair, "default"]

  @sc.function
  def renamed_pair(s: Annotated[NamedPair, "initial"]) -> Pair:
    return s

  assert renamed_pair.instantiate().input_names == ("initial_0", "initial_1")
  assert "renamed_pair_grouped" not in render_c_api_header(renamed_pair)
  dynamic = sc.Function.build(lambda s: s, (sc.Tup.of(JointPosition, Velocity, name="initial"),), Pair, "dynamic")
  assert dynamic.instantiate().input_names == renamed_pair.instantiate().input_names
  assert "dynamic_grouped" not in render_c_api_header(dynamic)
