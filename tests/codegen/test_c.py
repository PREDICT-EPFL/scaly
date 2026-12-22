from __future__ import annotations

from typing import Annotated
import ctypes
import math
import subprocess
import sys

import numpy as np
import pytest

import scaly as sc
from tests.compilers import c_compiler, cxx_compiler


def test_compiled_erf_matches_math_erf() -> None:
  @sc.function("compiled_erf")
  def f(x: Annotated[sc.VectorXd, 9]) -> Annotated[sc.VectorXd, 9, "y"]:
    return x.erf()

  values = np.array([-6.0, -4.5, -2.0, -0.25, 0.0, 0.25, 2.0, 4.5, 6.0])

  np.testing.assert_allclose(f(values), [math.erf(float(value)) for value in values], rtol=1e-14, atol=1e-15)


def test_c_api_header_exposes_sparse_output_metadata() -> None:
  @sc.function("f")
  def primal(x: sc.Vector3d) -> Annotated[sc.AnyTensor, "y"]:
    return sc.stack([x[0], x[2]])

  f = sc.sparse_jacobian(primal, "y", "x", name="f_spjac")
  from scaly.codegen import render_c_api_header

  header = render_c_api_header(f)
  assert "typedef struct { SCALY_ALIGNAS(16) double data[2]; } f_spjac_spjac_y_x_t;" in header
  assert "#define f_spjac_spjac_y_x_NNZ 2" in header
  assert "#define f_spjac_spjac_y_x_NROW 2" in header
  assert "#define f_spjac_spjac_y_x_NCOL 3" in header
  assert "static const int f_spjac_spjac_y_x_csc_col_ptr[4] = {0, 1, 1, 2};" in header
  assert "static const int f_spjac_spjac_y_x_csc_row_ind[2] = {0, 1};" in header
  assert "csr_row_ptr" not in header
  csr = render_c_api_header(sc.sparse_jacobian(primal, "y", "x", name="f_spjac_csr", layout="csr"))
  assert "static const int f_spjac_csr_spjac_y_x_csr_row_ptr[3] = {0, 1, 2};" in csr
  assert "static const int f_spjac_csr_spjac_y_x_csr_col_ind[2] = {0, 2};" in csr


def test_c_source_executes_scalar_subset_through_universal_abi(tmp_path) -> None:
  cc = c_compiler()

  @sc.function
  def f(x: sc.Vector2d) -> sc.Tup[Annotated[sc.AnyTensor, "y"], Annotated[sc.AnyTensor, "s"]]:
    a = sc.const(np.array([[2.0, -1.0], [0.5, 3.0]]))
    y = sc.concat([(a @ x).sin(), x.gather([1, 0])])
    return sc.tup(y, y.sum())

  from scaly.codegen import render_c_source

  src = tmp_path / "f.c"
  lib_path = tmp_path / ("libf.dylib" if sys.platform == "darwin" else "libf.so")
  src.write_text(render_c_source(f))
  cmd = [*cc, "-dynamiclib" if sys.platform == "darwin" else "-shared", "-fPIC", str(src), "-lm", "-o", str(lib_path)]
  subprocess.run(cmd, check=True)

  lib = ctypes.CDLL(str(lib_path))
  assert not hasattr(lib, "f_sz_w") and not hasattr(lib, "f_alloc_mem")

  c_double_p = ctypes.POINTER(ctypes.c_double)
  lib.f_abi.argtypes = [ctypes.POINTER(c_double_p), ctypes.POINTER(c_double_p), ctypes.c_void_p]
  lib.f_abi.restype = ctypes.c_int

  xv = np.array([0.25, -0.75])
  x_buf = (ctypes.c_double * 2)(*xv)
  y_buf = (ctypes.c_double * 4)()
  s_buf = (ctypes.c_double * 1)()
  args = (c_double_p * 1)(ctypes.cast(x_buf, c_double_p))
  res = (c_double_p * 2)(ctypes.cast(y_buf, c_double_p), ctypes.cast(s_buf, c_double_p))

  assert lib.f_abi(args, res, None) == 0
  expected = np.concatenate([np.sin(np.array([[2.0, -1.0], [0.5, 3.0]]) @ xv), xv[[1, 0]]])
  np.testing.assert_allclose(np.array(y_buf), expected)
  np.testing.assert_allclose(np.array(s_buf), expected.sum())

  assert lib.f_abi(None, res, None) == 1
  assert lib.f_abi(args, res, None) == 0
  bad_res = (c_double_p * 2)(c_double_p(), ctypes.cast(s_buf, c_double_p))
  assert lib.f_abi(args, bad_res, None) == 3
  bad_args = (c_double_p * 1)(c_double_p())
  assert lib.f_abi(bad_args, res, None) == 4


def test_entry_refuses_a_null_workspace_it_needs(tmp_path) -> None:
  cc = c_compiler()

  @sc.function
  def product(A: Annotated[sc.MatrixXd, (40, 40)], B: Annotated[sc.MatrixXd, (40, 40)]):
    return (A @ B).block()

  @sc.function("spilled")
  def f(inputs: sc.Tup[Annotated[sc.MatrixXd, (40, 40), "A"], Annotated[sc.MatrixXd, (40, 40), "B"]]) -> Annotated[sc.AnyTensor, "out0"]:
    A, B = inputs
    return (product(A, B) + product(B, A)).sum()

  from scaly.codegen import render_c_module

  module = render_c_module(f, frame_budget=8192)
  assert module.workspace_size > 0
  src = tmp_path / module.source_name
  lib_path = tmp_path / ("libspilled.dylib" if sys.platform == "darwin" else "libspilled.so")
  src.write_text(module.source)
  (tmp_path / module.header_name).write_text(module.header)
  subprocess.run([*cc, "-dynamiclib" if sys.platform == "darwin" else "-shared", "-fPIC", str(src), "-lm", "-o", str(lib_path)], check=True)

  lib = ctypes.CDLL(str(lib_path))
  c_double_p = ctypes.POINTER(ctypes.c_double)
  lib.spilled_abi.argtypes = [ctypes.POINTER(c_double_p), ctypes.POINTER(c_double_p), ctypes.c_void_p]
  lib.spilled_abi.restype = ctypes.c_int
  rng = np.random.default_rng(0)
  a, b = rng.standard_normal(1600), rng.standard_normal(1600)
  a_buf, b_buf, out_buf = (ctypes.c_double * 1600)(*a), (ctypes.c_double * 1600)(*b), (ctypes.c_double * 1)()
  scratch = np.empty(module.workspace_size + 63, dtype=np.uint8)
  workspace = ctypes.c_void_p((scratch.ctypes.data + 63) & ~63)
  args = (c_double_p * 2)(ctypes.cast(a_buf, c_double_p), ctypes.cast(b_buf, c_double_p))
  res = (c_double_p * 1)(ctypes.cast(out_buf, c_double_p))

  assert lib.spilled_abi(args, res, None) == 2
  assert lib.spilled_abi(args, res, workspace) == 0
  A, B = a.reshape(40, 40), b.reshape(40, 40)
  np.testing.assert_allclose(out_buf[0], (A @ B + B @ A).sum(), rtol=1e-12)


@pytest.mark.parametrize("casadi", [False, True])
def test_debug_entry_checks_buffer_ranges(tmp_path, casadi: bool) -> None:
  @sc.function
  def separated(
    x: Annotated[sc.VectorXd, 9000], y: Annotated[sc.VectorXd, 9000]
  ) -> sc.Tup[Annotated[sc.Vector2d, "out1"], Annotated[sc.Vector2d, "out2"]]:
    temp = (x + y).sin().block()
    return sc.tup(sc.stack([temp.sum(), temp.max()]), sc.stack([temp.min(), sc.sumsqr(temp)]))

  from scaly.codegen import render_c_module

  module = render_c_module(separated, casadi=casadi, dialect="c", vector_width=1, frame_budget=8192)
  assert module.workspace_size
  source = tmp_path / module.source_name
  source.write_text(module.source)
  (tmp_path / module.header_name).write_text(module.header)
  entry = "separated(arg, res, NULL, &workspace, 0)" if casadi else "separated_abi(arg, res, &workspace)"
  pointee = "double" if casadi else "void"
  abort_handler = "" if casadi else "static void on_abort(int status) { (void)status; _Exit(42); }"
  typed_call = (
    ""
    if casadi
    else """
  if (argc > 1) {
    static separated_x_t x;
    static separated_y_t y;
    static union { separated_out1_t first; separated_out2_t second; } outputs;
    signal(SIGABRT, on_abort);
    separated(&x, &y, &outputs.first, &outputs.second, &workspace);
  }"""
  )
  main = tmp_path / "main.c"
  main.write_text(f"""#include "separated.h"
#include <assert.h>
#include <math.h>
#include <signal.h>
#include <stdlib.h>

{abort_handler}
int main(int argc, char** argv) {{
  (void)argc;
  (void)argv;
  static separated_workspace_t workspace;
  static double values[9001] = {{1.0}};
  double output[4] = {{0}};
  const {pointee}* arg[] = {{values, values + 1}};
  {pointee}* res[] = {{output, output + 2}};
  assert({entry} == SCALY_SUCCESS);
  assert(fabs(output[0] - sin(1.0)) < 1e-12);
  assert(fabs(output[3] - sin(1.0) * sin(1.0)) < 1e-12);

  res[0] = values + 8999;
  assert({entry} == SCALY_ERR_OVERLAP);
  res[0] = output;
  res[1] = output + 1;
  assert({entry} == SCALY_ERR_OVERLAP);
  res[1] = workspace.f64 + 1;
  assert({entry} == SCALY_ERR_OVERLAP);
  res[1] = output + 2;
  arg[1] = workspace.f64;
  assert({entry} == SCALY_ERR_OVERLAP);
  {typed_call}
  return 0;
}}
""")
  exe = tmp_path / "check_buffers"
  subprocess.run(
    [*c_compiler(), "-std=c99", "-Wall", "-Wextra", "-Werror", "-DSCALY_DEBUG_BUFFERS", str(main), str(source), "-lm", "-o", str(exe)], check=True
  )
  subprocess.run([str(exe)], check=True)
  if not casadi:
    assert subprocess.run([str(exe), "typed"]).returncode == 42


def test_c_source_column_slice_is_not_contiguous(tmp_path) -> None:
  cc = c_compiler()

  @sc.function("g")
  def f(
    inputs: sc.Tup[Annotated[sc.MatrixXd, (5, 7), "x"], Annotated[sc.DenseTensor, sc.TensorType((5, 1, 7)), "y"]],
  ) -> sc.Tup[Annotated[sc.AnyTensor, "col1"], Annotated[sc.AnyTensor, "row2"], Annotated[sc.AnyTensor, "row2d"]]:
    x, y = inputs
    return sc.tup(x[:, 1], x[2, :], y[:, 0, :])

  from scaly.codegen import render_c_source

  src = tmp_path / "g.c"
  lib_path = tmp_path / ("libg.dylib" if sys.platform == "darwin" else "libg.so")
  src.write_text(render_c_source(f))
  cmd = [*cc, "-dynamiclib" if sys.platform == "darwin" else "-shared", "-fPIC", str(src), "-lm", "-o", str(lib_path)]
  subprocess.run(cmd, check=True)

  lib = ctypes.CDLL(str(lib_path))
  c_double_p = ctypes.POINTER(ctypes.c_double)
  lib.g_abi.argtypes = [ctypes.POINTER(c_double_p), ctypes.POINTER(c_double_p), ctypes.c_void_p]
  lib.g_abi.restype = ctypes.c_int

  xv = np.arange(35, dtype=np.float64).reshape(5, 7)
  yv = np.arange(35, dtype=np.float64).reshape(5, 1, 7) + 100.0
  x_buf = (ctypes.c_double * 35)(*xv.reshape(-1))
  y_buf = (ctypes.c_double * 35)(*yv.reshape(-1))
  col1_buf = (ctypes.c_double * 5)()
  row2_buf = (ctypes.c_double * 7)()
  row2d_buf = (ctypes.c_double * 35)()
  args = (c_double_p * 2)(ctypes.cast(x_buf, c_double_p), ctypes.cast(y_buf, c_double_p))
  res = (c_double_p * 3)(ctypes.cast(col1_buf, c_double_p), ctypes.cast(row2_buf, c_double_p), ctypes.cast(row2d_buf, c_double_p))
  assert lib.g_abi(args, res, None) == 0
  np.testing.assert_allclose(np.array(col1_buf), xv[:, 1])
  np.testing.assert_allclose(np.array(row2_buf), xv[2, :])
  np.testing.assert_allclose(np.array(row2d_buf).reshape(5, 7), yv[:, 0, :])


def test_c_source_lowers_call_nodes_through_internal_raw_function(tmp_path) -> None:
  cc = c_compiler()

  @sc.function
  def inner(x: sc.Vector2d) -> sc.Tup[Annotated[sc.AnyTensor, "sq"], Annotated[sc.AnyTensor, "sum"]]:
    return sc.tup(x * x, x.sum())

  @sc.function
  def outer(z: sc.Vector2d) -> Annotated[sc.AnyTensor, "y"]:
    inner_sq, inner_sum = inner(z + 1.0)
    return inner_sq + inner_sum

  from scaly.codegen import render_c_source

  src = tmp_path / "outer.c"
  lib_path = tmp_path / ("libouter.dylib" if sys.platform == "darwin" else "libouter.so")
  source = render_c_source(outer)
  assert source.index("void inner_raw(") < source.index("void outer(")
  src.write_text(source)
  cmd = [*cc, "-dynamiclib" if sys.platform == "darwin" else "-shared", "-fPIC", str(src), "-lm", "-o", str(lib_path)]
  subprocess.run(cmd, check=True)

  lib = ctypes.CDLL(str(lib_path))
  c_double_p = ctypes.POINTER(ctypes.c_double)
  lib.outer_abi.argtypes = [ctypes.POINTER(c_double_p), ctypes.POINTER(c_double_p), ctypes.c_void_p]
  lib.outer_abi.restype = ctypes.c_int

  zv = np.array([0.25, -0.75])
  z_buf = (ctypes.c_double * 2)(*zv)
  y_buf = (ctypes.c_double * 2)()
  args = (c_double_p * 1)(ctypes.cast(z_buf, c_double_p))
  res = (c_double_p * 1)(ctypes.cast(y_buf, c_double_p))

  assert lib.outer_abi(args, res, None) == 0
  actual = zv + 1.0
  np.testing.assert_allclose(np.array(y_buf), actual * actual + actual.sum())


def test_c_header_typed_buffers_compile_and_run_from_c(tmp_path) -> None:
  """A C11 caller: the workspace is a struct it owns, and every buffer type is 16-byte aligned."""
  cc = c_compiler()

  @sc.function
  def f(x: sc.Vector3d) -> sc.Tup[Annotated[sc.AnyTensor, "y"], Annotated[sc.AnyTensor, "s"]]:
    return sc.tup(x.sin() + 2.0, x.sum())

  from scaly.codegen import render_c_module

  module = render_c_module(f)
  assert module.header_name == "f.h"
  assert module.source_name == "f.c"
  assert '#include "f.h"' in module.source
  (tmp_path / module.header_name).write_text(module.header)
  source = tmp_path / module.source_name
  source.write_text(module.source)
  main = tmp_path / "main.c"
  exe = tmp_path / "main"
  main.write_text(
    """
#include <math.h>
#include <stdalign.h>
#include "f.h"

_Static_assert(alignof(f_x_t) == 16, "aligned");
_Static_assert(sizeof(f_workspace_t) == 1, "no scratch");
_Static_assert(sizeof(((f_x_t*)0)->data) == 3 * sizeof(double), "three doubles");

int main(void) {
  static f_workspace_t workspace;
  f_x_t x = {{0.25, -0.75, 1.5}};
  f_y_t y = {{0}};
  f_s_t s = {{0}};
  int err = f_call(&x, &y, &s, &workspace);
  if (err) return err;
  if (fabs(y.data[0] - (sin(0.25) + 2.0)) > 1e-12) return 10;
  if (fabs(y.data[2] - (sin(1.5) + 2.0)) > 1e-12) return 11;
  if (fabs(s.data[0] - 1.0) > 1e-12) return 12;
  return f_call(&x, &y, &s, NULL);
}
"""
  )

  subprocess.run([*cc, "-std=c11", "-Wall", "-Wextra", "-Werror", str(main), str(source), "-lm", "-o", str(exe)], check=True)
  subprocess.run([str(exe)], check=True)


def test_c_header_typed_buffers_compile_and_run_from_cpp(tmp_path) -> None:
  cc, cxx = c_compiler(), cxx_compiler()

  @sc.function
  def nlp(x: sc.Vector2d) -> sc.Tup[Annotated[sc.AnyTensor, "f"], Annotated[sc.AnyTensor, "g"]]:
    return sc.tup(x[0] * x[0], x * x)

  hess = sc.lagrangian_hessian(nlp, "x", name="h")
  from scaly.codegen import render_c_module

  module = render_c_module(hess)
  assert "h_lam_f_t" in module.header
  assert "h_lam_g_t" in module.header
  assert "h_hess_gamma_x_x_t" in module.header
  (tmp_path / module.header_name).write_text(module.header)
  source = tmp_path / module.source_name
  source.write_text(module.source)
  cpp = tmp_path / "main.cpp"
  obj = tmp_path / "h.o"
  exe = tmp_path / "main"
  cpp.write_text(
    """
#include <cmath>
#include "h.h"

static_assert(alignof(h_x_t) == 16, "aligned");

int main() {
  h_x_t x = {{2.0, 3.0}};
  h_lam_f_t lam_f = {{1.5}};
  h_lam_g_t lam_g = {{0.25, -0.5}};
  h_hess_gamma_x_x_t hess = {};
  h_workspace_t workspace;
  int err = h_call(&x, &lam_f, &lam_g, &hess, &workspace);
  if (err) return err;
  if (std::fabs(hess.data[0] - 3.5) > 1e-12) return 10;
  if (std::fabs(hess.data[1]) > 1e-12) return 11;
  if (std::fabs(hess.data[2]) > 1e-12) return 12;
  if (std::fabs(hess.data[3] + 1.0) > 1e-12) return 13;
  return 0;
}
"""
  )

  subprocess.run([*cc, "-c", str(source), "-o", str(obj)], check=True)
  subprocess.run([*cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", str(cpp), str(obj), "-lm", "-o", str(exe)], check=True)
  subprocess.run([str(exe)], check=True)


def test_scalarized_stores_coalesce_into_vector_accesses() -> None:
  from scaly.codegen.aot import render_c_source

  @sc.function("coalesced")
  def f(x: Annotated[sc.VectorXd, 7]) -> Annotated[sc.VectorXd, 7, "y"]:
    return (x * 2.0 + 1.0).scalar()

  source = render_c_source(f, vector_width=1)
  assert "*(double2*)(y) = (double2){" in source
  assert "*(double2*)(y + 4) = (double2){" in source
  assert "y[6] = " in source
  values = np.arange(7.0) + 0.5

  assert np.array_equal(f(values), values * 2.0 + 1.0)


def test_store_run_stays_scalar_when_not_contiguous_or_reading_its_own_target(tmp_path) -> None:
  from scaly.codegen.c import _render_raw_callee
  from scaly.ir import program as p
  from scaly.ir.program import ProgramOp
  from scaly.ir.types import dtypes
  from scaly.passes.program.coalesce_stores import coalesce_stores
  from scaly.passes.program.prepare_scalar import prepare_scalar_expressions

  x = p.buffer("x", dtypes.float64, (4,))
  y = p.buffer("y", dtypes.float64, (5,))

  def at(buf, i):
    return p.view(buf, [p.const_int(i)])

  body = [
    p.store(at(y, 0), p.load(at(x, 0))),
    p.store(at(y, 2), p.load(at(x, 2))),
    p.store(at(y, 3), p.load(at(y, 2))),
    p.store(at(y, 4), p.load(at(y, 3))),
  ]
  proc = p.proc("gaps", [x, y], body)
  optimized = prepare_scalar_expressions(coalesce_stores(p.program([proc]))).args[0]
  assert all(stmt.op != ProgramOp.STORE_PAIR for stmt in optimized.args[optimized.attrs["param_count"] :])
  source = "\n".join(_render_raw_callee(optimized))

  assert "double2" not in source
  assert "y[0] = x[0];" in source and "y[2] = x[2];" in source and "y[3] = y[2];" in source and "y[4] = y[3];" in source

  cc = c_compiler()
  src = tmp_path / "gaps.c"
  lib_path = tmp_path / ("libgaps.dylib" if sys.platform == "darwin" else "libgaps.so")
  src.write_text("#include <stddef.h>\n" + source + "\nvoid gaps_test(double* x, double* y) { gaps_raw(x, y); }\n")
  cmd = [*cc, "-dynamiclib" if sys.platform == "darwin" else "-shared", "-fPIC", str(src), "-o", str(lib_path)]
  subprocess.run(cmd, check=True)
  lib = ctypes.CDLL(str(lib_path))
  c_double_p = ctypes.POINTER(ctypes.c_double)
  lib.gaps_test.argtypes = [c_double_p, c_double_p]
  xv = (ctypes.c_double * 4)(1, 2, 3, 4)
  yv = (ctypes.c_double * 5)()
  lib.gaps_test(xv, yv)
  assert list(yv) == [1, 0, 3, 3, 3]
