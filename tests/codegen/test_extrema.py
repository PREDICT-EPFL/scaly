"""Extrema and selects preserve floating-point semantics in generated C."""

from typing import Annotated
import numpy as np
import pytest

import scaly as sc
from scaly.codegen import aot, render_c_source
from scaly.ir.program import ProgramOp, RangeKind, walk_program
from tests.codegen.test_float32 import _run_raw


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_nested_extrema_source_grows_linearly(dtype):
  sizes = []
  for depth in (4, 12):

    @sc.function
    def f(x: Annotated[sc.AnyTensor, sc.arg("x", depth)]) -> Annotated[sc.AnyTensor, "y"]:
      x = sc.cast(x, dtype)
      y = x[0]
      for i in range(1, depth):
        y = (sc.maximum if i % 2 else sc.minimum)(y, x[i])
      return sc.cast(y, "float64").scalar()

    source = render_c_source(f)
    sizes.append(len(source))
    point = np.linspace(-2.0, 3.0, depth).astype(dtype)
    expected = point[0]
    for i in range(1, depth):
      expected = (np.maximum if i % 2 else np.minimum)(expected, point[i])
    np.testing.assert_equal(f(point.astype(float)), expected)
  assert sizes[1] < 4 * sizes[0]
  assert sizes[1] < 10000


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_extremum_operands_appear_once_in_scalar_source(dtype):
  @sc.function
  def f(x: sc.Vector2d) -> Annotated[sc.AnyTensor, "y"]:
    x = sc.cast(x, dtype)
    return sc.cast(sc.maximum(x[0].sin(), x[1].cos()), "float64").scalar()

  source = render_c_source(f)
  suffix = "f" if dtype == "float32" else ""
  assert source.count(f"sin{suffix}(") == 1
  assert source.count(f"cos{suffix}(") == 1


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("dtype", [sc.dtypes.float32, sc.dtypes.float64])
def test_vector_select_preserves_operand_bits(tmp_path, dialect, dtype):
  shape = sc.TensorType((19,), dtype)
  suffix = "_f32" if dtype == sc.dtypes.float32 else ""
  mask_type = f"lanes_4_4_4_4{suffix}_vec_i{dtype.bits}"

  @sc.function
  def select(
    flag: Annotated[sc.DenseTensor, shape, mask_type],
    x: Annotated[sc.DenseTensor, shape],
    y: Annotated[sc.DenseTensor, shape],
  ):
    return sc.where((flag > 0) & (flag < 2), x, y).block()

  flag = np.resize(np.array([-1, 1, 1, np.nan, 1, -1, np.inf, 0], dtype=dtype.numpy()), 19)
  x = np.resize(np.array([np.nan, -0.0, 0.0, 8.0], dtype=dtype.numpy()), 19)
  y = np.resize(np.array([0.0, np.nan, np.nan, -0.0], dtype=dtype.numpy()), 19)
  bits = f"uint{dtype.bits}"
  y.view(bits)[np.isnan(y)] |= 1

  scalar, vector = np.empty_like(x), np.empty_like(x)
  for lanes, out in ((1, scalar), (4, vector)):
    program = aot.lower_function(select, vector_width=lanes)
    assert any(n.op == ProgramOp.FOR and n.args[0].attrs["kind"] == RangeKind.VECTOR for n in walk_program(program)) == (lanes > 1)
    directory = tmp_path / str(lanes)
    directory.mkdir()
    _run_raw(program, directory, [flag, x, y], [out], dialect=dialect)
  np.testing.assert_array_equal(scalar.view(bits), np.where((flag > 0) & (flag < 2), x, y).view(bits))
  np.testing.assert_array_equal(vector.view(bits), scalar.view(bits))
