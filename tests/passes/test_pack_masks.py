"""Packing Range IR multiplier palettes into bits preserves their floating-point products."""

from __future__ import annotations

from typing import Annotated
import ctypes
import subprocess

import numpy as np
import pytest

import scaly as sc

from scaly.ir.program import ProgramOp, walk_program
from scaly.codegen.c import _includes, _render_raw_callee
from scaly.passes.range import lower_function
from tests.compilers import c_compiler

DIRECTIONS, STAGES, ENTRIES = 7, 9, 5  # positions = 45, not a multiple of 8, so the split loop has a tail


def _masks(seed: int, count: int = 2, stages: int = STAGES) -> list[np.ndarray]:
  """Irregular 0/1 masks: each entry belongs to at most one direction, as a coloring seed's do."""
  rng = np.random.default_rng(seed)
  owner = rng.integers(-1, DIRECTIONS, size=(count, stages * ENTRIES))
  return [(np.arange(DIRECTIONS)[:, None] == owner[c][None, :]).astype(np.float64) for c in range(count)]


def _lowered_masks(masks, vector_width):
  stages = masks[0].shape[1] // ENTRIES
  positions = stages * ENTRIES

  @sc.function("kernel")
  def kernel(x: Annotated[sc.VectorXd, len(masks) * positions]):
    terms = [
      sc.const(mask.reshape(DIRECTIONS, stages, ENTRIES)) * x[c * positions : (c + 1) * positions].reshape((stages, ENTRIES))
      for c, mask in enumerate(masks)
    ]
    return sum(terms[1:], terms[0]).block()

  return lower_function(kernel, vector_width=vector_width)


def _assert_identical(result: np.ndarray, expected: np.ndarray) -> None:
  """Equal as IEEE values, signed zeros and NaNs included.

  A NaN's sign is left out: it depends on which operand of an addition the CPU propagates.
  """
  np.testing.assert_array_equal(result, expected)
  number = ~np.isnan(expected)
  np.testing.assert_array_equal(np.signbit(result[number]), np.signbit(expected[number]))


def _reference(masks: list[np.ndarray], x: np.ndarray) -> np.ndarray:
  positions = masks[0].shape[1]
  with np.errstate(invalid="ignore"):
    terms = [mask * x[c * positions : (c + 1) * positions][None, :] for c, mask in enumerate(masks)]
  return sum(terms[1:], terms[0]).reshape(-1)  # starting from 0 would turn -0.0 into +0.0


def _run(prog, tmp_path, lanes: int, x: np.ndarray, out_size: int) -> np.ndarray:
  source = "\n".join([*_includes(dialect="gnu", prog=prog), *_render_raw_callee(prog.args[0], dialect="gnu")])
  layout = prog.args[0].attrs.get("workspace_layout", ())
  scratch = " ".join(f"static {dtype.c_type} w{i}[{count}];" for i, (dtype, count) in enumerate(layout))
  args = ", ".join(["x", "y", *(f"w{i}" for i in range(len(layout)))])
  source += f"\nvoid run(double *x, double *y) {{ {scratch} kernel_raw({args}); }}\n"
  path, library = tmp_path / f"kernel{lanes}.c", tmp_path / f"kernel{lanes}.so"
  path.write_text(source)
  subprocess.run(
    [
      *c_compiler(),
      "-shared",
      "-fPIC",
      "-O3",
      "-march=native",
      "-fno-math-errno",
      "-std=c99",
      f"-DSCALY_VECTOR_WIDTH={lanes}",
      str(path),
      "-lm",
      "-o",
      str(library),
    ],
    check=True,
    capture_output=True,
  )
  run = ctypes.CDLL(str(library)).run
  run.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
  x = np.ascontiguousarray(x, dtype=np.float64)
  y = np.full(out_size, 8765.0)
  run(x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
  return y


@pytest.mark.parametrize("lanes", [1, 2, 4, 8])
def test_split_loop_matches_numpy_at_every_lane_width(tmp_path, lanes):
  masks = _masks(lanes)
  prog = _lowered_masks(masks, vector_width="auto")
  assert any(n.op == ProgramOp.BIT_SELECT for n in walk_program(prog))
  assert any(
    n.op == ProgramOp.FOR and "vector_helper" in n.attrs and any(m.op == ProgramOp.BIT_SELECT for m in walk_program(n)) for n in walk_program(prog)
  )
  x = np.random.default_rng(10 + lanes).normal(size=2 * STAGES * ENTRIES)
  expected = _reference(masks, x)
  result = _run(prog, tmp_path, lanes, x, expected.size)
  _assert_identical(result, expected)


def test_masks_with_the_same_lane_bits_share_one_bit_vector():
  prog = _lowered_masks(_masks(5), vector_width="auto")
  source = "\n".join(_render_raw_callee(prog.args[0], dialect="gnu"))
  # Both masks test the same lane bits, so each helper builds the bit vector once.
  packed_helpers = [n for n in walk_program(prog) if "vector_helper" in n.attrs and any(a.op == ProgramOp.BIT_SELECT for a in walk_program(n))]
  assert packed_helpers and source.count("_vec_i64 kb;") == len(packed_helpers) and "kb_2" not in source


def test_scalar_rendering_matches_numpy(tmp_path):
  masks = _masks(21)
  prog = _lowered_masks(masks, vector_width=1)
  assert any(n.op == ProgramOp.BIT_SELECT for n in walk_program(prog))
  assert not any(n.op == ProgramOp.FOR and "vector_helper" in n.attrs for n in walk_program(prog))
  x = np.random.default_rng(22).normal(size=2 * STAGES * ENTRIES)
  expected = _reference(masks, x)
  _assert_identical(_run(prog, tmp_path, 1, x, expected.size), expected)


@pytest.mark.parametrize("stages", [1, 8], ids=["tail_only", "no_tail"])
@pytest.mark.parametrize("lanes", [1, 4])
def test_small_tables_are_packed_and_match_numpy(tmp_path, stages, lanes):
  # 5 positions leave no full block of eight; 40 positions leave no tail.
  masks = _masks(30 + stages, stages=stages)
  prog = _lowered_masks(masks, vector_width="auto")
  assert any(n.op == ProgramOp.BIT_SELECT for n in walk_program(prog))
  x = np.random.default_rng(40 + stages).normal(size=2 * stages * ENTRIES)
  expected = _reference(masks, x)
  _assert_identical(_run(prog, tmp_path, lanes, x, expected.size), expected)


@pytest.mark.parametrize("lanes", ["scalar", 1, 2, 4, 8])
def test_packed_mask_products_match_ieee_for_nonfinite_and_negative_values(tmp_path, lanes):
  masks = _masks(50)
  prog = _lowered_masks(masks, vector_width=1 if lanes == "scalar" else "auto")
  lanes = 1 if lanes == "scalar" else lanes
  x = -np.abs(np.random.default_rng(51).normal(size=2 * STAGES * ENTRIES))  # 0 * -x would be -0.0
  x[::7], x[3::11] = np.inf, np.nan
  expected = _reference(masks, x)
  nonfinite = ~np.isfinite(x.reshape(len(masks), -1))
  cleared = np.any((np.asarray(masks) == 0) & nonfinite[:, None, :], axis=0)
  assert cleared.any() and np.isnan(expected.reshape(cleared.shape)[cleared]).all()
  assert np.any((expected == 0) & np.signbit(expected))
  _assert_identical(_run(prog, tmp_path, lanes, x, expected.size), expected)
  assert any(n.op == ProgramOp.BIT_SELECT for n in walk_program(prog))


def test_empty_reverse_matches_numpy():
  @sc.function
  def empty_reverse(x: Annotated[sc.MatrixXd, (2, 0)]) -> Annotated[sc.AnyTensor, "dx"]:
    return sc.vjp((x.sin(),), (x,), (sc.const(np.empty((2, 0))),))[0]

  x = np.empty((2, 0))
  result = empty_reverse(x)
  np.testing.assert_array_equal(result, np.cos(x) * np.empty((2, 0)))
