from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from scaly import TensorType
from scaly.ir.layout import DenseLayout


def check_dense_reference(
  compact,
  rows,
  cols,
  expected,
  shape: tuple[int, int],
  *,
  label: str,
  layout: str = "full",
) -> None:
  """Compare a compact result with a dense reference at the pattern's coordinates.

  ``full`` checks every position in the matrix, which also catches a nonzero reference entry
  omitted by the pattern. A triangular Hessian intentionally omits the reflected half, so
  ``lower`` and ``upper`` compare every position in the selected triangle and treat a missing
  coordinate as zero.
  """
  expected = np.asarray(expected, dtype=np.float64).reshape(-1)
  if expected.size != shape[0] * shape[1]:
    raise RuntimeError(f"{label}: expected dense {shape}, got {expected.shape}")
  n_rows, n_cols = shape
  for row in range(n_rows):
    if np.isnan(expected[row * n_cols : (row + 1) * n_cols]).any():
      raise RuntimeError(f"{label}: reference contains NaN - fix the sample inputs before benchmarking")
  compact = np.asarray(compact, dtype=np.float64).reshape(-1)
  rows = np.asarray(rows, dtype=np.int64).reshape(-1)
  cols = np.asarray(cols, dtype=np.int64).reshape(-1)
  if compact.size != rows.size or rows.size != cols.size:
    raise RuntimeError(f"{label}: compact result has {compact.size} values for {rows.size} coordinates")
  if layout not in {"full", "lower", "upper"}:
    raise ValueError(f"{label}: unsupported dense-reference layout {layout!r}")
  if np.any(rows < 0) or np.any(rows >= shape[0]) or np.any(cols < 0) or np.any(cols >= shape[1]):
    raise RuntimeError(f"{label}: compact pattern contains a coordinate outside {shape}")
  if layout == "lower" and np.any(rows < cols):
    raise RuntimeError(f"{label}: lower layout contains an upper-triangle coordinate")
  if layout == "upper" and np.any(rows > cols):
    raise RuntimeError(f"{label}: upper layout contains a lower-triangle coordinate")
  flat = rows * shape[1] + cols
  if np.unique(flat).size != flat.size:
    raise RuntimeError(f"{label}: compact pattern contains duplicate coordinates")
  entries = sorted(
    ((int(row), int(col), float(value)) for row, col, value in zip(rows, cols, compact, strict=True)),
    key=lambda entry: (entry[0], entry[1]),
  )
  cursor = 0

  def check_value(row: int, col: int, got: float, want: float) -> None:
    matches = np.isclose(got, want, atol=1e-9, rtol=1e-9)
    matches |= got == want  # inf == inf must pass without producing NaN in a diff
    matches |= np.isnan(got) & np.isnan(want)
    if not matches:
      raise RuntimeError(f"{label}: dense[{row},{col}]={got:.17g}, expected {want:.17g}")

  def check_zero_run(row: int, start: int, stop: int) -> None:
    if start >= stop:
      return
    expected_run = expected[row * n_cols + start : row * n_cols + stop]
    matches = np.isclose(expected_run, 0.0, atol=1e-9, rtol=1e-9)
    matches |= expected_run == 0.0  # exact zero also covers signed zero
    if not np.all(matches):
      bad = int(np.flatnonzero(~matches)[0])
      col = start + bad
      raise RuntimeError(f"{label}: dense[{row},{col}]=0, expected {expected[row * n_cols + col]:.17g}")

  for row in range(n_rows):
    if layout == "lower":
      start, stop = 0, min(row + 1, n_cols)
    elif layout == "upper":
      start, stop = row, n_cols
    else:
      start, stop = 0, n_cols
    col = start
    while cursor < len(entries) and entries[cursor][0] == row:
      _, entry_col, entry_value = entries[cursor]
      check_zero_run(row, col, entry_col)
      check_value(row, entry_col, entry_value, expected[row * n_cols + entry_col])
      col = entry_col + 1
      cursor += 1
    check_zero_run(row, col, stop)
  if cursor != len(entries):
    raise RuntimeError(f"{label}: compact pattern contains a coordinate outside the selected {layout} region")


@dataclass(frozen=True)
class DenseReference:
  """Check one compact derivative result against a dense reference."""

  expected: np.ndarray
  rows: np.ndarray
  cols: np.ndarray
  shape: tuple[int, int]
  label: str
  layout: str

  def __call__(self, index: int, outputs: tuple[np.ndarray, ...]) -> None:
    (result,) = outputs
    check_dense_reference(result, self.rows, self.cols, self.expected, self.shape, label=self.label, layout=self.layout)


def write_inputs(
  out_dir: Path, inputs: tuple[tuple[str, TensorType], ...], samples: tuple[tuple[np.ndarray, ...], ...]
) -> tuple[list[tuple[Path, ...]], list[str]]:
  """Write one file per input leaf and hash their bytes in ABI order for each sample."""
  if not samples:
    raise ValueError("a problem needs at least one input set")
  paths, hashes = [], []
  for index, sample in enumerate(samples):
    files = []
    digest = hashlib.sha256()
    for leaf, ((name, type_), value) in enumerate(zip(inputs, sample, strict=True)):
      array = np.asarray(value, dtype=type_.dtype.numpy())
      if array.size != type_.storage_size:
        raise ValueError(f"input {name!r} has {array.size} values, expected {type_.storage_size}")
      data = array.tobytes()
      path = out_dir / f"sample_{index}_{leaf}_{name}.bin"
      path.write_bytes(data)
      files.append(path)
      digest.update(data)
    paths.append(tuple(files))
    hashes.append(digest.hexdigest())
  return paths, hashes


def read_outputs(path: Path, info: dict) -> tuple[np.ndarray, ...]:
  """Read the requested result leaves, with compact sparse values in their declared order."""
  values = []
  with path.open("rb") as file:
    for index, type_ in info["outputs"].items():
      array = np.fromfile(file, dtype=type_.dtype.numpy(), count=type_.storage_size)
      layout = info.get("output_layouts", {}).get(index)
      values.append(layout.dense_array(array, type_.shape) if isinstance(layout, DenseLayout) else array.reshape(type_.storage_shape))
    if file.read(1):
      raise RuntimeError(f"{path.name} contains extra output bytes")
  return tuple(values)
