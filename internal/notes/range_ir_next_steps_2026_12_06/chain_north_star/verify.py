"""Compare every handwritten packed Hessian entry with the saved sweep kernels."""

import argparse
import ctypes
import os
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SWEEP = Path(os.environ.get("SWEEP_DIR", HERE.parents[3] / "benchmarks/results/monday-2026-12-06/perf-study/sweep"))
CELL = Path("chain/repeat_1/chain/scaly_M9")
STEM = "chain_M9_N40_hess_lower"
NX, NZ, STEPS, STAGE_NNZ, NNZ = 45, 48, 40, 816, 32643
INPUTS = {"z": 1965, "p": 50, "lam_f": 1, "lam_g": 1845}
TOL = 1e-11


def expected_coordinates():
  stage = []
  for row in range(NZ):
    mass = row % 24 // 3
    first, last = max(0, mass - 3), min(7, mass + 3)
    if row < 24:
      cols = range(3 * first, row + 1)
    else:
      cols = [*range(3 * first, 3 * (last + 1)), *range(24 + 3 * first, row + 1)]
    stage.extend((row, col) for col in cols)
  assert len(stage) == STAGE_NNZ
  coords = [(k * NZ + row, k * NZ + col) for k in range(STEPS) for row, col in stage]
  coords.extend((i, i) for i in range(STEPS * NZ + 21, STEPS * NZ + 24))
  return np.array(coords).T


def read_layout(route, coords):
  header = (SWEEP / route / CELL / f"{STEM}.h").read_text()
  for axis, expected in zip(("rows", "cols"), coords, strict=True):
    match = re.search(rf"{STEM}_sphess_gamma_z_z_{axis}\[{NNZ}\] = \{{([^}}]+)\}}", header)
    assert match, f"Missing {route} {axis}"
    np.testing.assert_array_equal(np.fromstring(match[1], dtype=int, sep=","), expected)
  return int(re.search(rf"#define {STEM}_WORKSPACE_BYTES (\d+)", header)[1])


def cases():
  nominal = {name: np.fromfile(SWEEP / "default" / CELL / f"sample_{name}.bin") for name in INPUTS}
  for name, size in INPUTS.items():
    assert nominal[name].shape == (size,), name
    np.testing.assert_array_equal(nominal[name], np.fromfile(SWEEP / "range" / CELL / f"sample_{name}.bin"))
  yield "nominal", nominal
  for seed in (17, 28, 39):
    rng = np.random.default_rng(seed)
    yield f"seed {seed}", {
      "z": nominal["z"] + rng.normal(0, 0.08, INPUTS["z"]),
      "p": nominal["p"] * rng.uniform(0.75, 1.25, INPUTS["p"]) + np.r_[rng.normal(0, 0.05, NX), np.zeros(5)],
      "lam_f": rng.normal(size=1),
      "lam_g": rng.normal(size=INPUTS["lam_g"]),
    }
  yield "cost only", {**nominal, "lam_g": np.zeros(INPUTS["lam_g"])}


def evaluate(lib, kernel, workspace_bytes, inputs):
  function = getattr(lib, f"chain_m9_{kernel}_abi")
  function.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p)
  function.restype = ctypes.c_int
  args = (ctypes.c_void_p * len(INPUTS))(*(inputs[name].ctypes.data for name in INPUTS))
  buffer = np.full(NNZ + 4, np.nan)
  buffer[[0, 1, -2, -1]] = (-31.0, 37.0, 41.0, -43.0)
  out = buffer[2:-2]
  result = (ctypes.c_void_p * 1)(out.ctypes.data)
  work_buffer = ctypes.create_string_buffer(workspace_bytes + 63) if workspace_bytes else None
  workspace = (ctypes.addressof(work_buffer) + 63) & ~63 if work_buffer is not None else None
  assert function(args, result, workspace) == 0, kernel
  np.testing.assert_array_equal(buffer[[0, 1, -2, -1]], (-31.0, 37.0, 41.0, -43.0))
  assert np.isfinite(out).all(), f"{kernel} left non-finite entries"
  return out


def errors(out, reference, coords, label):
  absolute = np.abs(out - reference)
  relative = np.divide(absolute, np.abs(reference), out=np.zeros_like(absolute), where=reference != 0)
  relative[(reference == 0) & (absolute != 0)] = np.inf
  i = absolute.argmax()
  assert absolute[i] < TOL, (
    f"{label} absolute error {absolute[i]:.3e} at packed offset {i} ({tuple(coords[:, i])}). "
    f"Got {out[i]:.17g}, expected {reference[i]:.17g}"
  )
  scale = np.max(np.abs(reference))
  relative_inf = absolute[i] / scale if scale else relative.max()
  assert relative_inf < TOL, f"{label} relative infinity-norm error {relative_inf:.3e}"
  assert np.all(absolute[reference == 0] == 0), f"{label} differs at an exact zero"
  return absolute[i], relative_inf, relative.max(), np.count_nonzero(relative >= TOL)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--strict-pointwise", action="store_true", help="Require the unscaled relative tolerance at each entry.")
  options = parser.parse_args()
  coords = expected_coordinates()
  workspace = {route: read_layout(route, coords) for route in ("default", "range")}
  lib = ctypes.CDLL(str(HERE / "build/libchain_verify.so"))
  strict_failures = []
  print("case       kernel     max absolute  relative inf.  max pointwise    >= 1e-11")
  for case, inputs in cases():
    reference = evaluate(lib, "default", workspace["default"], inputs)
    if case == "nominal":
      dense = np.memmap(SWEEP / "default" / CELL / "expected_dense.bin", shape=(INPUTS["z"],) * 2, dtype=np.float64, mode="r")
      np.testing.assert_allclose(reference, dense[tuple(coords)], rtol=1e-9, atol=1e-9)
    for kernel in ("tier1", "tier2", "range"):
      out = evaluate(lib, kernel, workspace.get(kernel, 0), inputs)
      absolute, relative, pointwise, count = errors(out, reference, coords, f"{case}/{kernel}")
      print(f"{case:10s} {kernel:10s} {absolute:12.6e}  {relative:12.6e}  {pointwise:12.6e}  {count:6d}")
      if count and kernel != "range":
        strict_failures.append(f"{case}/{kernel} ({count} entries)")
  if options.strict_pointwise and strict_failures:
    raise SystemExit("Unscaled pointwise relative error exceeds tolerance for " + ", ".join(strict_failures))


if __name__ == "__main__":
  main()
