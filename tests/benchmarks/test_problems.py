"""Run registered Functions through the same wrapper as the derivative sweeps."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import os
from pathlib import Path
import pickle
import subprocess
import sys
from typing import Annotated

import numpy as np
import pytest

import scaly as sc
from benchmarks.harness import sweep
from benchmarks.harness.correctness import DenseReference, read_outputs


@sc.function("harness_toy")
def toy(x: Annotated[sc.Vector3d, "lam_f"], y: Annotated[sc.DenseTensor, sc.TensorType((3,), sc.dtypes.int32), "lam:f"]):
  return x * sc.cast(y, sc.dtypes.float64) + x.sin(), y.sum()


X, Y = np.array([0.5, -1.0, 2.0]), np.array([2, 1, -3], dtype=np.int32)
SEQUENCE = ((X, Y), (2 * X, -Y))


def _build_toy(size: int, backend: str, out_dir: Path) -> dict:
  return sweep.function_kernel(toy, out_dir, build_ms=0.0)


def _sample_toy(size: int, info: dict):
  def check(index: int, outputs: tuple[np.ndarray, ...]) -> None:
    x, y = SEQUENCE[index]
    np.testing.assert_allclose(outputs[0], x * y + np.sin(x), rtol=1e-12)
    np.testing.assert_equal(outputs[1], y.sum(dtype=np.int32))
    assert outputs[1].dtype == np.int32

  return sweep.Sample(SEQUENCE[:size], check)


def _sample_wrong(size: int, info: dict):
  def check(index: int, outputs: tuple[np.ndarray, ...]) -> None:
    raise AssertionError("wrong result")

  return sweep.Sample(SEQUENCE[:size], check)


def _sample_jit(size: int, info: dict):
  cache = Path(os.environ["SCALY_CACHE_DIR"])
  assert cache.is_dir() and not list(cache.iterdir())
  toy(X, Y)
  assert list(cache.iterdir())
  return _sample_toy(size, info)


@pytest.fixture
def toy_problem(monkeypatch: pytest.MonkeyPatch):
  entry = sweep.Problem((1, 2), "N", ("scaly",), _build_toy, _sample_toy)
  monkeypatch.setitem(sweep.PROBLEMS, "toy", entry)
  return entry


def _run(problem: str, size: int, path: Path, *, codegen_timeout: float = 300):
  return sweep.run_cell(
    problem, size, "scaly", path, codegen_timeout=codegen_timeout, compile_timeout=180, max_source_mb=50, benchmark_min_time="0.01s"
  )


def test_a_new_problem_needs_no_wrapper_change(tmp_path: Path, toy_problem) -> None:
  (record,), _ = _run("toy", 1, tmp_path / "cell")
  assert record["runtime_status"] == "ok", record["note"]
  assert float(str(record["runtime_ns"])) > 0


def test_a_failing_check_keeps_the_timing_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, toy_problem) -> None:
  monkeypatch.setitem(sweep.PROBLEMS, "toy", replace(toy_problem, sample=_sample_wrong))
  cell = tmp_path / "cell"
  (record,), _ = _run("toy", 1, cell)
  assert record["runtime_status"] == "correctness_fail" and "wrong result" in str(record["note"])
  assert record["runtime_ns"] == ""
  assert (cell / "output_0.bin").is_file()
  assert not (cell / "run.log").exists()


@pytest.mark.parametrize(
  ("returncode", "stderr", "note"),
  [
    pytest.param(-11, "", "exited -11", id="crash"),
    pytest.param(1, "nonzero ABI status", "nonzero ABI status", id="abi-status"),
    pytest.param(None, "", "timed out", id="timeout"),
  ],
)
def test_a_failed_output_run_is_a_runtime_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, toy_problem, returncode, stderr, note) -> None:
  run = subprocess.run

  def run_with_failed_outputs(command, *args, **kwargs):
    if command[1:] != ["--write-outputs"]:
      return run(command, *args, **kwargs)
    if returncode is None:
      raise subprocess.TimeoutExpired(command, kwargs["timeout"])
    return subprocess.CompletedProcess(command, returncode, stdout="", stderr=stderr)

  monkeypatch.setattr(subprocess, "run", run_with_failed_outputs)
  cell = tmp_path / "cell"
  (record,), _ = _run("toy", 1, cell, codegen_timeout=0)
  assert record["compile_status"] == "ok"
  assert record["runtime_status"] == "runtime_error" and note in str(record["note"])
  assert record["runtime_ns"] == ""
  assert not (cell / "run.log").exists()


def test_each_input_set_is_timed_and_recorded(tmp_path: Path, toy_problem) -> None:
  records, _ = _run("toy", 2, tmp_path / "cell")
  assert [row["runtime_status"] for row in records] == ["ok", "ok"], records
  assert [row["input_index"] for row in records] == [0, 1]
  assert [row["inputs_sha256"] for row in records] == [hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest() for x, y in SEQUENCE]


def test_chain_hessian_uses_the_sampler_bytes_and_checks_its_triangle(tmp_path: Path) -> None:
  cell = tmp_path / "cell"
  (record,), info = _run("chain", 3, cell)
  assert record["runtime_status"] == "ok", record["note"]
  info = pickle.loads(pickle.dumps(info))  # Windows returns cell metadata through a process pipe.
  assert info is not None and info["layout"] == "lower"
  sampled = sweep.PROBLEMS["chain"].sample(3, info)
  (inputs,) = sampled.inputs
  check = sampled.check
  assert [(cell / f"sample_0_{leaf}_{name}.bin").read_bytes() for leaf, (name, _) in enumerate(info["inputs"])] == [
    value.tobytes() for value in inputs
  ]
  (result,) = read_outputs(cell / "output_0.bin", info)
  check(0, (result,))
  result[result.size // 2] += 1e-6
  with pytest.raises(RuntimeError, match=r"dense\["):
    check(0, (result,))


def test_cholesky_checks_the_factor_and_status(tmp_path: Path) -> None:
  cell = tmp_path / "cell"
  (record,), info = _run("cholesky", 4, cell)
  assert record["runtime_status"] == "ok", record["note"]
  assert info is not None
  sampled = sweep.PROBLEMS["cholesky"].sample(4, info)
  ((A,),) = sampled.inputs
  check = sampled.check
  L = np.linalg.cholesky(A)
  check(0, (L, np.array(0, dtype=np.int32)))
  with pytest.raises(AssertionError):
    check(0, (L, np.array(1, dtype=np.int32)))
  L[3, 1] += 1e-6
  with pytest.raises(AssertionError):
    check(0, (L, np.array(0, dtype=np.int32)))


@pytest.mark.solver("piqp")
def test_piqp_times_solve_with_state_from_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  from examples.piqp_scaly import Status
  from examples.piqp_scaly.build import INFO_FIELDS, SOLUTION_FIELDS, TO_SCALY_STATUS

  cell = tmp_path / "cell"
  (record,), info = _run("piqp_sparse", 3, cell)
  assert record["runtime_status"] == "ok", record["note"]
  assert record["state_bytes"] == record["input_bytes"]
  assert isinstance(record["state_bytes"], int) and record["state_bytes"] > 0
  assert info is not None and info["name"].endswith("_solve")
  assert "private" not in info
  assert list((cell / "scaly-cache").iterdir())
  monkeypatch.setenv("SCALY_CACHE_DIR", str(cell / "scaly-cache"))
  entry = sweep.PROBLEMS["piqp_sparse"]
  reference_dir = tmp_path / "reference"
  reference_dir.mkdir()
  sampled = entry.sample(3, entry.build(3, "scaly", reference_dir))
  (state,) = sampled.inputs
  check = sampled.check
  assert [value.tobytes() for value in state] == [
    (cell / f"sample_0_{leaf}_{name}.bin").read_bytes() for leaf, (name, _) in enumerate(info["inputs"])
  ]
  outputs = read_outputs(cell / "output_0.bin", info)
  assert outputs[0].item() == TO_SCALY_STATUS[Status.SOLVED]
  check(0, outputs)
  for leaf in (0, 1, 1 + len(SOLUTION_FIELDS) + INFO_FIELDS.index("iter")):
    wrong = [value.copy() for value in outputs]
    wrong[leaf].flat[0] += 1
    with pytest.raises(AssertionError):
      check(0, tuple(wrong))


def test_cell_sampler_builds_with_an_empty_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, toy_problem) -> None:
  user_cache = tmp_path / "user-cache"
  user_cache.mkdir()
  marker = user_cache / "existing"
  marker.write_bytes(b"user cache")
  monkeypatch.setenv("SCALY_CACHE_DIR", str(user_cache))
  monkeypatch.setitem(sweep.PROBLEMS, "toy", replace(toy_problem, sample=_sample_jit))
  cell = tmp_path / "cell"
  (record,), _ = _run("toy", 1, cell)
  assert record["runtime_status"] == "ok", record["note"]
  assert list((cell / "scaly-cache").iterdir())
  assert os.environ["SCALY_CACHE_DIR"] == str(user_cache)
  assert list(user_cache.iterdir()) == [marker] and marker.read_bytes() == b"user cache"


def test_sampling_a_cell_twice_gives_the_same_inputs_and_reference(tmp_path: Path) -> None:
  problem = sweep.PROBLEMS["chain"]
  info = problem.build(3, "scaly", tmp_path)
  before = problem.sample(3, info)
  (inputs,) = before.inputs
  after = problem.sample(3, info)
  assert [value.tobytes() for value in after.inputs[0]] == [value.tobytes() for value in inputs]
  assert isinstance(before.check, DenseReference) and isinstance(after.check, DenseReference)
  np.testing.assert_array_equal(before.check.expected, after.check.expected)


def test_record_separates_io_workspace_state_and_stack(tmp_path: Path) -> None:
  (record,), _ = _run("cholesky", 4, tmp_path / "cell")
  assert record["runtime_status"] == "ok", record["note"]
  assert record["input_bytes"] == 16 * 8
  assert record["output_bytes"] == 16 * 8 + 4
  assert record["state_bytes"] == 0
  assert record["vector_width"] in {1, 2, 4, 8}
  if sys.platform in {"linux", "darwin"}:
    assert isinstance(record["stack_bytes"], int) and record["stack_bytes"] > 0
  else:
    assert record["stack_bytes"] == ""
