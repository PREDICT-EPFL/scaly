"""Run cases through the cell runner, the registry's and a toy one, and check what each cell records."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from typing import Annotated

import numpy as np
import pytest

import scaly as sc
from scaly.function.model import as_concrete
from benchmarks import registry
from benchmarks.harness import gbench
from benchmarks.harness.case import Case, Sample
from benchmarks.harness.cell import read_outputs, render, run_cell, write_inputs
from benchmarks.nlp import DenseReference, casadi_function, casadi_oracle


@sc.function("harness_toy")
def toy(x: Annotated[sc.Vector3d, "lam_f"], y: Annotated[sc.DenseTensor, sc.TensorType((3,), sc.dtypes.int32), "lam:f"]):
  return x * sc.cast(y, sc.dtypes.float64) + x.sin(), y.sum()


X, Y = np.array([0.5, -1.0, 2.0]), np.array([2, 1, -3], dtype=np.int32)
SEQUENCE = ((X, Y), (2 * X, -Y))


def _build_toy(size: int):
  return toy


def _sample_toy(size: int, function) -> Sample:
  def check(index: int, outputs: tuple[np.ndarray, ...]) -> None:
    x, y = SEQUENCE[index]
    np.testing.assert_allclose(outputs[0], x * y + np.sin(x), rtol=1e-12)
    np.testing.assert_equal(outputs[1], y.sum(dtype=np.int32))
    assert outputs[1].dtype == np.int32

  return Sample(SEQUENCE[:size], check)


def _sample_wrong(size: int, function) -> Sample:
  def check(index: int, outputs: tuple[np.ndarray, ...]) -> None:
    raise AssertionError("wrong result")

  return Sample(SEQUENCE[:size], check)


def _sample_jit(size: int, function) -> Sample:
  cache = Path(os.environ["SCALY_CACHE_DIR"])
  assert cache.is_dir() and not list(cache.iterdir())
  toy(X, Y)
  assert list(cache.iterdir())
  return _sample_toy(size, function)


TOY = Case("toy/kernel/scaly", (1, 2), _build_toy, _sample_toy)


def _run(case: Case, size: int, path: Path, *, codegen_timeout: float = 300) -> list[dict]:
  return run_cell(case, size, path, codegen_timeout=codegen_timeout, compile_timeout=180, max_source_mb=50, benchmark_min_time="0.01s")


def _rendered(case: Case, size: int, out: Path):
  out.mkdir()
  fun = as_concrete(case.build(size))
  return fun, render(fun, out)


def test_a_new_problem_needs_no_wrapper_change(tmp_path: Path) -> None:
  (record,) = _run(TOY, 1, tmp_path / "cell")
  assert record["runtime_status"] == "ok", record["note"]
  for column in ("runtime_ns", "render_ms", "kernel_compile_ms", "wrapper_compile_ms", "link_ms", "source_bytes", "executable_bytes"):
    assert float(str(record[column])) > 0, column


def test_a_failing_check_keeps_the_timing_out(tmp_path: Path) -> None:
  cell = tmp_path / "cell"
  (record,) = _run(replace(TOY, sample=_sample_wrong), 1, cell)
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
def test_a_failed_output_run_is_a_runtime_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncode, stderr, note) -> None:
  run = subprocess.run

  def run_with_failed_outputs(command, *args, **kwargs):
    if command[1:] != ["--write-outputs"]:
      return run(command, *args, **kwargs)
    if returncode is None:
      raise subprocess.TimeoutExpired(command, kwargs["timeout"])
    return subprocess.CompletedProcess(command, returncode, stdout="", stderr=stderr)

  monkeypatch.setattr(subprocess, "run", run_with_failed_outputs)
  cell = tmp_path / "cell"
  (record,) = _run(TOY, 1, cell, codegen_timeout=0)
  assert record["compile_status"] == "ok"
  assert record["runtime_status"] == "runtime_error" and note in str(record["note"])
  assert record["runtime_ns"] == ""
  assert not (cell / "run.log").exists()


def test_each_input_set_is_timed_and_recorded(tmp_path: Path) -> None:
  records = _run(TOY, 2, tmp_path / "cell")
  assert [row["runtime_status"] for row in records] == ["ok", "ok"], records
  assert [row["input_index"] for row in records] == [0, 1]
  assert [row["inputs_sha256"] for row in records] == [hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest() for x, y in SEQUENCE]


def test_chain_hessian_uses_the_sampler_bytes_and_checks_its_triangle(tmp_path: Path) -> None:
  case = registry.CASES["chain/hess/scaly"]
  cell = tmp_path / "cell"
  (record,) = _run(case, 3, cell)
  assert record["runtime_status"] == "ok", record["note"]
  assert record["layout"] == "lower"
  fun, rendered = _rendered(case, 3, tmp_path / "again")
  sampled = case.sample(3, fun)
  (inputs,) = sampled.inputs
  assert [(cell / f"sample_0_{leaf}_{name}.bin").read_bytes() for leaf, (name, _, _) in enumerate(rendered.inputs)] == [
    np.asarray(value, dtype=np.float64).tobytes() for value in inputs
  ]
  (result,) = read_outputs(cell / "output_0.bin", rendered)
  check = sampled.check
  check(0, (result,))
  result[result.size // 2] += 1e-6
  with pytest.raises(RuntimeError, match=r"dense\["):
    check(0, (result,))


def test_cholesky_checks_the_factor_and_status(tmp_path: Path) -> None:
  case = registry.CASES["cholesky/factor/scaly"]
  (record,) = _run(case, 4, tmp_path / "cell")
  assert record["runtime_status"] == "ok", record["note"]
  fun, _ = _rendered(case, 4, tmp_path / "again")
  sampled = case.sample(4, fun)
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

  case = registry.CASES["oscillating_masses/solve/scaly_sparse"]
  cell = tmp_path / "cell"
  records = _run(case, 3, cell)
  assert [record["runtime_status"] for record in records] == ["ok"] * 4, [record["note"] for record in records]
  record = records[0]
  assert record["state_bytes"] == record["input_bytes"]
  assert isinstance(record["state_bytes"], int) and record["state_bytes"] > 0
  assert list((cell / "scaly-cache").iterdir())
  monkeypatch.setenv("SCALY_CACHE_DIR", str(cell / "scaly-cache"))
  reference = tmp_path / "reference"
  fun, rendered = _rendered(case, 3, reference)
  assert fun.name.endswith("_solve")
  sampled = case.sample(3, fun)
  paths, _ = write_inputs(reference, rendered.inputs, sampled.inputs)
  assert [path.read_bytes() for path in paths[0]] == [(cell / path.name).read_bytes() for path in paths[0]]
  outputs = read_outputs(cell / "output_0.bin", rendered)
  assert outputs[0].item() == TO_SCALY_STATUS[Status.SOLVED]
  check = sampled.check
  check(0, outputs)
  for leaf in (0, 1, 1 + len(SOLUTION_FIELDS) + INFO_FIELDS.index("iter")):
    wrong = [value.copy() for value in outputs]
    wrong[leaf].flat[0] += 1
    with pytest.raises(AssertionError):
      check(0, tuple(wrong))


@pytest.mark.solver("piqp")
def test_quadcopter_checks_three_frozen_solves(tmp_path: Path) -> None:
  case = registry.CASES["quadcopter_tracking/solve/scaly_multistage"]
  records = _run(case, 10, tmp_path / "cell")
  assert [record["runtime_status"] for record in records] == ["ok"] * 3, [record["note"] for record in records]
  assert [record["input_index"] for record in records] == [0, 1, 2]
  assert len({record["inputs_sha256"] for record in records}) == 3


def test_cell_sampler_builds_with_an_empty_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  user_cache = tmp_path / "user-cache"
  user_cache.mkdir()
  marker = user_cache / "existing"
  marker.write_bytes(b"user cache")
  monkeypatch.setenv("SCALY_CACHE_DIR", str(user_cache))
  cell = tmp_path / "cell"
  (record,) = _run(replace(TOY, sample=_sample_jit), 1, cell)
  assert record["runtime_status"] == "ok", record["note"]
  assert list((cell / "scaly-cache").iterdir())
  assert os.environ["SCALY_CACHE_DIR"] == str(user_cache)
  assert list(user_cache.iterdir()) == [marker] and marker.read_bytes() == b"user cache"


def test_sampling_a_cell_twice_gives_the_same_inputs_and_reference() -> None:
  case = registry.CASES["chain/hess/scaly"]
  fun = as_concrete(case.build(3))
  before = case.sample(3, fun)
  (inputs,) = before.inputs
  after = case.sample(3, fun)
  assert [value.tobytes() for value in after.inputs[0]] == [value.tobytes() for value in inputs]
  assert isinstance(before.check, DenseReference) and isinstance(after.check, DenseReference)
  np.testing.assert_array_equal(before.check.expected, after.check.expected)


def test_record_separates_io_workspace_state_and_stack(tmp_path: Path) -> None:
  (record,) = _run(registry.CASES["cholesky/factor/scaly"], 4, tmp_path / "cell")
  assert record["runtime_status"] == "ok", record["note"]
  assert record["input_bytes"] == 16 * 8
  assert record["output_bytes"] == 16 * 8 + 4
  assert record["workspace_bytes"] == record["state_bytes"] == 0
  assert record["vector_width"] in {1, 2, 4, 8}
  if sys.platform in {"linux", "darwin"}:
    assert isinstance(record["stack_bytes"], int) and record["stack_bytes"] > 0
  else:
    assert record["stack_bytes"] == ""


@pytest.mark.parametrize("kernel", ["hess", "jac"])
def test_a_casadi_kernel_through_extern_gives_casadi_values(tmp_path: Path, kernel: str) -> None:
  """The benchmark driver calls CasADi's generated C through ``sc.extern``, with the inputs in CasADi's
  order and the result at the oracle's requested output. The Jacobian oracle's first output, g, gets a
  null pointer, which CasADi's code skips."""
  import casadi as ca

  x, p = ca.SX.sym("x", 3), ca.SX.sym("p")
  cost = x[0] * x[1] + p * ca.sin(x[2])
  constraints = ca.vertcat(x[0] * x[2] + p, x[1] * x[1], ca.exp(x[0]) * x[2])
  oracle = casadi_oracle(f"extern_{kernel}", x, p, cost, constraints, kernel, expand=True)
  output = 0 if kernel == "hess" else 1
  args = [np.array([0.3, -0.7, 1.1]), np.array([0.2]), *([np.array([1.5]), np.array([0.5, -1.5, 0.25])] if kernel == "hess" else [])]
  expected = np.asarray(oracle.call(args)[output].nonzeros())
  assert expected.size > 1 and np.all(expected != 0)

  fun = as_concrete(casadi_function(oracle, f"extern_{kernel}", output))
  rendered = render(fun, tmp_path)
  assert rendered.workspace_bytes >= 8 * oracle.sz_w() > 0
  paths, _ = write_inputs(tmp_path, rendered.inputs, (tuple(args),))
  gbench.write_cpp(rendered, tmp_path, paths)
  status, _, note, _ = gbench.compile_kernel(rendered, tmp_path, timeout=60)
  assert status == "ok", note
  gbench.write_outputs(tmp_path)
  (actual,) = read_outputs(tmp_path / "output_0.bin", rendered)
  np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)
