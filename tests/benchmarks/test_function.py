"""One call to a generated Function is the unit of measurement: a case supplies the function, its inputs and its checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import scaly as sc
from benchmarks import cases
from benchmarks.harness.function import Case, measure
from benchmarks.harness.sweep import build_kernel, sample_values


@sc.function(sc.arg("x", (3,)), sc.arg("y", (3,)), name="harness_toy")
def toy(x: sc.Expr, y: sc.Expr) -> sc.Expr:
  return x * y + sc.sin(x)


X, Y = np.array([0.5, -1.0, 2.0]), np.array([1.5, 0.25, -3.0])


def _toy_check(index: int, outputs: tuple[np.ndarray, ...]) -> None:
  np.testing.assert_allclose(outputs[0], X * Y + np.sin(X), rtol=1e-12)


def test_a_new_case_needs_no_driver_change(tmp_path: Path) -> None:
  record = measure(Case("toy", toy, inputs=((X, Y),), check=_toy_check), tmp_path, budget=0.01)
  assert record["status"] == "ok", record["note"]
  for key in ("generate_ms", "compile_ms", "link_ms", "source_bytes", "object_bytes", "input_bytes", "output_bytes", "stack_bytes"):
    assert record[key] > 0, key
  assert record["input_bytes"] == 48 and record["output_bytes"] == 24
  assert record["workspace_bytes"] >= 0 and record["state_bytes"] == 0 and record["frame_bytes"] >= 0
  (run,) = record["runs"]
  assert run["median_ns"] > 0 and run["min_ns"] <= run["median_ns"] and run["calls"] > 0
  assert run["inputs_sha256"] and record["compiler"] and record["compile_flags"]
  assert record["recipe"]["vector_width"] and record["cache_entries"] >= 0


def test_a_failing_check_keeps_the_timing_out(tmp_path: Path) -> None:
  def wrong(index: int, outputs: tuple[np.ndarray, ...]) -> None:
    np.testing.assert_allclose(outputs[0], X * Y, rtol=1e-12)

  record = measure(Case("toy_wrong", toy, inputs=((X, Y),), check=wrong), tmp_path, budget=0.01)
  assert record["status"] == "correctness_fail" and "Not equal" in record["note"]
  assert record["runs"] == []


def test_each_input_of_a_sequence_is_timed_and_recorded(tmp_path: Path) -> None:
  sequence = ((X, Y), (2 * X, Y), (X, -Y))
  seen: list[int] = []

  def check(index: int, outputs: tuple[np.ndarray, ...]) -> None:
    x, y = sequence[index]
    seen.append(index)
    np.testing.assert_allclose(outputs[0], x * y + np.sin(x), rtol=1e-12)

  record = measure(Case("toy_sequence", toy, inputs=sequence, check=check), tmp_path, budget=0.01)
  assert record["status"] == "ok" and seen == [0, 1, 2]
  assert [run["index"] for run in record["runs"]] == [0, 1, 2]
  assert len({run["inputs_sha256"] for run in record["runs"]}) == 3


def test_the_chain_hessian_case_keeps_the_sweep_inputs_layout_and_reference(tmp_path: Path) -> None:
  case = cases.sweep_cell("chain", 3)
  (tmp_path / "sweep").mkdir()
  info = build_kernel("chain", 3, "scaly", tmp_path / "sweep")
  values, expected = sample_values("chain", 3, info)
  (inputs,) = case.inputs
  assert [np.asarray(value).tobytes() for value in inputs] == [np.asarray(values[name]).tobytes() for name, _ in info["inputs"]]
  outputs = (np.asarray(expected).reshape(info["n_rows"], info["n_cols"])[np.asarray(info["rows"]), np.asarray(info["cols"])],)
  case.check(0, outputs)
  outputs[0][len(outputs[0]) // 2] += 1e-6
  with pytest.raises(AssertionError):
    case.check(0, outputs)
  record = measure(case, tmp_path / "harness", budget=0.01)
  assert record["status"] == "ok", record["note"]


def test_the_cholesky_case_checks_against_an_independent_factorization(tmp_path: Path) -> None:
  case = cases.cholesky(6)
  record = measure(case, tmp_path, budget=0.01)
  assert record["status"] == "ok", record["note"]
  (A,) = case.inputs[0]
  L = np.linalg.cholesky(A)
  case.check(0, (L, np.zeros((), np.int32)))
  L[3, 1] += 1e-6
  with pytest.raises(AssertionError):
    case.check(0, (L, np.zeros((), np.int32)))


@pytest.mark.solver("piqp")
@pytest.mark.parametrize("part", ["setup", "solve", "update"])
def test_the_generated_piqp_solver_is_measured_one_call_at_a_time(part: str, tmp_path: Path) -> None:
  case = cases.piqp(part, "sparse", horizon=3)
  record = measure(case, tmp_path, budget=0.01)
  assert record["status"] == "ok", record["note"]
  assert record["state_bytes"] > 0


def test_a_fresh_run_builds_with_an_empty_cache(tmp_path: Path) -> None:
  from benchmarks.harness.function import run_fresh

  record = run_fresh("cholesky:4", tmp_path, budget=0.01)
  assert record["status"] == "ok", record["note"]
  assert record["cache_entries"] == 0
  assert Path(record["cache_dir"]).is_relative_to(tmp_path)


def test_a_previous_closed_loop_run_never_changes_a_sweep_cell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  from benchmarks.harness import sweep
  from benchmarks.problems import chain

  (tmp_path / "kernel").mkdir()
  info = build_kernel("chain", 5, "scaly", tmp_path / "kernel")
  before, expected = sample_values("chain", 5, info)
  harvested = tmp_path / "closed-loop" / "chain" / "ipopt+scaly"
  harvested.mkdir(parents=True)
  z, p = chain.sample_inputs(5, chain.HORIZON)
  np.savez(harvested / "representative_fe_inputs.npz", z=z + 0.1, p=p)
  monkeypatch.setattr(sweep, "RESULTS", tmp_path, raising=False)
  after, after_expected = sample_values("chain", 5, info)
  assert before.keys() == after.keys() and all(np.array_equal(before[name], after[name]) for name in before)
  np.testing.assert_array_equal(expected, after_expected)
