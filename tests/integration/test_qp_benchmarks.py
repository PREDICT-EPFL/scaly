"""The parts of ``examples/case_studies/qp_benchmarks`` that can go wrong without the board."""

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import sparse

FOLDER = Path(__file__).resolve().parents[2] / "examples" / "case_studies" / "qp_benchmarks"
_spec = importlib.util.spec_from_file_location("qp_benchmarks_oscillating_masses", FOLDER / "oscillating_masses.py")
assert _spec is not None and _spec.loader is not None
masses = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(masses)
harness = masses.harness


@pytest.mark.parametrize("form", ["qocogen", "piqp"])
def test_forms_state_the_problem(form):
  """A simulated trajectory satisfies the equalities, has the problem's cost and violates exactly the bounds it exceeds."""
  T, rng = 8, np.random.default_rng(0)
  d = masses.problem(T)
  u = rng.normal(size=(T, masses.NU)) * 3
  x = [d["x_init"]]
  for k in range(T):
    x.append(d["A"] @ x[k] + d["B"] @ u[k])
  copies = np.concatenate([*(np.r_[x[k], u[k]] for k in range(T)), x[T]])
  z = np.concatenate([copies, *x, *u])
  cost = sum(x[k] @ d["Q"] @ x[k] + u[k] @ d["R"] @ u[k] for k in range(T)) + x[T] @ d["Q"] @ x[T]
  excess = np.concatenate([np.r_[np.abs(x[k]) - masses.X_MAX, np.abs(u[k]) - masses.U_MAX] for k in range(T)])
  assert (excess > 0).any() and (excess < 0).any()

  if form == "qocogen":
    q = masses.qocogen_form(T)
    violation = q["G"] @ z - q["h"]
  else:
    q, order = masses.piqp_form(T)
    z = z[order]
    violation = np.r_[q["G"] @ z - q["h_u"], q["h_l"] - q["G"] @ z]
  np.testing.assert_allclose(q["A"] @ z, q["b"], atol=1e-12)
  np.testing.assert_allclose(0.5 * z @ (q["P"] @ z) + q["c"] @ z, cost, rtol=1e-12)
  np.testing.assert_allclose(np.sort(violation[violation > 0]), np.sort(excess[excess > 0]), rtol=1e-9)


def test_errors_catch_a_solver_that_lost_the_bounds():
  """The instances solved have no active bound, so only the start from ``X_ACTIVE`` can show it."""
  T = 8
  q = masses.qocogen_form(T, masses.X_ACTIVE)
  n, p = q["P"].shape[0], len(q["b"])
  kkt = np.block([[q["P"].toarray(), q["A"].toarray().T], [q["A"].toarray(), np.zeros((p, p))]])
  unbounded = np.linalg.lstsq(kkt, np.r_[-q["c"], q["b"]], rcond=None)[0][:n]
  assert any("bounds" in e for e in masses.errors(T, unbounded, unbounded, masses.X_ACTIVE))

  paper = masses.qocogen_form(T)
  solution = np.linalg.lstsq(kkt, np.r_[-paper["c"], paper["b"]], rcond=None)[0][:n]
  assert masses.errors(T, solution, solution) == []
  assert masses.errors(T, np.full(n, np.nan), solution)
  assert masses.errors(T, solution[:-1], solution)


def test_objects_depend_on_everything_they_are_compiled_from(tmp_path):
  source, header = tmp_path / "a.c", tmp_path / "a.h"
  source.write_text("int f(void);")
  header.write_text("#define N 1")
  key = harness.object_key(source, [tmp_path], (), "gcc 1")
  assert key == harness.object_key(source, [tmp_path], (), "gcc 1")
  assert key != harness.object_key(source, [tmp_path], ("NDEBUG",), "gcc 1")
  assert key != harness.object_key(source, [tmp_path], (), "gcc 2")
  header.write_text("#define N 2")
  assert key != harness.object_key(source, [tmp_path], (), "gcc 1")


def test_a_label_stands_for_one_version(tmp_path, monkeypatch):
  monkeypatch.setattr(harness, "WORK", tmp_path)
  folder = tmp_path / "oscillating_masses" / "piqp_scaly" / "v1" / "T8"
  (folder / "generated").mkdir(parents=True)
  (folder / "meta.json").write_text(json.dumps({"inputs": "another version", "generated": harness.digest(folder / "generated")}))
  with pytest.raises(SystemExit, match="use a new label"):
    masses.prepare(8, "piqp_scaly", "v1")


def test_compare_shows_what_cannot_be_compared():
  timed = {"solve_us": 10.0, "factor_us": 0.0, "kkt_solve_us": 4.0, "other_us": 6.0}
  case = lambda size, solver, solve_us: {"size": size, "solver": solver, "solved": True, "iterations": 5, "solve_us": solve_us, "timed": timed}  # noqa: E731
  fixed = {"board": "a", "compiler": "gcc", "flags": "-O3", "runs": 10, "settings": {"size_name": "T", "eps": 1e-7}}
  old: dict[str, Any] = {**fixed, "label": "old", "cases": [case(8, "piqp_scaly", 10_000.0), case(20, "piqp_scaly", 30_000.0)]}
  new: dict[str, Any] = copy.deepcopy(old) | {"label": "new", "board": "b"}
  new["cases"][0]["solve_us"] = 5_000.0
  new["cases"][1]["solved"] = False
  new["cases"].append(case(8, "piqp_scaly_sparse_data", 4_000.0))
  text = harness.compare(old, new)
  assert "10.00 → 5.00 (-50.0%)" in text
  assert "WARNING: board differs" in text
  assert "piqp_scaly at T = 20 failed in new" in text and "30.00" not in text
  assert "piqp_scaly_sparse_data at T = 8 is not in old" in text


def test_compare_pairs_the_only_mode_of_each_record():
  timed = {"solve_us": 10.0, "factor_us": 2.0, "kkt_solve_us": 4.0, "other_us": 4.0}
  case = {"size": 8, "solved": True, "iterations": 5, "timed": timed}
  fixed = {"board": "a", "compiler": "gcc", "flags": "-O3", "runs": 10, "settings": {"size_name": "T"}}
  old = {**fixed, "label": "old", "cases": [{**case, "solver": "piqp_scaly", "backend": "DENSE_DATA", "solve_us": 10_000.0}]}
  new = {**fixed, "label": "new", "cases": [{**case, "solver": "piqp_scaly_sparse_data", "backend": "SPARSE_DATA", "solve_us": 4_000.0}]}
  text = harness.compare(old, new)
  assert "10.00 → 4.00 (-60.0%)" in text and "is not in" not in text
  assert "`DENSE_DATA` in old and `SPARSE_DATA` in new" in text


def test_timing_errors_catch_timers_that_missed_a_region():
  run = {"solve_ns": 1e6, "factor_ns": 5e5, "kkt_solve_ns": 3e5, "factor_calls": 6, "kkt_solve_calls": 11}
  assert harness.timing_errors([run, run], counts_calls=True) == []
  assert harness.timing_errors([run, {**run, "factor_ns": 0}], counts_calls=True)
  assert harness.timing_errors([run, {**run, "kkt_solve_ns": 2e6}], counts_calls=True)
  assert harness.timing_errors([run, {**run, "kkt_solve_calls": 10}], counts_calls=True)
  uncounted = {**run, "factor_calls": 0, "kkt_solve_calls": 0}
  assert harness.timing_errors([uncounted], counts_calls=True)
  assert harness.timing_errors([uncounted], counts_calls=False) == []


def test_generator_inputs_depend_on_the_stored_entries(monkeypatch):
  """A stored zero changes the pattern the generators see, and no value."""
  form, order = masses.piqp_form(8)
  key = masses.generator_inputs(8, "piqp_cpp")
  A = form["A"].tocoo()
  row, col = np.argwhere(form["A"].toarray() == 0)[0]
  more = sparse.csr_array((np.r_[A.data, 0.0], (np.r_[A.row, row], np.r_[A.col, col])), shape=A.shape)
  assert more.nnz == A.nnz + 1
  monkeypatch.setattr(masses, "piqp_form", lambda T: ({**form, "A": more}, order))
  assert masses.generator_inputs(8, "piqp_cpp") != key


def test_save_never_replaces_a_record(tmp_path, monkeypatch):
  monkeypatch.setattr(harness, "HERE", tmp_path)
  monkeypatch.setattr(harness, "tables", lambda record: record["note"])
  path = harness.save({"problem": "p", "label": "v1", "note": "first"})
  with pytest.raises(FileExistsError):
    harness.save({"problem": "p", "label": "v1", "note": "second"})
  assert json.loads(path.read_text())["note"] == path.with_suffix(".md").read_text() == "first"
