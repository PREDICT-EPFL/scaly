"""Exercise the standalone feedback loops with only Scaly as the controller backend."""

from pathlib import Path
import importlib
import runpy
import sys

import numpy as np
import pytest

from scaly import SolverStats

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "closed_loop"
pytestmark = pytest.mark.solver("ipopt")


@pytest.fixture
def run_example(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
  monkeypatch.syspath_prepend(str(EXAMPLES))
  for name in {*sys.modules, "casadi", "benchmarks"}:
    if name.split(".", 1)[0] in {"casadi", "benchmarks"}:
      monkeypatch.setitem(sys.modules, name, None)

  def run(name: str, steps: int):
    example = runpy.run_path(str(EXAMPLES / f"{name}.py"))
    episode = example["run_episode"](steps)
    record = tmp_path / f"{name}.mcap"
    example["record_episode"](record, *episode)
    assert record.is_file() and record.stat().st_size > 0
    return episode

  return run


def check_solves(stats: list[SolverStats], steps: int, *, violations: np.ndarray | None = None) -> None:
  assert len(stats) == steps
  if violations is None:
    violations = np.array([solve.primal_viol for solve in stats])
  for step, (solve, violation) in enumerate(zip(stats, violations, strict=True)):
    assert solve.to_solver_status().ok, f"step {step}: {solve.status.name}"
    assert 0.0 <= violation <= 1e-6, f"step {step}: constraint violation {violation:g}"


def test_chain_moves_toward_reference(run_example) -> None:
  states, controls, stats, _ = run_example("chain", 20)
  check_solves(stats, 20)
  assert states.shape == (21, 21) and np.isfinite(states).all()
  assert controls.shape == (20, 3) and np.max(np.abs(controls)) <= 1.0 + 1e-9
  error = np.linalg.norm(states[:, 9:12] - np.array([0.75, 0.0, 0.0]), axis=1)
  assert error[-1] < 0.6 * error[0]


def test_race_car_progresses_inside_corridor(run_example) -> None:
  states, controls, stats, references, _, progress = run_example("race_car", 40)
  check_solves(stats, 40)
  assert states.shape == (41, 4) and references.shape == (41, 51, 3)
  assert np.isfinite(states).all() and np.isfinite(references).all()
  assert controls.shape == (40, 2) and np.all(np.abs(controls) <= [500.0 + 1e-9, 0.5 + 1e-9])
  assert progress.shape == (41,) and np.all(np.diff(progress) > -1e-3) and progress[-1] > 5.0
  nearest = references[:, 0]
  dx, dy = (states[:, :2] - nearest[:, :2]).T
  heading = states[:, 2] - nearest[:, 2]
  lateral = -np.sin(nearest[:, 2]) * dx + np.cos(nearest[:, 2]) * dy
  front = lateral + 1.4 * np.sin(heading)
  assert np.max(np.abs(front) + 0.75 * np.abs(np.cos(heading))) <= 1.5


def test_neural_mpc_swings_up_and_holds(run_example) -> None:
  states, controls, stats, _, slacks = run_example("neural_mpc", 50)
  check_solves(stats, 50)
  assert states.shape == (51, 4) and np.isfinite(states).all()
  assert controls.shape == (50, 1) and np.max(np.abs(controls)) <= 0.05 + 1e-9
  error_deg = np.rad2deg(np.abs((states[:, 0] + np.pi) % (2 * np.pi) - np.pi))
  assert error_deg[0] == pytest.approx(180.0)
  assert np.max(error_deg[20:]) < 10.0
  assert error_deg[-1] < 1.0
  assert np.max(np.abs(controls[30:])) < 0.005
  assert np.max(np.abs(states[:, 1])) < 2.0
  assert np.max(np.abs(slacks)) < 1e-6


def test_unbumpercars_filters_controls_without_collisions(run_example) -> None:
  states, controls, stats, desired, slacks, margins = run_example("unbumpercars", 40)
  violations = np.max([np.zeros(40), -margins, -slacks.min(axis=1)], axis=0)
  check_solves(stats, 40, violations=violations)
  assert states.shape == (41, 8, 7) and np.isfinite(states).all()
  assert controls.shape == desired.shape == (40, 8, 2)
  assert np.max(np.abs(controls)) <= 1.0 + 1e-9
  assert np.count_nonzero(np.max(np.abs(controls - desired), axis=(1, 2)) > 1e-3) >= 3
  i, j = np.triu_indices(8, k=1)
  assert np.min(np.linalg.norm(states[:, i, :2] - states[:, j, :2], axis=-1)) >= 1.9
  assert np.all((0.0 < states[..., :2]) & (states[..., :2] < 15.0))


@pytest.mark.solver("piqp")
def test_oscillating_masses_solves_at_each_new_state(monkeypatch: pytest.MonkeyPatch) -> None:
  """Each step's forces are PIQP's at the state the step starts from, and the plant moves to PIQP's predicted next state, onto the model's bounds and not past them."""
  monkeypatch.setattr(sys, "path", [*sys.path])
  example = runpy.run_path(str(EXAMPLES / "oscillating_masses.py"))
  states, controls, statuses = example["run_episode"](8)
  reference = importlib.import_module("piqp_scaly.reference")
  qp = example["oscillating_masses"](example["HORIZON"], example["MASSES"])
  nu = example["MASSES"]
  nx = 2 * nu
  assert statuses == [example["Status"].SOLVED] * 8
  np.testing.assert_array_equal(states[0], example["START"])
  for k, u in enumerate(controls):
    ref = reference.solve(
      **(qp._asdict() | {"b": np.concatenate([states[k], qp.b[nx:]])}), settings=example["Settings"](), kkt_solver=reference.SPARSE_MULTISTAGE
    )
    assert ref.status == example["Status"].SOLVED, f"step {k}"
    np.testing.assert_allclose(u, ref.variables["x"][nx : nx + nu], rtol=0.0, atol=1e-6, err_msg=f"step {k}")
    np.testing.assert_allclose(states[k + 1], ref.variables["x"][nx + nu : 2 * nx + nu], rtol=0.0, atol=1e-6, err_msg=f"step {k}")
  x_max, u_max = qp.h_u[:nx], qp.h_u[nx : nx + nu]
  assert np.all(np.abs(states) <= x_max + 1e-6) and np.all(np.abs(controls) <= u_max + 1e-6)
  assert np.count_nonzero(np.any(np.abs(states) >= x_max - 1e-6, axis=1)) >= 2
