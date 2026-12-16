"""Swing a Furuta pendulum upright using a learned model in the controller."""

import argparse
from pathlib import Path
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_discrete_are

import scaly as sc
from scaly.utils import load_torch_state_dict

CHECKPOINT = Path(__file__).resolve().parents[2] / "benchmarks/problems/npmpc/data/cnp_model.pth"
N, DT, SUBSTEPS = 12, 0.02, 80
MODEL_SHAPES = ((32, 9), (32, 32), (2, 32))
MODEL_BLOCKS = (5, 5, 2, 2, 288, 1024, 64, 2, 4)
MODEL_SIZE = sum(MODEL_BLOCKS)
ARM_LIMIT, TORQUE_LIMIT = 2.0, 0.05
ARM_LENGTH, ARM_MASS = 0.08949330135206067, 0.027303962257072
PENDULUM_LENGTH, PENDULUM_MASS = 0.1377502795417797, 0.00880773464519363


def load_decoder() -> np.ndarray:
  checkpoint = load_torch_state_dict(CHECKPOINT)
  decoder, inputs, outputs = checkpoint["decoder"], checkpoint["x_direct_scaler"], checkpoint["y_inverse_scaler"]
  # This four-value latent code selects the pendulum used in the original swing-up experiment.
  latent = np.array([-2.34141442, 0.16122490, -10.00758909, -1.65464341])
  return np.concatenate(
    [
      inputs["weight"].ravel(),
      inputs["bias"].ravel(),
      outputs["weight"].ravel(),
      outputs["bias"].ravel(),
      *(decoder[f"mu_decoder.{i}.weight"].ravel() for i in (0, 2, 4)),
      decoder["mu_decoder.4.bias"],
      latent,
    ]
  )


@sc.function
def learned_step(x: sc.Vector4d, u: sc.Vector1d, model: Annotated[sc.DenseTensor, sc.TensorType((MODEL_SIZE,), diff=False)]) -> sc.Vector4d:
  input_scale, input_bias, output_scale, output_bias, w0, w1, w2, bias, latent = sc.split(model, MODEL_BLOCKS)
  features = sc.stack([x[0].sin(), x[0].cos(), x[2], x[3], u[0]])
  h = sc.concat([input_scale * features + input_bias, latent])
  for weight, shape in zip((w0, w1), MODEL_SHAPES[:2], strict=True):
    h = 1.0 / (1.0 + (-(weight.reshape(shape) @ h)).exp())
  rate_change = output_scale * (w2.reshape(MODEL_SHAPES[2]) @ h + bias) + output_bias
  return x + sc.concat([DT * (x[2:] + 0.5 * rate_change), rate_change])


def plant_step(x: np.ndarray, torque: float) -> np.ndarray:
  """Integrate the rigid-body plant while holding the torque for one sample."""
  j_arm = ARM_MASS * ARM_LENGTH**2 / 3.0 + PENDULUM_MASS * ARM_LENGTH**2
  j_pendulum = PENDULUM_MASS * PENDULUM_LENGTH**2 / 3.0
  coupling = PENDULUM_MASS * ARM_LENGTH * PENDULUM_LENGTH / 2.0

  def dynamics(state: np.ndarray) -> np.ndarray:
    theta, _, theta_rate, phi_rate = state
    mass = np.array(
      [
        [j_pendulum, -coupling * np.cos(theta)],
        [-coupling * np.cos(theta), j_arm + j_pendulum * np.sin(theta) ** 2],
      ]
    )
    forces = np.array(
      [
        0.5 * j_pendulum * np.sin(2.0 * theta) * phi_rate**2 + PENDULUM_MASS * PENDULUM_LENGTH * 9.81 / 2.0 * np.sin(theta),
        torque - j_pendulum * np.sin(2.0 * theta) * phi_rate * theta_rate - coupling * np.sin(theta) * theta_rate**2,
      ]
    )
    return np.concatenate([state[2:], np.linalg.solve(mass, forces)])

  h = DT / SUBSTEPS
  for _ in range(SUBSTEPS):
    x = x + h * dynamics(x + 0.5 * h * dynamics(x))
  return x


type Plan = sc.Tup[
  Annotated[sc.MatrixXd, (N + 1, 4), "xs"],
  Annotated[sc.MatrixXd, (N, 1), "us"],
  Annotated[sc.Scalar64, "slack"],
]
type Parameters = sc.Tup[
  Annotated[sc.Vector4d, "measured"],
  Annotated[sc.VectorXd, MODEL_SIZE, "model"],
  Annotated[sc.Matrix44d, "terminal_weight"],
]


@sc.problem
def pendulum_mpc(variables: Plan, params: Parameters) -> sc.ProblemSpec[Plan]:
  xs, us, slack = variables
  measured, model, terminal_weight = params
  predicted = sc.vmap(learned_step, N)(xs[:-1], us, sc.broadcast(model))
  theta, phi, theta_rate, phi_rate = (xs[:-1, i] for i in range(4))
  rate_change = xs[1:, 2:] - xs[:-1, 2:]
  cost = 5.0 * (1.0 - theta.cos()).sum() + 1.5 * sc.sumsqr(phi) + 0.005 * sc.sumsqr(theta_rate) + 0.01 * sc.sumsqr(phi_rate)
  cost += 0.05 * sc.sumsqr(rate_change[:, 0]) + 0.125 * sc.sumsqr(rate_change[:, 1]) + sc.sumsqr(us)
  terminal = sc.concat([sc.stack([2.0 * (0.5 * xs[-1, 0]).sin()]), xs[-1, 1:]])
  # Only the arm angle can use slack. The torque limit is a hard bound.
  return sc.ProblemSpec(
    minimize=cost + sc.dot(terminal, terminal_weight @ terminal) + 500.0 * (slack**2 + slack),
    eq=((predicted - xs[1:]).ravel(),),
    ineq=(
      sc.bounded(xs[0] - measured, lo=-1e-3, hi=1e-3),
      sc.bounded(xs[:, 1] + slack, lo=-ARM_LIMIT),
      sc.bounded(xs[:, 1] - slack, hi=ARM_LIMIT),
    ),
    lb=sc.tup(sc.NO_LB, sc.const(-TORQUE_LIMIT), sc.const(0.0)),
    ub=sc.tup(sc.NO_UB, sc.const(TORQUE_LIMIT), sc.const(5.0)),
  )


def upright_error(x: np.ndarray) -> np.ndarray:
  return np.abs((x[..., 0] + np.pi) % (2 * np.pi) - np.pi)


def run_episode(steps: int = 100, *, record: Path | None = None) -> tuple[np.ndarray, np.ndarray, list[sc.SolverStats], np.ndarray]:
  model = load_decoder()
  at_rest = (np.zeros(4), np.zeros(1), model)
  a = np.asarray(sc.jacobian(learned_step, wrt="x")(*at_rest), dtype=np.float64)
  b = np.asarray(sc.jacobian(learned_step, wrt="u")(*at_rest), dtype=np.float64)
  q: NDArray[np.float64] = np.diag(np.array([1.0, 10.0, 0.1, 0.1], dtype=np.float64))
  terminal_weight = solve_discrete_are(a, b, q, np.ones((1, 1), dtype=np.float64))
  solve = sc.solver(pendulum_mpc, "ipopt", options={"print_level": 0, "sb": "yes", "max_iter": 50, "tol": 1e-6, "warm_start_init_point": "yes"})

  state = np.array([np.pi, 0.0, 0.0, 0.0])
  guess_states = np.zeros((N + 1, 4))
  guess_states[:, 0] = np.linspace(np.pi, 2.0 * np.pi, N + 1)
  guess_controls, slack = np.zeros((N, 1)), np.array(0.0)
  states, controls, predictions, slacks, stats = [state], [], [], [], []
  for step in range(steps):
    (xs, us, slack), *_ = solve((state, model, terminal_weight), x0=(guess_states, guess_controls, slack))
    status = solve.stats()
    if not status.to_solver_status().ok:
      raise RuntimeError(f"Pendulum solve {step} failed with {status.status.name}")
    control = np.clip(us[0], -TORQUE_LIMIT, TORQUE_LIMIT)
    state = plant_step(state, float(control[0]))
    states.append(state)
    controls.append(control)
    slacks.append(float(slack))
    stats.append(status)
    if record is not None:
      predictions.append(xs)

    # Shift the controls, then roll out the learned model from the new measurement.
    guess_controls = np.concatenate([us[1:], us[-1:]])
    guess_states[0] = state
    for stage in range(N):
      guess_states[stage + 1] = learned_step(guess_states[stage], guess_controls[stage], model)

  if record is not None:
    record_episode(record, states, controls, predictions, slacks, stats)
  return np.array(states), np.array(controls), stats, np.array(slacks)


def record_episode(
  path: Path, states: list[np.ndarray], controls: list[np.ndarray], predictions: list[np.ndarray], slacks: list[float], stats: list[sc.SolverStats]
) -> None:
  from recording import ControlState, FurutaPlan, FurutaShape, FurutaState, NpmpcRecorder, RunMetadata, solver_telemetry

  shape = FurutaShape(arm_length=ARM_LENGTH, pendulum_length=PENDULUM_LENGTH, torque_scale=0.5 * ARM_LENGTH / TORQUE_LIMIT, arm_limit=ARM_LIMIT)
  with NpmpcRecorder(path, allow_overwrite=True, shape=shape) as recorder:
    recorder.record_metadata(
      RunMetadata(
        run_id=f"npmpc-ipopt+scaly-N{N}",
        problem="npmpc",
        solver="ipopt",
        oracle="scaly",
        seed=0,
        dt=DT,
        config={"horizon": N, "steps": len(controls), "decoder": [32, 32], "substeps": SUBSTEPS},
      )
    )
    recorder.record_furuta_static()
    for step, state in enumerate(states):
      time_s = step * DT
      theta, phi, theta_rate, phi_rate = map(float, state)
      torque = float(controls[step][0]) if step < len(controls) else 0.0
      recorder.record_furuta(FurutaState(step=step, time_s=time_s, theta=theta, phi=phi, torque=torque))
      if step < len(controls):
        recorder.record_control([ControlState(step=step, time_s=time_s, entity_id="arm", applied=[torque])])
        prediction = predictions[step]
        recorder.record_furuta_plan(FurutaPlan(step=step, time_s=time_s, theta=prediction[:, 0].tolist(), phi=prediction[:, 1].tolist()))
        recorder.record_telemetry(
          solver_telemetry(
            stats[step],
            step,
            time_s,
            constraint_margin=ARM_LIMIT - abs(phi),
            upright_error_deg=float(np.rad2deg(upright_error(state))),
            arm_angle=phi,
            pendulum_rate=theta_rate,
            arm_rate=phi_rate,
            slack=slacks[step],
          )
        )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--record", type=Path, metavar="MCAP", help="write a Foxglove recording")
  args = parser.parse_args()
  states, controls, stats, slacks = run_episode(record=args.record)
  print(f"{len(stats)} steps, final pendulum error {np.rad2deg(upright_error(states[-1])):.3f} deg")
  if args.record is not None:
    print(f"Recorded {args.record}")
