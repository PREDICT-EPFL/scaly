"""Swing a torque-limited pendulum up and hold it with Model Predictive Path Integral control (MPPI).

The pendulum hangs at ``theta = pi`` and must reach the upright ``theta = 0``. Its torque is
limited to ``[-2, 2]``, too little to lift it directly, so it has to pump energy first. Semi-implicit
Euler with ``dt = 0.05`` gives

    omega_next = clip(omega + dt (15 sin(theta) + 3 u), -8, 8),   theta_next = theta + dt omega_next.

Each control step perturbs the nominal torque sequence with Gaussian noise drawn by NumPy, rolls out
every perturbed sequence, weights each by the exponential of its negative cost over a temperature,
averages the sequences, applies the first torque and shifts the average to warm-start the next step.
The update is one generated function: a ``scan`` over the horizon inside a ``vmap`` over the samples.
Near the top, smaller noise and a lower temperature hold the pendulum still.

Pass ``--record pendulum.mcap`` to write a Foxglove recording of the pendulum and its torque.
"""

import argparse
from pathlib import Path

import numpy as np

import scaly as sc

SAMPLES, HORIZON, STEPS, DT = 256, 32, 120, 0.05
U_MAX, OMEGA_MAX = 2.0, 8.0
SWING_UP, HOLD = (2.0, 0.25), (0.2, 0.0025)  # (sigma, temperature)


@sc.function(sc.arg("x", 2), sc.arg("u", ()))
def pendulum(x: sc.Expr, u: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
  omega = sc.minimum(sc.maximum(x[1] + DT * (15.0 * x[0].sin() + 3.0 * u), -OMEGA_MAX), OMEGA_MAX)
  theta = x[0] + DT * omega
  return sc.stack([theta, omega]), 4.0 * (1.0 - theta.cos()) + 0.05 * omega * omega


@sc.function(sc.arg("x", 2), sc.arg("nominal", HORIZON), sc.arg("noise", HORIZON), sc.arg("temperature", ()), sc.arg("sigma", ()))
def sample_cost(x: sc.Expr, nominal: sc.Expr, noise: sc.Expr, temperature: sc.Expr, sigma: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
  controls = sc.minimum(sc.maximum(nominal + noise, -U_MAX), U_MAX)
  _, (costs,) = sc.scan(pendulum, x, (controls,), length=HORIZON)
  return costs.sum() + temperature / (sigma * sigma) * (noise * nominal).sum(), controls


@sc.function(
  sc.arg("x", 2),
  sc.arg("nominal", HORIZON),
  sc.arg("noise", (SAMPLES, HORIZON)),
  sc.arg("temperature", ()),
  sc.arg("sigma", ()),
  outputs=sc.group(sc.arg("u", ()), sc.arg("next_nominal", HORIZON)),
)
def mppi_update(x: sc.Expr, nominal: sc.Expr, noise: sc.Expr, temperature: sc.Expr, sigma: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
  b = sc.broadcast
  costs, controls = sc.vmap(sample_cost, SAMPLES)(b(x), b(nominal), noise, b(temperature), b(sigma))
  weights = (-(costs - sc.min(costs)) / temperature).exp()
  average = (weights.reshape((SAMPLES, 1)) * controls).sum(axis=0) / weights.sum()
  return average[0], sc.concat([average[1:], sc.const(np.zeros(1))])


def pendulum_numpy(x: np.ndarray, u: np.ndarray | float) -> np.ndarray:
  omega = np.clip(x[1] + DT * (15.0 * np.sin(x[0]) + 3.0 * u), -OMEGA_MAX, OMEGA_MAX)
  return np.stack([x[0] + DT * omega, omega])


def mppi_update_numpy(x: np.ndarray, nominal: np.ndarray, noise: np.ndarray, temperature: float, sigma: float) -> tuple[float, np.ndarray]:
  controls = np.clip(nominal + noise, -U_MAX, U_MAX)
  states, costs = np.repeat(x[:, None], SAMPLES, axis=1), np.zeros(SAMPLES)
  for k in range(HORIZON):
    states = pendulum_numpy(states, controls[:, k])
    costs += 4.0 * (1.0 - np.cos(states[0])) + 0.05 * states[1] ** 2
  costs += temperature / sigma**2 * (noise @ nominal)
  weights = np.exp(-(costs - costs.min()) / temperature)
  average = weights @ controls / weights.sum()
  return average[0], np.append(average[1:], 0.0)


def run_episode(seed: int) -> tuple[np.ndarray, np.ndarray, float]:
  """States ``(STEPS + 1, 2)``, torques and the largest difference from the NumPy update."""
  rng = np.random.default_rng(seed)
  x, nominal = np.array([np.pi, 0.0]), np.zeros(HORIZON)
  states, torques, mismatch = [x], [], 0.0
  for _ in range(STEPS):
    near_top = np.cos(x[0]) > 0.98 and abs(x[1]) < 0.7
    sigma, temperature = HOLD if near_top else SWING_UP
    noise = sigma * rng.standard_normal((SAMPLES, HORIZON))
    u, next_nominal = mppi_update(x, nominal, noise, np.array(temperature), np.array(sigma))
    u_ref, nominal_ref = mppi_update_numpy(x, nominal, noise, temperature, sigma)
    mismatch = max(mismatch, abs(float(u) - u_ref), float(np.abs(next_nominal - nominal_ref).max()))
    x, nominal = pendulum_numpy(x, float(u)), next_nominal
    states.append(x)
    torques.append(float(u))
  return np.array(states), np.array(torques), mismatch


def record_episode(path: Path, states: np.ndarray, torques: np.ndarray) -> None:
  import foxglove
  from foxglove.channels import SceneUpdateChannel
  from foxglove.messages import Color, LinePrimitive, Point3, Pose, Quaternion, SceneEntity, SceneUpdate, SpherePrimitive, Vector3

  upright = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
  pose = Pose(position=Vector3(x=0.0, y=0.0, z=0.0), orientation=upright)
  context = foxglove.Context()
  with foxglove.open_mcap(path, allow_overwrite=True, context=context):
    scene = SceneUpdateChannel("/pendulum", context=context)
    telemetry = foxglove.Channel("/state", context=context)
    for k, (theta, omega) in enumerate(states):
      ns = int(round(k * DT * 1e9))
      tip_x, tip_z = float(np.sin(theta)), float(np.cos(theta))
      tip = Point3(x=tip_x, y=0.0, z=tip_z)
      rod = LinePrimitive(pose=pose, thickness=0.04, points=[Point3(x=0.0, y=0.0, z=0.0), tip], color=Color(r=0.8, g=0.8, b=0.8, a=1.0))
      bob = SpherePrimitive(
        pose=Pose(position=Vector3(x=tip_x, y=0.0, z=tip_z), orientation=upright),
        size=Vector3(x=0.15, y=0.15, z=0.15),
        color=Color(r=0.9, g=0.3, b=0.2, a=1.0),
      )
      scene.log(SceneUpdate(entities=[SceneEntity(frame_id="world", id="pendulum", lines=[rod], spheres=[bob])]), log_time=ns)
      torque = float(torques[min(k, len(torques) - 1)])
      telemetry.log({"theta": float(np.arctan2(np.sin(theta), np.cos(theta))), "omega": float(omega), "torque": torque}, log_time=ns)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--record", type=Path, metavar="MCAP", help="write a Foxglove recording of the first episode")
  args = parser.parse_args()

  final_second = int(round(1.0 / DT))
  for seed in range(10):
    states, torques, mismatch = run_episode(seed)
    angle = np.abs(np.arctan2(np.sin(states[-final_second:, 0]), np.cos(states[-final_second:, 0])))
    speed = np.abs(states[-final_second:, 1])
    print(f"seed {seed}: over the final second |theta| <= {angle.max():.3f} rad, |omega| <= {speed.max():.3f} rad/s")
    assert mismatch < 1e-9, f"generated update differs from NumPy by {mismatch:.1e}"
    assert np.abs(torques).max() <= U_MAX * (1 + 1e-12), "a weighted average of clipped torques exceeds the limit"
    assert angle.max() < 0.1 and speed.max() < 0.5, "the pendulum is not held upright"
    if seed == 0 and args.record is not None:
      record_episode(args.record, states, torques)
      print(f"recorded {args.record}")
