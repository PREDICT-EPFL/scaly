"""Safety filter for several cars, built on a hyperbolic control barrier function (HCBF).

At each step the filter picks the controls closest to the desired ones such that, one step ahead
under a learned vehicle model, the barrier of every pair of cars and of every car and arena wall
decreases no faster than allowed. Each barrier row has its own nonnegative slack, penalized in L1.
The benchmarked kernel is the Lagrangian Hessian of this nonlinear program (NLP) over the number of
cars ``C``.

The dense reference is CasADi's own Hessian of the same formulation, not an independent NumPy one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np

import scaly as sc
from scaly.utils import load_torch_state_dict
from benchmarks.nlp import nlp_cases

SIZES = (2, 4, 8)
NSTATE = 7
NCTRL = 2
N_PHYSICS = 8
# lf, lr, max_delta, steering time constant, x_min, x_max, y_min, y_max
PHYSICS = np.array([0.54, 0.33, 2.012, 0.1550, 0.0, 15.0, 0.0, 15.0])
DT = 0.1

# The network's weights come from the checkpoint and its feature scaling from the model's code.
CHECKPOINT = Path(__file__).resolve().parents[3] / "examples/closed_loop/data/dt_kinematic_mlp.pt"
X_SCALE = np.array([1.9, 0.6, 0.1, 2.012])
W0_SHAPE, W1_SHAPE, W2_SHAPE = (256, 6), (128, 256), (3, 128)
WEIGHT_SHAPES = (W0_SHAPE, (256,), W1_SHAPE, (128,), W2_SHAPE, (3,))
OFFSETS = tuple(int(x) for x in np.cumsum([0, X_SCALE.size, *(np.prod(s) for s in WEIGHT_SHAPES)]))
N_WEIGHTS = OFFSETS[-1]
# The filter smooths the network's rectified linear units as relu(x) ≈ (x + sqrt(x^2 + eps^2)) / 2,
# so that the NLP has second derivatives. It costs one square root where softplus costs an
# exponential and a logarithm, and cannot overflow.
RELU_EPS = 0.01

SAFETY_RADIUS = 2.28
WALL_MARGIN = 1.0
WALL_EPS = 1e-4
PAIR_GAMMA = 0.35
WALL_GAMMA = 0.35
# The braking envelope V(d) = ENVELOPE_C d^ENVELOPE_Q of a pair, and its smoothing of |d|.
ENVELOPE_C = 1.00994
ENVELOPE_Q = 0.8355
ENVELOPE_EPS = 0.05
# A single car's envelope, from V_pair(d) = 2 V_single(d / 2).
SINGLE_ENVELOPE_C = ENVELOPE_C / 2.0 ** (1.0 - ENVELOPE_Q)
R = (10.0, 1.0)
# The L1 penalty is exact once its weight exceeds the largest barrier multiplier.
SLACK_WEIGHT = 1_000.0

SEED = 42
NOMINAL_SPEED = 0.55


def n_rows(ncars: int) -> int:
  """One barrier row per pair of cars, then four per car, one per wall."""
  return ncars * (ncars - 1) // 2 + 4 * ncars


# The formulation in Scaly.

type State = Annotated[sc.VectorXd, NSTATE]
type Control = Annotated[sc.VectorXd, NCTRL]
type Physics = Annotated[sc.VectorXd, N_PHYSICS]


def world_velocity(state: sc.Expr, physics: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr]:
  lf, lr = physics[0], physics[1]
  theta, vf, beta_f, beta_r = state[2], state[3], state[4], state[5]
  omega = vf * (beta_f - beta_r).sin() / ((lf + lr) * beta_r.cos())
  vx_b = vf * beta_f.cos()
  vy_b = vf * beta_f.sin() - lf * omega
  return vx_b * theta.cos() - vy_b * theta.sin(), vx_b * theta.sin() + vy_b * theta.cos(), omega


@sc.function("ctdt_pose_dot")
def pose_dot(state: State, physics: Physics) -> Annotated[State, "posedot"]:
  x_dot, y_dot, omega = world_velocity(state, physics)
  zero = 0.0 * state[3]
  return sc.stack([x_dot, y_dot, omega, zero, zero, zero, zero])


def smooth_relu(x: sc.Expr) -> sc.Expr:
  return 0.5 * (x + (x * x + RELU_EPS**2).sqrt())


@sc.function("ctdt_dt_mlp_step")
def step(state: State, u: Control, pw: Annotated[sc.VectorXd, N_WEIGHTS], physics: Physics, dt: sc.Vector1d) -> Annotated[State, "next"]:
  """One step of the car: fourth-order Runge-Kutta on the pose with the velocity held over the step,
  the network for the next velocity block, and a first-order steering actuator.

  The network reads ``[vf, beta_f - delta, beta_r, delta]`` scaled, then the two controls in the
  opposite order to ours, and outputs the next ``vf``, ``beta_f - delta`` and ``beta_r``.
  """
  h_dt = dt[0]
  max_delta, steering_time_constant = physics[2], physics[3]
  delta = state[6]
  k1 = pose_dot(state, physics)
  k2 = pose_dot(state + 0.5 * h_dt * k1, physics)
  k3 = pose_dot(state + 0.5 * h_dt * k2, physics)
  k4 = pose_dot(state + h_dt * k3, physics)
  pose = state + (h_dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
  x_scale = pw[OFFSETS[0] : OFFSETS[1]]
  w0 = pw[OFFSETS[1] : OFFSETS[2]].reshape(W0_SHAPE)
  b0 = pw[OFFSETS[2] : OFFSETS[3]]
  w1 = pw[OFFSETS[3] : OFFSETS[4]].reshape(W1_SHAPE)
  b1 = pw[OFFSETS[4] : OFFSETS[5]]
  w2 = pw[OFFSETS[5] : OFFSETS[6]].reshape(W2_SHAPE)
  b2 = pw[OFFSETS[6] : OFFSETS[7]]
  phi = sc.concat([sc.stack([state[3], state[4] - delta, state[5], delta]) / x_scale, sc.stack([u[1], u[0]])])
  h = smooth_relu(w0 @ phi + b0)
  h = smooth_relu(w1 @ h + b1)
  learned = w2 @ h + b2
  delta_next = delta + h_dt * (u[1] * max_delta - delta) / steering_time_constant
  return sc.stack([pose[0], pose[1], pose[2], learned[0], learned[1] + delta_next, learned[2], delta_next])


def pair_barrier(xi: sc.Expr, xj: sc.Expr, physics: sc.Expr) -> sc.Expr:
  px, py = xj[0] - xi[0], xj[1] - xi[1]
  vxi, vyi, _ = world_velocity(xi, physics)
  vxj, vyj, _ = world_velocity(xj, physics)
  vx, vy = vxj - vxi, vyj - vyi
  r = (px * px + py * py).sqrt()
  v_x = (px * vx + py * vy) / r
  v_y = (px * vy - py * vx) / r
  d_eps = ((r - SAFETY_RADIUS) * (r - SAFETY_RADIUS) + ENVELOPE_EPS**2).sqrt()
  s = (r - SAFETY_RADIUS) / d_eps
  a_env = ENVELOPE_C * d_eps**ENVELOPE_Q
  q = (d_eps * (r + SAFETY_RADIUS)).sqrt() / SAFETY_RADIUS * v_y
  return v_x + s * (a_env**4 + q**4).sqrt().sqrt()


def wall_barriers(xi: sc.Expr, physics: sc.Expr) -> sc.Expr:
  x_min, x_max, y_min, y_max = [physics[i] for i in range(4, 8)]
  vx, vy, _ = world_velocity(xi, physics)
  clearances = [xi[0] - (x_min + WALL_MARGIN), (x_max - WALL_MARGIN) - xi[0], xi[1] - (y_min + WALL_MARGIN), (y_max - WALL_MARGIN) - xi[1]]
  out = []
  for clearance, v_closing in zip(clearances, (-vx, vx, -vy, vy), strict=True):
    d_eps = (clearance * clearance + WALL_EPS**2).sqrt()
    s = clearance / d_eps
    v_max = SINGLE_ENVELOPE_C * d_eps**ENVELOPE_Q
    out.append(s * v_max - v_closing)
  return sc.stack(out)


@sc.function
def pair_hcbf(xi: State, xj: State, xi_next: State, xj_next: State, physics: Physics) -> Annotated[sc.Vector1d, "g"]:
  return sc.stack([pair_barrier(xi_next, xj_next, physics) - (1.0 - PAIR_GAMMA) * pair_barrier(xi, xj, physics)])


@sc.function
def wall_hcbf(state: State, state_next: State, physics: Physics) -> Annotated[sc.Vector4d, "g"]:
  return wall_barriers(state_next, physics) - (1.0 - WALL_GAMMA) * wall_barriers(state, physics)


def cost_and_rows(ncars: int, z: sc.Expr, bar_x: sc.Expr, u_des: sc.Expr, pw: sc.Expr, physics: sc.Expr, dt: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
  """The tracking cost and the slackened barrier rows, for controls and slacks stacked in ``z``."""
  u = z[: NCTRL * ncars]
  slack = z[NCTRL * ncars :]
  states_next = sc.vmap(step, ncars)(bar_x, u, sc.broadcast(pw), sc.broadcast(physics), sc.broadcast(dt)).ravel()
  idx_i, idx_j = [np.concatenate([np.arange(NSTATE) + k * NSTATE for k in bodies]) for bodies in np.triu_indices(ncars, k=1)]
  pair_rows = sc.vmap(pair_hcbf, ncars * (ncars - 1) // 2)(
    sc.gather(bar_x, idx_i), sc.gather(bar_x, idx_j), sc.gather(states_next, idx_i), sc.gather(states_next, idx_j), sc.broadcast(physics)
  ).ravel()
  wall_rows = sc.vmap(wall_hcbf, ncars)(bar_x, states_next, sc.broadcast(physics)).ravel()
  g = sc.concat([pair_rows, wall_rows]) + slack
  diff = u - u_des
  weights = sc.const(np.tile(np.asarray(R, dtype=np.float64), ncars))
  return sc.dot(diff, weights * diff) + SLACK_WEIGHT * slack.sum(), g


# The formulation in CasADi, which also gives the reference.


def casadi_world_velocity(x, physics):
  import casadi as ca

  lf, lr = physics[0], physics[1]
  theta, vf, beta_f, beta_r = x[2], x[3], x[4], x[5]
  omega = vf * ca.sin(beta_f - beta_r) / ((lf + lr) * ca.cos(beta_r))
  vx_b = vf * ca.cos(beta_f)
  vy_b = vf * ca.sin(beta_f) - lf * omega
  return vx_b * ca.cos(theta) - vy_b * ca.sin(theta), vx_b * ca.sin(theta) + vy_b * ca.cos(theta), omega


def casadi_weights(pw):
  import casadi as ca

  def mat(i: int, shape: tuple[int, int]):
    return ca.reshape(pw[OFFSETS[i] : OFFSETS[i + 1]], shape[1], shape[0]).T

  return (
    pw[OFFSETS[0] : OFFSETS[1]],
    mat(1, W0_SHAPE),
    pw[OFFSETS[2] : OFFSETS[3]],
    mat(3, W1_SHAPE),
    pw[OFFSETS[4] : OFFSETS[5]],
    mat(5, W2_SHAPE),
    pw[OFFSETS[6] : OFFSETS[7]],
  )


def casadi_smooth_relu(t):
  import casadi as ca

  return 0.5 * (t + ca.sqrt(t * t + RELU_EPS**2))


def casadi_pose(x, physics, dt):
  import casadi as ca

  def pose_dot(s):
    x_dot, y_dot, omega = casadi_world_velocity(s, physics)
    return ca.vertcat(x_dot, y_dot, omega, 0.0, 0.0, 0.0, 0.0)

  k1 = pose_dot(x)
  k2 = pose_dot(x + 0.5 * dt * k1)
  k3 = pose_dot(x + 0.5 * dt * k2)
  k4 = pose_dot(x + dt * k3)
  return (x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))[0:3]


def casadi_step(x, u, pw, physics, dt):
  import casadi as ca

  max_delta, steering_time_constant = physics[2], physics[3]
  delta = x[6]
  x_scale, w0, b0, w1, b1, w2, b2 = casadi_weights(pw)
  phi = ca.vertcat(ca.vertcat(x[3], x[4] - delta, x[5], delta) / x_scale, u[1], u[0])
  h = casadi_smooth_relu(ca.mtimes(w0, phi) + b0)
  h = casadi_smooth_relu(ca.mtimes(w1, h) + b1)
  learned = ca.mtimes(w2, h) + b2
  delta_next = delta + dt * (u[1] * max_delta - delta) / steering_time_constant
  return ca.vertcat(casadi_pose(x, physics, dt), learned[0], learned[1] + delta_next, learned[2], delta_next)


def casadi_steps_batched(states, us, pw, physics, dt) -> list:
  """``casadi_step`` for every car at once, each network layer one product ``W @ [phi_1 ... phi_C]``."""
  import casadi as ca

  max_delta, steering_time_constant = physics[2], physics[3]
  x_scale, w0, b0, w1, b1, w2, b2 = casadi_weights(pw)
  n = len(states)
  phis = [ca.vertcat(ca.vertcat(x[3], x[4] - x[6], x[5], x[6]) / x_scale, u[1], u[0]) for x, u in zip(states, us, strict=True)]
  h = casadi_smooth_relu(ca.mtimes(w0, ca.horzcat(*phis)) + ca.repmat(b0, 1, n))
  h = casadi_smooth_relu(ca.mtimes(w1, h) + ca.repmat(b1, 1, n))
  learned = ca.mtimes(w2, h) + ca.repmat(b2, 1, n)
  out = []
  for i, (x, u) in enumerate(zip(states, us, strict=True)):
    delta = x[6]
    delta_next = delta + dt * (u[1] * max_delta - delta) / steering_time_constant
    out.append(ca.vertcat(casadi_pose(x, physics, dt), learned[0, i], learned[1, i] + delta_next, learned[2, i], delta_next))
  return out


def casadi_pair_barrier(xi, xj, physics):
  import casadi as ca

  p = xj[0:2] - xi[0:2]
  vxi, vyi, _ = casadi_world_velocity(xi, physics)
  vxj, vyj, _ = casadi_world_velocity(xj, physics)
  v = ca.vertcat(vxj - vxi, vyj - vyi)
  r = ca.sqrt(ca.dot(p, p))
  v_x = (p[0] * v[0] + p[1] * v[1]) / r
  v_y = (p[0] * v[1] - p[1] * v[0]) / r
  d_eps = ca.sqrt((r - SAFETY_RADIUS) ** 2 + ENVELOPE_EPS**2)
  s = (r - SAFETY_RADIUS) / d_eps
  a_env = ENVELOPE_C * d_eps**ENVELOPE_Q
  q = ca.sqrt(d_eps * (r + SAFETY_RADIUS)) / SAFETY_RADIUS * v_y
  return v_x + s * ca.sqrt(ca.sqrt(a_env**4 + q**4))


def casadi_wall_barriers(xi, physics) -> list:
  import casadi as ca

  x_min, x_max, y_min, y_max = [physics[i] for i in range(4, 8)]
  vx, vy, _ = casadi_world_velocity(xi, physics)
  clearances = [xi[0] - (x_min + WALL_MARGIN), (x_max - WALL_MARGIN) - xi[0], xi[1] - (y_min + WALL_MARGIN), (y_max - WALL_MARGIN) - xi[1]]
  out = []
  for clearance, v_closing in zip(clearances, (-vx, vx, -vy, vy), strict=True):
    d_eps = ca.sqrt(clearance * clearance + WALL_EPS**2)
    s = clearance / d_eps
    v_max = SINGLE_ENVELOPE_C * d_eps**ENVELOPE_Q
    out.append(s * v_max - v_closing)
  return out


def casadi_formulation(ncars: int, sym, *, batched: bool = False) -> tuple:
  """The decision vector, the packed parameters, the cost and the constraints in CasADi, with ``sym``
  (``ca.SX`` or ``ca.MX``) symbols and, when ``batched``, the network layers of all cars as one product."""
  import casadi as ca

  n_u = NCTRL * ncars
  z = sym.sym("z", n_u + n_rows(ncars))
  p = sym.sym("p", NSTATE * ncars + n_u + N_WEIGHTS + N_PHYSICS + 1)
  bar_x = p[: NSTATE * ncars]
  u_des = p[NSTATE * ncars : NSTATE * ncars + n_u]
  offset = NSTATE * ncars + n_u
  pw = p[offset : offset + N_WEIGHTS]
  physics = p[offset + N_WEIGHTS : offset + N_WEIGHTS + N_PHYSICS]
  dt = p[-1]
  u = z[:n_u]
  slack = z[n_u:]
  states = [bar_x[NSTATE * i : NSTATE * (i + 1)] for i in range(ncars)]
  us = [u[NCTRL * i : NCTRL * (i + 1)] for i in range(ncars)]
  if batched:
    states_next = casadi_steps_batched(states, us, pw, physics, dt)
  else:
    states_next = [casadi_step(states[i], us[i], pw, physics, dt) for i in range(ncars)]
  rows = []
  for i in range(ncars):
    for j in range(i + 1, ncars):
      b_next = casadi_pair_barrier(states_next[i], states_next[j], physics)
      rows.append(b_next - (1.0 - PAIR_GAMMA) * casadi_pair_barrier(states[i], states[j], physics))
  for i in range(ncars):
    for b_next, b_cur in zip(casadi_wall_barriers(states_next[i], physics), casadi_wall_barriers(states[i], physics), strict=True):
      rows.append(b_next - (1.0 - WALL_GAMMA) * b_cur)
  g = ca.vertcat(*rows) + slack
  weights = np.tile(np.asarray(R, dtype=np.float64), ncars)
  du = u - u_des
  cost = ca.dot(du, ca.DM(weights) * du) + SLACK_WEIGHT * ca.sum1(slack)
  return z, p, cost, g


# The sampled values.


def arena_states(ncars: int) -> np.ndarray:
  """Seeded car states over the arena, inset from the walls. Cars may overlap: only the kernel's values matter."""
  rng = np.random.default_rng(SEED)
  margin = max(SAFETY_RADIUS + 0.4, WALL_MARGIN + 0.4)
  lo, hi = PHYSICS[[4, 6]] + margin, PHYSICS[[5, 7]] - margin
  states = np.zeros((ncars, NSTATE))
  for state in states:
    state[0:2] = rng.uniform(lo, hi)
    state[2] = rng.uniform(-np.pi, np.pi)
    state[3] = 0.05
  return states.reshape(-1)


def network_weights() -> np.ndarray:
  """The feature scaling, then each layer's weight, flattened row by row, and bias."""
  state = load_torch_state_dict(CHECKPOINT)
  layers = [np.asarray(state[f"model.{i}.{kind}"], dtype=np.float64).reshape(-1) for i in (0, 2, 4) for kind in ("weight", "bias")]
  return np.concatenate([X_SCALE, *layers])


def scaly_nlp(ncars: int) -> sc.Solver:
  """The filter's NLP over the controls, within [-1, 1], and nonnegative slacks."""
  n_u, n_s = NCTRL * ncars, n_rows(ncars)
  type Controls = Annotated[sc.VectorXd, n_u]
  type Decisions = sc.Tup[Annotated[Controls, "u"], Annotated[sc.VectorXd, n_s, "s"]]
  type Parameters = sc.Tup[
    Annotated[sc.VectorXd, NSTATE * ncars, "bar_x"],
    Annotated[Controls, "u_des"],
    Annotated[sc.VectorXd, N_WEIGHTS, "pw"],
    Annotated[Physics, "physics"],
    Annotated[sc.Vector1d, "dt"],
  ]

  @sc.problem(f"ctdt_scaly_problem_N{ncars}_walls")
  def problem(variables: Decisions, params: Parameters) -> sc.ProblemSpec[Decisions]:
    u, s = variables
    cost, constraints = cost_and_rows(ncars, sc.concat([u, s]), *params)
    return sc.ProblemSpec(
      minimize=cost,
      ineq=(sc.bounded(constraints, lo=sc.const(np.zeros(n_s)), name="barrier"),),
      lb=sc.tup(sc.const(-np.ones(n_u)), sc.const(np.zeros(n_s))),
      ub=sc.tup(sc.const(np.ones(n_u)), sc.const(np.full(n_s, np.inf))),
    )

  return sc.solver(problem, "ipopt", name=f"ctdt_scaly_ipopt_nlp_N{ncars}_walls")


def casadi_nlp(ncars: int, encoding) -> tuple:
  """The NLP in CasADi in the given ``benchmarks.nlp.Encoding``: decision vector, parameters, cost and constraints."""
  return casadi_formulation(ncars, encoding.sym, batched=encoding.gemm)


def values(ncars: int, kernel: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
  """The inputs by name, both the Scaly kernel's split parameters and CasADi's packed ``p``, and the
  reference: CasADi's Hessian of the Lagrangian of the MX formulation."""
  import casadi as ca

  u_des = np.tile([NOMINAL_SPEED, 0.0], ncars)
  pieces = {
    "z": np.concatenate([u_des, np.zeros(n_rows(ncars))]),
    "lam_f": np.array(1.0),
    "lam_g": np.linspace(0.1, 1.0, n_rows(ncars)),
    "bar_x": arena_states(ncars),
    "u_des": u_des,
    "pw": network_weights(),
    "physics": PHYSICS,
    "dt": np.array([DT]),
  }
  pieces["p"] = np.concatenate([pieces[name] for name in ("bar_x", "u_des", "pw", "physics", "dt")])
  z, p, cost, g = casadi_formulation(ncars, ca.MX)
  lam = ca.MX.sym("lam", int(g.size1()))
  sigma = ca.MX.sym("sigma")
  hessian = ca.Function("ctdt_hess_lag", [z, p, sigma, lam], [ca.hessian(sigma * cost + ca.dot(lam, g), z)[0]])
  return pieces, np.asarray(hessian(pieces["z"], pieces["p"], pieces["lam_f"], pieces["lam_g"]), dtype=np.float64)


CASES = nlp_cases(
  "unbumpercars",
  SIZES,
  scaly=scaly_nlp,
  casadi=casadi_nlp,
  values=values,
  casadi_names={"hess": "unbumpercars_lag_hess_C"},
  encodings=("sx", "mx", "mx_gemm"),
)
