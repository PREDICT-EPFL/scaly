"""Neural process model predictive control (MPC) of a Furuta pendulum: a trained decoder network is the
one-step dynamics model at every node of the prediction horizon.

The benchmarked kernels are the Lagrangian Hessian and the constraint Jacobian of the transcribed
nonlinear program (NLP), over the horizon ``N`` with the trained decoder (``npmpc``), and over the
width ``W`` of the decoder's two hidden layers at the deployed horizon (``npmpc_decoder``).
"""

from __future__ import annotations

import builtins
import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import numpy as np

import scaly as sc
from scaly.utils import load_torch_state_dict
from benchmarks.nlp import lagrangian_hessian_np, mixed_sign_multipliers, nlp_cases, repeat_stage

HORIZONS = (6, 12, 25, 50, 100, 200)
WIDTHS = (16, 32, 64, 128, 256)

# State (theta, phi, theta_dot, phi_dot) with theta = 0 upright, input (torque,), decoder output (d theta_dot, d phi_dot).
NX, NU, NY = 4, 1, 2
# Decoder features are (sin theta, cos theta, theta_dot, phi_dot, torque), then the latent code is appended.
NFEAT, NLATENT = 5, 4
N_COST_WEIGHTS = 10
N_RUNTIME_CONFIG = 1 + N_COST_WEIGHTS + NX * NX  # dt, cost weights, terminal weight
HORIZON = 12
DT = 0.02
MODEL_PATH = Path(__file__).resolve().parents[3] / "examples/closed_loop/data/cnp_model.pth"

# Operating limits, from the reference implementation's `furuta_mpc.json`. The arm angle is the only
# bounded state and the only one the slack softens; the torque bound is hard. The first horizon node
# is pinned to the measured state by a band of inequalities, as in their controller.
PHI_LIMIT = 2.0
SLACK_LIMIT = 5.0
TORQUE_LIMIT = 0.05
X0_BAND = 1e-3

# The reference implementation's cost weights (paper Table 2), in the order of the cost block of the
# parameter vector: the state (4), the inter-stage state difference (4), the torque and the slack.
COST_WEIGHTS = (2.5, 1.5, 0.005, 0.01, 0.0, 0.0, 0.05, 0.125, 1.0, 1000.0)
# The state and torque weights of the Riccati equation that gives the terminal weight.
TERMINAL_Q, TERMINAL_R = (1.0, 10.0, 0.1, 0.1), 1.0

# The latent code for the paper's system 3. Their code encodes it at startup from a context
# trajectory that cannot be reproduced and never saves it, so it was fitted to the neural-process
# rollout of their released episode; see the README.
LATENT_SYS3 = np.array([-2.34141442, 0.16122490, -10.00758909, -1.65464341], dtype=np.float64)

type State = Annotated[sc.VectorXd, NX]
type Control = Annotated[sc.VectorXd, NU]
type Cost = Annotated[sc.Scalar64, "cost"]


@dataclass(frozen=True, slots=True)
class Decoder:
  """The mean decoder's architecture, and the layout of the parameter tail that carries it.

  `hidden` is the tuple of hidden widths. Following the reference implementation's `create_mlp`,
  every layer but the last is bias-free and followed by a sigmoid; the last carries a bias and no
  activation. The trained checkpoint is `(32, 32)`.
  """

  hidden: tuple[int, ...] = (32, 32)

  @property
  def widths(self) -> tuple[int, ...]:
    return (NFEAT + NLATENT, *self.hidden, NY)

  @property
  def weight_shapes(self) -> tuple[tuple[int, int], ...]:
    w = self.widths
    return tuple((w[i + 1], w[i]) for i in range(len(w) - 1))

  @property
  def blocks(self) -> tuple[tuple[str, int], ...]:
    """The parameter tail, in order: input scaler, output scaler, weight matrices, final bias, latent code."""
    return (
      ("x_scale_w", NFEAT),
      ("x_scale_b", NFEAT),
      ("y_inv_w", NY),
      ("y_inv_b", NY),
      *((f"w{i}", int(np.prod(shape))) for i, shape in enumerate(self.weight_shapes)),
      ("bias", NY),
      ("latent", NLATENT),
    )

  @property
  def offsets(self) -> tuple[int, ...]:
    return tuple(int(x) for x in np.cumsum([0, *(size for _, size in self.blocks)]))

  @property
  def n_pw(self) -> int:
    return self.offsets[-1]

  def slice(self, name: str) -> builtins.slice:
    names = [n for n, _ in self.blocks]
    i = names.index(name)
    return slice(self.offsets[i], self.offsets[i + 1])


def n_dec(horizon: int) -> int:
  """Decision-vector length: the states blocked first, then the controls, then the arm-angle slack."""
  return NX * (horizon + 1) + NU * horizon + 1


def n_param(decoder: Decoder) -> int:
  """Parameter length: initial state, decoder tail, time step, cost weights, then terminal weight."""
  return NX + decoder.n_pw + N_RUNTIME_CONFIG


def param_slices(decoder: Decoder) -> tuple[slice, slice, slice, slice]:
  """The decoder tail, time step, cost weights and terminal weight in the parameter vector."""
  pw_stop = NX + decoder.n_pw
  return (
    slice(NX, pw_stop),
    slice(pw_stop, pw_stop + 1),
    slice(pw_stop + 1, pw_stop + 1 + N_COST_WEIGHTS),
    slice(pw_stop + 1 + N_COST_WEIGHTS, pw_stop + N_RUNTIME_CONFIG),
  )


def constraint_counts(horizon: int) -> tuple[int, int]:
  """Row counts of the transcription: the dynamics equalities, then the inequality rows."""
  return NX * horizon, NX + 2 * (horizon + 1)


# The formulation in Scaly. Decoder layer layouts fix reshapes and packed parameter slices, so one
# stage function is cached per architecture.


@functools.cache
def stage_function(decoder: Decoder):
  """The dynamics residual of one horizon stage: `x + f(x, u) - xnext`, with the weights read out of the parameter tail.

  The decoder gives the velocity change and explicit trapezoidal integration the position rows.
  """
  shapes = decoder.weight_shapes
  name = "npmpc_stage_h" + "x".join(str(h) for h in decoder.hidden)

  @sc.function(name)
  def stage(x: State, xnext: State, u: Control, pw: Annotated[sc.VectorXd, decoder.n_pw], dt: sc.Scalar64) -> Annotated[State, "eq"]:
    feat = sc.stack([x[0].sin(), x[0].cos(), x[2], x[3], u[0]]) * pw[decoder.slice("x_scale_w")] + pw[decoder.slice("x_scale_b")]
    h = sc.concat([feat, pw[decoder.slice("latent")]])
    for i, shape in enumerate(shapes[:-1]):
      h = 1.0 / (1.0 + (-(pw[decoder.slice(f"w{i}")].reshape(shape) @ h)).exp())
    last = len(shapes) - 1
    y = (pw[decoder.slice(f"w{last}")].reshape(shapes[last]) @ h + pw[decoder.slice("bias")]) * pw[decoder.slice("y_inv_w")] + pw[
      decoder.slice("y_inv_b")
    ]
    return x + sc.concat([dt * (x[2:4] + y / 2.0), y]) - xnext

  return stage


@sc.function("npmpc_stage_cost")
def stage_cost_function(x: State, xnext: State, u: Control, cost_weights: Annotated[sc.VectorXd, N_COST_WEIGHTS]) -> Cost:
  """One horizon stage of the objective with runtime cost weights.

  Mapped over the horizon, so the objective's generated source stays constant in the horizon as the
  dynamics' does. Written as a Python loop over stages, it unrolls and the source grows linearly.
  """
  dx = xnext - x
  # The pendulum angle uses the 2*pi-periodic half-angle lift, so every upright pose costs the
  # same: (2 sin(theta/2))^2 = 2 (1 - cos theta).
  total = cost_weights[0] * 2.0 * (1.0 - x[0].cos()) + cost_weights[8] * u[0] * u[0]
  for k in (1, 2, 3):
    total = total + cost_weights[k] * x[k] * x[k]
  for k in range(NX):
    total = total + cost_weights[NX + k] * dx[k] * dx[k]
  return total


def cost_expr(z: sc.Expr, horizon: int, P: sc.Expr, weights: sc.Expr) -> sc.Expr:
  """Total objective: stage, inter-stage, terminal and slack penalty (paper eq. 15)."""
  offset = NX * (horizon + 1)
  stages = sc.vmap(stage_cost_function, horizon)(sc.window(z, 0, NX), sc.window(z, NX, NX), sc.window(z, offset, NU), sc.broadcast(weights)).ravel()
  xN = z[NX * horizon : NX * (horizon + 1)]
  e_end = sc.stack([2.0 * (xN[0] / 2.0).sin(), xN[1], xN[2], xN[3]])
  terminal = sc.dot(e_end, P.reshape((NX, NX)) @ e_end)
  slack = z[offset + NU * horizon]
  return stages.sum() + terminal + weights[9] * 0.5 * (slack * slack + slack)


def ineq_bounds(horizon: int) -> tuple[np.ndarray, np.ndarray]:
  """Bounds on the inequality rows: the initial-state band, then the two softened arm-angle families.

  Solver bounds are constants, so the slack moves onto the rows, turning
  `-PHI_LIMIT - s <= phi_i <= PHI_LIMIT + s` into one one-sided row per side.
  """
  band, free = np.full(NX, X0_BAND), np.full(horizon + 1, np.inf)
  lower = np.concatenate([-band, np.full(horizon + 1, -PHI_LIMIT), -free])
  upper = np.concatenate([band, free, np.full(horizon + 1, PHI_LIMIT)])
  return lower, upper


def ineq_rows(z: sc.Expr, xstart: sc.Expr, horizon: int) -> sc.Expr:
  """The inequality rows: the initial-state band, then the softened arm-angle limits, each one strided gather plus the slack."""
  slack = z[NX * (horizon + 1) + NU * horizon]
  phi = z[1 : NX * (horizon + 1) : NX]
  return sc.concat([z[:NX] - xstart, phi + slack, phi - slack])


def box_bounds(horizon: int) -> tuple[np.ndarray, np.ndarray]:
  """Decision-vector bounds: the states are free, the torques hard-bounded, the slack non-negative."""
  offset = NX * (horizon + 1)
  lower, upper = np.full(n_dec(horizon), -np.inf), np.full(n_dec(horizon), np.inf)
  lower[offset : offset + NU * horizon], upper[offset : offset + NU * horizon] = -TORQUE_LIMIT, TORQUE_LIMIT
  lower[-1], upper[-1] = 0.0, SLACK_LIMIT
  return lower, upper


def nlp(horizon: int, decoder: Decoder) -> sc.Solver:
  """The MPC as one IPOPT solver: mapped dynamics, mapped cost, one arm-angle slack.

  `p` carries the initial state, decoder tail, time step, cost weights and terminal weight, so only
  the horizon and the decoder architecture specialize the generated code.
  """
  lower, upper = box_bounds(horizon)
  l_ineq, u_ineq = ineq_bounds(horizon)
  problem_name = f"npmpc_N{horizon}"
  pw_slice, dt_slice, cost_slice, P_slice = param_slices(decoder)

  @sc.problem(problem_name)
  def problem(z: Annotated[sc.VectorXd, n_dec(horizon)], p: Annotated[sc.VectorXd, n_param(decoder)]) -> sc.ProblemSpec[sc.VectorXd]:
    eq = sc.vmap(stage_function(decoder), horizon)(
      sc.window(z, 0, NX),
      sc.window(z, NX, NX),
      sc.window(z, NX * (horizon + 1), NU),
      sc.broadcast(p[pw_slice]),
      sc.broadcast(p[dt_slice].reshape(())),
    ).ravel()
    rows = ineq_rows(z, p[:NX], horizon)
    return sc.ProblemSpec(
      minimize=cost_expr(z, horizon, p[P_slice], p[cost_slice]),
      eq=(eq,),
      ineq=(sc.bounded(rows, lo=sc.const(l_ineq), hi=sc.const(u_ineq), name="soft_bounds"),),
      lb=sc.const(lower),
      ub=sc.const(upper),
    )

  return sc.solver(problem, "ipopt", name=f"{problem_name}_ipopt")


# The dense references: the decoder in NumPy, the Lagrangian Hessian by hyper-dual numbers, and the
# constraint Jacobian from the stage function's own Jacobian, scattered into place.


def decoder_mu_np(decoder: Decoder, pw: np.ndarray, x: np.ndarray, u: np.ndarray) -> np.ndarray:
  """The mean decoder in NumPy: the velocity change it predicts for one state and control."""
  feat = np.array([np.sin(x[0]), np.cos(x[0]), x[2], x[3], np.reshape(u, -1)[0]])
  h = np.concatenate([feat * pw[decoder.slice("x_scale_w")] + pw[decoder.slice("x_scale_b")], pw[decoder.slice("latent")]])
  for i, shape in enumerate(decoder.weight_shapes[:-1]):
    h = 1.0 / (1.0 + np.exp(-(pw[decoder.slice(f"w{i}")].reshape(shape) @ h)))
  last = len(decoder.weight_shapes) - 1
  y = pw[decoder.slice(f"w{last}")].reshape(decoder.weight_shapes[last]) @ h + pw[decoder.slice("bias")]
  return y * pw[decoder.slice("y_inv_w")] + pw[decoder.slice("y_inv_b")]


@functools.cache
def stage_jac_function(decoder: Decoder):
  stage = stage_function(decoder)
  assert stage.inputs is not None
  return stage.factory(
    f"npmpc_stage_jac_h{'x'.join(str(h) for h in decoder.hidden)}",
    list(stage.inputs.names),
    [sc.factory.Jac("eq", "x"), sc.factory.Jac("eq", "u"), sc.factory.Jac("eq", "xnext")],
  )


def unpack_params(decoder: Decoder, p: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
  """The decoder tail, time step, cost weights and terminal weight in ``p``."""
  pw_slice, dt_slice, cost_slice, P_slice = param_slices(decoder)
  return p[pw_slice], float(p[dt_slice][0]), p[cost_slice], p[P_slice].reshape(NX, NX)


def lag_hess_dense_reference(horizon: int, decoder: Decoder, z: np.ndarray, p: np.ndarray, lam_f: float, lam_g: np.ndarray) -> np.ndarray:
  """Dense NumPy Hessian of ``lam_f * f + dot(lam_g, [h_eq; g_ineq])``.

  Stage ``i`` touches ``x_i``, ``x_{i+1}`` and ``u_i``: the stage cost through the inter-stage
  difference, the learned step through ``x_i`` and ``u_i``. The inequality rows are linear. The
  terminal term and the slack penalty are added on their own blocks. Each block is one exact
  hyper-dual evaluation per column.
  """
  pw, dt, weights, terminal_weight = unpack_params(decoder, p)
  offset = NX * (horizon + 1)
  dense = np.zeros((z.size, z.size), dtype=np.float64)

  def stage(v):
    x, xnext, u = v[:NX], v[NX : 2 * NX], v[2 * NX :]
    dx = xnext - x
    cost = weights[0] * 2.0 * (1.0 - np.cos(x[0])) + weights[8] * u[0] * u[0]
    cost = cost + sum(weights[k] * x[k] * x[k] for k in (1, 2, 3))
    cost = cost + sum(weights[NX + k] * dx[k] * dx[k] for k in range(NX))
    y = decoder_mu_np(decoder, pw, x, u)
    return [cost, *(x + np.concatenate([dt * (x[2:4] + y / 2.0), y]) - xnext)]

  def terminal(xn):
    e_end = [2.0 * np.sin(xn[0] / 2.0), xn[1], xn[2], xn[3]]
    return [sum(e_end[a] * float(terminal_weight[a, b]) * e_end[b] for a in range(NX) for b in range(NX))]

  for i in range(horizon):
    index = np.r_[NX * i : NX * (i + 2), offset + NU * i : offset + NU * (i + 1)]
    dense[np.ix_(index, index)] += lagrangian_hessian_np(stage, z[index], np.concatenate([[lam_f], lam_g[NX * i : NX * (i + 1)]]))
  block = slice(NX * horizon, offset)
  dense[block, block] += lagrangian_hessian_np(terminal, z[block], np.array([lam_f]))
  dense[-1, -1] += lam_f * weights[9]
  return dense


def constraint_jac_dense_reference(horizon: int, decoder: Decoder, z: np.ndarray, p: np.ndarray) -> np.ndarray:
  """Dense Jacobian of every equality and inequality row.

  Each stage's residual touches only its own state, control and successor state, so the dynamics
  rows are one small dense Jacobian of the stage function per stage, which never builds the mapped
  graph the sparse kernel comes from. The inequality rows are written out by hand.
  """
  pw, dt, _, _ = unpack_params(decoder, p)
  jac = stage_jac_function(decoder)
  offset = NX * (horizon + 1)
  n_eq, n_ineq = constraint_counts(horizon)
  dense = np.zeros((n_eq + n_ineq, z.size), dtype=np.float64)
  for i in range(horizon):
    x, xnext = z[NX * i : NX * (i + 1)], z[NX * (i + 1) : NX * (i + 2)]
    u = z[offset + NU * i : offset + NU * (i + 1)]
    d_x, d_u, d_xnext = (np.asarray(block, dtype=np.float64).reshape(NX, -1) for block in jac(x, xnext, u, pw, np.array(dt)))
    rows = slice(NX * i, NX * (i + 1))
    dense[rows, NX * i : NX * (i + 1)] = d_x
    dense[rows, NX * (i + 1) : NX * (i + 2)] = d_xnext
    dense[rows, offset + NU * i : offset + NU * (i + 1)] = d_u
  dense[n_eq : n_eq + NX, :NX] = np.eye(NX)
  slack_col = z.size - 1
  for stage in range(horizon + 1):
    phi_col = NX * stage + 1
    dense[n_eq + NX + stage, [phi_col, slack_col]] = 1.0
    dense[n_eq + NX + horizon + 1 + stage, [phi_col, slack_col]] = [1.0, -1.0]
  return dense


# The formulation in CasADi, in Scaly's row and column order.


def casadi_formulation(horizon: int, decoder: Decoder, sym, *, dynamics: bool = True, batched: bool = False) -> tuple:
  """The decision vector, the runtime symbols (initial state, decoder tail, time step, cost weights,
  terminal weight), the cost, the dynamics rows and the inequality rows.

  ``dynamics=False`` leaves the dynamics rows empty for a caller that encodes them otherwise.
  ``batched`` decodes every stage's features as one matrix-matrix product per layer.
  """
  import casadi as ca

  z = sym.sym("z", n_dec(horizon))
  xstart = sym.sym("xstart", NX)
  pw = sym.sym("pw", decoder.n_pw)
  dt = sym.sym("dt")
  cost_weights = sym.sym("cost_weights", N_COST_WEIGHTS)
  terminal_weight = sym.sym("P", NX, NX)
  if dynamics:
    xw, xb = pw[decoder.slice("x_scale_w")], pw[decoder.slice("x_scale_b")]
    yw, yb = pw[decoder.slice("y_inv_w")], pw[decoder.slice("y_inv_b")]
    latent, bias = pw[decoder.slice("latent")], pw[decoder.slice("bias")]
    # CasADi reshapes in column-major order, so build the transpose and flip it.
    mats = [ca.reshape(pw[decoder.slice(f"w{i}")], shape[1], shape[0]).T for i, shape in enumerate(decoder.weight_shapes)]

    def decode(h, k: int):
      for mat in mats[:-1]:
        h = 1.0 / (1.0 + ca.exp(-ca.mtimes(mat, h)))
      return (ca.mtimes(mats[-1], h) + ca.repmat(bias, 1, k)) * ca.repmat(yw, 1, k) + ca.repmat(yb, 1, k)

  offset = NX * (horizon + 1)
  stages = [(z[NX * i : NX * (i + 1)], z[NX * (i + 1) : NX * (i + 2)], z[offset + NU * i : offset + NU * (i + 1)]) for i in range(horizon)]
  ys: list = []
  if dynamics:
    feats = [ca.vertcat(ca.vertcat(ca.sin(x[0]), ca.cos(x[0]), x[2], x[3], u[0]) * xw + xb, latent) for x, _, u in stages]
    if batched:
      y_all = decode(ca.horzcat(*feats), horizon)
      ys = [y_all[:, i] for i in range(horizon)]
    else:
      ys = [decode(h, 1) for h in feats]
  rows, cost_terms = [], []
  for i, (x, xnext, u) in enumerate(stages):
    if dynamics:
      y = ys[i]
      rows.append(x + ca.vertcat(dt * (x[2:4] + y / 2.0), y) - xnext)
    dx = xnext - x
    cost_terms.append(
      cost_weights[0] * 2.0 * (1.0 - ca.cos(x[0]))
      + sum(cost_weights[k] * x[k] ** 2 for k in (1, 2, 3))
      + cost_weights[8] * u[0] ** 2
      + sum(cost_weights[NX + k] * dx[k] ** 2 for k in range(NX))
    )
  slack = z[offset + NU * horizon]
  xN = z[NX * horizon : offset]
  e_end = ca.vertcat(2.0 * ca.sin(xN[0] / 2.0), xN[1], xN[2], xN[3])
  cost = sum(cost_terms) + e_end.T @ terminal_weight @ e_end + cost_weights[9] * 0.5 * (slack**2 + slack)
  phi = ca.vertcat(*[z[NX * i + 1] for i in range(horizon + 1)])
  eq = ca.vertcat(*rows)
  return z, (xstart, pw, dt, cost_weights, terminal_weight), cost, eq, ca.vertcat(z[:NX] - xstart, phi + slack, phi - slack)


def casadi_joint(horizon: int, decoder: Decoder, sym, *, dynamics: bool = True, batched: bool = False) -> tuple:
  """``casadi_formulation`` with its runtime symbols folded into the solver's single parameter vector."""
  import casadi as ca

  z, symbols, cost, eq, ineq = casadi_formulation(horizon, decoder, sym, dynamics=dynamics, batched=batched)
  p = sym.sym("p", n_param(decoder))
  pw_slice, dt_slice, cost_slice, P_slice = param_slices(decoder)
  cost, eq, ineq = ca.substitute([cost, eq, ineq], list(symbols), [p[:NX], p[pw_slice], p[dt_slice], p[cost_slice], ca.reshape(p[P_slice], NX, NX).T])
  return z, p, cost, eq, ineq


def casadi_repeated(horizon: int, decoder: Decoder, stage_sym, *, mapped: bool) -> tuple:
  """``casadi_joint`` in MX with the dynamics rows as ``horizon`` calls of one ``stage_sym`` stage Function."""
  import casadi as ca

  z, p, cost, _, ineq = casadi_joint(horizon, decoder, ca.MX, dynamics=False)
  one_z, (_, one_pw, one_dt, _, _), _, one_eq, _ = casadi_formulation(1, decoder, stage_sym)
  stage = ca.Function("npmpc_stage", [one_z, one_pw, one_dt], [one_eq])
  offset = NX * (horizon + 1)
  states = ca.reshape(z[:offset], NX, horizon + 1)
  controls = ca.reshape(z[offset : offset + NU * horizon], NU, horizon)
  stage_z = ca.vertcat(states[:, :horizon], states[:, 1:], controls, ca.repmat(z[-1], 1, horizon))
  pw = p[NX : NX + decoder.n_pw]
  dt = p[NX + decoder.n_pw]
  rows = repeat_stage(stage, horizon, (stage_z, ca.repmat(pw, 1, horizon), ca.repmat(dt, 1, horizon)), mapped=mapped)
  return z, p, cost, ca.reshape(rows, NX * horizon, 1), ineq


# The sampled values.


def load_decoder_weights() -> np.ndarray:
  """The trained mean decoder and its scalers, read from the checkpoint in `Decoder.blocks` order without the latent code."""
  decoder = Decoder()
  state = load_torch_state_dict(MODEL_PATH)
  mu, x_scale, y_inv = state["decoder"], state["x_direct_scaler"], state["y_inverse_scaler"]
  # The reference `Sequential` interleaves activations, so linear layers sit at even indices.
  weights = [mu[f"mu_decoder.{2 * i}.weight"] for i in range(len(decoder.weight_shapes))]
  for weight, shape in zip(weights, decoder.weight_shapes, strict=True):
    if tuple(weight.shape) != shape:
      raise ValueError(f"checkpoint layer shape {tuple(weight.shape)} does not match the expected {shape}")
  return np.concatenate(
    [
      x_scale["weight"].reshape(-1),
      x_scale["bias"].reshape(-1),
      y_inv["weight"].reshape(-1),
      y_inv["bias"].reshape(-1),
      *(weight.reshape(-1) for weight in weights),
      mu[f"mu_decoder.{2 * (len(weights) - 1)}.bias"].reshape(-1),
    ]
  ).astype(np.float64)


def random_decoder_weights(decoder: Decoder) -> np.ndarray:
  """Untrained weights, Kaiming-scaled so the sigmoids sit in their responsive range rather than saturating."""
  rng = np.random.default_rng(0)
  parts = [np.ones(NFEAT), np.zeros(NFEAT), np.ones(NY), np.zeros(NY)]
  parts += [rng.normal(scale=np.sqrt(2.0 / shape[1]), size=shape).reshape(-1) for shape in decoder.weight_shapes]
  parts.append(np.zeros(NY))
  return np.concatenate(parts).astype(np.float64)


def terminal_P(decoder: Decoder, pw: np.ndarray) -> np.ndarray:
  """Terminal weight from the discrete algebraic Riccati equation for the learned model linearized upright.

  The stage residual is `x + f(x, u) - xnext`, so its derivatives with respect to `x` and `u` at the
  equilibrium are `A` and `B`.
  """
  from scipy.linalg import solve_discrete_are

  d_x, d_u, _ = (
    np.asarray(block, dtype=np.float64).reshape(NX, -1)
    for block in stage_jac_function(decoder)(np.zeros(NX), np.zeros(NX), np.zeros(NU), pw, np.array(DT))
  )
  Q, R = np.diag(np.asarray(TERMINAL_Q, dtype=np.float64)), np.diag(np.asarray([TERMINAL_R], dtype=np.float64))
  return np.asarray(solve_discrete_are(d_x, d_u, Q, R), dtype=np.float64)


def sample_z(horizon: int) -> np.ndarray:
  """A synthetic decision vector, spread over a swing-up's range of angles and speeds."""
  rng = np.random.default_rng(11)
  states = np.stack(
    [
      rng.uniform(-np.pi, np.pi, horizon + 1),
      rng.uniform(-2.0, 2.0, horizon + 1),
      rng.normal(scale=4.0, size=horizon + 1),
      rng.normal(scale=4.0, size=horizon + 1),
    ],
    axis=1,
  )
  return np.concatenate([states.reshape(-1), rng.uniform(-0.05, 0.05, horizon * NU), np.zeros(1)])


def dimensions(axis: str, size: int) -> tuple[int, Decoder]:
  """The horizon and decoder of a size on the horizon axis ``N`` or the width axis ``W``."""
  return (size, Decoder()) if axis == "N" else (HORIZON, Decoder((size, size)))


def runtime_params(axis: str, decoder: Decoder, xstart: np.ndarray) -> np.ndarray:
  """The parameter vector at ``xstart``.

  The horizon axis carries the trained decoder with the Riccati terminal weight its linearization
  gives. The width axis is untrained at every width, including 32, so the axis stays homogeneous:
  kernel timing and code size depend on the graph's shape, not on the numbers in it. An untrained
  model has no reason to be stabilizable upright, so those cells take the plain terminal state weight.
  """
  pw = np.concatenate([load_decoder_weights() if axis == "N" else random_decoder_weights(decoder), LATENT_SYS3])
  P = terminal_P(decoder, pw) if axis == "N" else np.diag(TERMINAL_Q)
  return np.concatenate([xstart, pw, np.array([DT]), np.asarray(COST_WEIGHTS, dtype=np.float64), P.reshape(-1)])


def scaly_nlp(axis: str, size: int) -> sc.Solver:
  return nlp(*dimensions(axis, size))


def casadi_nlp(axis: str, size: int, encoding) -> tuple:
  """The NLP in CasADi in the given ``benchmarks.nlp.Encoding``: decision vector, parameters, cost and constraints."""
  import casadi as ca

  horizon, decoder = dimensions(axis, size)
  if encoding.calls:
    z, p, cost, eq, ineq = casadi_repeated(horizon, decoder, encoding.sym, mapped=encoding.mapped)
  else:
    z, p, cost, eq, ineq = casadi_joint(horizon, decoder, encoding.sym, batched=encoding.gemm)
  return z, p, cost, ca.vertcat(eq, ineq)


def values(axis: str, size: int, kernel: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
  """The kernel's inputs at the sampled point, with mixed-sign multipliers, and its dense reference."""
  horizon, decoder = dimensions(axis, size)
  z = sample_z(horizon)
  p = runtime_params(axis, decoder, z[:NX])
  if kernel == "jac":
    return {"z": z, "p": p}, constraint_jac_dense_reference(horizon, decoder, z, p)
  lam_g = mixed_sign_multipliers(sum(constraint_counts(horizon)))
  return {"z": z, "lam_f": np.array(1.0), "lam_g": lam_g, "p": p}, lag_hess_dense_reference(horizon, decoder, z, p, 1.0, lam_g)


def axis_cases(problem: str, sizes: tuple[int, ...], axis: str):
  return nlp_cases(
    problem,
    sizes,
    scaly=functools.partial(scaly_nlp, axis),
    casadi=functools.partial(casadi_nlp, axis),
    values=functools.partial(values, axis),
    casadi_names={"hess": f"npmpc_lag_hess_{axis}", "jac": f"npmpc_constraints_jac_{axis}"},
    encodings=("sx", "mx", "call_mx", "map_sx", "mx_gemm"),
  )


CASES = (*axis_cases("npmpc", HORIZONS, "N"), *axis_cases("npmpc_decoder", WIDTHS, "W"))
