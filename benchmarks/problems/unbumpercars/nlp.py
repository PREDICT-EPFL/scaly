"""Scaly and CasADi formulations of the Unbumpercars safety filter."""

from __future__ import annotations

from typing import Any

import numpy as np

import scaly as sc
from .common import (
  ClosedLoopConfig,
  CTFullWeights,
  DT_OFFSETS,
  DT_RELU_EPS,
  DT_W0_SHAPE,
  DT_W1_SHAPE,
  DT_W2_SHAPE,
  DTMLPWeights,
  FilterConfig,
  NCTRL,
  NSTATE,
  N_PHYSICS,
  N_PW,
  N_PW_DT,
  OFFSETS,
  W0_SHAPE,
  W1_SHAPE,
  W2_SHAPE,
)


def filter_n_pw(filt_cfg: FilterConfig) -> int:
  """Size of the weight tail the filter's own model reads out of `p`."""
  return N_PW_DT if filt_cfg.model == "dt" else N_PW


class CasadiDTCBFSafetyFilter:
  """CasADi cost, constraints and derivatives of the safety filter."""

  def __init__(
    self,
    loop_cfg: ClosedLoopConfig,
    filt_cfg: FilterConfig,
    weights: CTFullWeights | DTMLPWeights,
    *,
    _sym_t=None,
    _mlp: str = "percar",
  ):
    import casadi as ca

    self.ca = ca
    self.loop_cfg = loop_cfg
    self.filt_cfg = filt_cfg
    self.ncars = loop_cfg.ncars
    self.n_u = NCTRL * self.ncars
    self.n_s = loop_cfg.n_slack
    self.n_z = self.n_u + self.n_s
    self.n_pw = weights.packed.size
    self.n_p = NSTATE * self.ncars + self.n_u + self.n_pw + N_PHYSICS + 1
    self._sym_t = ca.MX if _sym_t is None else _sym_t
    # _mlp="batched" evaluates every car's MLP layer as one matrix-matrix product.
    self._mlp = _mlp
    self._build()

  def _unpack_pw(self, pw):
    ca = self.ca
    x_scale = pw[OFFSETS[0] : OFFSETS[1]]

    def mat(i: int, shape: tuple[int, int]):
      return ca.reshape(pw[OFFSETS[i] : OFFSETS[i + 1]], shape[1], shape[0]).T

    return (
      x_scale,
      mat(1, W0_SHAPE),
      pw[OFFSETS[2] : OFFSETS[3]],
      mat(3, W1_SHAPE),
      pw[OFFSETS[4] : OFFSETS[5]],
      mat(5, W2_SHAPE),
      pw[OFFSETS[6] : OFFSETS[7]],
    )

  def _silu(self, x):
    ca = self.ca
    return x / (1.0 + ca.exp(-x))

  def _world_vel(self, x, physics):
    ca = self.ca
    lf, lr = physics[0], physics[1]
    theta, vf, beta_f, beta_r = x[2], x[3], x[4], x[5]
    omega = vf * ca.sin(beta_f - beta_r) / ((lf + lr) * ca.cos(beta_r))
    vx_b = vf * ca.cos(beta_f)
    vy_b = vf * ca.sin(beta_f) - lf * omega
    return vx_b * ca.cos(theta) - vy_b * ca.sin(theta), vx_b * ca.sin(theta) + vy_b * ca.cos(theta), omega

  def _ode(self, x, u, pw, physics):
    ca = self.ca
    max_delta, steering_time_constant = physics[2], physics[3]
    delta = x[6]
    x_dot, y_dot, omega = self._world_vel(x, physics)
    delta_dot = (u[1] * max_delta - delta) / (steering_time_constant * 3.0)
    x_scale, w0, b0, w1, b1, w2, b2 = self._unpack_pw(pw)
    phi = ca.vertcat(x[3:7] / x_scale, u)
    h = self._silu(w0 @ phi + b0)
    h = self._silu(w1 @ h + b1)
    learned = w2 @ h + b2
    return ca.vertcat(x_dot, y_dot, omega, learned[0], learned[1], learned[2], delta_dot)

  def _rk4(self, x, u, pw, physics, dt):
    k1 = self._ode(x, u, pw, physics)
    k2 = self._ode(x + 0.5 * dt * k1, u, pw, physics)
    k3 = self._ode(x + 0.5 * dt * k2, u, pw, physics)
    k4 = self._ode(x + dt * k3, u, pw, physics)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

  def _unpack_pw_dt(self, pw):
    ca = self.ca

    def mat(i: int, shape: tuple[int, int]):
      return ca.reshape(pw[DT_OFFSETS[i] : DT_OFFSETS[i + 1]], shape[1], shape[0]).T

    return (
      pw[DT_OFFSETS[0] : DT_OFFSETS[1]],
      mat(1, DT_W0_SHAPE),
      pw[DT_OFFSETS[2] : DT_OFFSETS[3]],
      mat(3, DT_W1_SHAPE),
      pw[DT_OFFSETS[4] : DT_OFFSETS[5]],
      mat(5, DT_W2_SHAPE),
      pw[DT_OFFSETS[6] : DT_OFFSETS[7]],
    )

  def _pose_rk4(self, x, physics, dt):
    """RK4 on the pose rows with the velocity block held over the step; theta is left unwrapped."""
    ca = self.ca

    def pose_dot(s):
      x_dot, y_dot, omega = self._world_vel(s, physics)
      return ca.vertcat(x_dot, y_dot, omega, 0.0, 0.0, 0.0, 0.0)

    k1 = pose_dot(x)
    k2 = pose_dot(x + 0.5 * dt * k1)
    k3 = pose_dot(x + 0.5 * dt * k2)
    k4 = pose_dot(x + dt * k3)
    return (x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))[0:3]

  def _dt_step(self, x, u, pw, physics, dt):
    """The discrete MLP's one-step map; see ``common.dt_mlp_step_smooth_np``."""
    ca = self.ca
    max_delta, steering_time_constant = physics[2], physics[3]
    delta = x[6]
    x_scale, w0, b0, w1, b1, w2, b2 = self._unpack_pw_dt(pw)
    phi = ca.vertcat(ca.vertcat(x[3], x[4] - delta, x[5], delta) / x_scale, u[1], u[0])
    smooth_relu = lambda t: 0.5 * (t + ca.sqrt(t * t + DT_RELU_EPS**2))  # noqa: E731
    h = smooth_relu(ca.mtimes(w0, phi) + b0)
    h = smooth_relu(ca.mtimes(w1, h) + b1)
    learned = ca.mtimes(w2, h) + b2
    delta_next = delta + dt * (u[1] * max_delta - delta) / steering_time_constant
    return ca.vertcat(self._pose_rk4(x, physics, dt), learned[0], learned[1] + delta_next, learned[2], delta_next)

  def _dt_step_batched(self, states, us, pw, physics, dt) -> list[Any]:
    """``_dt_step`` for every car at once: the MLP layers become ``W @ [phi_1 ... phi_C]``."""
    ca = self.ca
    max_delta, steering_time_constant = physics[2], physics[3]
    x_scale, w0, b0, w1, b1, w2, b2 = self._unpack_pw_dt(pw)
    n = len(states)
    phis = [ca.vertcat(ca.vertcat(x[3], x[4] - x[6], x[5], x[6]) / x_scale, u[1], u[0]) for x, u in zip(states, us, strict=True)]
    smooth_relu = lambda t: 0.5 * (t + ca.sqrt(t * t + DT_RELU_EPS**2))  # noqa: E731
    h = smooth_relu(ca.mtimes(w0, ca.horzcat(*phis)) + ca.repmat(b0, 1, n))
    h = smooth_relu(ca.mtimes(w1, h) + ca.repmat(b1, 1, n))
    learned = ca.mtimes(w2, h) + ca.repmat(b2, 1, n)
    out = []
    for i, (x, u) in enumerate(zip(states, us, strict=True)):
      delta = x[6]
      delta_next = delta + dt * (u[1] * max_delta - delta) / steering_time_constant
      out.append(ca.vertcat(self._pose_rk4(x, physics, dt), learned[0, i], learned[1, i] + delta_next, learned[2, i], delta_next))
    return out

  def _step(self, x, u, pw, physics, dt):
    return self._dt_step(x, u, pw, physics, dt) if self.filt_cfg.model == "dt" else self._rk4(x, u, pw, physics, dt)

  def _pair_b(self, xi, xj, physics):
    """Order-1 hyperbolic pair barrier; see ``common.HCBFConfig``."""
    ca = self.ca
    hcbf, R = self.loop_cfg.hcbf, self.loop_cfg.safety_radius
    p = xj[0:2] - xi[0:2]
    vxi, vyi, _ = self._world_vel(xi, physics)
    vxj, vyj, _ = self._world_vel(xj, physics)
    v = ca.vertcat(vxj - vxi, vyj - vyi)
    r = ca.sqrt(ca.dot(p, p))
    v_x = (p[0] * v[0] + p[1] * v[1]) / r
    v_y = (p[0] * v[1] - p[1] * v[0]) / r
    d_eps = ca.sqrt((r - R) ** 2 + hcbf.eps**2)
    s = (r - R) / d_eps
    # a_env is the braking envelope V(d) = envelope_c d^envelope_q: the largest closing speed
    # the pair can still stop away within the clearance it has. The shipped constants are one
    # conservative fit covering both vehicle models — see common.HCBFConfig.
    a_env = hcbf.envelope_c * d_eps**hcbf.envelope_q
    q = ca.sqrt(d_eps * (r + R)) / R * v_y
    return v_x + s * ca.sqrt(ca.sqrt(a_env**4 + q**4))

  def _wall_b(self, xi, physics) -> list[Any]:
    ca = self.ca
    m = self.loop_cfg.wall_margin
    x_min, x_max, y_min, y_max = [physics[i] for i in range(4, 8)]
    vx, vy, _ = self._world_vel(xi, physics)
    clearances = [xi[0] - (x_min + m), (x_max - m) - xi[0], xi[1] - (y_min + m), (y_max - m) - xi[1]]
    out = []
    for clearance, v_closing in zip(clearances, (-vx, vx, -vy, vy), strict=True):
      d_eps = ca.sqrt(clearance * clearance + self.loop_cfg.wall_eps**2)
      s = clearance / d_eps
      v_max = self.loop_cfg.hcbf.single_envelope_c * d_eps**self.loop_cfg.hcbf.envelope_q
      out.append(s * v_max - v_closing)
    return out

  def _build(self) -> None:
    ca = self.ca
    z = self._sym_t.sym("z", self.n_z)
    p = self._sym_t.sym("p", self.n_p)
    bar_x = p[: NSTATE * self.ncars]
    u_des = p[NSTATE * self.ncars : NSTATE * self.ncars + self.n_u]
    offset = NSTATE * self.ncars + self.n_u
    pw = p[offset : offset + self.n_pw]
    physics = p[offset + self.n_pw : offset + self.n_pw + N_PHYSICS]
    dt = p[-1]
    u = z[: self.n_u]
    slack = z[self.n_u :]
    states = [bar_x[NSTATE * i : NSTATE * (i + 1)] for i in range(self.ncars)]
    us = [u[NCTRL * i : NCTRL * (i + 1)] for i in range(self.ncars)]
    if self._mlp == "batched":
      assert self.filt_cfg.model == "dt", "the batched MLP is only written for the discrete model"
      states_next = self._dt_step_batched(states, us, pw, physics, dt)
    else:
      states_next = [self._step(states[i], us[i], pw, physics, dt) for i in range(self.ncars)]

    rows = []
    for i in range(self.ncars):
      for j in range(i + 1, self.ncars):
        b_next = self._pair_b(states_next[i], states_next[j], physics)
        rows.append(b_next - (1.0 - self.loop_cfg.pair_gamma) * self._pair_b(states[i], states[j], physics))
    if self.loop_cfg.arena_avoidance:
      for i in range(self.ncars):
        for b_next, b_cur in zip(self._wall_b(states_next[i], physics), self._wall_b(states[i], physics), strict=True):
          rows.append(b_next - (1.0 - self.loop_cfg.wall_gamma) * b_cur)
    assert len(rows) == self.n_s
    g = ca.vertcat(*rows) + slack if rows else self._sym_t.zeros(0)
    weights = np.tile(np.asarray(self.filt_cfg.R, dtype=np.float64), self.ncars)
    du = u - u_des
    cost = ca.dot(du, ca.DM(weights) * du) + self.filt_cfg.slack_weight * ca.sum1(slack)

    self.cost_fn = ca.Function("ctdt_cost", [z, p], [cost])
    self.z_expr = z
    self.p_expr = p
    self.cost_expr = cost
    self.g_expr = g
    self.g_fn = ca.Function("ctdt_g", [z, p], [g])
    self.jac_fn = ca.Function("ctdt_jac", [z, p], [ca.jacobian(g, z)])
    lam = self._sym_t.sym("lam", int(g.size1()))
    sigma = self._sym_t.sym("sigma")
    self.hess_fn = ca.Function("ctdt_hess_lag", [z, p, sigma, lam], [ca.hessian(sigma * cost + ca.dot(lam, g), z)[0]])


def _silu_expr(x: sc.Expr) -> sc.Expr:
  return x / (1.0 + (-x).exp())


def _unpack_pw_expr(pw: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr, sc.Expr, sc.Expr, sc.Expr, sc.Expr]:
  x_scale = pw[OFFSETS[0] : OFFSETS[1]]
  w0 = pw[OFFSETS[1] : OFFSETS[2]].reshape(W0_SHAPE)
  b0 = pw[OFFSETS[2] : OFFSETS[3]]
  w1 = pw[OFFSETS[3] : OFFSETS[4]].reshape(W1_SHAPE)
  b1 = pw[OFFSETS[4] : OFFSETS[5]]
  w2 = pw[OFFSETS[5] : OFFSETS[6]].reshape(W2_SHAPE)
  b2 = pw[OFFSETS[6] : OFFSETS[7]]
  return x_scale, w0, b0, w1, b1, w2, b2


def _world_vel_expr(state: sc.Expr, physics: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr]:
  lf, lr = physics[0], physics[1]
  theta, vf, beta_f, beta_r = state[2], state[3], state[4], state[5]
  omega = vf * (beta_f - beta_r).sin() / ((lf + lr) * beta_r.cos())
  vx_b = vf * beta_f.cos()
  vy_b = vf * beta_f.sin() - lf * omega
  return vx_b * theta.cos() - vy_b * theta.sin(), vx_b * theta.sin() + vy_b * theta.cos(), omega


@sc.function(
  sc.arg("state", NSTATE),
  sc.arg("u", NCTRL),
  sc.arg("pw", N_PW),
  sc.arg("physics", N_PHYSICS),
  outputs=sc.arg("xdot", NSTATE),
  name="ctdt_ctfull_ode",
)
def scaly_ctfull_ode_fn(state: sc.Expr, u: sc.Expr, pw: sc.Expr, physics: sc.Expr) -> sc.Expr:
  max_delta, steering_time_constant = physics[2], physics[3]
  delta = state[6]
  x_dot, y_dot, omega = _world_vel_expr(state, physics)
  delta_dot = (u[1] * max_delta - delta) / (steering_time_constant * 3.0)
  x_scale, w0, b0, w1, b1, w2, b2 = _unpack_pw_expr(pw)
  phi = sc.concat([state[3:7] / x_scale, u])
  h = _silu_expr((w0 @ phi + b0))
  h = _silu_expr((w1 @ h + b1))
  learned = w2 @ h + b2
  return sc.stack([x_dot, y_dot, omega, learned[0], learned[1], learned[2], delta_dot])


@sc.function(
  sc.arg("state", NSTATE),
  sc.arg("u", NCTRL),
  sc.arg("pw", N_PW),
  sc.arg("physics", N_PHYSICS),
  sc.arg("dt", 1),
  outputs=sc.arg("next", NSTATE),
  name="ctdt_ctfull_rk4",
)
def scaly_ctfull_rk4_fn(state: sc.Expr, u: sc.Expr, pw: sc.Expr, physics: sc.Expr, dt: sc.Expr) -> sc.Expr:
  h = dt[0]
  k1 = scaly_ctfull_ode_fn(state, u, pw, physics)
  k2 = scaly_ctfull_ode_fn(state + 0.5 * h * k1, u, pw, physics)
  k3 = scaly_ctfull_ode_fn(state + 0.5 * h * k2, u, pw, physics)
  k4 = scaly_ctfull_ode_fn(state + h * k3, u, pw, physics)
  return state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _smooth_relu_expr(x: sc.Expr) -> sc.Expr:
  return 0.5 * (x + (x * x + DT_RELU_EPS**2).sqrt())


def _unpack_pw_dt_expr(pw: sc.Expr) -> tuple[sc.Expr, ...]:
  return (
    pw[DT_OFFSETS[0] : DT_OFFSETS[1]],
    pw[DT_OFFSETS[1] : DT_OFFSETS[2]].reshape(DT_W0_SHAPE),
    pw[DT_OFFSETS[2] : DT_OFFSETS[3]],
    pw[DT_OFFSETS[3] : DT_OFFSETS[4]].reshape(DT_W1_SHAPE),
    pw[DT_OFFSETS[4] : DT_OFFSETS[5]],
    pw[DT_OFFSETS[5] : DT_OFFSETS[6]].reshape(DT_W2_SHAPE),
    pw[DT_OFFSETS[6] : DT_OFFSETS[7]],
  )


@sc.function(sc.arg("state", NSTATE), sc.arg("physics", N_PHYSICS), outputs=sc.arg("posedot", NSTATE), name="ctdt_pose_dot")
def scaly_pose_dot_fn(state: sc.Expr, physics: sc.Expr) -> sc.Expr:
  x_dot, y_dot, omega = _world_vel_expr(state, physics)
  zero = 0.0 * state[3]
  return sc.stack([x_dot, y_dot, omega, zero, zero, zero, zero])


@sc.function(
  sc.arg("state", NSTATE),
  sc.arg("u", NCTRL),
  sc.arg("pw", N_PW_DT),
  sc.arg("physics", N_PHYSICS),
  sc.arg("dt", 1),
  outputs=sc.arg("next", NSTATE),
  name="ctdt_dt_mlp_step",
)
def scaly_dt_mlp_step_fn(state: sc.Expr, u: sc.Expr, pw: sc.Expr, physics: sc.Expr, dt: sc.Expr) -> sc.Expr:
  """The discrete MLP's one-step map; see ``common.dt_mlp_step_smooth_np``."""
  h_dt = dt[0]
  max_delta, steering_time_constant = physics[2], physics[3]
  delta = state[6]
  k1 = scaly_pose_dot_fn(state, physics)
  k2 = scaly_pose_dot_fn(state + 0.5 * h_dt * k1, physics)
  k3 = scaly_pose_dot_fn(state + 0.5 * h_dt * k2, physics)
  k4 = scaly_pose_dot_fn(state + h_dt * k3, physics)
  pose = state + (h_dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
  x_scale, w0, b0, w1, b1, w2, b2 = _unpack_pw_dt_expr(pw)
  phi = sc.concat([sc.stack([state[3], state[4] - delta, state[5], delta]) / x_scale, sc.stack([u[1], u[0]])])
  h = _smooth_relu_expr((w0 @ phi + b0))
  h = _smooth_relu_expr((w1 @ h + b1))
  learned = w2 @ h + b2
  delta_next = delta + h_dt * (u[1] * max_delta - delta) / steering_time_constant
  return sc.stack([pose[0], pose[1], pose[2], learned[0], learned[1] + delta_next, learned[2], delta_next])


def build_scaly_oracle(loop_cfg: ClosedLoopConfig, filt_cfg: FilterConfig) -> sc.Function:
  """Build the safety filter's tracking cost and discrete barrier rows."""
  ncars = loop_cfg.ncars
  n_u = NCTRL * ncars
  n_s = loop_cfg.n_slack

  def constant(size: int) -> sc.TensorType:
    return sc.TensorType((size,), diff=False)

  @sc.function(
    sc.arg("z", n_u + n_s),
    sc.arg("bar_x", constant(NSTATE * ncars)),
    sc.arg("u_des", constant(n_u)),
    sc.arg("pw", constant(filter_n_pw(filt_cfg))),
    sc.arg("physics", constant(N_PHYSICS)),
    sc.arg("dt", constant(1)),
    outputs=sc.group(sc.arg("cost", ()), sc.arg("g", n_s)),
    name=f"ctdt_scaly_oracle_N{ncars}_{'walls' if loop_cfg.arena_avoidance else 'pairs'}",
  )
  def oracle(z: sc.Expr, bar_x: sc.Expr, u_des: sc.Expr, pw: sc.Expr, physics: sc.Expr, dt: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    return _scaly_oracle_outputs((z, bar_x, u_des, pw, physics, dt), loop_cfg, filt_cfg)

  return oracle


def _scaly_oracle_outputs(
  inputs: tuple[sc.Expr, sc.Expr, sc.Expr, sc.Expr, sc.Expr, sc.Expr], loop_cfg: ClosedLoopConfig, filt_cfg: FilterConfig
) -> tuple[sc.Expr, sc.Expr]:
  """Build the objective and barrier rows traced by ``build_scaly_oracle``."""
  z, bar_x, u_des, pw, physics, dt = inputs
  ncars = loop_cfg.ncars
  n_u = NCTRL * ncars
  n_s = loop_cfg.n_slack
  u = z[:n_u]
  slack = z[n_u:]
  step_fn = scaly_dt_mlp_step_fn if filt_cfg.model == "dt" else scaly_ctfull_rk4_fn
  states_next = sc.vmap(step_fn, ncars)(bar_x, u, sc.broadcast(pw), sc.broadcast(physics), sc.broadcast(dt)).ravel()
  hcbf, R = loop_cfg.hcbf, loop_cfg.safety_radius

  def pair_b(xi: sc.Expr, xj: sc.Expr, physics: sc.Expr) -> sc.Expr:
    """Order-1 hyperbolic pair barrier; see ``common.HCBFConfig``."""
    px, py = xj[0] - xi[0], xj[1] - xi[1]
    vxi, vyi, _ = _world_vel_expr(xi, physics)
    vxj, vyj, _ = _world_vel_expr(xj, physics)
    vx, vy = vxj - vxi, vyj - vyi
    r = (px * px + py * py).sqrt()
    v_x = (px * vx + py * vy) / r
    v_y = (px * vy - py * vx) / r
    d_eps = ((r - R) * (r - R) + hcbf.eps**2).sqrt()
    s = (r - R) / d_eps
    # a_env is the braking envelope V(d) = envelope_c d^envelope_q: the largest closing speed
    # the pair can still stop away within the clearance it has. The shipped constants are one
    # conservative fit covering both vehicle models — see common.HCBFConfig.
    a_env = hcbf.envelope_c * d_eps**hcbf.envelope_q
    q = (d_eps * (r + R)).sqrt() / R * v_y
    return v_x + s * (a_env**4 + q**4).sqrt().sqrt()

  m = loop_cfg.wall_margin

  def wall_b(xi: sc.Expr, physics: sc.Expr) -> sc.Expr:
    x_min, x_max, y_min, y_max = [physics[i] for i in range(4, 8)]
    vx, vy, _ = _world_vel_expr(xi, physics)
    clearances = [xi[0] - (x_min + m), (x_max - m) - xi[0], xi[1] - (y_min + m), (y_max - m) - xi[1]]
    out = []
    for clearance, v_closing in zip(clearances, (-vx, vx, -vy, vy), strict=True):
      d_eps = (clearance * clearance + loop_cfg.wall_eps**2).sqrt()
      s = clearance / d_eps
      v_max = hcbf.single_envelope_c * d_eps**hcbf.envelope_q
      out.append((s * v_max - v_closing))
    return sc.stack(out)

  @sc.function(
    sc.arg("xi", NSTATE),
    sc.arg("xj", NSTATE),
    sc.arg("xi_next", NSTATE),
    sc.arg("xj_next", NSTATE),
    sc.arg("physics", N_PHYSICS),
    outputs=sc.arg("g", 1),
    name="pair_hcbf",
  )
  def pair_hcbf(xi: sc.Expr, xj: sc.Expr, xi_next: sc.Expr, xj_next: sc.Expr, physics: sc.Expr) -> sc.Expr:
    return sc.stack([pair_b(xi_next, xj_next, physics) - (1.0 - loop_cfg.pair_gamma) * pair_b(xi, xj, physics)])

  @sc.function(
    sc.arg("state", NSTATE),
    sc.arg("state_next", NSTATE),
    sc.arg("physics", N_PHYSICS),
    outputs=sc.arg("g", 4),
    name="wall_hcbf",
  )
  def wall_hcbf(state: sc.Expr, state_next: sc.Expr, physics: sc.Expr) -> sc.Expr:
    return wall_b(state_next, physics) - (1.0 - loop_cfg.wall_gamma) * wall_b(state, physics)

  rows: list[sc.Expr] = []
  if loop_cfg.n_pairs:
    pairs = np.triu_indices(ncars, k=1)
    idx_i, idx_j = [np.concatenate([np.arange(NSTATE) + k * NSTATE for k in bodies]) for bodies in pairs]
    rows.append(
      sc.vmap(pair_hcbf, loop_cfg.n_pairs)(
        sc.gather(bar_x, idx_i), sc.gather(bar_x, idx_j), sc.gather(states_next, idx_i), sc.gather(states_next, idx_j), sc.broadcast(physics)
      ).ravel()
    )
  if loop_cfg.arena_avoidance:
    rows.append(sc.vmap(wall_hcbf, ncars)(bar_x, states_next, sc.broadcast(physics)).ravel())
  g = (sc.concat(rows) + slack) if rows else sc.const(np.zeros((0,)))
  assert g.shape == (n_s,)
  diff = u - u_des
  weights = sc.const(np.tile(np.asarray(filt_cfg.R, dtype=np.float64), ncars))
  cost = sc.dot(diff, weights * diff) + filt_cfg.slack_weight * slack.sum()
  return cost, g


def build_scaly_nlp(
  loop_cfg: ClosedLoopConfig,
  filt_cfg: FilterConfig,
  *,
  solver: str = "ipopt",
  options: dict[str, str | int | float] | None = None,
) -> sc.Solver:
  """Build the safety-filter NLP over car controls and nonnegative barrier slacks."""
  base = build_scaly_oracle(loop_cfg, filt_cfg)
  n_u, n_s = NCTRL * loop_cfg.ncars, loop_cfg.n_slack
  vars_tree = sc.group(sc.arg("u", (n_u,)), sc.arg("s", (n_s,)))
  params_tree = sc.group(
    sc.arg("bar_x", NSTATE * loop_cfg.ncars),
    sc.arg("u_des", n_u),
    sc.arg("pw", filter_n_pw(filt_cfg)),
    sc.arg("physics", N_PHYSICS),
    sc.arg("dt", 1),
  )
  problem_name = base.name.replace("_oracle", "_problem")

  @sc.problem(vars=vars_tree, params=params_tree, name=problem_name)
  def problem(
    variables: tuple[sc.Expr, sc.Expr], params: tuple[sc.Expr, sc.Expr, sc.Expr, sc.Expr, sc.Expr]
  ) -> sc.ProblemSpec[tuple[sc.Expr, sc.Expr]]:
    u, s = variables
    cost, constraints = _scaly_oracle_outputs((sc.concat([u, s]), *params), loop_cfg, filt_cfg)
    inequalities = (sc.bounded(constraints, lo=sc.const(np.zeros(n_s)), name="barrier"),) if n_s else ()
    return sc.ProblemSpec(
      minimize=cost,
      ineq=inequalities,
      lb=(sc.const(-np.ones(n_u)), sc.const(np.zeros(n_s))),
      ub=(sc.const(np.ones(n_u)), sc.const(np.full(n_s, np.inf))),
    )

  return sc.solver(problem, solver, name=base.name.replace("_oracle", f"_{solver}_nlp"), options=options)
