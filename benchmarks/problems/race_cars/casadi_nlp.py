"""CasADi mirror of the race-car tracking formulation for derivative comparisons."""

from __future__ import annotations

from typing import Any

import numpy as np

from benchmarks.problems.race_cars import CAR_LENGTH, CAR_WIDTH, DELTA_MAX, N_PARAMS, NU, NX, NZ, T_MAX, n_param


def _continuous_dynamics(ca, x, u, params):
  wheelbase, _, mass, c_m0, c_r0, c_r1, c_r2 = [params[i] for i in range(N_PARAMS)]
  phi, v = x[2], x[3]
  throttle, delta = u[0], u[1]
  beta = 0.5 * delta
  vx = v * ca.cos(beta)
  return ca.vertcat(
    v * ca.cos(phi + beta),
    v * ca.sin(phi + beta),
    v * ca.sin(beta) / (0.5 * wheelbase),
    (c_m0 * throttle - (c_r0 + c_r1 * vx + c_r2 * vx * vx) * ca.tanh(10 * vx)) / mass,
  )


def _rk4(ca, x, u, params):
  dt = params[1]
  k1 = _continuous_dynamics(ca, x, u, params)
  k2 = _continuous_dynamics(ca, x + dt / 2 * k1, u, params)
  k3 = _continuous_dynamics(ca, x + dt / 2 * k2, u, params)
  k4 = _continuous_dynamics(ca, x + dt * k3, u, params)
  return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def build_casadi_race_car_nlp(config, sym_t=None, *, dynamics: bool = True) -> dict[str, Any]:
  """Return the symbolic pieces of the OCP, in Scaly's row and column order.

  Set ``dynamics=False`` only when the caller replaces ``h_eq`` with an equivalent encoding.
  """

  import casadi

  sym_t = casadi.MX if sym_t is None else sym_t
  ca = casadi
  n = config.horizon
  z = sym_t.sym("z", NZ * (n + 1))
  p = sym_t.sym("p", n_param(n))
  params = p[NX * (n + 1) :]
  c_m0, c_r0, c_r1, c_r2 = params[3], params[4], params[5], params[6]
  half_length, half_width = 0.5 * CAR_LENGTH, 0.5 * CAR_WIDTH

  weights: list[float] = []
  residuals = []
  corridor = []
  for i in range(n + 1):
    zi, ref = z[i * NZ : (i + 1) * NZ], p[i * NX : (i + 1) * NX]
    v_ref = ref[3]
    throttle_ref = ca.tanh(10.0 * v_ref) * (c_r0 + c_r1 * v_ref + c_r2 * v_ref * v_ref) / c_m0
    weights.extend([config.r_throttle, config.r_steering])
    residuals.extend([zi[NX] - throttle_ref, zi[NX + 1]])
    if i == 0:
      continue
    cos_ref, sin_ref = ca.cos(ref[2]), ca.sin(ref[2])
    dx, dy = zi[0] - ref[0], zi[1] - ref[1]
    e_lon = cos_ref * dx + sin_ref * dy
    e_lat = -sin_ref * dx + cos_ref * dy
    d_phi, d_v = zi[2] - ref[2], zi[3] - v_ref
    if i == n:
      weights.extend([config.q_lon_f, config.q_lat_f, config.q_phi_f, config.q_v_f])
    else:
      weights.extend([config.q_lon, config.q_lat, config.q_phi, config.q_v])
    residuals.extend([e_lon, e_lat, d_phi, d_v])
    reach = e_lat + half_length * ca.sin(d_phi)
    corridor.extend([reach + half_width * ca.cos(d_phi), reach - half_width * ca.cos(d_phi)])
  stacked = ca.vertcat(*residuals)
  cost = ca.dot(ca.DM(np.array(weights)), stacked * stacked)

  eq = [z[:NX] - p[:NX]]
  for i in range(n) if dynamics else ():
    zi = z[i * NZ : (i + 1) * NZ]
    eq.append(_rk4(ca, zi[:NX], zi[NX : NX + NU], params) - z[(i + 1) * NZ : (i + 1) * NZ + NX])

  lb, ub = np.full(NZ * (n + 1), -np.inf), np.full(NZ * (n + 1), np.inf)
  for i in range(n + 1):
    lb[i * NZ + 3], ub[i * NZ + 3] = 0.0, config.max_speed
    lb[i * NZ + NX : (i + 1) * NZ] = [-T_MAX, -DELTA_MAX]
    ub[i * NZ + NX : (i + 1) * NZ] = [T_MAX, DELTA_MAX]
  return {
    "z": z,
    "p": p,
    "f": cost,
    "h_eq": ca.vertcat(*eq),
    "g_ineq": ca.vertcat(*corridor),
    "n_eq": NX * (n + 1),
    "n_ineq": 2 * n,
    "x_lb": lb,
    "x_ub": ub,
  }
