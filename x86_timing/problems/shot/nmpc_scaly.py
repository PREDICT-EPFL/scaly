"""The hovercraft's shot NLP (holohover_planner/shot_mpc/shot_nlp.py) in Scaly, solved with Fatrop.

Same variables in the same stage order as the CasADi version, so a recorded guess can be replayed:
  stage 0: x t u | stage k: x t u_last u s_box s_av s_wall | stage N: x t phi vp zeta s_box s_reg s_wall
"""
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated

import numpy as np

import scaly as sc
from scaly.solvers.stages import StageLayout

HERE = Path(__file__).resolve().parent
P = SimpleNamespace(**json.loads((HERE / "params.json").read_text()))
N, NW, NP = P.N, 7 + 12 * (P.N - 1) + 12, 25
CLIP, ZETA_MIN = 2e-3, 1e-3
UMAX = np.array(P.F_max[:2]) / P.m_R
KAPPA, C_W = (1 + P.e) * P.m_R / (P.m_R + P.m_p), (1 + P.e_t_w) * P.mu_w * (1 + P.e_w)
w_side, x_mid, h_eff, R = 0.5 * P.W - P.r_p, 0.5 * P.X, P.h - P.r_p - P.goal_margin, P.r_R + P.r_p
x_hi, y_hi = x_mid - P.r_R, 0.5 * P.W - P.r_R
x_lo_c, y_hi_c = P.r_R + P.wall_clearance, y_hi - P.wall_clearance
d_min = R + P.delta / N

type W = Annotated[sc.VectorXd, NW]
type Par = Annotated[sc.VectorXd, NP]  # the CasADi p (23), then t_lo, t_hi
type Stage = Annotated[sc.VectorXd, 12]
type Next = Annotated[sc.VectorXd, 7]


def phi(t, g):
  return (1 - (-g * t).exp()) / g


def step(x, u, t):
  g, dt = P.gamma, t / N
  e1 = (-g * dt).exp()
  a = (1 - e1) / g
  b = (dt - a) / g
  return x[:2] + a * x[2:4] + b * u, e1 * x[2:4] + a * u


@sc.function
def gap(z: Stage, nxt: Next) -> Next:
  """Dynamics of an inner stage: robot, t_f and the last input."""
  p, v = step(z[:4], z[7:9], z[4])
  return nxt - sc.concat([p, v, z[4:5], z[7:9]])


@sc.function
def path(z: Stage, k: sc.Scalar64, par: Par) -> Annotated[sc.VectorXd, 8]:
  """Own half, wall clearance and puck avoidance of node k, each less its slack: <= 0."""
  x, y, t = z[0], z[1], k / N * z[4]
  q0, v0, qb, vb, tb = par[12:14], par[14:16], par[18:20], par[20:22], par[22]
  pp = sc.where(t < tb, qb + vb * phi(t, P.gamma_p), q0 + v0 * phi(t, P.gamma_p))
  av = (d_min**2 - sc.sumsqr(z[:2] - pp)) / (2 * d_min)
  box, wall = z[9], z[11]
  return sc.stack([x - x_hi - box, P.r_R - x - box, y - y_hi - box, -y_hi - y - box, x_lo_c - x - wall, y - y_hi_c - wall, -y_hi_c - y - wall, av - z[10]])


@sc.function
def stage_cost(z: Stage) -> sc.Scalar64:
  u = z[7:9] / sc.const(UMAX)
  du = u - z[5:7] / sc.const(UMAX)
  return P.w_u / N * z[4] * sc.sumsqr(u) + P.w_du * sc.sumsqr(du) + P.w_slack * (z[9] + z[10]) + P.w_wall * z[11]


def smooth_clip(x, a):
  return 0.5 * (((x + a) ** 2 + CLIP**2).sqrt() - ((x - a) ** 2 + CLIP**2).sqrt())


@sc.function
def terminal(z: Stage, par: Par) -> sc.Tup[Annotated[sc.VectorXd, 5], Annotated[sc.VectorXd, 16], sc.Scalar64]:
  """Impact, aim and wall rows of the last node: equalities, inequalities <= 0, cost."""
  x, t, ph, vp, zeta, s_box, s_reg, s_wall = z[:4], z[4], z[5], z[6:8], z[8], z[9], z[10], z[11]
  ybar, hbar, xbar, hs, s_w, beta, q0, v0, w_p, w_R = par[6], par[7], par[8], par[9], par[10], par[11], par[12:14], par[14:16], par[16], par[17]
  p_c, v_minus = q0 + v0 * phi(t, P.gamma_p), v0 * (-P.gamma_p * t).exp()
  c, s = ph.cos(), ph.sin()
  n, tan = sc.stack([c, s]), sc.stack([-s, c])
  rel = x[2:4] - v_minus
  v_n = sc.dot(rel, n)
  f = smooth_clip((sc.dot(rel, tan) + P.r_R * w_R + P.r_p * w_p) / (3 * (1 + P.e)), P.mu * v_n)
  j = v_n * n + f * tan
  vR_plus = x[2:4] - KAPPA * P.m_p / P.m_R * j
  eq = sc.concat([x[:2] - p_c + R * n, vp - v_minus - KAPPA * j, sc.stack([zeta * vp[0] - vp[0] + P.gamma_p * (xbar - p_c[0])])])

  aim = (p_c[1] - ybar) * vp[0] + (xbar - p_c[0]) * vp[1]
  mouth = hbar * vp[0] - hs * vp[1]
  a, b, lam = vp[0], s_w * vp[1], 3 * P.mu_w * (1 + P.e_w)
  r_w = P.r_p * w_p - 2 * sc.dot(vp - v_minus, tan)
  adverse = 0.5 * (s_w * r_w + ((s_w * r_w) ** 2 + CLIP**2).sqrt())
  regime = s_w**2 * (b * adverse - (a - lam * b) * (b - P.gamma_p * (w_side - s_w * p_c[1])))
  clear = x[:2] + vR_plus * phi(P.t_clear * sc.const(1.0), P.gamma)
  stop = x[0] + vR_plus[0] * P.t_react + vR_plus[0] * vR_plus[0].abs() / (2 * UMAX[0])
  ineq = [P.v_min - v_n, aim - mouth, -aim - mouth, regime - s_reg, beta * b - a - s_reg]
  ineq += [r - s_box for r in (x[0] - x_hi, P.r_R - x[0], x[1] - y_hi, -y_hi - x[1], stop - x_hi, P.r_R - clear[0], clear[1] - y_hi, -y_hi - clear[1])]
  ineq += [x_lo_c - x[0] - s_wall, x[1] - y_hi_c - s_wall, -y_hi_c - x[1] - s_wall]
  e_aim = aim / vp[0] / hbar
  cost = P.w_t / P.t_ref * t - P.w_T / P.T_ref / P.gamma_p * zeta.log() + P.w_a * e_aim**2 + P.w_slack * s_box + P.w_regime * s_reg + P.w_wall * s_wall
  return eq, sc.stack(ineq), cost


@sc.function
def clear_rows(z: Stage, par: Par) -> sc.Vector3d:
  """Wall clearance of the robot t_clear after the impact."""
  v0, w_p, w_R, t, ph, x = par[14:16], par[16], par[17], z[4], z[5], z[:4]
  v_minus = v0 * (-P.gamma_p * t).exp()
  c, s = ph.cos(), ph.sin()
  n, tan = sc.stack([c, s]), sc.stack([-s, c])
  rel = x[2:4] - v_minus
  v_n = sc.dot(rel, n)
  f = smooth_clip((sc.dot(rel, tan) + P.r_R * w_R + P.r_p * w_p) / (3 * (1 + P.e)), P.mu * v_n)
  q = x[:2] + (x[2:4] - KAPPA * P.m_p / P.m_R * (v_n * n + f * tan)) * phi(P.t_clear * sc.const(1.0), P.gamma)
  return sc.stack([x_lo_c - q[0], q[1] - y_hi_c, -y_hi_c - q[1]]) - z[11]


def bounds():
  inf = np.inf
  lo, hi = np.full(NW, -inf), np.full(NW, inf)
  for k in range(N + 1):
    o = 0 if k == 0 else 7 + 12 * (k - 1)
    if k < N:
      i = o + (5 if k == 0 else 7)
      lo[i : i + 2], hi[i : i + 2] = -UMAX, UMAX
    if k > 0:
      lo[o + 9 : o + 12] = 0.0
  o = NW - 12
  lo[o + 6], lo[o + 8], hi[o + 8] = P.eps, ZETA_MIN, 1.0
  return lo, hi


LO, HI = bounds()


@sc.problem("shot")
def shot(z: W, par: Par) -> sc.ProblemSpec[W]:
  M, o = N - 1, NW - 12
  t_lo, t_hi, last = par[23], par[24], z[o:]
  p0, v0 = step(z[:4], z[5:7], z[4])
  pN, vN = step(z[o - 12 : o - 8], z[o - 5 : o - 3], z[o - 8])
  gaps = sc.vmap(gap, M - 1)(sc.window(z, 7, 12), sc.window(z, 19, 12))
  eqN, ineqN, costN = terminal(last, par)
  rows = sc.vmap(path, M)(sc.window(z, 7, 12), sc.const(np.arange(1.0, N)), sc.broadcast(par))
  u0, um = z[5:7] / sc.const(UMAX), par[4:6] / sc.const(UMAX)
  cost = P.w_u / N * z[4] * sc.sumsqr(u0) + P.w_du * sc.sumsqr(u0 - um) + sc.vmap(stage_cost, M)(sc.window(z, 7, 12)).sum() + costN
  return sc.ProblemSpec(
    minimize=cost,
    eq=(z[:4] - par[:4], z[7:14] - sc.concat([p0, v0, z[4:5], z[5:7]]), gaps.ravel(), z[o : o + 5] - sc.concat([pN, vN, z[o - 8 : o - 7]]), eqN),
    ineq=(sc.bounded(rows.ravel(), hi=0.0), sc.bounded(ineqN, hi=0.0), sc.bounded(clear_rows(last, par), hi=0.0)),
    lb=sc.concat([sc.const(LO[:4]), t_lo.reshape((1,)), sc.const(LO[5:])]),
    ub=sc.concat([sc.const(HI[:4]), t_hi.reshape((1,)), sc.const(HI[5:])]),
  )


def layout():
  """The stage sizes, given by hand as in the CasADi version: Scaly's detection takes the impact rows,
  whose last variables are the terminal controls phi, vp and zeta, for the dynamics of further stages."""
  r = lambda a, n: tuple(range(a, a + n))
  dyn = tuple(r(4 + 7 * k, 7) for k in range(N - 1)) + (r(4 + 7 * (N - 1), 5),)
  e = 4 + 7 * (N - 1) + 5
  i = e + 5
  return StageLayout(nx=(5, *(7,) * (N - 1), 5), nu=(2, *(5,) * (N - 1), 7), dynamics=dyn,
    eq=(r(0, 4), *((),) * (N - 1), r(e, 5)), ineq=((), *(r(i + 8 * k, 8) for k in range(N - 1)), r(i + 8 * (N - 1), 19)))


def solver(**options):
  return sc.solver(replace(shot, stage_layout=layout()), "fatrop", options={"max_iter": P.max_iter, "tol": P.tol, **options})
