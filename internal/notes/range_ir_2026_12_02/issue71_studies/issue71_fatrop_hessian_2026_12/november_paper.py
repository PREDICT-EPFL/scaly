"""The stage model, point and independent reference from the 2026-11-09 kernel study."""

from typing import Annotated
import numpy as np


def stage_problem(m, N, *, guard, box_bounds):
  import scaly as sc

  nx = 3 * (2 * m + 1)

  @sc.function
  def force(left: sc.Vector3d, right: sc.Vector3d):
    d = right - left
    squared = sc.sumsqr(d)
    norm = sc.where(squared > 0, squared.sqrt(), 0.0) if guard else squared.sqrt()
    return 1.6 * (1 - 0.0055 / norm) * d

  @sc.function
  def rhs(x: Annotated[sc.AnyTensor, sc.arg('x', nx)], u: sc.Vector3d):
    pos = sc.concat([sc.const(np.zeros(3)), x[: 3 * (m + 1)]])
    links = sc.vmap(force, m + 1)(sc.window(pos, 0, 3), sc.window(pos, 3, 3))
    f = links.ravel() if hasattr(sc.Expr, "ravel") else links.vec()
    return sc.concat([x[3 * (m + 1) :], u, (f[3:] - f[: 3 * m]) / 0.03 + sc.const(np.tile([0, -9.81, 0], m))])

  @sc.function
  def step(x: Annotated[sc.AnyTensor, sc.arg('x', nx)], u: sc.Vector3d):
    h = 2 / N
    k1 = rhs(x, u)
    k2 = rhs(x + h / 2 * k1, u)
    k3 = rhs(x + h / 2 * k2, u)
    k4 = rhs(x + h * k3, u)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

  @sc.function
  def cost(x: Annotated[sc.AnyTensor, sc.arg('x', nx)], u: sc.Vector3d):
    return 25 * sc.sumsqr(x[3 * m : 3 * (m + 1)] - sc.const(np.array([1.0, 0, 0]))) + sc.sumsqr(x[3 * (m + 1) :]) + 0.01 * sc.sumsqr(u)

  @sc.function
  def controls(x: Annotated[sc.AnyTensor, sc.arg('x', nx)], u: sc.Vector3d):
    return u

  bounds = {"u_bounds": (-1, 1)} if box_bounds else {"path": (sc.StageConstraint(controls, lo=-1, hi=1),)}
  ocp = sc.DiscreteOCP(N=N, dynamics=step, stage_cost=cost, name=f"paper_M{m}_N{N}", **bounds)
  return ocp.stage_problem()


def reference(m, N, z, lamdyn):
  import casadi as ca

  nx, nu = 3 * (2 * m + 1), 3
  x, u, lam = ca.SX.sym("x", nx), ca.SX.sym("u", 3), ca.SX.sym("lam", nx)

  def rhs(x, u):
    pos = [ca.SX.zeros(3), *[x[3 * i : 3 * (i + 1)] for i in range(m + 1)]]
    forces = []
    for left, right in zip(pos[:-1], pos[1:]):
      d = right - left
      forces.append(1.6 * (1 - 0.0055 / ca.sqrt(ca.sumsqr(d))) * d)
    return ca.vertcat(x[3 * (m + 1) :], u, *[(forces[i + 1] - forces[i]) / 0.03 + ca.DM([0, -9.81, 0]) for i in range(m)])

  h = 2 / N
  k1 = rhs(x, u)
  k2 = rhs(x + h / 2 * k1, u)
  k3 = rhs(x + h / 2 * k2, u)
  k4 = rhs(x + h * k3, u)
  f = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
  cost = 25 * ca.sumsqr(x[3 * m : 3 * (m + 1)] - ca.DM([1, 0, 0])) + ca.sumsqr(x[3 * (m + 1) :]) + 0.01 * ca.sumsqr(u)
  v = ca.vertcat(x, u)
  lag = cost + ca.dot(lam, f)
  fn = ca.Function("ref", [x, u, lam], [ca.jacobian(f, v), ca.hessian(lag, v)[0], ca.gradient(lag, v)])
  states = z[:-nx].reshape(N, nx + nu)
  jacobians, hessians, gradients = [], [], []
  for row, multiplier in zip(states, lamdyn, strict=True):
    jac, hess, grad = fn(row[:nx], row[nx:], multiplier)
    jacobians.append(np.asarray(jac))
    hessians.append(np.asarray(hess))
    gradients.append(np.asarray(grad).ravel())
  return np.stack(jacobians), np.stack(hessians), np.stack(gradients)


def point(m, N):
  nx = 3 * (2 * m + 1)
  nz = nx + 3
  line = np.linspace(np.zeros(3), [1, 0, 0], m + 2)
  node = np.zeros(nz)
  node[: 3 * m] = line[1 : m + 1].ravel()
  rng = np.random.default_rng(0)
  z = np.r_[np.tile(node, N), node[:nx]] + 0.05 * rng.standard_normal(N * nz + nx)
  lamdyn = rng.uniform(-1, 1, (N, nx))
  initial = node[:nx].copy()
  laminit = rng.uniform(-1, 1, nx)
  lamcontrol = rng.uniform(-1, 1, N * 3)
  return z, initial, lamdyn, laminit, lamcontrol


def sample_and_reference(m, N, kernel, *, box_bounds):
  nx = 3 * (2 * m + 1)
  nz = nx + 3
  z, initial, dynamics_lam, initial_lam, control_lam = point(m, N)
  jac, hess, grad = reference(m, N, z, dynamics_lam)
  if kernel == "jac":
    path = np.zeros((3, nz))
    path[:, nx:] = np.eye(3)
    return (z, initial), (jac, np.eye(nx), np.tile(path, (N, 1, 1)) if not box_bounds else np.zeros((N, 0, nz)), np.zeros((0, nx)))
  blocks = np.concatenate([hess, grad[:, None, :]], axis=1)
  blocks[0, -1, :nx] += initial_lam
  lam = np.r_[initial_lam, dynamics_lam.ravel()]
  if not box_bounds:
    blocks[:, -1, nx:] += control_lam.reshape(N, 3)
    lam = np.r_[lam, control_lam]
  return (z, initial, np.array(1.0), lam), (blocks, np.zeros((nx + 1, nx)))
