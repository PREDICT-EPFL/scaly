"""Kinematics of a 7-joint arm: forward kinematics as a scan, its Jacobian and batched inverse kinematics.

The arm is described by modified Denavit-Hartenberg parameters, here those of a Panda-like arm. Link
``i`` contributes

    T_i(q_i) = RotX(alpha_i) TransX(a_i) RotZ(q_i) TransZ(d_i),

and the flange pose is the product ``T_1 ... T_7`` followed by a fixed offset along the last z axis.
The product is a scan over the links whose carry is the ``3 x 4`` pose, reading one row
``(q_i, a_i, d_i, alpha_i)`` per step. The position Jacobian ``dp/dq`` is ``sc.jacobian`` through the
scan.

Inverse kinematics is damped least squares,

    q <- clip(q + J^T (J J^T + lambda^2 I)^{-1} (p* - p(q)), q_min, q_max),

in a ``while_loop`` that stops when the position error falls below 1e-10 m. One solve is a
``Function``, and ``sc.vmap`` runs it for a whole batch of targets as one loop in the generated C, as
a planner checking the reachability of many grasps would.
"""

import numpy as np

import scaly as sc
from scaly import linalg

NJ = 7
A = np.array([0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088])  # a_{i-1}
D = np.array([0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0])  # d_i
ALPHA = np.array([0.0, -np.pi / 2, np.pi / 2, np.pi / 2, -np.pi / 2, np.pi / 2, np.pi / 2])  # alpha_{i-1}
D_FLANGE = 0.107
Q_MIN = np.array([-2.9, -1.76, -2.9, -3.07, -2.9, -0.02, -2.9])
Q_MAX = np.array([2.9, 1.76, 2.9, -0.07, 2.9, 3.75, 2.9])
Q_REST = np.array([0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.8])
DAMPING, TOL, MAX_IK, BATCH = 1e-3, 1e-10, 200, 500


@sc.function(sc.arg("pose", (3, 4)), sc.arg("link", 4))
def link_step(pose: sc.Expr, link: sc.Expr) -> sc.Expr:
  q, a, d, alpha = link[0], link[1], link[2], link[3]
  cq, sq, ca, sa = q.cos(), q.sin(), alpha.cos(), alpha.sin()
  zero, one = sc.const(0.0), sc.const(1.0)
  local = sc.stack(
    [
      sc.stack([cq, -sq, zero, a]),
      sc.stack([sq * ca, cq * ca, -sa, -d * sa]),
      sc.stack([sq * sa, cq * sa, ca, d * ca]),
      sc.stack([zero, zero, zero, one]),
    ]
  )
  return pose @ local


@sc.function(sc.arg("q", NJ), outputs=sc.group(sc.arg("p", 3), sc.arg("R", (3, 3)), sc.arg("J", (3, NJ))))
def kinematics(q: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr]:
  table = sc.stack([q, sc.const(A), sc.const(D), sc.const(ALPHA)], axis=1)
  pose, _ = sc.scan(link_step, sc.const(np.eye(4)[:3]), (table,), length=NJ)
  p = pose[:, 3] + D_FLANGE * pose[:, 2]
  return p, pose[:, :3], sc.jacobian(p, q)


@sc.function(sc.arg("q", NJ), sc.arg("target", 3))
def dls_step(q: sc.Expr, target: sc.Expr) -> sc.Expr:
  p, _, J = kinematics(q)
  dq = J.T @ linalg.solve(J @ J.T + sc.const(DAMPING**2 * np.eye(3)), target - p, assume="pos")[0]
  return sc.minimum(sc.maximum(q + dq, sc.const(Q_MIN)), sc.const(Q_MAX))


@sc.function(sc.arg("q", NJ), sc.arg("target", 3), outputs=sc.arg("far", sc.TensorType((), sc.dtypes.bool_)))
def far(q: sc.Expr, target: sc.Expr) -> sc.Expr:
  return sc.norm_inf(target - kinematics(q)[0]) > TOL


@sc.function(sc.arg("target", 3), outputs=sc.group(sc.arg("q", NJ), sc.arg("iterations", sc.TensorType((), sc.dtypes.int64))))
def inverse_kinematics(target: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
  return sc.while_loop(far, dls_step, sc.const(Q_REST), max_iter=MAX_IK, params=(target,))


@sc.function(sc.arg("targets", (BATCH, 3)))
def batch_ik(targets: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
  return sc.vmap(inverse_kinematics, BATCH)(targets)


def flange_numpy(q: np.ndarray) -> np.ndarray:
  pose = np.eye(4)
  for qi, a, d, al in zip(q, A, D, ALPHA, strict=True):
    ca, sa, cq, sq = np.cos(al), np.sin(al), np.cos(qi), np.sin(qi)
    pose = pose @ np.array([[cq, -sq, 0, a], [sq * ca, cq * ca, -sa, -d * sa], [sq * sa, cq * sa, ca, d * ca], [0, 0, 0, 1]])
  return pose[:3, 3] + D_FLANGE * pose[:3, 2]


rng = np.random.default_rng(0)
q = rng.uniform(Q_MIN, Q_MAX)
p, R, J = kinematics(q)
eps = 1e-7
J_fd = np.stack([(flange_numpy(q + eps * e) - flange_numpy(q - eps * e)) / (2 * eps) for e in np.eye(NJ)], axis=1)
print(f"flange position vs NumPy {np.abs(p - flange_numpy(q)).max():.1e}, R R^T - I {np.abs(R @ R.T - np.eye(3)).max():.1e}")
print(f"Jacobian vs central differences {np.abs(J - J_fd).max():.1e}")
assert np.abs(p - flange_numpy(q)).max() < 1e-14
assert np.abs(R @ R.T - np.eye(3)).max() < 1e-14
assert np.abs(J - J_fd).max() < 1e-8

# Reachable targets: the flange positions of random configurations near the rest pose.
q_samples = np.clip(Q_REST + rng.uniform(-0.8, 0.8, (BATCH, NJ)), Q_MIN, Q_MAX)
targets = np.stack([flange_numpy(qs) for qs in q_samples])
q_ik, iterations = batch_ik(targets)
errors = np.linalg.norm(np.stack([flange_numpy(qi) for qi in q_ik]) - targets, axis=1)
reached = errors < 1e-9
print(f"batched IK: {reached.sum()} of {BATCH} targets reached to 1e-9 m, median {np.median(iterations):.0f} iterations, max {iterations.max()}")
assert reached.mean() > 0.95
assert np.all((q_ik >= Q_MIN) & (q_ik <= Q_MAX))
assert np.all(iterations[reached] < MAX_IK)
