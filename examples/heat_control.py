"""Optimal control of a heated plate: sparse implicit time stepping, with a sparse matrix between Functions.

A square plate of two materials, the right half conducting five times worse, is held at ambient
temperature on its edges and warmed by four heaters under it. Choose the heater powers ``U`` over the
horizon so that at the final time a disc on the left is at temperature 1 while the rest of the plate
stays cool, which matters a tenth as much:

    minimize 1/2 |W (T_N - T_target)|^2 + alpha/2 |U|^2   subject to   0 <= U <= u_max,
    (I + dt L(kappa)) T_{k+1} = T_k + dt B u_k,   T_0 = 0,

with ``L(kappa)`` the finite-volume diffusion operator on an ``n x n`` grid. Implicit Euler needs one
sparse symmetric positive definite solve per step, always with the same matrix.

Two generated functions pass a sparse matrix between them. ``system(kappa)`` assembles the lower
triangle of ``K = I + dt L(kappa)``, a SciPy matrix when evaluated. ``simulate(K, U)`` takes a matrix
with exactly that pattern, factors it once with the sparse Cholesky factorization and runs the time
steps as a ``scan`` of triangular solves. ``objective`` calls both and takes the gradient of the cost in
``U``. Reverse mode runs back through the steps with transposed triangular solves, which is the adjoint
heat equation, and L-BFGS-B uses it.
"""

from typing import Annotated

import numpy as np
from scipy import optimize, sparse
from scipy.sparse import linalg as spla

import scaly as sc
from scaly import linalg

N_GRID, STEPS, DT = 14, 25, 0.012
N_HEATERS, ALPHA, U_MAX = 4, 1e-6, 400.0
H = 1.0 / (N_GRID + 1)
NODES = N_GRID * N_GRID
XY = np.array([((j + 1) * H, (i + 1) * H) for i in range(N_GRID) for j in range(N_GRID)])
GRID = np.arange(NODES).reshape(N_GRID, N_GRID)
FACE_P = np.r_[GRID[:, :-1].ravel(), GRID[:-1, :].ravel()]  # interior faces (p, q) with p < q
FACE_Q = np.r_[GRID[:, 1:].ravel(), GRID[1:, :].ravel()]
ROW, COL = np.divmod(np.arange(NODES), N_GRID)
WALLS = np.sum([ROW == 0, ROW == N_GRID - 1, COL == 0, COL == N_GRID - 1], axis=0, dtype=float)  # faces each node has on the edge
HEATERS = np.stack([np.exp(-np.sum((XY - c) ** 2, axis=1) / (2 * 0.08**2)) for c in [(0.25, 0.25), (0.25, 0.75), (0.75, 0.25), (0.75, 0.75)]], axis=1)
TARGET = (np.sum((XY - [0.3, 0.55]) ** 2, axis=1) < 0.15**2).astype(float)
WEIGHT = np.where(TARGET > 0, 1.0, np.sqrt(0.1))
KAPPA = np.where(XY[:, 0] < 0.5, 1.0, 0.2)
LOWER = sc.SparsityPattern((NODES, NODES), rows=tuple(np.r_[np.arange(NODES), FACE_Q]), cols=tuple(np.r_[np.arange(NODES), FACE_P]))
K_PATTERN, _ = LOWER.canonicalize()
K_TYPE = sc.TensorType((NODES, NODES), pattern=K_PATTERN)


type Temperatures = Annotated[sc.VectorXd, NODES]
type Controls = Annotated[sc.MatrixXd, (STEPS, N_HEATERS)]
type SystemMatrix = Annotated[sc.SparseTensor, K_TYPE]


@sc.function
def system(kappa: Temperatures) -> Annotated[SystemMatrix, "K"]:
  k_face = 0.5 * (sc.gather(kappa, FACE_P) + sc.gather(kappa, FACE_Q)) * (DT / H**2)  # a face conducts with the mean of its nodes
  diagonal = 1.0 + sc.segment_sum(sc.concat([k_face, k_face]), np.r_[FACE_P, FACE_Q], NODES) + kappa * sc.const(WALLS * DT / H**2)
  return sc.pack(sc.concat([diagonal, -k_face]), LOWER)


PERM = linalg.permutation(system(KAPPA))


@sc.function(bare=True)
def implicit_step(t: sc.Expr, u: sc.Expr, L: sc.Expr) -> sc.Expr:
  rhs = sc.gather(t + sc.const(HEATERS * DT) @ u, sc.const(PERM))
  z = linalg.solve_triangular(L, linalg.solve_triangular(L, rhs, lower=True), lower=True, trans=True)
  return sc.gather(z, sc.const(np.argsort(PERM)))


@sc.function
def simulate(K: SystemMatrix, U: Controls) -> Annotated[Temperatures, "T_final"]:
  L, _ = linalg.cholesky(K)  # factored once, in the order PERM
  t, _ = sc.scan(implicit_step, sc.const(np.zeros(NODES)), (U, sc.broadcast(L)), length=STEPS)
  return t


@sc.function
def objective(kappa: Temperatures, U: Controls) -> sc.Tup[Annotated[sc.Scalar64, "cost"], Annotated[Controls, "grad"]]:
  t_final = simulate(system(kappa), U)
  cost = 0.5 * sc.sumsqr(sc.const(WEIGHT) * (t_final - sc.const(TARGET))) + 0.5 * ALPHA * sc.sumsqr(U)
  return sc.tup(cost, sc.gradient(cost, U))


def reference_final(kappa: np.ndarray, u: np.ndarray) -> np.ndarray:
  """The same simulation with SciPy: the full symmetric matrix and ``spsolve``."""
  kf = 0.5 * (kappa[FACE_P] + kappa[FACE_Q]) * DT / H**2
  diagonal = 1.0 + np.bincount(np.r_[FACE_P, FACE_Q], np.r_[kf, kf], NODES) + kappa * WALLS * DT / H**2
  off = sparse.coo_array((-kf, (FACE_Q, FACE_P)), shape=(NODES, NODES))
  k = sparse.csc_array(sparse.diags_array(diagonal) + off + off.T)
  t = np.zeros(NODES)
  for step in range(STEPS):
    t = spla.spsolve(k, t + HEATERS @ u[step] * DT)
  return t


def reference_cost(u: np.ndarray) -> float:
  return 0.5 * np.sum((WEIGHT * (reference_final(KAPPA, u) - TARGET)) ** 2) + 0.5 * ALPHA * np.sum(u**2)


K = system(KAPPA)
u_test = np.random.default_rng(0).uniform(0, 50, (STEPS, N_HEATERS))
cost, grad = objective(KAPPA, u_test)
direction = np.random.default_rng(1).standard_normal((STEPS, N_HEATERS))
fd = (reference_cost(u_test + 1e-4 * direction) - reference_cost(u_test - 1e-4 * direction)) / 2e-4
print(f"{NODES} nodes, {STEPS} implicit steps, K with {K_PATTERN.nnz} stored entries (lower triangle)")
print(f"final temperature vs SciPy {np.abs(simulate(K, u_test) - reference_final(KAPPA, u_test)).max():.1e}")
print(f"directional derivative {np.sum(grad * direction):.10f} by reverse mode, {fd:.10f} by differences of SciPy")
assert np.abs(simulate(K, u_test) - reference_final(KAPPA, u_test)).max() < 1e-12
assert abs(cost - reference_cost(u_test)) < 1e-12 * cost
assert abs(np.sum(grad * direction) - fd) < 1e-6 * abs(fd)

zero = np.zeros(STEPS * N_HEATERS)


def fun(flat: np.ndarray) -> tuple[float, np.ndarray]:
  cost, grad = objective(KAPPA, flat.reshape(STEPS, N_HEATERS))
  return float(cost), grad.ravel()


result = optimize.minimize(fun, zero, jac=True, method="L-BFGS-B", bounds=[(0.0, U_MAX)] * zero.size, options={"maxiter": 500, "gtol": 1e-10})
u = result.x.reshape(STEPS, N_HEATERS)
t_final = reference_final(KAPPA, u)
inside = TARGET > 0
grad = objective(KAPPA, u)[1]
projected = np.where((u <= 0.0) & (grad > 0.0) | (u >= U_MAX) & (grad < 0.0), 0.0, grad)  # the KKT residual of the bounds
print(
  f"cost {fun(zero)[0]:.3f} with the heaters off, {result.fun:.4f} after {result.nit} L-BFGS-B iterations, projected gradient {np.abs(projected).max():.1e}"
)
print(f"final temperature: {t_final[inside].mean():.2f} on average on the disc, {t_final[~inside].mean():.2f} elsewhere")
print("mean heater power: " + ", ".join(f"{p:.1f}" for p in u.mean(axis=0)))
assert np.abs(projected).max() < 1e-6
assert result.fun < 0.3 * fun(zero)[0]
assert t_final[inside].mean() > 2 * t_final[~inside].mean()
