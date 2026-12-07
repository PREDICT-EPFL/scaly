"""Box-constrained random QP-MPC closed-loop example driven by Scaly's TinyMPC port."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .solver import Settings, build_solver


def make_random_mpc(
  nx: int = 10,
  nu: int = 4,
  N: int = 10,
  *,
  seed: int = 123,
  u_bound: float = 0.5,
  x_bound: float = 1e4,
) -> tuple[
  NDArray[np.float64],
  NDArray[np.float64],
  NDArray[np.float64],
  NDArray[np.float64],
  NDArray[np.float64],
  NDArray[np.float64],
  NDArray[np.float64],
  NDArray[np.float64],
  NDArray[np.float64],
  NDArray[np.float64],
]:
  """Generate a controllable linear system and feasible tracking reference."""
  rng = np.random.RandomState(seed)
  Q = rng.uniform(0.0, 10.0, nx)
  R = np.full(nu, 0.1)
  U = rng.normal(size=(nu, max(199, N)))
  while True:
    A = rng.uniform(-1.0, 1.0, (nx, nx))
    vectors, singular, vh = np.linalg.svd(A)
    A = (vectors * (singular / singular.max())) @ vh.T
    B = rng.uniform(-1.0, 1.0, (nx, nu))
    ctrb = np.hstack([np.linalg.matrix_power(A, k) @ B for k in range(nx)])
    if np.linalg.matrix_rank(ctrb) == nx:
      break
  xref = np.zeros((N, nx))
  for k in range(N - 1):
    xref[k + 1] = A @ xref[k] + B @ U[:, k]
  uref = np.zeros((N - 1, nu))
  xmax = np.full((N, nx), x_bound)
  xmin = -xmax
  umax = np.full((N - 1, nu), u_bound)
  umin = -umax
  return A, B, Q, R, xref, uref, xmin, xmax, umin, umax


def main() -> None:
  nx, nu, N = 10, 4, 10
  A, B, Q, R, xref, uref, xmin, xmax, umin, umax = make_random_mpc(nx, nu, N)
  solver = build_solver(A, B, Q, R, N, settings=Settings(rho=1.0, abs_pri_tol=1e-3, abs_dua_tol=1e-3, max_iter=300), name="random_mpc")

  state = solver.zero_state()
  x = np.full(nx, 0.25)
  for step in range(5):
    status, state, (_x_traj, u_traj), (iters,) = solver.solve(
      state,
      solver.values(x0=x, xref=xref, uref=uref, xmin=xmin, xmax=xmax, umin=umin, umax=umax),
    )
    u0 = np.asarray(u_traj)[0]
    x = A @ x + B @ u0
    print(f"step={step} status={int(status)} iter={int(iters)} |u0|_inf={np.max(np.abs(u0)):.4f} |x|_2={np.linalg.norm(x):.4f}")


if __name__ == "__main__":
  main()
