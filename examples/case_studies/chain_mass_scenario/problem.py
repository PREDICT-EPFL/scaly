"""The robust scenario MPC problem of a chain of masses, from the benchmarks of "Exploiting Multistage Optimization Structure in Proximal Solvers".

Schwan, Kuhn and Jones, CDC 2025 (https://arxiv.org/abs/2503.12664). Ported from
``src/problems/chain_mass_system.py`` and ``src/problems/chain_mass_scenario_problem.py`` of
https://github.com/PREDICT-EPFL/piqp_multistage_benchmarks, Copyright (c) 2023, EPFL, under the
BSD 2-Clause License. The construction is theirs, index for index; only the initial state is drawn
from a seeded generator here instead of NumPy's global one.

``M`` masses on a line are joined by springs and dampers, and the last ``M - 1`` take a force
each. ``Ns`` scenarios roll the chain out over ``N`` steps, each with its own spring constant
from ``linspace(1, 2, Ns)``. All scenarios start from the measured state ``x_0`` and apply the
same first input ``u_0``, the decision taken now; the later inputs adapt per scenario. The cost is
the average over the scenarios. With the variables ordered

    [x_1^1, u_1^1, ..., x_N^1,  x_1^2, ...,  x_N^Ns,  x_0, u_0],

``(x_0, u_0)`` are the variables every scenario couples to, which close the arrow of ``Psi``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.linalg import solve_discrete_are
from scipy.signal import cont2discrete


class ChainMassSystem:
  """The chain of ``M`` masses, discretized with a zero-order hold every 0.5 s, and its costs and bounds."""

  def __init__(self, M: int, N: int, nu: int | None = None, m: float = 1.0, c: float = 0.1, k: float = 1.0) -> None:
    self.M, self.N = M, N
    self.m, self.c, self.k = m, c, k  # mass, damping, spring constant
    self.nx_max, self.nu_max, self.nu_diff_max = 4.0, 0.5, 0.1
    self.nx: int = 2 * M
    self.nu: int = M - 1 if nu is None else nu
    assert 1 <= self.nu <= M, "nu must be in range [1, M]"
    # positions then velocities; each mass is pulled by the springs to its neighbours
    L = np.eye(M, k=-1)
    A = np.block([
      [np.zeros((M, M)), np.eye(M)],
      [(-2 * k * np.eye(M) + k * L + k * L.T) / m, (-2 * c * np.eye(M)) / m],
    ])  # fmt: skip
    B = np.block([[np.zeros((2 * M - self.nu, self.nu))], [np.eye(self.nu)]])
    discrete = cont2discrete((A, B, np.eye(self.nx), np.zeros((self.nx, self.nu))), 0.5, method="zoh")
    self.Ad: NDArray[np.float64] = np.asarray(discrete[0])
    self.Bd: NDArray[np.float64] = np.asarray(discrete[1])
    self.Q = 1e3 * np.eye(self.nx)
    self.R = 1e-1 * np.eye(self.nu)
    self.R_diff = 1e-1 * np.eye(self.nu)
    self.P: np.ndarray = solve_discrete_are(self.Ad, self.Bd, self.Q, self.R)  # terminal cost, from the discrete-time Riccati equation


@dataclass
class ChainMassScenarioProblem:
  """The QP ``minimize 1/2 x^T P x + c^T x`` subject to ``A x = b`` and ``x_l <= x <= x_u``, in PIQP's form.

  ``P`` holds the upper triangle only, as PIQP reads it. The initial state is fixed through its
  bounds, ``x_l = x_u = x_0``. There are no inequality rows.
  """

  M: int
  Ns: int
  N: int = 15
  seed: int = 0

  def __post_init__(self) -> None:
    self.ks = np.linspace(1.0, 2.0, self.Ns)
    self.systems = [ChainMassSystem(self.M, self.N, k=k) for k in self.ks]
    self._setup_qp()

  @property
  def matrices(self) -> dict[str, Any]:
    """The matrices and vectors that ``piqp_scaly.build_solver`` and ``Solver.values`` take, by keyword."""
    n = self.P.shape[0]
    return {
      "P": sparse.csc_array(self.P),
      "c": self.c,
      "A": sparse.csc_array(self.A),
      "b": self.b,
      "G": sparse.csc_array((0, n)),
      "h_l": np.zeros(0),
      "h_u": np.zeros(0),
      "x_l": self.x_l,
      "x_u": self.x_u,
    }

  def _randomize_x0(self) -> None:
    nx, nu = self.systems[0].nx, self.systems[0].nu
    rng = np.random.default_rng(self.seed)
    x0_bound = rng.uniform(0.5, 1.5)
    self.x0 = rng.uniform(-x0_bound, x0_bound, nx)
    self.x_l[-(nx + nu) : -nu] = self.x0
    self.x_u[-(nx + nu) : -nu] = self.x0

  def _setup_qp(self) -> None:
    N, Ns = self.N, self.Ns
    first = self.systems[0]
    nx, nu = first.nx, first.nu

    dim = nx + nu + Ns * ((N - 1) * (nx + nu) + nx)
    P = sparse.lil_array((dim, dim))
    A = sparse.lil_array((Ns * N * nx, dim))
    self.c = np.zeros(dim)
    self.b = np.zeros(Ns * N * nx)
    self.x_l = np.zeros(dim)
    self.x_u = np.zeros(dim)

    # Initial condition
    self._randomize_x0()

    # x0, u0
    P[-(nx + nu) : -nu, -(nx + nu) : -nu] = first.Q
    P[-nu:, -nu:] = first.R + first.R_diff
    self.x_l[-nu:] = -first.nu_max
    self.x_u[-nu:] = first.nu_max

    for s, system in enumerate(self.systems):
      offset = s * ((N - 1) * (nx + nu) + nx) - (nx + nu)
      eq_offset = s * N * nx
      for i in range(N):
        x = offset + i * (nx + nu)  # where x_i of scenario s starts; u_i follows it
        # Cost matrices
        if i > 0:
          P[x : x + nx, x : x + nx] = system.Q / Ns
          P[x + nx : x + nx + nu, x + nx : x + nx + nu] = (system.R + system.R_diff) / Ns
          if i == 1:
            P[x + nx : x + nx + nu, -nu:] = -system.R_diff / Ns
          elif i < N - 1:
            P[x + nx : x + nx + nu, x + (nx + nu) + nx : x + (nx + nu) + nx + nu] = -system.R_diff / Ns

        # Dynamics constraints
        rows = slice(eq_offset + i * nx, eq_offset + (i + 1) * nx)
        if i == 0:
          A[rows, -(nx + nu) : -nu] = system.Ad
          A[rows, -nu:] = system.Bd
        else:
          A[rows, x : x + nx] = system.Ad
          A[rows, x + nx : x + nx + nu] = system.Bd
        A[rows, x + (nx + nu) : x + (nx + nu) + nx] = -np.eye(nx)

        # Bounds
        if i > 0:
          self.x_l[x + nx : x + nx + nu] = -system.nu_max
          self.x_u[x + nx : x + nx + nu] = system.nu_max
        self.x_l[x + (nx + nu) : x + (nx + nu) + nx] = -system.nx_max
        self.x_u[x + (nx + nu) : x + (nx + nu) + nx] = system.nx_max

      # Terminal cost
      P[offset + N * (nx + nu) : offset + N * (nx + nu) + nx, offset + N * (nx + nu) : offset + N * (nx + nu) + nx] = system.P / Ns

    self.P, self.A = sparse.csc_array(P), sparse.csc_array(A)

  def trajectories(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The states ``(nx, N + 1, Ns)`` and inputs ``(nu, N, Ns)`` of each scenario from a solution of the QP."""
    N, nx, nu = self.N, self.systems[0].nx, self.systems[0].nu
    X, U = np.zeros((nx, N + 1, self.Ns)), np.zeros((nu, N, self.Ns))
    for s in range(self.Ns):
      X[:, 0, s], U[:, 0, s] = x[-(nx + nu) : -nu], x[-nu:]
      offset = s * ((N - 1) * (nx + nu) + nx) - (nx + nu)
      for i in range(1, N):
        X[:, i, s] = x[offset + i * (nx + nu) : offset + i * (nx + nu) + nx]
        U[:, i, s] = x[offset + i * (nx + nu) + nx : offset + i * (nx + nu) + nx + nu]
      X[:, N, s] = x[offset + N * (nx + nu) : offset + N * (nx + nu) + nx]
    return X, U
