"""The OSQP quadcopter tracking example solved by generated multistage PIQP.

The sample order is the first yaw step, the preceding settled hover and the first snapshot
during descent with both an input and a state bound active. The frozen OSQP trajectories check
the generated primal solution, and PIQP's multistage backend checks its status and solver outputs.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np
from scipy import sparse

from benchmarks.harness.case import Case, Sample

HORIZON = 10
# https://osqp.org/docs/examples/mpc.html
A = np.array(
  [
    [1, 0, 0, 0, 0, 0, 0.1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0.1, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0, 0, 0, 0.1, 0, 0, 0],
    [0.0488, 0, 0, 1, 0, 0, 0.0016, 0, 0, 0.0992, 0, 0],
    [0, -0.0488, 0, 0, 1, 0, 0, -0.0016, 0, 0, 0.0992, 0],
    [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0.0992],
    [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
    [0.9734, 0, 0, 0, 0, 0, 0.0488, 0, 0, 0.9846, 0, 0],
    [0, -0.9734, 0, 0, 0, 0, 0, -0.0488, 0, 0, 0.9846, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.9846],
  ]
)
B = np.array(
  [
    [0, -0.0726, 0, 0.0726],
    [-0.0726, 0, 0.0726, 0],
    [-0.0152, 0.0152, -0.0152, 0.0152],
    [0, -0.0006, 0, 0.0006],
    [0.0006, 0, -0.0006, 0],
    [0.0106, 0.0106, 0.0106, 0.0106],
    [0, -1.4512, 0, 1.4512],
    [-1.4512, 0, 1.4512, 0],
    [-0.3049, 0.3049, -0.3049, 0.3049],
    [0, -0.0236, 0, 0.0236],
    [0.0236, 0, -0.0236, 0],
    [0.2107, 0.2107, 0.2107, 0.2107],
  ]
)
NX, NU = B.shape
Q = np.array([0.0, 0.0, 10.0, 10.0, 10.0, 10.0, 0.0, 0.0, 0.0, 5.0, 5.0, 5.0])
R = np.full(NU, 0.1)
XMIN = np.array([-np.pi / 6, -np.pi / 6, -np.inf, -np.inf, -np.inf, -1.0, *([-np.inf] * 6)])
XMAX = np.array([np.pi / 6, np.pi / 6, *([np.inf] * 10)])
UMIN, UMAX = np.full(NU, 9.6 - 10.5916), np.full(NU, 13.0 - 10.5916)
PIQP_ATOL = 1e-6


def _piqp_data(n: int, x0: np.ndarray, ref: np.ndarray):
  nz = NX + NU
  nvars = n * nz + NX
  eq = sparse.lil_array(((n + 1) * NX, nvars))
  eq[:NX, :NX] = np.eye(NX)
  for k in range(n):
    rows = slice((k + 1) * NX, (k + 2) * NX)
    cols = k * nz
    eq[rows, cols : cols + NX] = A
    eq[rows, cols + NX : cols + nz] = B
    eq[rows, cols + nz : cols + nz + NX] = -np.eye(NX)
  return dict(
    P=sparse.diags_array(np.r_[np.tile(np.r_[Q, R], n), Q], format="csc"),
    c=np.r_[np.tile(np.r_[-Q * ref, np.zeros(NU)], n), -Q * ref],
    A=eq.tocsc(),
    b=np.r_[x0, np.zeros(n * NX)],
    x_l=np.r_[np.tile(np.r_[XMIN, UMIN], n), XMIN],
    x_u=np.r_[np.tile(np.r_[XMAX, UMAX], n), XMAX],
  )


@cache
def _piqp(n: int):
  from examples.piqp_scaly import Settings, build_solver
  from examples.piqp_scaly.multistage import SPARSE_MULTISTAGE

  if n != HORIZON:
    raise ValueError(f"quadcopter samples were frozen at horizon {HORIZON}")
  qp = _piqp_data(n, np.zeros(NX), np.zeros(NX))
  return build_solver(qp["P"], A=qp["A"], x_l=qp["x_l"], x_u=qp["x_u"], settings=Settings(), backend=SPARSE_MULTISTAGE, name="quadcopter_piqp")


def _build_piqp(n: int):
  return _piqp(n).solve.instantiate()


def _sample_piqp(n: int, function) -> Sample:
  from examples.piqp_scaly import Settings, Status, reference
  from examples.piqp_scaly.build import FROM_SCALY_STATUS, INFO_FIELDS, SOLUTION_FIELDS

  solver = _piqp(n)
  with np.load(Path(__file__).with_suffix(".npz"), allow_pickle=False) as data:
    problems = [_piqp_data(n, x0, ref) for x0, ref in zip(data["x0"], data["ref"], strict=True)]
    want_x, want_u = data["piqp_x"], data["piqp_u"]
  inputs = tuple(function.input_spec.flatten_numerical((solver.setup(solver.values(**qp)),), function.name) for qp in problems)
  expected = [
    reference.solve(qp["P"], qp["c"], qp["A"], qp["b"], x_l=qp["x_l"], x_u=qp["x_u"], settings=Settings(), kkt_solver=reference.SPARSE_MULTISTAGE)
    for qp in problems
  ]
  info_start = 1 + len(SOLUTION_FIELDS)

  def check(index: int, outputs: tuple[np.ndarray, ...]) -> None:
    want = expected[index]
    assert FROM_SCALY_STATUS.get(int(outputs[0].item())) == want.status == Status.SOLVED
    assert outputs[info_start + INFO_FIELDS.index("iter")].item() == want.info["iter"]
    result = dict(zip(SOLUTION_FIELDS, outputs[1:info_start], strict=True))
    for name, value in want.variables.items():
      finite = np.isfinite(value)
      np.testing.assert_array_equal(result[name][~finite], value[~finite], err_msg=name)
      scale = max(1.0, np.abs(value[finite]).max(initial=0.0))
      np.testing.assert_allclose(result[name][finite], value[finite], rtol=0, atol=PIQP_ATOL * scale, err_msg=name)
    primal = result["x"]
    stage = primal[: n * (NX + NU)].reshape(n, NX + NU)
    np.testing.assert_allclose(np.vstack((stage[:, :NX], primal[-NX:])), want_x[index], rtol=0, atol=PIQP_ATOL, err_msg="OSQP states")
    np.testing.assert_allclose(stage[:, NX:], want_u[index], rtol=0, atol=PIQP_ATOL, err_msg="OSQP inputs")

  return Sample(inputs, check, state_bytes=sum(value.nbytes for value in inputs[0]))


CASES = (Case("quadcopter_tracking/solve/scaly_multistage", (HORIZON,), _build_piqp, _sample_piqp, solvers=("piqp",)),)
