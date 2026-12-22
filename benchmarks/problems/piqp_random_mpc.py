"""Random linear model predictive control with stage constraints and a shared parameter, solved by multistage PIQP."""

from __future__ import annotations

from functools import cache, partial

import numpy as np

from benchmarks.harness.case import Case, Sample
from benchmarks.problems.oscillating_masses import sample_piqp


@cache
def _problem(n: int):
  from examples.piqp_scaly import Settings, build_solver
  from examples.piqp_scaly.benchmark_problems import mpc_qp
  from examples.piqp_scaly.multistage import SPARSE_MULTISTAGE

  qp = mpc_qp(n, nx=3, nu=2, n_global=1)._asdict()
  settings = Settings()
  structure = {name: value for name, value in qp.items() if name not in ("c", "b")}
  solver = build_solver(**structure, settings=settings, backend=SPARSE_MULTISTAGE, name="benchmark_random_piqp_mpc")
  return solver, qp, settings


def build(n: int):
  return _problem(n)[0].solve.instantiate()


def sample(n: int, function) -> Sample:
  from examples.piqp_scaly import reference

  solver, qp, settings = _problem(n)
  near = qp | {"c": np.zeros_like(qp["c"])}
  solve = partial(reference.solve, kkt_solver=reference.SPARSE_MULTISTAGE)
  return sample_piqp(solver, function, solve, settings, (near,), active=0)


CASES = (Case("piqp_random_mpc/solve/scaly_multistage", (4,), build, sample, solvers=("piqp",)),)
