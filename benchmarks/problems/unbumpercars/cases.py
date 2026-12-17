"""The Lagrangian Hessian case of the control-barrier-function safety filter over ``C`` cars."""

from __future__ import annotations

import numpy as np

from benchmarks.nlp import nlp_cases
from benchmarks.problems.unbumpercars.common import ClosedLoopConfig, FilterConfig, load_dt_mlp_weights, sample_initial_states
from benchmarks.problems.unbumpercars.nlp import CasadiDTCBFSafetyFilter, build_scaly_nlp

SIZES = (2, 4, 8)


def scaly_nlp(ncars: int):
  return build_scaly_nlp(ClosedLoopConfig(ncars=ncars), FilterConfig(model="dt"))


def casadi_nlp(ncars: int, encoding) -> tuple:
  controller = CasadiDTCBFSafetyFilter(
    ClosedLoopConfig(ncars=ncars), FilterConfig(model="dt"), load_dt_mlp_weights(), _sym_t=encoding.sym, _mlp="batched" if encoding.gemm else "percar"
  )
  return controller.z_expr, controller.p_expr, controller.cost_expr, controller.g_expr


def values(ncars: int, kernel: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
  """The inputs by name, for both the Scaly kernel's split parameters and CasADi's packed ``p``, and the
  reference from CasADi's own Hessian."""
  cfg, weights = ClosedLoopConfig(ncars=ncars), load_dt_mlp_weights()
  u_des = np.tile([cfg.nominal_speed, 0.0], ncars)
  pieces = {
    "z": np.concatenate([u_des, np.zeros(cfg.n_slack)]),
    "lam_f": np.array(1.0),
    "lam_g": np.linspace(0.1, 1.0, cfg.n_slack),
    "bar_x": sample_initial_states(cfg, collision_free=False).reshape(-1),
    "u_des": u_des,
    "pw": weights.packed,
    "physics": cfg.physics.array(),
    "dt": np.array([cfg.dt]),
  }
  pieces["p"] = np.concatenate([pieces[name] for name in ("bar_x", "u_des", "pw", "physics", "dt")])
  reference = CasadiDTCBFSafetyFilter(cfg, FilterConfig(model="dt"), weights)
  assert reference.hess_fn is not None
  return pieces, np.asarray(reference.hess_fn(pieces["z"], pieces["p"], pieces["lam_f"], pieces["lam_g"]), dtype=np.float64)


CASES = nlp_cases(
  "unbumpercars",
  SIZES,
  scaly=scaly_nlp,
  casadi=casadi_nlp,
  values=values,
  casadi_names={"hess": "unbumpercars_lag_hess_C"},
  encodings=("sx", "mx", "mx_gemm"),
)
