"""The race-car Lagrangian Hessian and constraint Jacobian cases."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from benchmarks.nlp import mixed_sign_multipliers, nlp_cases, repeat_stage
from benchmarks.problems.race_cars import NX, NZ, RaceCarParams, race_car_constraint_jac_dense_reference
from benchmarks.problems.race_cars.casadi_nlp import build_casadi_race_car_nlp
from benchmarks.problems.race_cars.nlp import EpisodeConfig, _race_car_nlp, race_car_lag_hess_dense_reference

SIZES = (5, 10, 25, 50, 100, 200, 400)


def _repeated_pieces(config: EpisodeConfig, stage_sym, *, mapped: bool) -> dict:
  import casadi as ca

  pieces = build_casadi_race_car_nlp(config, ca.MX, dynamics=False)
  one = build_casadi_race_car_nlp(replace(config, horizon=1), stage_sym)
  stage = ca.Function("race_car_stage", [one["z"], one["p"]], [one["h_eq"][NX:]])
  z, p = pieces["z"], pieces["p"]
  stages = ca.reshape(z, NZ, config.horizon + 1)
  refs = ca.reshape(p[: NX * (config.horizon + 1)], NX, config.horizon + 1)
  params = p[NX * (config.horizon + 1) :]
  stage_z = ca.vertcat(stages[:, : config.horizon], stages[:, 1:])
  stage_p = ca.vertcat(refs[:, : config.horizon], refs[:, 1:], ca.repmat(params, 1, config.horizon))
  rows = repeat_stage(stage, config.horizon, (stage_z, stage_p), mapped=mapped)
  h_eq = ca.vertcat(z[:NX] - p[:NX], ca.reshape(rows, NX * config.horizon, 1))
  return {**pieces, "h_eq": h_eq}


def scaly_nlp(horizon: int):
  return _race_car_nlp(EpisodeConfig(horizon=horizon))


def casadi_nlp(horizon: int, encoding) -> tuple:
  import casadi as ca

  config = EpisodeConfig(horizon=horizon)
  pieces = _repeated_pieces(config, encoding.sym, mapped=encoding.mapped) if encoding.calls else build_casadi_race_car_nlp(config, encoding.sym)
  return pieces["z"], pieces["p"], pieces["f"], ca.vertcat(pieces["h_eq"], pieces["g_ineq"])


def values(horizon: int, kernel: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
  rng = np.random.default_rng(7)
  z = rng.normal(scale=0.4, size=NZ * (horizon + 1))
  p = np.concatenate([rng.normal(scale=0.4, size=NX * (horizon + 1)), RaceCarParams().array()])
  if kernel == "jac":
    return {"z": z, "p": p}, race_car_constraint_jac_dense_reference(horizon, z, p)
  lam_g = mixed_sign_multipliers(NX * (horizon + 1) + 2 * horizon)
  return {"z": z, "lam_f": np.array(1.0), "lam_g": lam_g, "p": p}, race_car_lag_hess_dense_reference(EpisodeConfig(horizon=horizon), z, p, 1.0, lam_g)


CASES = nlp_cases(
  "race_cars",
  SIZES,
  scaly=scaly_nlp,
  casadi=casadi_nlp,
  values=values,
  casadi_names={"hess": "race_car_lag_hess_N", "jac": "race_car_constraints_jac_N"},
)
