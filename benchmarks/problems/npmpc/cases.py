"""The neural process MPC Lagrangian Hessian and constraint Jacobian cases, along the horizon
(``npmpc``) and along the decoder width (``npmpc_decoder``)."""

from __future__ import annotations

from functools import partial

import numpy as np

from benchmarks import nlp
from benchmarks.problems import npmpc

HORIZONS = (6, 12, 25, 50, 100, 200)
WIDTHS = (16, 32, 64, 128, 256)


def _cell(axis: str, size: int) -> tuple[int, npmpc.Decoder, np.ndarray, np.ndarray | None]:
  """Resolve a size on the horizon axis ``N`` or the width axis ``W`` into (horizon, decoder, weights, terminal weight).

  The horizon axis carries the trained decoder the paper deployed, with the Riccati terminal weight
  its linearization gives. The width axis is untrained at every width, including 32, so the axis
  stays homogeneous -- kernel timing and code size depend on the graph's shape, not on the numbers
  in it (see `npmpc.random_decoder_weights`). An untrained model has no reason to be stabilizable
  upright, so those cells take the plain terminal weight instead of solving the Riccati equation;
  the terminal matrix is a constant either way, so this cannot move a timing.
  """
  if axis == "N":
    decoder = npmpc.Decoder()
    weights = npmpc.load_decoder_weights(decoder)
    return size, decoder, weights, npmpc.terminal_P(decoder, npmpc.pack_params(decoder, weights))
  decoder = npmpc.Decoder((size, size))
  return npmpc.HORIZON, decoder, npmpc.random_decoder_weights(decoder), None


def _repeated_pieces(horizon: int, decoder: npmpc.Decoder, stage_sym, *, mapped: bool) -> dict:
  import casadi as ca

  pieces = npmpc._ca_npmpc_joint_parameter_pieces(horizon, decoder, ca.MX, dynamics=False)
  one = npmpc.ca_npmpc_pieces(1, decoder, stage_sym, cost=False)
  stage = ca.Function("npmpc_stage", [one["z"], one["pw"], one["dt"]], [one["h_eq"]])
  z, p = pieces["z"], pieces["p"]
  offset = npmpc.NX * (horizon + 1)
  states = ca.reshape(z[:offset], npmpc.NX, horizon + 1)
  controls = ca.reshape(z[offset : offset + npmpc.NU * horizon], npmpc.NU, horizon)
  stage_z = ca.vertcat(states[:, :horizon], states[:, 1:], controls, ca.repmat(z[-1], 1, horizon))
  pw = p[npmpc.NX : npmpc.NX + decoder.n_pw]
  dt = p[npmpc.NX + decoder.n_pw]
  rows = nlp.repeat_stage(stage, horizon, (stage_z, ca.repmat(pw, 1, horizon), ca.repmat(dt, 1, horizon)), mapped=mapped)
  return {**pieces, "h_eq": ca.reshape(rows, npmpc.NX * horizon, 1)}


def scaly_nlp(axis: str, size: int):
  horizon, decoder, _, _ = _cell(axis, size)
  return npmpc.npmpc_nlp(horizon, decoder)


def casadi_nlp(axis: str, size: int, encoding) -> tuple:
  import casadi as ca

  horizon, decoder, _, _ = _cell(axis, size)
  pieces = (
    _repeated_pieces(horizon, decoder, encoding.sym, mapped=encoding.mapped)
    if encoding.calls
    else npmpc._ca_npmpc_joint_parameter_pieces(horizon, decoder, encoding.sym, batched=encoding.gemm)
  )
  return pieces["z"], pieces["p"], pieces["f"], ca.vertcat(pieces["h_eq"], pieces["g_ineq"])


def values(axis: str, size: int, kernel: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
  horizon, decoder, weights, terminal = _cell(axis, size)
  z, pw = npmpc.sample_inputs(horizon, decoder, weights)
  terminal = np.diag(npmpc.CostWeights().x_end) if terminal is None else terminal
  p = npmpc.pack_nlp_params(decoder, z[: npmpc.NX], pw, terminal)
  if kernel == "jac":
    return {"z": z, "p": p}, npmpc.npmpc_constraint_jac_dense_reference(horizon, z, p, decoder)
  lam_g = nlp.mixed_sign_multipliers(sum(npmpc.constraint_counts(horizon)))
  return {"z": z, "lam_f": np.array(1.0), "lam_g": lam_g, "p": p}, npmpc.npmpc_lag_hess_dense_reference(horizon, z, p, 1.0, lam_g, decoder)


def _cases(problem: str, sizes: tuple[int, ...], axis: str):
  return nlp.nlp_cases(
    problem,
    sizes,
    scaly=partial(scaly_nlp, axis),
    casadi=partial(casadi_nlp, axis),
    values=partial(values, axis),
    casadi_names={"hess": f"npmpc_lag_hess_{axis}", "jac": f"npmpc_constraints_jac_{axis}"},
    encodings=("sx", "mx", "call_mx", "map_sx", "mx_gemm"),
  )


CASES = (*_cases("npmpc", HORIZONS, "N"), *_cases("npmpc_decoder", WIDTHS, "W"))
