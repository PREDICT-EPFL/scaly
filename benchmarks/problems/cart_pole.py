"""Cart-pole swing-up OCP solved by ``nlp_ipm`` (block Cholesky and Riccati), ``nlp_sqp``, native Fatrop, and native ``scaly-sqp``."""

from __future__ import annotations

from functools import cache, partial
from typing import Any

import numpy as np

import scaly as sc
from benchmarks.harness.case import Case, Sample

SIZES = (20, 60)
X0 = np.array([0.0, 0.1, 0.0, 0.0])


@cache
def _problem(n: int) -> tuple[sc.DiscreteOCP, Any, Any]:
  M, m, l_len, g, dt = 1.0, 0.2, 0.5, 9.81, 2.0 / n

  @sc.function
  def dyn(x: sc.Vector4d, u: sc.Vector1d) -> sc.Vector4d:
    def rhs(s: sc.Vector4d) -> sc.Vector4d:
      _, th, v, w = s[0], s[1], s[2], s[3]
      ct, st = th.cos(), th.sin()
      den = M + m * st * st
      a = (u[0] + m * st * (l_len * w * w + g * ct)) / den
      al = (-u[0] * ct - m * l_len * w * w * ct * st - (M + m) * g * st) / (l_len * den)
      return sc.stack([v, w, a, al])

    k1 = rhs(x)
    k2 = rhs(x + 0.5 * dt * k1)
    k3 = rhs(x + 0.5 * dt * k2)
    k4 = rhs(x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

  @sc.function
  def cost(x: sc.Vector4d, u: sc.Vector1d) -> sc.Scalar64:
    return dt * (u[0] ** 2 + 0.1 * x[0] ** 2 + 0.01 * x[2] ** 2)

  @sc.function
  def goal(x: sc.Vector4d) -> sc.Vector4d:
    return x - sc.const(np.array([0.0, np.pi, 0.0, 0.0]))

  ocp = sc.DiscreteOCP(
    N=n,
    dynamics=dyn,
    stage_cost=cost,
    terminal=sc.StageConstraint(goal, lo=0.0, hi=0.0),
    u_bounds=(-15.0, 15.0),
    name=f"cart_pole_{n}",
  )
  X = np.linspace(X0, np.array([0.0, np.pi, 0.0, 0.0]), n + 1)
  z0 = ocp.pack(X, np.zeros((n, 1)))
  return ocp, ocp.stage_problem(), z0


@cache
def _reference(n: int) -> np.ndarray:
  _, prob, z0 = _problem(n)
  ref = sc.solver(prob, "fatrop")
  z_ref, _, _, _ = ref(X0, x0=z0)
  return np.concatenate([np.asarray(leaf, dtype=np.float64).ravel() for leaf in (z_ref if isinstance(z_ref, tuple) else (z_ref,))])


@cache
def _solver(impl: str, n: int):
  _, prob, _ = _problem(n)
  if impl == "scaly_nlp_ipm_block":
    return sc.solver(prob, "nlp_ipm", options={"linear_solver": "block"})
  if impl == "scaly_nlp_ipm_riccati":
    return sc.solver(prob, "nlp_ipm", options={"linear_solver": "riccati"})
  if impl == "scaly_nlp_sqp_multistage":
    return sc.solver(prob, "nlp_sqp", options={"linear_solver": "multistage"})
  if impl == "fatrop":
    return sc.solver(prob, "fatrop")
  if impl == "sqp":
    return sc.solver(prob, "sqp")
  raise ValueError(f"unknown cart_pole implementation {impl!r}")


def build(impl: str, n: int):
  return _solver(impl, n).function.instantiate()


def sample(impl: str, n: int, function) -> Sample:
  _, prob, z0 = _problem(n)
  z_ref = _reference(n)
  n_eq, n_ineq = prob.n_eq, prob.n_ineq
  lam_box0 = tuple(np.zeros_like(leaf) for leaf in z0) if isinstance(z0, tuple) else np.zeros_like(z0)
  inputs = function.input_spec.flatten_numerical((z0, lam_box0, np.zeros(n_eq), np.zeros(n_ineq), X0), function.name)
  n_var_leaves = len(z0) if isinstance(z0, tuple) else 1

  def check(index: int, outputs: tuple[np.ndarray, ...]) -> None:
    got = np.concatenate([np.asarray(leaf, dtype=np.float64).ravel() for leaf in outputs[:n_var_leaves]])
    np.testing.assert_allclose(got, z_ref, rtol=0.0, atol=1e-4)

  return Sample((inputs,), check)


CASES = (
  Case(
    "cart_pole/solve/scaly_nlp_ipm_block", SIZES, partial(build, "scaly_nlp_ipm_block"), partial(sample, "scaly_nlp_ipm_block"), solvers=("fatrop",)
  ),
  Case(
    "cart_pole/solve/scaly_nlp_ipm_riccati",
    SIZES,
    partial(build, "scaly_nlp_ipm_riccati"),
    partial(sample, "scaly_nlp_ipm_riccati"),
    solvers=("fatrop",),
  ),
  Case(
    "cart_pole/solve/scaly_nlp_sqp_multistage",
    SIZES,
    partial(build, "scaly_nlp_sqp_multistage"),
    partial(sample, "scaly_nlp_sqp_multistage"),
    solvers=("fatrop",),
  ),
  Case("cart_pole/solve/fatrop", SIZES, partial(build, "fatrop"), partial(sample, "fatrop"), solvers=("fatrop",)),
  Case("cart_pole/solve/sqp", (20,), partial(build, "sqp"), partial(sample, "sqp"), solvers=("fatrop", "piqp")),
)
