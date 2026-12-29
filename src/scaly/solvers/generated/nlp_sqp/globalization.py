"""Step acceptance for ``nlp_sqp``: the filter, and the l1 merit function with its watchdog, as in ``scaly-sqp``."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from ....function.sugar import while_loop
from ....ir.expr import Expr, all_finite, any_ as sc_any, concat, dot, equal, index_set, norm_inf, scatter, where, zeros
from ....ir.types import dtypes
from ..common import const_bool, const_int, index, std_max

from .oracles import Oracles, violation
from .types import SQPSettings

FILTER_SIZE = 20
_MIN_ALPHA, _MAX_TRIALS = 1e-4, 100
_ARMIJO, _FILTER_MARGIN = 0.25, 1e-5


class _SearchState(NamedTuple):
  alpha: Expr
  accepted: Expr
  f: Expr
  v: Expr
  backtracks: Expr
  searching: Expr


class Point(NamedTuple):
  """An iterate with its QP step and multipliers, which the watchdog saves and restores together."""

  x: Expr
  lam_box: Expr
  lam_g: Expr
  f: Expr
  g: Expr
  grad: Expr
  step: Expr
  qp_lam_box: Expr
  qp_lam_g: Expr


class Trials(NamedTuple):
  """The outcome of a globalization: the point the step starts from and the step length accepted, if any."""

  point: Point
  alpha: Expr
  accepted: Expr
  backtracks: Expr
  evaluations: Expr
  penalty: Expr


def initial_state(oracles: Oracles, settings: SQPSettings) -> dict[str, Expr]:
  """What a globalization remembers between iterations. An unused filter entry is infinite, so it rejects nothing."""
  if settings.globalization == "filter":
    empty = Expr.const(np.full(FILTER_SIZE, np.inf))
    return {"filter_f": empty, "filter_v": empty}
  if settings.watchdog == 0:
    return {}
  n, m, zero = oracles.n, oracles.n_g, Expr.const(0.0)
  saved = Point(zeros(n), zeros(n), zeros(m), zero, zeros(m), zeros(n), zeros(n), zeros(n), zeros(m))
  return {f"saved_{k}": v for k, v in saved._asdict().items()} | {"wd_step": const_int(0), "wd_phi": zero, "wd_dphi": zero, "wd_mu": zero}


class Search:
  """The trial points of one SQP iteration, along the steps of the points it is given."""

  def __init__(self, oracles: Oracles, settings: SQPSettings, fixed: dict[str, Expr], cost_scale: Expr, alive: Expr) -> None:
    self.oracles, self.settings, self.alive = oracles, settings, alive
    self.leaves, self.bounds = oracles.unpack(fixed)
    self.cost_scale = cost_scale

  def run(self, point: Point, state: dict[str, Expr]) -> tuple[Trials, dict[str, Expr]]:
    """Accept a step from ``point``, and return what the next iteration needs to know."""
    if self.settings.globalization == "filter":
      return self._filter(point, state)
    return self._watchdog(point, state) if self.settings.watchdog else (self._merit(point), state)

  def _trial(self, x0: Expr, step: Expr, alpha: Expr) -> tuple[Expr, Expr, Expr]:
    """``f``, the violation and whether both are finite, at ``x0 + alpha * step``."""
    x = x0 + alpha * step
    f, g = self.oracles.base(x, self.leaves)
    return f * self.cost_scale, violation(x, g, self.bounds), all_finite((f, g)) if g.size else all_finite(f)

  def _backtrack(self, point: Point, accept: Callable[[Expr, Expr, Expr], Expr], searching: Expr) -> _SearchState:
    """Shrink the step until ``accept(alpha, trial_f, trial_v)`` holds."""

    def shorten(st: _SearchState) -> _SearchState:
      f, v, finite = self._trial(point.x, point.step, st.alpha)
      accepted = finite & accept(st.alpha, f, v)
      alpha = where(accepted, st.alpha, st.alpha * self.settings.line_search_beta)
      return _SearchState(
        alpha=alpha,
        accepted=accepted,
        f=f,
        v=v,
        backtracks=st.backtracks + where(accepted, const_int(0), const_int(1)),
        searching=~accepted & (alpha >= _MIN_ALPHA),
      )

    zero = Expr.const(0.0)
    first = _SearchState(Expr.const(1.0), const_bool(False), zero, zero, const_int(0), searching)
    final, _ = while_loop(lambda st: st.searching, shorten, first, max_iter=_MAX_TRIALS)
    return final

  def _violation(self, point: Point) -> Expr:
    return violation(point.x, point.g, self.bounds)

  def _filter(self, point: Point, state: dict[str, Expr]) -> tuple[Trials, dict[str, Expr]]:
    first = index([0])
    unused = equal(state["filter_f"][0], np.inf)
    filter_f = where(unused, index_set(state["filter_f"], first, point.f.reshape((1,))), state["filter_f"])
    filter_v = where(unused, index_set(state["filter_v"], first, self._violation(point).reshape((1,))), state["filter_v"])
    slope = dot(point.grad, point.step)

    def accept(alpha: Expr, f: Expr, v: Expr) -> Expr:
      model = alpha * slope
      dominated = sc_any((f > filter_f) & (v > filter_v))
      no_decrease = f > point.f + _ARMIJO * model
      in_margin = sc_any((f > filter_f - _FILTER_MARGIN * filter_v) & (v > (1.0 - _FILTER_MARGIN) * filter_v))
      return ~(dominated | where(model < 0.0, no_decrease, in_margin))

    found = self._backtrack(point, accept, self.alive)
    accepted = found.accepted
    added_f, added_v = _add_to_filter(filter_f, filter_v, found.f, found.v)
    state = {"filter_f": where(accepted, added_f, filter_f), "filter_v": where(accepted, added_v, filter_v)}
    evaluations = found.backtracks + accepted.cast(dtypes.int32)
    return Trials(point, found.alpha, accepted, found.backtracks, evaluations, Expr.const(0.0)), state

  def _merit(self, point: Point, searching: Expr | None = None) -> Trials:
    v, slope = self._violation(point), dot(point.grad, point.step)
    mu = self.settings.merit + where(v > 0.0, slope.abs() / (0.5 * where(v > 0.0, v, 1.0)), 0.0)
    merit = point.f + mu * v
    dmerit = slope - mu * v

    def accept(alpha: Expr, f: Expr, v: Expr) -> Expr:
      return f + mu * v <= merit + alpha * _ARMIJO * dmerit

    found = self._backtrack(point, accept, self.alive if searching is None else searching)
    evaluations = found.backtracks + found.accepted.cast(dtypes.int32)
    return Trials(point, found.alpha, found.accepted, found.backtracks, evaluations, mu)

  def _watchdog(self, point: Point, state: dict[str, Expr]) -> tuple[Trials, dict[str, Expr]]:
    """Accept full steps that do not decrease the merit function for a few iterations, then return to the best saved point and search from there."""
    v, slope, limit = self._violation(point), dot(point.grad, point.step), self.settings.watchdog
    fresh, within = equal(state["wd_step"], 0), state["wd_step"] < limit
    mu = where(fresh, norm_inf(concat([point.qp_lam_g, point.qp_lam_box])) + self.settings.merit, state["wd_mu"])
    phi = where(fresh, point.f + mu * v, state["wd_phi"])
    dphi = where(fresh, slope - mu * v, state["wd_dphi"])
    save = fresh | (within & (point.f + mu * v <= phi))
    saved = Point(*(where(save, now, state[f"saved_{k}"]) for k, now in point._asdict().items()))

    trial_f, trial_v, finite = self._trial(point.x, point.step, Expr.const(1.0))
    trial_phi = trial_f + mu * trial_v
    decreased = within & finite & (trial_phi <= phi + _ARMIJO * dphi)
    relaxed = within & finite & ~decreased & (trial_phi < 1e3 * std_max(1.0, phi.abs()))
    full = decreased | relaxed

    found = self._merit(saved, self.alive & ~full)
    chosen = Point(*(where(full, now, back) for now, back in zip(point, saved, strict=True)))
    wd_step = where(relaxed, state["wd_step"] + const_int(1), const_int(0))
    evaluations = found.evaluations + within.cast(dtypes.int32)
    trials = Trials(chosen, where(full, 1.0, found.alpha), full | found.accepted, found.backtracks, evaluations, where(full, mu, found.penalty))
    return trials, {f"saved_{k}": value for k, value in saved._asdict().items()} | {"wd_step": wd_step, "wd_phi": phi, "wd_dphi": dphi, "wd_mu": mu}


def _add_to_filter(filter_f: Expr, filter_v: Expr, f: Expr, v: Expr) -> tuple[Expr, Expr]:
  """Drop the entries that ``(f, v)`` is no worse than, keep the others in order, and append it, over the first entry of a full filter."""
  keep = (filter_f < np.inf) & ((f > filter_f) | (v > filter_v))
  kept = keep.cast(dtypes.int64)
  before = Expr.const(np.tri(FILTER_SIZE, k=-1, dtype=np.int64), dtype=dtypes.int64)
  position = (before * kept.reshape((1, FILTER_SIZE))).sum(1)
  count = kept.sum()
  slot = where(count < FILTER_SIZE, count, index(0))
  empty = Expr.const(np.full(FILTER_SIZE, np.inf))
  compact = lambda old, new: scatter(scatter(empty, position, where(keep, old, np.inf), combine="min"), slot, new, combine="set")  # noqa: E731
  return compact(filter_f, f), compact(filter_v, v)
