"""Guarding private producers by the conditions under which their results are read keeps every output bit-identical."""

from itertools import product
from typing import Annotated

import numpy as np
import pytest

import scaly as sc
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.passes.range import lower_function
from tests.passes.range.test_rangeify import needs_cc

_SWITCH = "SCALY_EXP_GUARD_PRODUCERS"


@sc.function
def products(M: Annotated[sc.MatrixXd, (6, 5)], x: Annotated[sc.VectorXd, 5], y: Annotated[sc.VectorXd, 6]):
  return M @ x, M.T @ y


@sc.function
def printed_products(M: Annotated[sc.MatrixXd, (6, 5)], x: Annotated[sc.VectorXd, 5], y: Annotated[sc.VectorXd, 6]):
  return sc.print("{}", M @ x), M.T @ y


def _certificates(variant: str = "") -> sc.Function:
  """Two infeasibility tests on the two outputs of one pure product, selecting a status and normalized vectors, as PIQP does."""
  call = printed_products if variant == "effectful" else products

  def body(
    M: Annotated[sc.MatrixXd, (6, 5)],
    dx: Annotated[sc.VectorXd, 5],
    dy: Annotated[sc.VectorXd, 6],
    x: Annotated[sc.VectorXd, 5],
    y: Annotated[sc.VectorXd, 6],
    res: Annotated[sc.VectorXd, 5],
  ):
    split = variant.startswith("split")
    Mdx, MTdy = call(M, dx, dy)
    # Written in two pieces, as PIQP unscales its bounds, so the guard must leave it to run before the group.
    scaled = sc.concat([2.0 * dx[:2], 0.5 * dx[2:]]) if split else dx
    norm_dy, norm_dx = sc.norm_inf(dy), sc.norm_inf(scaled)
    # The stalls and the activity are what the guard can test before the group starts.
    primal_stalled, dual_stalled, active = res[0] >= 0.95 * res[1], res[2] >= 0.95 * res[3], res[4] > 0.0
    if split and variant != "split_apart":
      # Always true; it puts both pieces before both tests, so the omitted statements lead the group.
      # Without it the pieces fall between the product's two outputs, which no suffix then holds together.
      primal_stalled = primal_stalled & (norm_dx >= 0.0)
    if variant == "late":
      primal_stalled, dual_stalled, active = norm_dy >= 0.95 * res[1], norm_dx >= 0.95 * res[3], sc.norm_inf(x) > res[4]
    primal = primal_stalled & (norm_dy > 0.0) & (sc.norm_inf(MTdy) <= 1e-4 * norm_dy)
    dual = dual_stalled & (norm_dx > 0.0) & (sc.norm_inf(Mdx) <= 1e-4 * norm_dx) & ~primal
    status = sc.where(active, sc.where(primal, -2.0, sc.where(dual, -3.0, 0.0)), 0.0)
    outputs = status, sc.where(active, sc.where(primal, dy / norm_dy, y), y), sc.where(active, sc.where(dual, dx / norm_dx, x), x)
    if variant in ("returned_norm", "split_returned_norm"):
      return (*outputs, norm_dy)
    if variant == "shared_product":
      return (*outputs, Mdx.sum())
    if variant == "selected_norm":
      return (*outputs, sc.where(active, norm_dy, 0.0))
    if variant == "called_product":
      return (*outputs, call(M, x, Mdx)[1])
    if variant in ("split", "split_apart"):
      return (*outputs, sc.norm_inf(scaled - scaled[0]))
    return outputs

  body.__name__ = f"certificates_{variant}" if variant else "certificates"
  return sc.function(body)


def _expected(variant, M, dx, dy, x, y, res):
  scaled = np.concatenate([2.0 * dx[:2], 0.5 * dx[2:]]) if variant.startswith("split") else dx
  norm_dy, norm_dx = np.abs(dy).max(), np.abs(scaled).max()
  primal_stalled, dual_stalled, active = res[0] >= 0.95 * res[1], res[2] >= 0.95 * res[3], res[4] > 0
  if variant == "late":
    primal_stalled, dual_stalled, active = norm_dy >= 0.95 * res[1], norm_dx >= 0.95 * res[3], np.abs(x).max() > res[4]
  primal = primal_stalled and norm_dy > 0 and np.abs(M.T @ dy).max() <= 1e-4 * norm_dy
  dual = dual_stalled and norm_dx > 0 and np.abs(M @ dx).max() <= 1e-4 * norm_dx and not primal
  status = (-2.0 if primal else -3.0 if dual else 0.0) if active else 0.0
  extra = {
    "returned_norm": (norm_dy,),
    "split_returned_norm": (norm_dy,),
    "shared_product": ((M @ dx).sum(),),
    "selected_norm": (norm_dy if active else 0.0,),
    "called_product": (M.T @ (M @ dx),),
    "split": (np.abs(scaled - scaled[0]).max(),),
    "split_apart": (np.abs(scaled - scaled[0]).max(),),
  }.get(variant, ())
  return status, dy / norm_dy if active and primal else y, dx / norm_dx if active and dual else x, *extra


def _guards(program: ProgramNode) -> list[ProgramNode]:
  return [n for n in walk_program(program) if n.op == ProgramOp.IF and not n.attrs.get("unlikely")]


def _check(variant: str, fun: sc.Function) -> None:
  """Every output against NumPy for each test passing, failing or meeting a zero norm, under every stall and activity."""
  rng = np.random.default_rng(3)
  # A rank-4 product with known null vectors.
  U, _ = np.linalg.qr(rng.standard_normal((6, 6)))
  V, _ = np.linalg.qr(rng.standard_normal((5, 5)))
  M = U[:, :4] @ np.diag([3.0, 2.0, 1.5, 0.5]) @ V[:, :4].T
  dxs = {"null": 0.25 * V[:, 4], "random": rng.standard_normal(5), "zero": np.zeros(5)}
  dys = {"null": -2.0 * U[:, 4], "random": rng.standard_normal(6), "zero": np.zeros(6)}
  x, y = rng.standard_normal(5), rng.standard_normal(6)
  statuses = set()
  for (dx_kind, dx), (dy_kind, dy), primal_stalled, dual_stalled, active in product(
    dxs.items(), dys.items(), (False, True), (False, True), (False, True)
  ):
    res = np.array([1.0 if primal_stalled else 0.5, 1.0, 1.0 if dual_stalled else 0.5, 1.0, float(active)])
    outputs = fun(M, dx, dy, x, y, res)
    statuses.add(float(outputs[0]))
    case = f"dx {dx_kind}, dy {dy_kind}, stalls {primal_stalled} {dual_stalled}, active {active}"
    for k, (got, want) in enumerate(zip(outputs, _expected(variant, M, dx, dy, x, y, res), strict=True)):
      # The extra outputs computed from the product depend on summation order; nothing else does.
      if variant in ("shared_product", "called_product") and k == 3:
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-13, err_msg=case)
      else:
        np.testing.assert_array_equal(got, want, err_msg=case)
  assert variant == "late" or statuses == {0.0, -2.0, -3.0}


@needs_cc
@pytest.mark.parametrize("width", [1, 4])
def test_guarded_certificates_match_numpy(monkeypatch, width):
  certificates = _certificates()
  monkeypatch.setenv(_SWITCH, "1")
  (guard,) = _guards(lower_function(certificates, vector_width=width))
  assert guard.args[0].op == ProgramOp.AND and guard.args[0].args[1].op == ProgramOp.OR
  taken, skipped = guard.args[1].args, guard.args[2].args
  assert any(n.op == ProgramOp.CALL for s in taken for n in walk_program(s))
  # The skipped path stores the two flags and the two norms only.
  assert len(skipped) == 4 and all(s.op == ProgramOp.STORE and s.args[1].op in (ProgramOp.CONST_INT, ProgramOp.CONST_FLOAT) for s in skipped)
  _check("", certificates)
  monkeypatch.setenv(_SWITCH, "0")
  assert not _guards(lower_function(certificates, vector_width=width))


@needs_cc
def test_norm_read_outside_its_flag_keeps_only_the_common_predicate(monkeypatch):
  monkeypatch.setenv(_SWITCH, "1")
  certificates = _certificates("selected_norm")
  (guard,) = _guards(lower_function(certificates, vector_width=1))
  assert guard.args[0].op == ProgramOp.LT
  _check("selected_norm", certificates)


@pytest.mark.parametrize("variant", ["shared_product", "called_product", "late", "split_apart"])
def test_guard_rejects_unsafe_groups(monkeypatch, variant):
  monkeypatch.setenv("SCALY_EXP_UNSWITCH_SELECTS", "0")
  monkeypatch.setenv(_SWITCH, "1")
  assert not _guards(lower_function(_certificates(variant), vector_width=1))


@needs_cc
@pytest.mark.parametrize("variant", ["returned_norm", "split_returned_norm", "effectful"])
def test_guard_leaves_out_what_runs_regardless(monkeypatch, capfd, variant):
  """A returned norm or a printing product cannot be held; the flag work after it still is."""
  monkeypatch.setenv(_SWITCH, "1")
  certificates = _certificates(variant)
  assert _guards(lower_function(certificates, vector_width=1))
  capfd.readouterr()
  _check(variant, certificates)
  # The product prints on every evaluation, held back by no guard.
  assert variant != "effectful" or len(capfd.readouterr().out.splitlines()) == 72


@needs_cc
@pytest.mark.parametrize("variant", ["shared_product", "called_product", "late", "split_apart"])
def test_unguarded_variants_match_numpy(monkeypatch, variant):
  monkeypatch.setenv(_SWITCH, "1")
  _check(variant, _certificates(variant))


@needs_cc
@pytest.mark.parametrize("width", [1, 4])
def test_guard_starts_after_a_producer_written_in_pieces(monkeypatch, width):
  certificates = _certificates("split")
  monkeypatch.setenv(_SWITCH, "1")
  (guard,) = _guards(program := lower_function(certificates, vector_width=width))
  taken = {n for s in guard.args[1].args for n in walk_program(s)}
  assert any(n.op == ProgramOp.CALL for n in taken)
  # Both pieces of the scaled dx, which the last output also reads, run before the branch.
  pieces = [n for n in walk_program(program) if n.op == ProgramOp.STORE and n.args[1].op == ProgramOp.MUL]
  assert len(pieces) == 2 and not taken.intersection(pieces)
  _check("split", certificates)
