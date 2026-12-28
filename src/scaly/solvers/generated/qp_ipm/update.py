"""Setup, expression-level partial updates, and CStruct-grouped Functions for ``qp_ipm`` (PIQP 0.7.0, Copyright (c) 2023, EPFL, BSD-2)."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Annotated, Any, NamedTuple

import numpy as np

from ....function.annotated import AnyTensor, CSR, DenseTensor, RowMajor, Tup
from ....function.model import Function
from ....ir.expr import Expr, equal, maximum, where
from ....ir.types import SparsityPattern, TensorType
from ...stats import ScalySolveStatus
from ..common import (
  F64,
  I32,
  INF,
  Layout,
  _flatten,
  _nest,
  all_true,
  const_bool,
  const_int,
  fresh_names,
  get_fields,
  inf_norm,
  on_rows,
  set_fields,
)
from ..kkt import KKT, KKTUpdateOptions
from ..kkt.block import MultistageKKT, SparseDataMultistageKKT
from ..kkt.dense import DenseKKT
from ..kkt.sparse import SparseKKT
from .data import (
  DenseQPProblem,
  MultistageQPProblem,
  QPBackend,
  QPProblem,
  SolverVars,
  SparseQPProblem,
  check_input_data,
)
from .iteration import solve as solve_impl
from .kkt_system import KKTSystem
from .preconditioner import (
  DenseRuizEquilibration,
  MultistageRuizEquilibration,
  RuizEquilibration,
  SparseRuizEquilibration,
)
from .types import FROM_SCALY_STATUS, Info, QPSettings, Result, TO_SCALY_STATUS, Variables

DENSE = QPBackend("dense", DenseQPProblem, DenseRuizEquilibration, DenseKKT)
SPARSE = QPBackend("sparse", SparseQPProblem, SparseRuizEquilibration, SparseKKT)
MULTISTAGE_DENSE_BLOCKS = QPBackend("multistage_dense_blocks", MultistageQPProblem, MultistageRuizEquilibration, MultistageKKT)
MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA = QPBackend(
  "multistage_dense_blocks_sparse_data", MultistageQPProblem, MultistageRuizEquilibration, SparseDataMultistageKKT
)

RAW_INPUTS = ("P", "c", "A", "b", "G", "h_l", "h_u", "x_l", "x_u")
SOLUTION_FIELDS = tuple(f.name for f in dataclasses.fields(Variables))
INFO_FIELDS = tuple(f.name for f in dataclasses.fields(Info) if f.name != "status")
_INTEGER_INFO = frozenset({"iter", "factor_retries", "no_primal_update", "no_dual_update"})


def setup(
  P: Expr,
  c: Expr,
  A: Expr | None = None,
  b: Expr | None = None,
  G: Expr | None = None,
  h_l: Expr | None = None,
  h_u: Expr | None = None,
  x_l: Expr | None = None,
  x_u: Expr | None = None,
  *,
  h_l_idx: np.ndarray | None = None,
  h_u_idx: np.ndarray | None = None,
  x_l_idx: np.ndarray | None = None,
  x_u_idx: np.ndarray | None = None,
  h_l_mask: Expr | None = None,
  h_u_mask: Expr | None = None,
  x_l_mask: Expr | None = None,
  x_u_mask: Expr | None = None,
  bounds_crossed: Expr | None = None,
  bounds_nan: Expr | None = None,
  settings: QPSettings,
  backend: QPBackend,
) -> tuple[QPProblem, Result, SolverVars, RuizEquilibration, KKTSystem, KKT]:
  """PIQP 0.7.0 ``setup_impl`` on Scaly expressions."""
  problem = backend.problem()
  problem.resize(P.shape[0], A.shape[0] if A is not None else 0, G.shape[0] if G is not None else 0)
  check_input_data(problem.n, problem.p, problem.m, P, c, A, b, G, h_l, h_u, x_l, x_u, setup=True)

  problem.P_utri = problem.upper_triangular(P)
  if A is not None:
    problem.AT = problem.transpose(A)
  if G is not None:
    problem.GT = problem.transpose(G)

  h_l_idx = np.arange(problem.m) if h_l_idx is None else h_l_idx
  h_u_idx = np.arange(problem.m) if h_u_idx is None else h_u_idx
  x_l_idx = np.arange(problem.n) if x_l_idx is None else x_l_idx
  x_u_idx = np.arange(problem.n) if x_u_idx is None else x_u_idx

  problem.c = c
  if b is not None:
    problem.b = b
  problem.set_h_l(h_l, h_l_idx, h_l_mask)
  problem.set_h_u(h_u, h_u_idx, h_u_mask)
  problem.disable_inf_constraints()
  problem.set_x_l(x_l, x_l_idx, x_l_mask)
  problem.set_x_u(x_u, x_u_idx, x_u_mask)
  if bounds_crossed is not None:
    problem.bounds_crossed = bounds_crossed
  if bounds_nan is not None:
    problem.bounds_nan = bounds_nan

  # Tiny-cost normalization: boosts (P, c) to O(1) only when 0 < max(|P|, |c|) < tiny_cost_threshold.
  if settings.tiny_cost_threshold > 0.0:
    cost_mag = maximum(problem.P_inf_norm(), inf_norm(problem.c))
    is_tiny = (cost_mag > 0.0) & (cost_mag < settings.tiny_cost_threshold)
    boost = where(is_tiny, 1.0 / where(cost_mag > 0.0, cost_mag, 1.0), 1.0)
    problem.cost_boost = boost
    problem.P_utri = problem.scale_P_scalar(boost)
    problem.c = problem.c * boost
  else:
    problem.cost_boost = Expr.const(1.0)

  finite = lambda bound, idx: np.unique(np.asarray(idx, dtype=np.int64)) if bound is not None else np.zeros(0, dtype=np.int64)  # noqa: E731
  problem.h_l_finite, problem.h_u_finite = finite(h_l, h_l_idx), finite(h_u, h_u_idx)
  problem.x_l_finite, problem.x_u_finite = finite(x_l, x_l_idx), finite(x_u, x_u_idx)

  result = Result()
  result.resize(*problem.variable_sizes())
  solver_vars = SolverVars()
  solver_vars.resize(problem)

  preconditioner = backend.preconditioner()
  preconditioner.init(problem)
  preconditioner.scale_data(problem, False, settings.preconditioner_scale_cost, settings.preconditioner_iter)

  kkt_system = KKTSystem()
  kkt_system.init(problem)
  kkt = backend.kkt(problem)
  return problem, result, solver_vars, preconditioner, kkt_system, kkt


def update(
  problem: QPProblem,
  preconditioner: RuizEquilibration,
  kkt_system: Any,
  kkt: KKT,
  P: Expr | None = None,
  c: Expr | None = None,
  A: Expr | None = None,
  b: Expr | None = None,
  G: Expr | None = None,
  h_l: Expr | None = None,
  h_u: Expr | None = None,
  x_l: Expr | None = None,
  x_u: Expr | None = None,
  *,
  h_l_idx: np.ndarray | None = None,
  h_u_idx: np.ndarray | None = None,
  x_l_idx: np.ndarray | None = None,
  x_u_idx: np.ndarray | None = None,
  h_l_mask: Expr | None = None,
  h_u_mask: Expr | None = None,
  x_l_mask: Expr | None = None,
  x_u_mask: Expr | None = None,
  bounds_crossed: Expr | None = None,
  bounds_nan: Expr | None = None,
  settings: QPSettings,
) -> Expr:
  """Expression-level partial update of any subset of QP data.

  When ``settings.preconditioner_reuse_on_update`` holds or no matrix changed, keeps the stored
  equilibration and scales ONLY the given parts without unscaling or reading untouched parts.
  Otherwise follows PIQP's full re-equilibration.
  """
  check_input_data(problem.n, problem.p, problem.m, P, c, A, b, G, h_l, h_u, x_l, x_u)

  bounds_kept = const_bool(True)
  if not problem.has_runtime_masks:
    for name, bound, idx, finite, size, lower in (
      ("h_l", h_l, h_l_idx, problem.h_l_finite, problem.m, True),
      ("h_u", h_u, h_u_idx, problem.h_u_finite, problem.m, False),
      ("x_l", x_l, x_l_idx, problem.x_l_finite, problem.n, True),
      ("x_u", x_u, x_u_idx, problem.x_u_finite, problem.n, False),
    ):
      if bound is not None:
        bounds_kept = bounds_kept & _keeps_finite_entries(name, bound, np.arange(size) if idx is None else idx, finite, lower)

  if bounds_crossed is not None:
    problem.bounds_crossed = bounds_crossed
  if bounds_nan is not None:
    problem.bounds_nan = bounds_nan

  has_matrix_update = P is not None or A is not None or G is not None
  reuse_preconditioner = settings.preconditioner_reuse_on_update or not has_matrix_update

  if reuse_preconditioner:
    # Fast path: keep scaling, NEVER touch omitted parts!
    update_options = KKTUpdateOptions.KKT_UPDATE_NONE
    n, p, m = problem.n, problem.p, problem.m
    delta_x = preconditioner.delta[:n]
    delta_y = preconditioner.delta[n : n + p]
    delta_z = preconditioner.delta[n + p :]

    if P is not None:
      P_utri = problem.upper_triangular(P)
      if not problem.same_structure(P_utri, problem.P_utri):
        raise ValueError("P nonzeros mismatch")
      problem.P_utri = P_utri
      problem.P_utri = problem.scale_P_scalar(problem.cost_boost)
      problem.P_utri = preconditioner.scale_P(preconditioner.scale_values(problem.P_utri, preconditioner.c), delta_x)
      update_options |= KKTUpdateOptions.KKT_UPDATE_P

    if c is not None:
      problem.c = (c * problem.cost_boost) * (preconditioner.c * delta_x)

    if A is not None:
      AT = problem.transpose(A)
      if not problem.same_structure(AT, problem.AT):
        raise ValueError("A nonzeros mismatch")
      problem.AT = preconditioner.scale_matrix(AT, delta_x, delta_y)
      update_options |= KKTUpdateOptions.KKT_UPDATE_A

    if b is not None:
      problem.b = b * delta_y

    if G is not None:
      GT = problem.transpose(G)
      if not problem.same_structure(GT, problem.GT):
        raise ValueError("G nonzeros mismatch")
      problem.GT = GT
      # Zero out statically disabled rows before scaling.
      disabled = np.setdiff1d(np.arange(m), np.union1d(problem.h_l_finite, problem.h_u_finite))
      for i in disabled:
        problem.set_G_row_zero(int(i))
      problem.GT = preconditioner.scale_matrix(problem.GT, delta_x, delta_z)
      update_options |= KKTUpdateOptions.KKT_UPDATE_G

    if h_l is not None:
      idx_l = np.arange(m) if h_l_idx is None else h_l_idx
      problem.set_h_l(h_l, idx_l, h_l_mask)
      disabled = np.setdiff1d(np.arange(m), np.union1d(problem.h_l_finite, problem.h_u_finite))
      if len(disabled) > 0:
        from .data import _with_rows

        problem.h_l, problem.h_l_idx, problem.h_l_mask = _with_rows(problem.h_l, problem.h_l_idx, problem.h_l_mask, disabled, -1.0)
        problem.n_h_l = len(problem.h_l_idx)
      problem.h_l = problem.h_l * _at_rows_scale(delta_z, problem.h_l_idx)

    if h_u is not None:
      idx_u = np.arange(m) if h_u_idx is None else h_u_idx
      problem.set_h_u(h_u, idx_u, h_u_mask)
      disabled = np.setdiff1d(np.arange(m), np.union1d(problem.h_l_finite, problem.h_u_finite))
      if len(disabled) > 0:
        from .data import _with_rows

        problem.h_u, problem.h_u_idx, problem.h_u_mask = _with_rows(problem.h_u, problem.h_u_idx, problem.h_u_mask, disabled, 1.0)
        problem.n_h_u = len(problem.h_u_idx)
      problem.h_u = problem.h_u * _at_rows_scale(delta_z, problem.h_u_idx)

    if x_l is not None:
      idx_xl = np.arange(n) if x_l_idx is None else x_l_idx
      problem.set_x_l(x_l, idx_xl, x_l_mask)
      if problem.n_x_l > 0:
        from ..common import index as idx_expr
        from ....ir.expr import gather, index_set

        first = idx_expr(np.arange(problem.n_x_l))
        problem.x_l = index_set(
          problem.x_l, first, gather(problem.x_l, first) * gather(preconditioner.delta_b, idx_expr(problem.x_l_idx[: problem.n_x_l]))
        )

    if x_u is not None:
      idx_xu = np.arange(n) if x_u_idx is None else x_u_idx
      problem.set_x_u(x_u, idx_xu, x_u_mask)
      if problem.n_x_u > 0:
        from ..common import index as idx_expr
        from ....ir.expr import gather, index_set

        first = idx_expr(np.arange(problem.n_x_u))
        problem.x_u = index_set(
          problem.x_u, first, gather(problem.x_u, first) * gather(preconditioner.delta_b, idx_expr(problem.x_u_idx[: problem.n_x_u]))
        )

    kkt_system.update_data(problem, update_options, kkt)
    return bounds_kept

  # Full rescale path (matching PIQP's preconditioner_reuse_on_update=False).
  preconditioner.unscale_data(problem)
  # Undo previous cost_boost on unscaled P_utri and c before replacing or recomputing.
  inv_boost = 1.0 / problem.cost_boost
  problem.P_utri = problem.scale_P_scalar(inv_boost)
  problem.c = problem.c * inv_boost

  if P is not None:
    P_utri = problem.upper_triangular(P)
    if not problem.same_structure(P_utri, problem.P_utri):
      raise ValueError("P nonzeros mismatch")
    problem.P_utri = P_utri
  if A is not None:
    AT = problem.transpose(A)
    if not problem.same_structure(AT, problem.AT):
      raise ValueError("A nonzeros mismatch")
    problem.AT = AT
  if G is not None:
    GT = problem.transpose(G)
    if not problem.same_structure(GT, problem.GT):
      raise ValueError("G nonzeros mismatch")
    problem.GT = GT
  if c is not None:
    problem.c = c
  if b is not None:
    problem.b = b
  if h_l is not None:
    problem.set_h_l(h_l, np.arange(problem.m) if h_l_idx is None else h_l_idx, h_l_mask)
  if h_u is not None:
    problem.set_h_u(h_u, np.arange(problem.m) if h_u_idx is None else h_u_idx, h_u_mask)
  if h_l is not None or h_u is not None:
    if h_l is None:
      problem.set_h_l(on_rows(problem.h_l, problem.h_l_idx, problem.m), problem.h_l_finite, problem.h_l_mask)
    if h_u is None:
      problem.set_h_u(on_rows(problem.h_u, problem.h_u_idx, problem.m), problem.h_u_finite, problem.h_u_mask)
    problem.disable_inf_constraints()
  if x_l is not None:
    problem.set_x_l(x_l, np.arange(problem.n) if x_l_idx is None else x_l_idx, x_l_mask)
  if x_u is not None:
    problem.set_x_u(x_u, np.arange(problem.n) if x_u_idx is None else x_u_idx, x_u_mask)

  if settings.tiny_cost_threshold > 0.0:
    cost_mag = maximum(problem.P_inf_norm(), inf_norm(problem.c))
    is_tiny = (cost_mag > 0.0) & (cost_mag < settings.tiny_cost_threshold)
    boost = where(is_tiny, 1.0 / where(cost_mag > 0.0, cost_mag, 1.0), 1.0)
    problem.cost_boost = boost
    problem.P_utri = problem.scale_P_scalar(boost)
    problem.c = problem.c * boost
  else:
    problem.cost_boost = Expr.const(1.0)

  preconditioner.scale_data(problem, False, settings.preconditioner_scale_cost, settings.preconditioner_iter)
  update_options = KKTUpdateOptions.KKT_UPDATE_P | KKTUpdateOptions.KKT_UPDATE_A | KKTUpdateOptions.KKT_UPDATE_G
  kkt_system.update_data(problem, update_options, kkt)
  return bounds_kept


def _at_rows_scale(delta_z: Expr, idx: np.ndarray) -> Expr:
  from ..common import at_rows

  return at_rows(delta_z, idx)


def _keeps_finite_entries(name: str, bound: Expr, idx: np.ndarray, finite: np.ndarray, lower: bool) -> Expr:
  if not np.array_equal(np.unique(np.asarray(idx, dtype=np.int64)), finite):
    raise ValueError(f"the update changes which entries of {name} are finite; generate a new solver for them")
  is_finite = bound > -INF if lower else bound < INF
  expected = np.zeros(bound.shape[0], dtype=bool)
  expected[finite] = True
  return all_true(equal(is_finite, Expr.const(expected)))


# ------------------ Grouped CStruct Data & Exported Functions ------------------


def _group_fields(problem: QPProblem, kkt: KKT) -> dict[str, dict[str, tuple[str, ...]]]:
  """Partition all solver state fields into four independent parts: ``cost``, ``eq``, ``ineq``, ``scaling``."""
  kkt_params = kkt.param_fields(problem)
  cost_kkt = tuple(f for f in kkt_params if f == "P_strict_utri" or f.startswith("P_"))
  eq_kkt = tuple(f for f in kkt_params if f == "AT_A" or f.startswith("AT_") or f.startswith("AtA_"))
  ineq_kkt = tuple(f for f in kkt_params if f.startswith("GT_"))
  assert set(cost_kkt) | set(eq_kkt) | set(ineq_kkt) == set(kkt_params), f"unclassified KKT param fields: {kkt_params}"

  masks = tuple(name for name in ("h_l_mask", "h_u_mask", "x_l_mask", "x_u_mask") if getattr(problem, name) is not None)
  groups: dict[str, dict[str, tuple[str, ...]]] = {
    "cost": {
      "problem": ("P_utri", "c"),
      "kkt_system": ("P_diag",),
      **({"kkt": cost_kkt} if cost_kkt else {}),
    },
    "eq": {
      "problem": (("AT", "b") if problem.p > 0 else ("b",)),
      **({"kkt": eq_kkt} if eq_kkt else {}),
    },
    "ineq": {
      "problem": (
        *(("GT",) if problem.m > 0 else ()),
        *(("h_l",) if problem.n_h_l > 0 else ()),
        *(("h_u",) if problem.n_h_u > 0 else ()),
        "x_l",
        "x_u",
        "bounds_crossed",
        "bounds_nan",
        *masks,
      ),
      **({"kkt": ineq_kkt} if ineq_kkt else {}),
    },
    "scaling": {
      "problem": ("x_b_scaling", "cost_boost"),
      "preconditioner": ("c", "c_inv", "delta", "delta_inv", "delta_b", "delta_b_inv"),
    },
  }
  return groups


def _struct_annotation(name: str, values: dict[str, Expr]) -> Any:
  """One ``CStruct`` ``Tup`` annotation holding every field in ``values`` (nested if more than 8 fields)."""
  items = [Annotated[AnyTensor, v.type, field_name, CSR if v.type.pattern is not None else RowMajor] for field_name, v in values.items()]
  if len(items) <= 8:
    return Tup.of(*items, name=name, c_struct=True)
  chunks = [_nest(items[i : i + 8], Tup.of) if len(items[i : i + 8]) > 1 else items[i] for i in range(0, len(items), 8)]
  return _nest(chunks, Tup.of) if len(chunks) > 8 else Tup.of(*chunks, name=name, c_struct=True)


def _pack_struct(names: tuple[str, ...], values: dict[str, Expr]) -> tuple[Expr, ...]:
  return tuple(values[name] for name in names)


def _pack_struct_tree(names: tuple[str, ...], values: dict[str, Expr]) -> Any:
  vals = [values[name] for name in names]
  return tuple(vals) if len(vals) <= 8 else _nest(vals, lambda *parts: parts)


def _unpack_struct(names: tuple[str, ...], tree: Any) -> dict[str, Expr]:
  return dict(zip(names, _flatten(tree), strict=True))


class MatrixQPSolver(NamedTuple):
  """Generated matrix-interface QP solver Functions with CStruct-grouped state and partial updates."""

  setup: Function[Any, Any]
  solve: Function[Any, Any]
  update: Function[Any, Any]
  update_cost: Function[Any, Any]
  update_eq: Function[Any, Any] | None
  update_ineq: Function[Any, Any]
  update_vectors: Function[Any, Any]
  inputs: tuple[str, ...]
  update_inputs: tuple[str, ...]
  types: dict[str, TensorType]
  settings: QPSettings

  def values(self, names: tuple[str, ...] | None = None, **parts: Any) -> Any:
    names = names or self.inputs
    return Layout(names, ()).pack({name: _raw_value(name, parts[name], self.types[name]) for name in names})

  def export_functions(self) -> tuple[Function[Any, Any], ...]:
    """Return ``(setup, update_cost, [update_eq], update_ineq, update_vectors, solve)`` for ``write_module``."""
    fns: list[Function[Any, Any]] = [self.setup, self.update_cost]
    if self.update_eq is not None:
      fns.append(self.update_eq)
    fns.extend([self.update_ineq, self.update_vectors, self.solve])
    return tuple(fns)


def build_qp_solver(
  P: Any,
  A: Any = None,
  G: Any = None,
  h_l: Any = None,
  h_u: Any = None,
  x_l: Any = None,
  x_u: Any = None,
  *,
  settings: QPSettings = QPSettings(),
  backend: QPBackend = SPARSE,
  update_parts: tuple[str, ...] = RAW_INPUTS,
  name: str | None = None,
) -> MatrixQPSolver:
  """Generate ``setup``, part-wise updates (``update_cost``, ``update_eq``, ``update_ineq``, ``update_vectors``),
  ``update``, and ``solve`` for a raw QP matrix structure (migrated from ``examples/piqp_scaly``).

  Reproduces PIQP 0.7.0. ``setup`` returns grouped ``CStruct`` ``(cost, eq, ineq, scaling)``.
  """
  with fresh_names():
    return _build_qp_solver(P, A, G, h_l, h_u, x_l, x_u, settings=settings, backend=backend, update_parts=update_parts, name=name)


def _build_qp_solver(
  P: Any,
  A: Any,
  G: Any,
  h_l: Any,
  h_u: Any,
  x_l: Any,
  x_u: Any,
  *,
  settings: QPSettings,
  backend: QPBackend,
  update_parts: tuple[str, ...],
  name: str | None,
) -> MatrixQPSolver:
  name = name or f"qp_ipm_{backend.name}"
  from scipy import sparse

  P = sparse.csr_array(P)
  n = P.shape[0]
  A = None if A is None else sparse.csr_array(A)
  G = None if G is None else sparse.csr_array(G)
  bounds = {"h_l": h_l, "h_u": h_u, "x_l": x_l, "x_u": x_u}
  idx = {f"{key}_idx": np.flatnonzero(np.abs(np.asarray(bound, dtype=np.float64)) < INF) for key, bound in bounds.items() if bound is not None}

  dense = not backend.problem.stores_pattern
  matrix = lambda M: TensorType(M.shape, F64) if dense else TensorType(M.shape, F64, pattern=_pattern(M))  # noqa: E731
  vector = lambda size: TensorType((size,), F64)  # noqa: E731
  types: dict[str, TensorType] = {"P": matrix(P if dense else sparse.triu(P, format="csr")), "c": vector(n)}
  if A is not None:
    types |= {"A": matrix(A), "b": vector(A.shape[0])}
  if G is not None:
    types["G"] = matrix(G)
  m = 0 if G is None else G.shape[0]
  given = [key for key, bound in bounds.items() if bound is not None and (G is not None or key.startswith("x"))]
  types |= {key: vector(m if key.startswith("h") else n) for key in given}
  inputs = tuple(key for key in RAW_INPUTS if key in types)
  update_inputs = tuple(key for key in inputs if key in update_parts)
  raw = Layout(inputs, tuple(types[key] for key in inputs))
  raw_update = Layout(update_inputs, tuple(types[key] for key in update_inputs))
  idx = {key: value for key, value in idx.items() if key[:-4] in types}

  traced: dict[str, Any] = {}

  def trace_setup(tree: Any) -> Any:
    kw: dict[str, Any] = {**raw.unpack(tree), **idx}
    objects = _objects(*setup(**kw, settings=settings, backend=backend))
    groups = _group_fields(objects.problem, objects.kkt)
    group_vals = {part: get_fields(objects, flds) for part, flds in groups.items()}
    if "groups" not in traced:
      traced["groups"] = groups
      traced["group_names"] = {part: tuple(vals) for part, vals in group_vals.items()}
      traced["group_ann"] = {part: _struct_annotation(part, vals) for part, vals in group_vals.items()}
      traced["data_ann"] = Tup.of(*(traced["group_ann"][p] for p in ("cost", "eq", "ineq", "scaling")), name="data", c_struct=True)
      traced["problem"] = objects.problem
    return tuple(_pack_struct_tree(traced["group_names"][p], group_vals[p]) for p in ("cost", "eq", "ineq", "scaling"))

  Function.build(trace_setup, (raw.annotation(),), None, f"{name}_setup_probe")
  template: QPProblem = traced["problem"]
  group_names: dict[str, tuple[str, ...]] = traced["group_names"]
  group_ann: dict[str, Any] = traced["group_ann"]
  data_ann = traced["data_ann"]

  setup_fn = Function.build(trace_setup, (raw.annotation(),), data_ann, f"{name}_setup")

  def unpack_data(data_tree: Any) -> dict[str, Expr]:
    flat: dict[str, Expr] = {}
    for part, sub in zip(("cost", "eq", "ineq", "scaling"), data_tree, strict=True):
      flat.update(_unpack_struct(group_names[part], sub))
    return flat

  def pack_data(objects: SimpleNamespace) -> Any:
    groups = traced["groups"]
    return tuple(_pack_struct_tree(group_names[p], get_fields(objects, groups[p])) for p in ("cost", "eq", "ineq", "scaling"))

  solution = Layout(SOLUTION_FIELDS, tuple(vector(size) for size in _solution_sizes(template)), "result_")
  info_layout = Layout(INFO_FIELDS, tuple(TensorType((), I32 if f in _INTEGER_INFO else F64) for f in INFO_FIELDS), "info_")

  def solve_body(data_tree: Any) -> Any:
    objects = _restore(backend, template, unpack_data(data_tree))
    result, solver_vars = Result(), SolverVars()
    result.resize(*template.variable_sizes())
    solver_vars.resize(template)
    status = solve_impl(objects.problem, result, solver_vars, objects.preconditioner, objects.kkt_system, objects.kkt, settings)
    stats = {f: getattr(result.info, f) for f in INFO_FIELDS}
    return _scaly_status(status), solution.pack({f: getattr(result, f) for f in SOLUTION_FIELDS}), info_layout.pack(stats)

  solve_fn = Function.build(
    solve_body,
    (data_ann,),
    Tup.of(Annotated[DenseTensor, TensorType((), I32), "status"], solution.annotation(), info_layout.annotation()),
    f"{name}_solve",
  )

  # Full update (for compatibility with PIQP's update_impl, rescaling if preconditioner_reuse_on_update=False).
  def update_body(data_tree: Any, raw_tree: Any) -> Any:
    objects = _restore(backend, template, unpack_data(data_tree))
    kw: dict[str, Any] = raw_update.unpack(raw_tree)
    kw |= {key: value for key, value in idx.items() if key[:-4] in kw}
    kept = update(objects.problem, objects.preconditioner, objects.kkt_system, objects.kkt, **kw, settings=settings)
    error = where(kept, const_int(int(ScalySolveStatus.OK)), const_int(int(ScalySolveStatus.ERROR)))
    return error, pack_data(objects)

  update_fn = Function.build(
    update_body,
    (data_ann, raw_update.annotation()),
    Tup.of(Annotated[DenseTensor, TensorType((), I32), "error"], data_ann),
    f"{name}_update",
  )

  # Part-wise updates: take ONLY their raw inputs + scaling, write ONLY their part!
  reuse_settings = dataclasses.replace(settings, preconditioner_reuse_on_update=True)

  def build_part_update(part: str, part_keys: tuple[str, ...]) -> Function[Any, Any]:
    present = tuple(k for k in part_keys if k in types)
    part_raw = Layout(present, tuple(types[k] for k in present))

    def part_body(raw_tree: Any, scaling_tree: Any) -> Any:
      objects = _restore(backend, template, _unpack_struct(group_names["scaling"], scaling_tree))
      kw: dict[str, Any] = part_raw.unpack(raw_tree)
      kw |= {key: value for key, value in idx.items() if key[:-4] in kw}
      update(objects.problem, objects.preconditioner, objects.kkt_system, objects.kkt, **kw, settings=reuse_settings)
      return _pack_struct_tree(group_names[part], get_fields(objects, traced["groups"][part]))

    return Function.build(part_body, (part_raw.annotation(), group_ann["scaling"]), group_ann[part], f"{name}_update_{part}")

  update_cost_fn = build_part_update("cost", ("P", "c"))
  update_eq_fn = build_part_update("eq", ("A", "b")) if A is not None else None
  ineq_keys = tuple(k for k in ("G", "h_l", "h_u", "x_l", "x_u") if k in types)
  update_ineq_fn = build_part_update("ineq", ineq_keys) if ineq_keys else build_part_update("ineq", ("c",))  # empty fallback

  # Vectors-only update: scales (c, b, h_l, h_u, x_l, x_u) without touching P, A, A^T A, G.
  vec_keys = tuple(k for k in ("c", "b", "h_l", "h_u", "x_l", "x_u") if k in types)
  vec_raw = Layout(vec_keys, tuple(types[k] for k in vec_keys))
  vec_out_fields = (
    "problem__c",
    "problem__b",
    *(("problem__h_l",) if template.n_h_l > 0 else ()),
    *(("problem__h_u",) if template.n_h_u > 0 else ()),
    "problem__x_l",
    "problem__x_u",
  )

  def vec_body(raw_tree: Any, scaling_tree: Any) -> Any:
    objects = _restore(backend, template, _unpack_struct(group_names["scaling"], scaling_tree))
    kw: dict[str, Any] = vec_raw.unpack(raw_tree)
    kw |= {key: value for key, value in idx.items() if key[:-4] in kw}
    update(objects.problem, objects.preconditioner, objects.kkt_system, objects.kkt, **kw, settings=reuse_settings)
    vals = get_fields(objects, {"problem": tuple(f.split("__", 1)[1] for f in vec_out_fields)})
    return _pack_struct_tree(vec_out_fields, vals)

  vec_ann = _struct_annotation(
    "vectors",
    {f: getattr(template, f.split("__", 1)[1]) for f in vec_out_fields},
  )
  update_vectors_fn = Function.build(vec_body, (vec_raw.annotation(), group_ann["scaling"]), vec_ann, f"{name}_update_vectors")

  return MatrixQPSolver(
    setup=setup_fn,
    solve=solve_fn,
    update=update_fn,
    update_cost=update_cost_fn,
    update_eq=update_eq_fn,
    update_ineq=update_ineq_fn,
    update_vectors=update_vectors_fn,
    inputs=inputs,
    update_inputs=update_inputs,
    types=types,
    settings=settings,
  )


def _objects(problem: QPProblem, result: Result, solver_vars: SolverVars, preconditioner: Any, kkt_system: Any, kkt: KKT) -> SimpleNamespace:
  return SimpleNamespace(problem=problem, preconditioner=preconditioner, kkt_system=kkt_system, kkt=kkt)


def _restore(backend: QPBackend, template: QPProblem, values: dict[str, Expr]) -> SimpleNamespace:
  problem = backend.problem()
  problem.resize(template.n, template.p, template.m)
  for key, value in vars(template).items():
    if not isinstance(value, Expr):
      setattr(problem, key, value)
  # Preserve template's placeholder expressions for any omitted part so restore never fails on unset fields.
  for key, value in vars(template).items():
    if isinstance(value, Expr) and f"problem__{key}" not in values:
      setattr(problem, key, value)
  objects = SimpleNamespace(problem=problem)
  set_fields(objects, {key: value for key, value in values.items() if key.startswith("problem__")})

  objects.preconditioner = backend.preconditioner()
  objects.preconditioner.init(problem)
  objects.kkt_system = KKTSystem()
  objects.kkt_system.init(problem)
  objects.kkt = backend.kkt(problem)
  set_fields(objects, values)
  return objects


def _solution_sizes(problem: QPProblem) -> tuple[int, ...]:
  n, p = problem.n, problem.p
  m_l, m_u = (problem.m if n_h > 0 else 0 for n_h in (problem.n_h_l, problem.n_h_u))
  return (n, p, m_l, m_u, n, n, m_l, m_u, n, n)


def _scaly_status(status: Expr) -> Expr:
  out = const_int(int(ScalySolveStatus.ERROR))
  for piqp, scaly in TO_SCALY_STATUS.items():
    out = where(equal(status, const_int(int(piqp))), const_int(int(scaly)), out)
  return out


def _pattern(M: Any) -> Any:
  from scipy import sparse

  M = sparse.coo_array(M)
  return SparsityPattern(M.shape, rows=tuple(M.row.tolist()), cols=tuple(M.col.tolist())).canonicalize()[0]


def _raw_value(name: str, value: Any, type_: TensorType) -> np.ndarray:
  from scipy import sparse

  if type_.pattern is None:
    array = value.toarray() if sparse.issparse(value) else np.asarray(value, dtype=np.float64)
    if array.shape != type_.shape:
      raise ValueError(f"{name} must have shape {type_.shape}, got {array.shape}")
    return np.ascontiguousarray(array, dtype=np.float64)
  M = sparse.triu(value, format="coo") if name == "P" else sparse.coo_array(value)
  if _pattern(M) != type_.pattern:
    raise ValueError(f"{name} does not have the pattern the solver was built for")
  M = sparse.csr_array(M)
  M.sort_indices()
  return np.asarray(M.data, dtype=np.float64)


__all__ = [
  "DENSE",
  "FROM_SCALY_STATUS",
  "INFO_FIELDS",
  "MULTISTAGE_DENSE_BLOCKS",
  "MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA",
  "MatrixQPSolver",
  "RAW_INPUTS",
  "SOLUTION_FIELDS",
  "SPARSE",
  "TO_SCALY_STATUS",
  "build_qp_solver",
  "setup",
  "update",
]
