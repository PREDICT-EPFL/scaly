"""``qp_ipm``: PIQP 0.7.0's proximal interior-point method generated in Scaly for ``sc.Problem`` and ``sc.DiscreteOCP``.

Reproduces PIQP 0.7.0 (Copyright (c) 2023, EPFL, BSD 2-Clause License) on dense Cholesky, sparse
LDL^T (via ``sc.linalg.analyze``), and multistage block Cholesky linear solvers, with grouped
``CStruct`` state and independent part-wise updates (``setup``, ``update_cost``, ``update_eq``,
``update_ineq``, ``update_vectors``, ``solve``).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np

from ....ad.sparsity import _depends_on
from ....function.concrete import ConcreteFunction, CustomRules
from ....function.model import Function
from ....function.spec import _Leaf, _Tuple
from ....ir.expr import Expr, ExprOp, concat, gather, index_set, pack, values as stored_values
from ....ir.layout import sparse_layout
from ....ir.types import SparsityPattern, TensorType
from ...model import solver_signature
from ...problem import Problem
from ...qp import NotQuadratic, _decides_on, _prove_quadratic, _prove_variable_independent_bounds, _qp_data, _reaches_op
from ...stats import SolverStats
from ..bounds import check_bounds_runtime, classify_problem_bounds, runtime_active_mask
from ..common import F64, I32, INF, fresh_names, get_fields, index, make_solver_stats, zeros, zeros_for_spec
from ..kkt.sparse import empty_sparse, rows_cols
from .data import QPBackend, QPProblem, SolverVars
from .iteration import solve as solve_impl
from .types import FROM_SCALY_STATUS, QPSettings, Result, RuntimeQPSettings, Status, TO_SCALY_STATUS
from .update import (
  DENSE,
  INFO_FIELDS,
  MULTISTAGE_DENSE_BLOCKS,
  MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA,
  RAW_INPUTS,
  SOLUTION_FIELDS,
  SPARSE,
  MatrixQPSolver,
  _group_fields,
  _objects,
  _pack_struct,
  _restore,
  _scaly_status,
  _unpack_struct,
  build_qp_solver,
  setup,
  update,
)

_BACKEND_MAP: dict[str, QPBackend] = {
  "dense": DENSE,
  "sparse": SPARSE,
  "multistage": MULTISTAGE_DENSE_BLOCKS,
  "block": MULTISTAGE_DENSE_BLOCKS,
  "multistage_dense_blocks": MULTISTAGE_DENSE_BLOCKS,
  "multistage_sparse_data": MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA,
}


def _select_backend(problem: Problem[Any, Any], options: dict[str, Any]) -> QPBackend:
  choice = options.pop("linear_solver", None) or options.pop("kkt_solver", None) or options.pop("structure", None)
  sparse_opt = options.pop("sparse", None)
  if choice is not None:
    if choice == "auto":
      choice = None
    elif choice not in _BACKEND_MAP:
      raise ValueError(f"qp_ipm: linear_solver must be one of {sorted(_BACKEND_MAP)} or 'auto', got {choice!r}")
    else:
      return _BACKEND_MAP[choice]
  if sparse_opt is not None:
    return SPARSE if sparse_opt else DENSE
  if problem.stage_layout is not None or problem.stage_functions is not None:
    return MULTISTAGE_DENSE_BLOCKS
  return DENSE if problem._nlp.x.size <= 40 else SPARSE


def _parse_settings(options: dict[str, Any]) -> QPSettings:
  valid = {f.name for f in dataclasses.fields(QPSettings)}
  if unknown := sorted(set(options) - valid):
    raise ValueError(
      f"qp_ipm: unknown option {unknown[0]!r}; valid options are {sorted(valid | {'linear_solver', 'kkt_solver', 'structure', 'sparse'})}"
    )
  return QPSettings(**options)


def _select_rows_matrix(M: Expr, rows: np.ndarray, *, is_sparse: bool) -> Expr:
  """Select ``rows`` from matrix ``M`` (dense or sparse)."""
  n_cols = M.shape[1]
  if rows.size == 0:
    return empty_sparse(0, n_cols) if is_sparse else Expr.const(np.zeros((0, n_cols)))
  if rows.size == M.shape[0] and np.array_equal(rows, np.arange(M.shape[0])):
    return M
  if not is_sparse:
    return gather(M, index(rows), axis=0)
  r_all, c_all = rows_cols(M)
  row_map = np.full(M.shape[0], -1, dtype=np.int64)
  row_map[rows] = np.arange(rows.size, dtype=np.int64)
  new_r = row_map[r_all]
  keep = np.flatnonzero(new_r >= 0)
  if keep.size == 0:
    return empty_sparse(int(rows.size), n_cols)
  order = np.lexsort((c_all[keep], new_r[keep]))
  keep = keep[order]
  pat = SparsityPattern((int(rows.size), n_cols), tuple(new_r[keep].tolist()), tuple(c_all[keep].tolist())).canonicalize()[0]
  return pack(gather(stored_values(M), index(keep)), pat)


def _vstack_matrices(top: Expr, bottom: Expr, *, is_sparse: bool) -> Expr:
  """Vertically stack two matrices (dense or sparse)."""
  if top.shape[0] == 0:
    return bottom
  if bottom.shape[0] == 0:
    return top
  if not is_sparse:
    return concat([top, bottom], axis=0)
  r1, c1 = rows_cols(top)
  r2, c2 = rows_cols(bottom)
  rows = np.concatenate([r1, r2 + top.shape[0]])
  cols = np.concatenate([c1, c2])
  pat = SparsityPattern((top.shape[0] + bottom.shape[0], top.shape[1]), tuple(rows.tolist()), tuple(cols.tolist())).canonicalize()[0]
  return pack(concat([stored_values(top), stored_values(bottom)]), pat)


def _unstack_vars(vec: Expr, shapes: tuple[tuple[int, ...], ...]) -> list[Expr]:
  ends = np.cumsum([math.prod(shape) for shape in shapes])
  return [vec[int(end) - math.prod(shape) : int(end)].reshape(shape) for end, shape in zip(ends, shapes, strict=True)]


def _unpack_multipliers(
  result: Result,
  n_eq_orig: int,
  n_ineq_orig: int,
  eq_from_ineq: np.ndarray,
  ineq_kept: np.ndarray,
  n: int,
) -> tuple[Expr, Expr, Expr]:
  """Convert PIQP's two-sided multipliers back into ``(lam_box, lam_eq, lam_ineq)`` of ``sc.solver``."""
  lam_box = result.z_bu - result.z_bl
  lam_eq = result.y[:n_eq_orig] if n_eq_orig > 0 else zeros(0)
  if n_ineq_orig == 0:
    return lam_box, lam_eq, zeros(0)
  m_kept = int(ineq_kept.size)
  z_u = result.z_u if result.z_u.size == m_kept else zeros(m_kept)
  z_l = result.z_l if result.z_l.size == m_kept else zeros(m_kept)
  lam_kept = z_u - z_l
  if eq_from_ineq.size == 0:
    return lam_box, lam_eq, lam_kept
  lam_ineq = zeros(n_ineq_orig)
  if m_kept > 0:
    lam_ineq = index_set(lam_ineq, index(ineq_kept), lam_kept)
  lam_ineq = index_set(lam_ineq, index(eq_from_ineq), result.y[n_eq_orig:])
  return lam_box, lam_eq, lam_ineq


def _part_param_deps(exprs: tuple[Expr, ...], params: tuple[Expr, ...]) -> tuple[int, ...]:
  memo: dict[tuple[int, int], bool] = {}
  return tuple(i for i, p in enumerate(params) if any(_depends_on(e, p, memo) for e in exprs if e.size > 0))


class GeneratedQPSolver:
  """Typed ``qp_ipm`` solver built for an ``sc.Problem``, compatible with ``sc.Solver``.

  Provides:
  - ``__call__(params, *, x0=None, warm=None)`` returning ``(vars, lam_box, lam_eq, lam_ineq)``
    with automatic incremental updates when parameters change;
  - ``stats()`` returning ``SolverStats`` of the latest numerical call;
  - explicit part-wise methods ``setup(params)``, ``update_cost(params)``, ``update_eq(params)``,
    ``update_ineq(params)``, ``update_vectors(params)``, ``solve()``;
  - exported ``Function`` handles ``setup_function``, ``update_cost_function``,
    ``update_eq_function``, ``update_ineq_function``, ``update_vectors_function``,
    ``solve_function``, and the combined 5-in/4-out ``function``.
  """

  def __init__(
    self,
    *,
    problem: Problem[Any, Any],
    backend: QPBackend,
    settings: QPSettings,
    function: Function[Any, Any],
    setup_function: Function[Any, Any],
    solve_function: Function[Any, Any],
    update_cost_function: Function[Any, Any],
    update_eq_function: Function[Any, Any] | None,
    update_ineq_function: Function[Any, Any],
    update_vectors_function: Function[Any, Any],
    deps: dict[str, tuple[int, ...]],
    vector_slot_map: dict[str, tuple[int, int]],
  ) -> None:
    self._problem = problem
    self._backend = backend
    self.settings = settings
    self.function = function
    self.setup_function = setup_function
    self.solve_function = solve_function
    self.update_cost_function = update_cost_function
    self.update_eq_function = update_eq_function
    self.update_ineq_function = update_ineq_function
    self.update_vectors_function = update_vectors_function
    self._deps = deps
    self._vector_slot_map = vector_slot_map
    self._cached_data: list[Any] | None = None
    self._cached_params: tuple[np.ndarray, ...] | None = None
    self._last_stats: SolverStats | None = None
    self._rt_vec = settings.runtime_vector()

  def _flat_params(self, params: Any) -> tuple[np.ndarray, ...]:
    return tuple(np.asarray(leaf, dtype=np.float64).copy() for leaf in self._problem.params.flatten_numerical(params, self._problem.name))

  def setup(self, params: Any) -> Any:
    """Compute a fresh Ruiz equilibration and all grouped data parts ``(cost, eq, ineq, scaling)``."""
    data = self.setup_function(params)
    self._cached_data = list(data)
    self._cached_params = self._flat_params(params)
    return data

  def update_cost(self, params: Any) -> Any:
    """Recompute only ``data.cost`` keeping the cached scaling."""
    if self._cached_data is None:
      return self.setup(params)[0]
    new_cost = self.update_cost_function(params, self._cached_data[3])
    self._cached_data[0] = new_cost
    return new_cost

  def update_eq(self, params: Any) -> Any:
    """Recompute only ``data.eq`` (including ``A^T A``) keeping the cached scaling."""
    if self._cached_data is None:
      return self.setup(params)[1]
    if self.update_eq_function is None:
      return self._cached_data[1]
    new_eq = self.update_eq_function(params, self._cached_data[3])
    self._cached_data[1] = new_eq
    return new_eq

  def update_ineq(self, params: Any) -> Any:
    """Recompute only ``data.ineq`` keeping the cached scaling."""
    if self._cached_data is None:
      return self.setup(params)[2]
    new_ineq = self.update_ineq_function(params, self._cached_data[3])
    self._cached_data[2] = new_ineq
    return new_ineq

  def update_vectors(self, params: Any) -> Any:
    """Recompute only the scaled vectors ``(c, b, h_l, h_u, x_l, x_u)`` keeping scaling and all matrices."""
    if self._cached_data is None:
      self.setup(params)
      return None
    vecs = self.update_vectors_function(params, self._cached_data[3])
    vecs_tuple = vecs if isinstance(vecs, tuple) else (vecs,)
    parts = [list(p) if isinstance(p, tuple) else [p] for p in self._cached_data]
    for (part_idx, field_idx), val in zip(self._vector_slot_map.values(), vecs_tuple, strict=True):
      parts[part_idx][field_idx] = val
    for i in range(3):
      self._cached_data[i] = tuple(parts[i]) if isinstance(self._cached_data[i], tuple) else parts[i][0]
    return vecs

  def solve(self, *, settings: np.ndarray | None = None) -> Any:
    """Solve using the currently cached grouped data."""
    if self._cached_data is None:
      raise RuntimeError("call setup(params) or solver(params) before solve()")
    rt = self._rt_vec if settings is None else np.asarray(settings, dtype=np.float64)
    out = self.solve_function(tuple(self._cached_data), rt)
    solution, diag = out[0], out[1]
    status_code, native_status, iters, obj, primal_viol = diag
    self._last_stats = make_solver_stats(
      status=int(status_code),
      native_status=int(native_status),
      iter=int(iters),
      obj=float(obj),
      primal_viol=float(primal_viol),
    )
    return solution

  def __call__(self, params: Any, /, *, x0: Any = None, warm: Any = None) -> Any:
    if x0 is not None and warm is not None:
      raise TypeError("pass either x0 or warm, not both")
    parts = self.function.instantiate().input_spec
    assert isinstance(parts, _Tuple)
    if parts.parts[4].is_symbolic(params):
      if warm is None:
        warm = (zeros_for_spec(parts.parts[0], True) if x0 is None else x0, *(zeros_for_spec(p, True) for p in parts.parts[1:4]))
      return self.function(*warm, params)

    # Numerical call: incrementally update only the parts whose parameters changed!
    flat = self._flat_params(params)
    if self._cached_data is None or self._cached_params is None:
      self.setup(params)
    else:
      changed = {i for i, (a, b) in enumerate(zip(flat, self._cached_params, strict=True)) if not np.array_equal(a, b)}
      if changed:
        mat_changed = bool(changed & set(self._deps["matrices"]))
        if mat_changed and not self.settings.preconditioner_reuse_on_update:
          self.setup(params)
        elif mat_changed:
          if changed & set(self._deps["cost"]):
            self.update_cost(params)
          if self.update_eq_function is not None and (changed & set(self._deps["eq"])):
            self.update_eq(params)
          if changed & set(self._deps["ineq"]):
            self.update_ineq(params)
          self._cached_params = flat
        else:
          self.update_vectors(params)
          self._cached_params = flat
    return self.solve()

  def stats(self) -> SolverStats:
    if self._last_stats is None:
      raise RuntimeError("solver has not been called numerically yet")
    return self._last_stats


def build_qp_ipm(problem: Problem[Any, Any], *, name: str, options: dict[str, Any] | None = None) -> GeneratedQPSolver:
  """Build a generated ``qp_ipm`` (PIQP 0.7.0) solver for ``problem``."""
  opts = dict(options or {})
  backend = _select_backend(problem, opts)
  settings = _parse_settings(opts)

  _prove_variable_independent_bounds(problem)
  proof_targets = (problem.spec.minimize, *problem.spec.eq, *(group.expr for group in problem.spec.ineq))
  if _reaches_op(proof_targets, ExprOp.EXTERN):
    raise NotQuadratic(f"{problem.name}: cannot prove QP structure through a nested solver or extern")
  if _reaches_op(proof_targets, ExprOp.STOP_GRADIENT):
    raise NotQuadratic(f"{problem.name}: cannot prove QP structure through stop_gradient")
  if _decides_on(proof_targets, problem._var_symbols):
    raise NotQuadratic(f"{problem.name}: a condition or nonsmooth operation depends on the variables")
  _prove_quadratic(problem)

  is_sparse = backend.problem.stores_pattern
  P_raw, c_raw, A_orig, b_orig, G_orig, g_lb_orig, g_ub_orig, x_lb_raw, x_ub_raw = _qp_data(problem, sparse=is_sparse)
  cls = classify_problem_bounds(problem, promote_equal_ineq=True, inf_threshold=INF)

  # Separate provably equal inequalities into equalities; keep parametric ones as two-sided inequalities.
  if cls.eq_from_ineq.size > 0:
    A_extra = _select_rows_matrix(G_orig, cls.eq_from_ineq, is_sparse=is_sparse)
    b_extra = gather(g_lb_orig, index(cls.eq_from_ineq))
    A_raw = _vstack_matrices(A_orig, A_extra, is_sparse=is_sparse)
    b_raw = concat([b_orig, b_extra]) if b_orig.size > 0 else b_extra
  else:
    A_raw, b_raw = A_orig, b_orig

  G_raw = _select_rows_matrix(G_orig, cls.ineq_kept, is_sparse=is_sparse)
  g_lb_raw = gather(g_lb_orig, index(cls.ineq_kept)) if cls.ineq_kept.size > 0 else zeros(0)
  g_ub_raw = gather(g_ub_orig, index(cls.ineq_kept)) if cls.ineq_kept.size > 0 else zeros(0)

  n, p_eq, m_ineq = cls.n, cls.n_eq, cls.n_ineq
  param_syms = problem._param_symbols
  params_spec = problem.params

  # Track parameter dependencies per part for automatic incremental updates.
  deps = {
    "cost": _part_param_deps((P_raw, c_raw), param_syms),
    "eq": _part_param_deps((A_raw, b_raw), param_syms),
    "ineq": _part_param_deps((G_raw, g_lb_raw, g_ub_raw, x_lb_raw, x_ub_raw), param_syms),
    "matrices": _part_param_deps((P_raw, A_raw, G_raw), param_syms),
  }

  # Build one ConcreteFunction that evaluates the extracted QP matrices/vectors from problem params,
  # so every exported Function (setup, update_cost, update_eq, update_ineq, update_vectors) simply calls/substitutes it.
  def _eval_raw(param_leaves: tuple[Expr, ...]) -> dict[str, Any]:
    from ....ir.expr import substitute

    rep = dict(zip(param_syms, param_leaves, strict=True))
    sub = lambda e: substitute(e, rep)  # noqa: E731
    P_e, c_e = sub(P_raw), sub(c_raw)
    A_e, b_e = sub(A_raw), sub(b_raw)
    G_e = sub(G_raw)
    g_lb_e, g_ub_e = sub(g_lb_raw), sub(g_ub_raw)
    x_lb_e, x_ub_e = sub(x_lb_raw), sub(x_ub_raw)

    has_nan, has_crossed = check_bounds_runtime(x_lb_e, x_ub_e, g_lb_e if m_ineq > 0 else None, g_ub_e if m_ineq > 0 else None, inf_threshold=INF)

    # Prepare safe bound values and optional runtime active masks for parametric bounds.
    h_l_val = h_u_val = x_l_val = x_u_val = None
    h_l_mask = h_u_mask = x_l_mask = x_u_mask = None
    if m_ineq > 0 and cls.g_l_idx.size > 0:
      sub_hl = gather(g_lb_e, index(cls.g_l_idx))
      safe_hl, m_hl = runtime_active_mask(sub_hl, lower=True, always_finite=cls.g_l_always_finite, inf_threshold=INF)
      h_l_val = index_set(zeros(m_ineq), index(cls.g_l_idx), safe_hl) if not cls.g_l_always_finite.all() else g_lb_e
      h_l_mask = None if cls.g_l_always_finite.all() else m_hl
    if m_ineq > 0 and cls.g_u_idx.size > 0:
      sub_hu = gather(g_ub_e, index(cls.g_u_idx))
      safe_hu, m_hu = runtime_active_mask(sub_hu, lower=False, always_finite=cls.g_u_always_finite, inf_threshold=INF)
      h_u_val = index_set(zeros(m_ineq), index(cls.g_u_idx), safe_hu) if not cls.g_u_always_finite.all() else g_ub_e
      h_u_mask = None if cls.g_u_always_finite.all() else m_hu
    if cls.x_l_idx.size > 0:
      sub_xl = gather(x_lb_e, index(cls.x_l_idx))
      safe_xl, m_xl = runtime_active_mask(sub_xl, lower=True, always_finite=cls.x_l_always_finite, inf_threshold=INF)
      x_l_val = index_set(zeros(n), index(cls.x_l_idx), safe_xl) if not cls.x_l_always_finite.all() else x_lb_e
      x_l_mask = None if cls.x_l_always_finite.all() else m_xl
    if cls.x_u_idx.size > 0:
      sub_xu = gather(x_ub_e, index(cls.x_u_idx))
      safe_xu, m_xu = runtime_active_mask(sub_xu, lower=False, always_finite=cls.x_u_always_finite, inf_threshold=INF)
      x_u_val = index_set(zeros(n), index(cls.x_u_idx), safe_xu) if not cls.x_u_always_finite.all() else x_ub_e
      x_u_mask = None if cls.x_u_always_finite.all() else m_xu

    out: dict[str, Any] = {
      "P": P_e,
      "c": c_e,
      "A": A_e if p_eq > 0 else None,
      "b": b_e if p_eq > 0 else None,
      "G": G_e if m_ineq > 0 else None,
      "h_l": h_l_val,
      "h_u": h_u_val,
      "x_l": x_l_val,
      "x_u": x_u_val,
      "h_l_idx": cls.g_l_idx if h_l_val is not None else None,
      "h_u_idx": cls.g_u_idx if h_u_val is not None else None,
      "x_l_idx": cls.x_l_idx if x_l_val is not None else None,
      "x_u_idx": cls.x_u_idx if x_u_val is not None else None,
      "h_l_mask": h_l_mask,
      "h_u_mask": h_u_mask,
      "x_l_mask": x_l_mask,
      "x_u_mask": x_u_mask,
      "bounds_crossed": has_crossed,
      "bounds_nan": has_nan,
    }
    return out

  with fresh_names():
    # Build setup_fn directly over problem.params using ConcreteFunction.build so any Param spec works!
    p_in_syms = tuple(params_spec.flatten_symbolic(params_spec.symbols(diff=False), f"{name}_params"))
    raw0 = _eval_raw(p_in_syms)
    objs0 = _objects(*setup(**raw0, settings=settings, backend=backend))
    template: QPProblem = objs0.problem
    groups = _group_fields(template, objs0.kkt)
    group_vals0 = {part: get_fields(objs0, flds) for part, flds in groups.items()}
    group_names = {part: tuple(vals) for part, vals in group_vals0.items()}
    group_specs = {part: _struct_spec(part, vals) for part, vals in group_vals0.items()}
    data_spec = _Tuple(
      tuple(group_specs[part] for part in ("cost", "eq", "ineq", "scaling")),
      struct="data",
      fields=("cost", "eq", "ineq", "scaling"),
    )

    setup_out_leaves = tuple(leaf for part in ("cost", "eq", "ineq", "scaling") for leaf in _pack_struct(group_names[part], group_vals0[part]))
    setup_in_spec = _Tuple((params_spec,))
    setup_fn = Function._from_instance(ConcreteFunction.build(f"{name}_setup", setup_in_spec, p_in_syms, data_spec, setup_out_leaves))

    def unpack_data(data_tree: Any) -> dict[str, Expr]:
      flat: dict[str, Expr] = {}
      for part, sub in zip(("cost", "eq", "ineq", "scaling"), data_tree, strict=True):
        flat.update(_unpack_struct(group_names[part], sub))
      return flat

    # Build part-wise update Functions: (params, scaling) -> part
    reuse_settings = dataclasses.replace(settings, preconditioner_reuse_on_update=True)
    scaling_spec = group_specs["scaling"]
    update_in_spec = _Tuple((params_spec, scaling_spec))
    u_syms = tuple(update_in_spec.flatten_symbolic(update_in_spec.symbols(diff=False), f"{name}_upd"))
    u_param_syms, u_scaling_syms = u_syms[: len(p_in_syms)], u_syms[len(p_in_syms) :]
    u_raw = _eval_raw(u_param_syms)
    u_scaling_dict = dict(zip(group_names["scaling"], u_scaling_syms, strict=True))

    def make_part_fn(part: str, keys: tuple[str, ...]) -> Function[Any, Any]:
      objs = _restore(backend, template, u_scaling_dict)
      kw: dict[str, Any] = {k: u_raw[k] for k in keys if u_raw.get(k) is not None}
      for k in ("h_l_idx", "h_u_idx", "x_l_idx", "x_u_idx", "h_l_mask", "h_u_mask", "x_l_mask", "x_u_mask"):
        if k.rsplit("_", 1)[0] in kw and u_raw.get(k) is not None:
          kw[k] = u_raw[k]
      if part == "ineq":
        kw["bounds_crossed"] = u_raw["bounds_crossed"]
        kw["bounds_nan"] = u_raw["bounds_nan"]
      update(objs.problem, objs.preconditioner, objs.kkt_system, objs.kkt, **kw, settings=reuse_settings)
      out_vals = get_fields(objs, groups[part])
      out_leaves = _pack_struct(group_names[part], out_vals)
      return Function._from_instance(ConcreteFunction.build(f"{name}_update_{part}", update_in_spec, u_syms, group_specs[part], out_leaves))

    update_cost_fn = make_part_fn("cost", ("P", "c"))
    update_eq_fn = make_part_fn("eq", ("A", "b")) if p_eq > 0 else None
    update_ineq_fn = make_part_fn("ineq", ("G", "h_l", "h_u", "x_l", "x_u"))

    # Vectors-only update: writes only vector fields across cost, eq, ineq.
    vec_fields_in_parts: list[tuple[str, int, int]] = []
    vec_field_names = {
      "problem__c",
      "problem__b",
      "problem__h_l",
      "problem__h_u",
      "problem__x_l",
      "problem__x_u",
      "problem__bounds_crossed",
      "problem__bounds_nan",
      "problem__h_l_mask",
      "problem__h_u_mask",
      "problem__x_l_mask",
      "problem__x_u_mask",
    }
    for p_idx, part in enumerate(("cost", "eq", "ineq")):
      for f_idx, fname in enumerate(group_names[part]):
        if fname in vec_field_names:
          vec_fields_in_parts.append((fname, p_idx, f_idx))
    vector_slot_map = {fname: (p_idx, f_idx) for fname, p_idx, f_idx in vec_fields_in_parts}

    vec_objs = _restore(backend, template, u_scaling_dict)
    vec_kw: dict[str, Any] = {k: u_raw[k] for k in ("c", "b", "h_l", "h_u", "x_l", "x_u") if u_raw.get(k) is not None}
    for k in ("h_l_idx", "h_u_idx", "x_l_idx", "x_u_idx", "h_l_mask", "h_u_mask", "x_l_mask", "x_u_mask"):
      if k.rsplit("_", 1)[0] in vec_kw and u_raw.get(k) is not None:
        vec_kw[k] = u_raw[k]
    vec_kw["bounds_crossed"] = u_raw["bounds_crossed"]
    vec_kw["bounds_nan"] = u_raw["bounds_nan"]
    update(vec_objs.problem, vec_objs.preconditioner, vec_objs.kkt_system, vec_objs.kkt, **vec_kw, settings=reuse_settings)
    vec_vals = get_fields(vec_objs, {"problem": tuple(f.split("__", 1)[1] for f, _, _ in vec_fields_in_parts)})
    vec_spec = _struct_spec("vectors", {f: vec_vals[f] for f, _, _ in vec_fields_in_parts})
    vec_leaves = tuple(vec_vals[f] for f, _, _ in vec_fields_in_parts)
    update_vectors_fn = Function._from_instance(ConcreteFunction.build(f"{name}_update_vectors", update_in_spec, u_syms, vec_spec, vec_leaves))

    # Build solve_fn: (data, settings_vec) -> (solution, diagnostics)
    sig_in, sig_out = solver_signature(problem.vars, problem.params, problem.n_eq, problem.n_ineq)
    rt_spec = _Leaf("settings", TensorType((len(RuntimeQPSettings._fields),), F64, diff=False))
    solve_in_spec = _Tuple((data_spec, rt_spec))
    s_syms = tuple(solve_in_spec.flatten_symbolic(solve_in_spec.symbols(diff=False), f"{name}_solve"))
    s_data_tree = data_spec.unflatten(s_syms[:-1])
    s_rt_vec = s_syms[-1]
    s_objs = _restore(backend, template, unpack_data(s_data_tree))
    s_result, s_vars = Result(), SolverVars()
    s_result.resize(*template.variable_sizes())
    s_vars.resize(template)
    s_status = solve_impl(
      s_objs.problem,
      s_result,
      s_vars,
      s_objs.preconditioner,
      s_objs.kkt_system,
      s_objs.kkt,
      settings,
      runtime=RuntimeQPSettings.from_vector(s_rt_vec),
    )
    lam_box, lam_eq, lam_ineq = _unpack_multipliers(s_result, cls.n_eq_orig, cls.n_ineq_orig, cls.eq_from_ineq, cls.ineq_kept, n)
    sol_leaves = (*_unstack_vars(s_result.x, problem.vars.shapes), *_unstack_vars(lam_box, problem.vars.shapes), lam_eq, lam_ineq)
    diag_leaves = (_scaly_status(s_status), s_status, s_result.info.iter, s_result.info.primal_obj, s_result.info.primal_res)
    diag_spec = _Tuple(
      (
        _Leaf("status", TensorType((), I32, diff=False)),
        _Leaf("native_status", TensorType((), I32, diff=False)),
        _Leaf("iter", TensorType((), I32, diff=False)),
        _Leaf("obj", TensorType((), F64, diff=False)),
        _Leaf("primal_viol", TensorType((), F64, diff=False)),
      )
    )
    solve_concrete = ConcreteFunction.build(
      f"{name}_solve",
      solve_in_spec,
      s_syms,
      _Tuple((sig_out, diag_spec)),
      (*sol_leaves, *diag_leaves),
    )
    solve_concrete = dataclasses.replace(solve_concrete, rules=CustomRules(refuse_derivative=True))
    solve_fn = Function._from_instance(solve_concrete)

    # Combined 5-in/4-out SolverFunction (calling setup_fn and solve_fn symbolically), refusing derivatives.
    comb_syms = tuple(sig_in.flatten_symbolic(sig_in.symbols(), name))
    comb_params = sig_in.parts[4].unflatten(comb_syms[len(comb_syms) - len(p_in_syms) :])
    comb_data = setup_fn(comb_params)
    comb_sol, _ = solve_fn(comb_data, Expr.const(settings.runtime_vector()))
    comb_out_leaves = tuple(sig_out.flatten_symbolic(comb_sol, f"{name}_out"))
    comb_concrete = ConcreteFunction.build(name, sig_in, comb_syms, sig_out, comb_out_leaves)
    comb_concrete = dataclasses.replace(comb_concrete, rules=CustomRules(refuse_derivative=True))
    combined_fn = Function._from_instance(comb_concrete)

  return GeneratedQPSolver(
    problem=problem,
    backend=backend,
    settings=settings,
    function=combined_fn,
    setup_function=setup_fn,
    solve_function=solve_fn,
    update_cost_function=update_cost_fn,
    update_eq_function=update_eq_fn,
    update_ineq_function=update_ineq_fn,
    update_vectors_function=update_vectors_fn,
    deps=deps,
    vector_slot_map=vector_slot_map,
  )


def _struct_spec(name: str, values: dict[str, Expr]) -> _Tuple:
  leaves = tuple(
    _Leaf(
      fname,
      TensorType(v.type.shape, v.type.dtype, diff=False, pattern=v.type.pattern),
      layout=sparse_layout(v.type.pattern, "csr") if v.type.pattern is not None else None,
    )
    for fname, v in values.items()
  )
  return _Tuple(leaves, struct=name, fields=tuple(values))


__all__ = [
  "DENSE",
  "FROM_SCALY_STATUS",
  "GeneratedQPSolver",
  "INFO_FIELDS",
  "MULTISTAGE_DENSE_BLOCKS",
  "MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA",
  "MatrixQPSolver",
  "QPBackend",
  "QPSettings",
  "RAW_INPUTS",
  "RuntimeQPSettings",
  "SOLUTION_FIELDS",
  "SPARSE",
  "Status",
  "TO_SCALY_STATUS",
  "build_qp_ipm",
  "build_qp_solver",
  "setup",
  "solve_impl",
  "update",
]
