"""``qp_ipm``: PIQP 0.7.0's proximal interior-point method generated in Scaly for ``sc.Problem`` and ``sc.DiscreteOCP``.

Reproduces PIQP 0.7.0 (Copyright (c) 2023, EPFL, BSD 2-Clause License) on dense Cholesky, sparse
LDL^T (via ``sc.linalg.analyze``), and multistage block Cholesky linear solvers, with grouped
``CStruct`` ``QPData`` records and independent part-wise updates (``setup``, ``update_cost``,
``update_eq``, ``update_ineq``, ``update_vectors``, ``solve``).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np

from ....ad.sparsity import _depends_on
from ....function.api import custom_derivative
from ....function.model import Function
from ....function.spec import _Leaf, _Tuple
from ....ir.expr import Expr, ExprOp, concat, index_set, substitute, zeros
from ....ir.types import TensorType
from ...model import solver_signature
from ...problem import Problem
from ...qp import NotQuadratic, _decides_on, _prove_quadratic, _prove_variable_independent_bounds, _qp_data, _reaches_op
from ...stats import SolverStats
from ..bounds import bound_inputs, check_bounds_runtime, classify_problem_bounds
from ..common import F64, I32, INF, index, make_solver_stats, zeros_for_spec
from ..kkt.sparse import empty_sparse
from .data import (
  DENSE,
  MULTISTAGE_DENSE_BLOCKS,
  MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA,
  SPARSE,
  QPBackend,
  QPForm,
)
from .iteration import solve as solve_impl
from .types import FROM_SCALY_STATUS, TO_SCALY_STATUS, QPData, QPSettings, Result, RuntimeQPSettings, Status
from .update import (
  INFO_FIELDS,
  RAW_INPUTS,
  SOLUTION_FIELDS,
  MatrixQPSolver,
  VectorData,
  _scaly_status,
  build_fn,
  build_qp_solver,
  qp_data_specs,
  setup,
  update,
  update_cost_part,
  update_eq_part,
  update_ineq_part,
  update_vectors_part,
  vector_data_spec,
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
  """Select ``rows`` from a dense or sparse matrix ``M`` using Scaly's native array indexing."""
  n_cols = M.shape[1]
  if rows.size == 0:
    return empty_sparse(0, n_cols) if is_sparse else zeros((0, n_cols))
  if rows.size == M.shape[0] and np.array_equal(rows, np.arange(M.shape[0])):
    return M
  return M[rows]


def _vstack_matrices(top: Expr, bottom: Expr, *, is_sparse: bool) -> Expr:
  """Vertically stack two dense or sparse matrices using ``sc.concat``."""
  del is_sparse
  if top.shape[0] == 0:
    return bottom
  if bottom.shape[0] == 0:
    return top
  return concat([top, bottom], axis=0)


def _unstack_vars(vec: Expr, shapes: tuple[tuple[int, ...], ...]) -> list[Expr]:
  ends = np.cumsum([math.prod(shape) for shape in shapes])
  return [vec[int(end) - math.prod(shape) : int(end)].reshape(shape) for end, shape in zip(ends, shapes, strict=True)]


def _unpack_multipliers(
  result: Result,
  n_eq_orig: int,
  n_ineq_orig: int,
  eq_from_ineq: np.ndarray,
  ineq_kept: np.ndarray,
) -> tuple[Expr, Expr, Expr]:
  """Convert PIQP's two-sided multipliers back into ``(lam_box, lam_eq, lam_ineq)`` of ``sc.solver``."""
  v = result.variables
  lam_box = v.z_bu - v.z_bl
  lam_eq = v.y[:n_eq_orig] if n_eq_orig > 0 else zeros(0)
  if n_ineq_orig == 0:
    return lam_box, lam_eq, zeros(0)
  m_kept = int(ineq_kept.size)
  z_u = v.z_u if v.z_u.size == m_kept else zeros(m_kept)
  z_l = v.z_l if v.z_l.size == m_kept else zeros(m_kept)
  lam_kept = z_u - z_l
  if eq_from_ineq.size == 0:
    return lam_box, lam_eq, lam_kept
  lam_ineq = zeros(n_ineq_orig)
  if m_kept > 0:
    lam_ineq = index_set(lam_ineq, index(ineq_kept), lam_kept)
  lam_ineq = index_set(lam_ineq, index(eq_from_ineq), v.y[n_eq_orig:])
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
    self._cached_data: Any = None
    self._cached_params: tuple[np.ndarray, ...] | None = None
    self._last_stats: SolverStats | None = None
    self._rt_vec = settings.runtime_vector()

  def _flat_params(self, params: Any) -> tuple[np.ndarray, ...]:
    return tuple(np.asarray(leaf, dtype=np.float64).copy() for leaf in self._problem.params.flatten_numerical(params, self._problem.name))

  def setup(self, params: Any) -> QPData:
    """Compute a fresh Ruiz equilibration and all grouped data parts ``QPData(cost, eq, ineq, scaling)``."""
    data: QPData = self.setup_function(params)
    self._cached_data = data
    self._cached_params = self._flat_params(params)
    return data

  def update_cost(self, params: Any) -> Any:
    """Recompute only ``data.cost`` keeping the cached scaling."""
    if self._cached_data is None:
      return self.setup(params).cost
    new_cost = self.update_cost_function(params, self._cached_data.scaling)
    self._cached_data = self._cached_data._replace(cost=new_cost)
    self._cached_params = None
    return new_cost

  def update_eq(self, params: Any) -> Any:
    """Recompute only ``data.eq`` (including ``A^T A``) keeping the cached scaling."""
    if self._cached_data is None:
      return self.setup(params).eq
    if self.update_eq_function is None:
      self._cached_params = None
      return self._cached_data.eq
    new_eq = self.update_eq_function(params, self._cached_data.scaling)
    self._cached_data = self._cached_data._replace(eq=new_eq)
    self._cached_params = None
    return new_eq

  def update_ineq(self, params: Any) -> Any:
    """Recompute only ``data.ineq`` keeping the cached scaling."""
    if self._cached_data is None:
      return self.setup(params).ineq
    new_ineq = self.update_ineq_function(params, self._cached_data.scaling)
    self._cached_data = self._cached_data._replace(ineq=new_ineq)
    self._cached_params = None
    return new_ineq

  def update_vectors(self, params: Any) -> VectorData | None:
    """Recompute only the scaled vectors ``(c, b, h_l, h_u, x_l, x_u)`` keeping scaling and all matrices."""
    if self._cached_data is None:
      self.setup(params)
      return None
    vecs: VectorData = self.update_vectors_function(params, self._cached_data.scaling)
    d = self._cached_data
    self._cached_data = d._replace(
      cost=d.cost._replace(c=vecs.c),
      eq=d.eq._replace(b=vecs.b),
      ineq=d.ineq._replace(
        h_l=vecs.h_l,
        h_u=vecs.h_u,
        x_l=vecs.x_l,
        x_u=vecs.x_u,
        h_l_mask=vecs.h_l_mask,
        h_u_mask=vecs.h_u_mask,
        x_l_mask=vecs.x_l_mask,
        x_u_mask=vecs.x_u_mask,
        bounds_crossed=vecs.bounds_crossed,
        bounds_nan=vecs.bounds_nan,
      ),
    )
    self._cached_params = None
    return vecs

  def _needs_cost_boost_refresh(self) -> bool:
    """True when cached ``cost_boost`` might become stale after a cost change (tiny or zero ``P``)."""
    thresh = self.settings.tiny_cost_threshold
    if thresh <= 0.0 or self._cached_data is None:
      return False
    sc = self._cached_data.scaling
    cost_boost = float(sc.cost_boost)
    if cost_boost != 1.0:
      return True
    p_scaled = self._cached_data.cost.P_utri
    p_arr = np.asarray(p_scaled.data if hasattr(p_scaled, "data") else p_scaled, dtype=np.float64)
    if p_arr.size == 0:
      return True
    p_max = float(np.max(np.abs(p_arr)))
    if p_max == 0.0:
      return True
    n = self._problem._nlp.x.size
    delta_x = np.asarray(sc.delta, dtype=np.float64)[:n]
    d_max = float(np.max(delta_x)) if delta_x.size > 0 else 1.0
    denom = max(cost_boost * float(sc.c) * d_max * d_max, 1e-300)
    return (p_max / denom) < thresh

  def solve(self, *, settings: np.ndarray | None = None) -> Any:
    """Solve using the currently cached grouped data."""
    if self._cached_data is None:
      raise RuntimeError("call setup(params) or solver(params) before solve()")
    rt = self._rt_vec if settings is None else np.asarray(settings, dtype=np.float64)
    solution, diag = self.solve_function(self._cached_data, rt)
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

    flat = self._flat_params(params)
    if self._cached_data is None or self._cached_params is None:
      self.setup(params)
    else:
      changed = {i for i, (a, b) in enumerate(zip(flat, self._cached_params, strict=True)) if not np.array_equal(a, b)}
      if changed:
        mat_changed = bool(changed & set(self._deps["matrices"]))
        cost_changed = bool(changed & set(self._deps["cost"]))
        if (mat_changed and not self.settings.preconditioner_reuse_on_update) or (cost_changed and self._needs_cost_boost_refresh()):
          self.setup(params)
        elif mat_changed:
          if cost_changed:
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

  def export_functions(self) -> tuple[Function[Any, Any], ...]:
    """Return ``(setup, update_cost, [update_eq], update_ineq, update_vectors, solve)`` for ``write_module``."""
    fns: list[Function[Any, Any]] = [self.setup_function, self.update_cost_function]
    if self.update_eq_function is not None:
      fns.append(self.update_eq_function)
    fns.extend([self.update_ineq_function, self.update_vectors_function, self.solve_function])
    return tuple(fns)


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

  is_sparse = backend.is_sparse
  P_raw, c_raw, A_orig, b_orig, G_orig, g_lb_orig, g_ub_orig, x_lb_raw, x_ub_raw = _qp_data(problem, sparse=is_sparse)
  cls = classify_problem_bounds(problem, promote_equal_ineq=True, inf_threshold=INF)

  if cls.eq_from_ineq.size > 0:
    A_raw = _vstack_matrices(A_orig, _select_rows_matrix(G_orig, cls.eq_from_ineq, is_sparse=is_sparse), is_sparse=is_sparse)
    b_extra = g_lb_orig[cls.eq_from_ineq]
    b_raw = concat([b_orig, b_extra]) if b_orig.size > 0 else b_extra
  else:
    A_raw, b_raw = A_orig, b_orig

  G_raw = _select_rows_matrix(G_orig, cls.ineq_kept, is_sparse=is_sparse)
  g_lb_raw = g_lb_orig[cls.ineq_kept] if cls.ineq_kept.size > 0 else zeros(0)
  g_ub_raw = g_ub_orig[cls.ineq_kept] if cls.ineq_kept.size > 0 else zeros(0)

  p_eq, m_ineq = cls.n_eq, cls.n_ineq
  param_syms = problem._param_symbols
  params_spec = problem.params

  deps = {
    "cost": _part_param_deps((P_raw, c_raw), param_syms),
    "eq": _part_param_deps((A_raw, b_raw), param_syms),
    "ineq": _part_param_deps((G_raw, g_lb_raw, g_ub_raw, x_lb_raw, x_ub_raw), param_syms),
    "matrices": _part_param_deps((P_raw, A_raw, G_raw), param_syms),
  }

  def eval_raw(param_leaves: tuple[Expr, ...]) -> dict[str, Any]:
    rep = dict(zip(param_syms, param_leaves, strict=True))
    sub = lambda e: substitute(e, rep)  # noqa: E731
    x_lb_e, x_ub_e = sub(x_lb_raw), sub(x_ub_raw)
    g_lb_all_e, g_ub_all_e = sub(g_lb_orig), sub(g_ub_orig)
    has_nan, has_crossed = check_bounds_runtime(
      x_lb_e,
      x_ub_e,
      g_lb_all_e if cls.n_ineq_orig > 0 else None,
      g_ub_all_e if cls.n_ineq_orig > 0 else None,
      inf_threshold=INF,
    )
    return {
      "P": sub(P_raw),
      "c": sub(c_raw),
      "A": sub(A_raw) if p_eq > 0 else None,
      "b": sub(b_raw) if p_eq > 0 else None,
      "G": sub(G_raw) if m_ineq > 0 else None,
      **bound_inputs(cls, x_lb_e, x_ub_e, sub(g_lb_raw), sub(g_ub_raw)),
      "bounds_crossed": has_crossed,
      "bounds_nan": has_nan,
    }

  # 1. setup: (params) -> QPData
  setup_in_spec = _Tuple((params_spec,))
  p_syms = tuple(setup_in_spec.flatten_symbolic(setup_in_spec.symbols(diff=False), f"{name}_params"))
  form, data0 = setup(**eval_raw(p_syms), settings=settings, backend=backend)
  data_spec, part_specs = qp_data_specs(form, data0)
  setup_fn = build_fn(f"{name}_setup", setup_in_spec, p_syms, data_spec, data0)

  # 2. Part-wise updates: (params, scaling) -> CostData | EqData | IneqData | VectorData
  scaling_spec = part_specs["scaling"]
  upd_in_spec = _Tuple((params_spec, scaling_spec))
  u_syms = tuple(upd_in_spec.flatten_symbolic(upd_in_spec.symbols(diff=False), f"{name}_upd"))
  u_param_syms, u_scaling = u_syms[: len(p_syms)], scaling_spec.unflatten(u_syms[len(p_syms) :])
  u_raw = eval_raw(u_param_syms)

  update_cost_fn = build_fn(
    f"{name}_update_cost",
    upd_in_spec,
    u_syms,
    part_specs["cost"],
    update_cost_part(form, u_scaling, u_raw["P"], u_raw["c"]),
  )
  update_eq_fn = (
    build_fn(
      f"{name}_update_eq",
      upd_in_spec,
      u_syms,
      part_specs["eq"],
      update_eq_part(form, u_scaling, u_raw["A"], u_raw["b"]),
    )
    if p_eq > 0
    else None
  )
  update_ineq_fn = build_fn(
    f"{name}_update_ineq",
    upd_in_spec,
    u_syms,
    part_specs["ineq"],
    update_ineq_part(
      form,
      u_scaling,
      u_raw["G"],
      u_raw["h_l"],
      u_raw["h_u"],
      u_raw["x_l"],
      u_raw["x_u"],
      h_l_mask=u_raw["h_l_mask"],
      h_u_mask=u_raw["h_u_mask"],
      x_l_mask=u_raw["x_l_mask"],
      x_u_mask=u_raw["x_u_mask"],
      bounds_crossed=u_raw["bounds_crossed"],
      bounds_nan=u_raw["bounds_nan"],
    ),
  )
  vec_out = update_vectors_part(
    form,
    u_scaling,
    u_raw["c"],
    u_raw["b"],
    u_raw["h_l"],
    u_raw["h_u"],
    u_raw["x_l"],
    u_raw["x_u"],
    h_l_mask=u_raw["h_l_mask"],
    h_u_mask=u_raw["h_u_mask"],
    x_l_mask=u_raw["x_l_mask"],
    x_u_mask=u_raw["x_u_mask"],
    bounds_crossed=u_raw["bounds_crossed"],
    bounds_nan=u_raw["bounds_nan"],
  )
  update_vectors_fn = build_fn(f"{name}_update_vectors", upd_in_spec, u_syms, vector_data_spec(vec_out), vec_out)

  # 3. solve: (QPData, settings_vec) -> (solution, diagnostics)
  sig_in, sig_out = solver_signature(problem.vars, problem.params, problem.n_eq, problem.n_ineq)
  rt_spec = _Leaf("settings", TensorType((len(RuntimeQPSettings._fields),), F64, diff=False))
  solve_in_spec = _Tuple((data_spec, rt_spec))
  s_syms = tuple(solve_in_spec.flatten_symbolic(solve_in_spec.symbols(diff=False), f"{name}_solve"))
  s_data, s_rt_vec = data_spec.unflatten(s_syms[:-1]), s_syms[-1]
  s_res = solve_impl(form, s_data, settings, runtime=RuntimeQPSettings.from_vector(s_rt_vec))
  lam_box, lam_eq, lam_ineq = _unpack_multipliers(s_res, cls.n_eq_orig, cls.n_ineq_orig, cls.eq_from_ineq, cls.ineq_kept)
  sol_leaves = (*_unstack_vars(s_res.variables.x, problem.vars.shapes), *_unstack_vars(lam_box, problem.vars.shapes), lam_eq, lam_ineq)
  diag_spec = _Tuple(
    (
      _Leaf("status", TensorType((), I32, diff=False)),
      _Leaf("native_status", TensorType((), I32, diff=False)),
      _Leaf("iter", TensorType((), I32, diff=False)),
      _Leaf("obj", TensorType((), F64, diff=False)),
      _Leaf("primal_viol", TensorType((), F64, diff=False)),
    )
  )
  diag_vals = (_scaly_status(s_res.info.status), s_res.info.status, s_res.info.iter, s_res.info.primal_obj, s_res.info.primal_res)
  solve_fn = custom_derivative(
    build_fn(f"{name}_solve", solve_in_spec, s_syms, _Tuple((sig_out, diag_spec)), (sig_out.unflatten(sol_leaves), diag_vals)),
    refuse=True,
  )

  # 4. Combined 5-in/4-out SolverFunction (calling setup_fn and solve_fn symbolically), refusing derivatives.
  comb_syms = tuple(sig_in.flatten_symbolic(sig_in.symbols(), name))
  comb_params = sig_in.parts[4].unflatten(comb_syms[len(comb_syms) - len(p_syms) :])
  comb_data = data0 if not p_syms else setup_fn(comb_params)
  comb_sol, _ = solve_fn(comb_data, Expr.const(settings.runtime_vector()))
  combined_fn = custom_derivative(build_fn(name, sig_in, comb_syms, sig_out, comb_sol), refuse=True)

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
  )


__all__ = [
  "DENSE",
  "FROM_SCALY_STATUS",
  "GeneratedQPSolver",
  "INFO_FIELDS",
  "MULTISTAGE_DENSE_BLOCKS",
  "MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA",
  "MatrixQPSolver",
  "QPBackend",
  "QPData",
  "QPForm",
  "QPSettings",
  "RAW_INPUTS",
  "RuntimeQPSettings",
  "SOLUTION_FIELDS",
  "SPARSE",
  "Status",
  "TO_SCALY_STATUS",
  "VectorData",
  "build_qp_ipm",
  "build_qp_solver",
  "setup",
  "solve_impl",
  "update",
  "update_cost_part",
  "update_eq_part",
  "update_ineq_part",
  "update_vectors_part",
]
