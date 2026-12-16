"""Prove and extract typed quadratic problems for QP solver plugins."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Any

import numpy as np

from ..ad.derivatives import jacobian
from ..ad.sparse import sparse_jacobian
from ..ad.sparsity import _depends_on, _jac_mask
from ..function.concrete import ConcreteFunction
from ..function.annotated import Dual, MatrixXd, Tup, VectorXd
from ..function.model import Function
from ..function.tree import group, arg, Tree
from ..ir.expr import Expr, ExprOp, is_map, callees_of, concat, substitute, to_dense, topo, values as stored_values
from ..ir.types import SparsityPattern, TensorType
from ..passes.expr import simplify_cse_fixpoint
from .model import SolverDescriptor, descriptor_function, solver_options
from .problem import Problem, ProblemSpec, bounded, problem
from .registry import SolverBackend

type QPData[T] = tuple[tuple[T, T], tuple[T, T], tuple[T, T, T]]


class NotQuadratic(ValueError):
  """A problem rejected because a QP oracle depends nonlinearly on its variables."""


def _qp_matrix_sparsity(mat: Expr, params: Sequence[Expr], probe: np.ndarray, *, triu: bool = False) -> SparsityPattern:
  """Return the structural matrix pattern in compressed sparse column order."""
  nrow, ncol = mat.shape
  vec = mat.ravel()
  keep = np.asarray(probe, dtype=np.float64).reshape(-1) != 0.0
  # A condition on a parameter can zero an entry at the probe that another value makes nonzero.
  if _decides_on((mat,), params):
    keep[:] = True
  for param in params:
    keep |= np.asarray(_jac_mask(vec, param, {}).sum(axis=1)).reshape(-1) != 0
  rows, cols = np.divmod(np.flatnonzero(keep), ncol)
  if triu:
    upper = rows <= cols
    rows, cols = rows[upper], cols[upper]
  if rows.size == 0:
    rows, cols = np.array([0]), np.array([0])
  order = np.lexsort((rows, cols))
  return SparsityPattern((nrow, ncol), tuple(int(row) for row in rows[order]), tuple(int(col) for col in cols[order]))


def _gathered(mat: Expr, sparsity: SparsityPattern) -> Expr:
  """Return compact matrix values in the pattern's compressed sparse column order."""
  flat = np.asarray(sparsity.rows, dtype=np.int64) * mat.shape[1] + np.asarray(sparsity.cols, dtype=np.int64)
  return mat.ravel().gather(flat)


def _reaches_op(exprs: Sequence[Expr], op: ExprOp) -> bool:
  """Return whether an expression reaches ``op``, including through ConcreteFunction calls."""
  seen: set[int] = set()

  def visit(targets: Sequence[Expr]) -> bool:
    for node in topo(targets):
      if node.op == op:
        return True
      for callee in callees_of(node):
        if id(callee) not in seen:
          seen.add(id(callee))
          if visit(callee.results):
            return True
    return False

  return visit(exprs)


def _decides_on(exprs: Sequence[Expr], variables: Sequence[Expr]) -> bool:
  """Whether a discrete or nonsmooth choice depends on ``variables``, inside calls too.

  Derivatives can miss a change of branch: ``where(x > 0, x, -x)`` has a zero
  Hessian and is still not quadratic.
  """
  memo: dict[tuple[int, int], bool] = {}
  seen: set[tuple[int, tuple[int, ...]]] = set()

  def visit(targets: Sequence[Expr], active: Sequence[Expr]) -> bool:
    for node in topo(targets):
      if callees_of(node) and (node.op != ExprOp.LOOP or is_map(node)):
        actuals = node.args[1:] if node.op == ExprOp.COND else node.args
        for callee in callees_of(node):
          formals = tuple(f for f, a in zip(callee.inputs, actuals, strict=True) if any(_depends_on(a, v, memo) for v in active))
          key = (id(callee), tuple(f.id for f in formals))
          if formals and key not in seen:
            seen.add(key)
            if visit(callee.results, formals):
              return True
      elif (
        not node.type.dtype.is_floating
        or node.op == ExprOp.LOOP
        and not is_map(node)
        or node.op in {ExprOp.MAXIMUM, ExprOp.MINIMUM, ExprOp.ABS, ExprOp.FLOOR, ExprOp.CEIL}
        or node.op == ExprOp.REDUCE
        and node.attrs["kind"] != "add"
      ) and any(_depends_on(node, v, memo) for v in active):
        return True
    return False

  return visit(exprs, variables)


def _prove_variable_independent_bounds(problem: Problem[Any, Any]) -> None:
  for side, bound in (("lb", problem.spec.lb), ("ub", problem.spec.ub)):
    if bound is None:
      continue
    for name, expr in zip(problem.vars.names, problem.vars.flatten_symbolic(bound, f"{problem.name} {side}"), strict=True):
      if _reaches_op((expr,), ExprOp.EXTERN):
        raise NotQuadratic(f"{problem.name}: cannot prove {side} for {name!r} independent through a nested solver or extern")
      if _reaches_op((expr,), ExprOp.STOP_GRADIENT):
        raise NotQuadratic(f"{problem.name}: cannot prove {side} for {name!r} independent through stop_gradient")
      if any(_jac_mask(expr, variable, {}).nnz for variable in problem._var_symbols) or _decides_on((expr,), problem._var_symbols):
        raise NotQuadratic(f"{problem.name}: {side} for {name!r} depends on the variables")
  for index, inequality in enumerate(problem.spec.ineq):
    label = inequality.name or str(index)
    for side, bound in (("lower bound", inequality.lo), ("upper bound", inequality.hi)):
      if bound is not None:
        if _reaches_op((bound,), ExprOp.EXTERN):
          raise NotQuadratic(f"{problem.name}: cannot prove ineq {label} {side} independent through a nested solver or extern")
        if _reaches_op((bound,), ExprOp.STOP_GRADIENT):
          raise NotQuadratic(f"{problem.name}: cannot prove ineq {label} {side} independent through stop_gradient")
        if any(_jac_mask(bound, variable, {}).nnz for variable in problem._var_symbols) or _decides_on((bound,), problem._var_symbols):
          raise NotQuadratic(f"{problem.name}: ineq {label} {side} depends on the variables")


def _prove_quadratic(problem: Problem[Any, Any]) -> None:
  """Prove that the cost is quadratic and every constraint is affine in the variables."""
  x = problem._nlp.x
  if _jac_mask(stored_values(problem._nlp.cost_hessian), x, {}).nnz:
    raise NotQuadratic(f"{problem.name}: cost is not quadratic in the variables")

  def prove_affine(expr: Expr, label: str) -> None:
    derivative = simplify_cse_fixpoint(jacobian(expr, x))
    if _jac_mask(derivative, x, {}).nnz:
      raise NotQuadratic(f"{problem.name}: {label} is not affine in the variables")

  for index, expr in enumerate(problem._nlp.equalities):
    prove_affine(expr, f"eq[{index}]")
  for index, (inequality, expr) in enumerate(zip(problem.spec.ineq, problem._nlp.inequalities, strict=True)):
    prove_affine(expr, f"ineq {inequality.name or index}")


def _bound(expr: Expr | None, shape: tuple[int, ...], fill: float) -> Expr:
  if expr is None:
    return Expr.const(np.full(shape, fill))
  if expr.shape == shape:
    return expr
  if expr.shape == ():
    return Expr.const(np.zeros(shape)) + expr
  raise TypeError(f"bound has shape {expr.shape}, expected scalar or {shape}")


def _concat_vectors(exprs: tuple[Expr, ...]) -> Expr:
  if not exprs:
    return Expr.const(np.zeros(0))
  vectors = tuple(expr.ravel() for expr in exprs)
  return vectors[0] if len(vectors) == 1 else concat(vectors)


def _qp_data(problem: Problem[Any, Any]) -> tuple[Expr, Expr, Expr, Expr, Expr, Expr, Expr, Expr, Expr]:
  nlp = problem._nlp
  x = nlp.x
  n = x.size
  zero = Expr.const(np.zeros(x.shape))
  replacements = {x: zero}

  P = simplify_cse_fixpoint(substitute(to_dense(nlp.cost_hessian), replacements))
  c = simplify_cse_fixpoint(substitute(nlp.grad.outputs[0], replacements))

  h = nlp.h
  if h is None:
    A = Expr.const(np.zeros((0, n)))
    b = Expr.const(np.zeros(0))
  else:
    A = simplify_cse_fixpoint(substitute(to_dense(sparse_jacobian(h, x)), replacements))
    b = simplify_cse_fixpoint(-substitute(h, replacements))

  g = nlp.g_ineq
  if g is None:
    G_mat = Expr.const(np.zeros((0, n)))
    g_lb = Expr.const(np.zeros(0))
    g_ub = Expr.const(np.zeros(0))
  else:
    G_mat = simplify_cse_fixpoint(substitute(to_dense(sparse_jacobian(g, x)), replacements))
    g_lb = Expr.const(np.zeros(g.shape))
    g_ub = Expr.const(np.zeros(g.shape))

  variable_bounds: list[Expr] = []
  for side, declared, fill in (("lb", problem.spec.lb, -np.inf), ("ub", problem.spec.ub, np.inf)):
    if declared is None:
      variable_bounds.append(Expr.const(np.full(n, fill)))
    else:
      leaves = problem.vars.flatten_symbolic(declared, f"{problem.name} {side}")
      variable_bounds.append(
        _concat_vectors(tuple(_bound(expr, variable.shape, fill) for expr, variable in zip(leaves, problem._var_symbols, strict=True)))
      )
  x_lb, x_ub = variable_bounds
  if g is not None:
    lower = _concat_vectors(
      tuple(_bound(inequality.lo, expr.shape, -np.inf) for inequality, expr in zip(problem.spec.ineq, nlp.inequalities, strict=True))
    )
    upper = _concat_vectors(
      tuple(_bound(inequality.hi, expr.shape, np.inf) for inequality, expr in zip(problem.spec.ineq, nlp.inequalities, strict=True))
    )
    offset = simplify_cse_fixpoint(substitute(g, replacements))
    g_lb = simplify_cse_fixpoint(lower - offset)
    g_ub = simplify_cse_fixpoint(upper - offset)
  return P, c, A, b, G_mat, g_lb, g_ub, x_lb, x_ub


def build_qp[SV, NV, SP, NP](
  problem: Problem[Dual[SV, NV], Dual[SP, NP]],
  backend: SolverBackend,
  *,
  name: str,
  options: dict[str, Any] | None,
) -> Function[
  Tree[tuple[SV, SV, Expr, Expr, SP], tuple[NV, NV, np.ndarray, np.ndarray, NP]],
  Tree[tuple[SV, SV, Expr, Expr], tuple[NV, NV, np.ndarray, np.ndarray]],
]:
  """Build a typed QP solver after proving and extracting the problem's matrix data."""
  compile_options, resolved_options = backend.prepare_options(options or {})
  _prove_variable_independent_bounds(problem)
  proof_targets = (problem.spec.minimize, *problem.spec.eq, *(group.expr for group in problem.spec.ineq))
  if _reaches_op(proof_targets, ExprOp.EXTERN):
    raise NotQuadratic(f"{problem.name}: cannot prove QP structure through a nested solver or extern")
  if _reaches_op(proof_targets, ExprOp.STOP_GRADIENT):
    raise NotQuadratic(f"{problem.name}: cannot prove QP structure through stop_gradient")
  if _decides_on(proof_targets, problem._var_symbols):
    raise NotQuadratic(f"{problem.name}: a condition or nonsmooth operation depends on the variables")
  _prove_quadratic(problem)
  P, c, A, b, G_mat, g_lb, g_ub, x_lb, x_ub = _qp_data(problem)
  n, n_eq, n_ineq = P.shape[0], A.shape[0], G_mat.shape[0]

  params = problem._param_symbols

  P_sp = A_sp = G_sp = None
  if compile_options.get("sparse", False):
    matrices = (P, A, G_mat)
    probe = ConcreteFunction._from_exprs(
      f"{name}_pattern_probe",
      params,
      tuple(matrix.ravel() for matrix in matrices),
      problem.params.names,
      ("P", "A", "G"),
    )
    rng = np.random.default_rng(0)
    sample = probe.input_tree.unflatten(tuple(rng.standard_normal(param.shape) for param in params))
    values = probe(*sample)
    P_sp = _qp_matrix_sparsity(P, params, values[0], triu=True)
    A_sp = _qp_matrix_sparsity(A, params, values[1]) if n_eq else None
    G_sp = _qp_matrix_sparsity(G_mat, params, values[2]) if n_ineq else None

  oracle_outputs: list[Expr] = [_gathered(P, P_sp) if P_sp is not None else P.ravel(), c]
  oracle_names = ["P", "c"]
  if n_eq:
    oracle_outputs.extend((_gathered(A, A_sp) if A_sp is not None else A.ravel(), b))
    oracle_names.extend(("A_eq", "b_eq"))
  if n_ineq:
    oracle_outputs.extend((_gathered(G_mat, G_sp) if G_sp is not None else G_mat.ravel(), g_lb, g_ub))
    oracle_names.extend(("G_ineq", "l_ineq", "u_ineq"))
  oracle_outputs.extend((x_lb, x_ub))
  oracle_names.extend(("x_lb", "x_ub"))
  oracle = ConcreteFunction._from_exprs(
    f"{name}_oracle", params, oracle_outputs, problem.params.names, tuple(f"qp:{output}" for output in oracle_names)
  )

  solver_vars = problem.vars
  input_tree = group(
    solver_vars,
    solver_vars.relabel("lam:"),
    arg("lam_eq", TensorType((n_eq,))),
    arg("lam_ineq", TensorType((n_ineq,))),
    problem.params,
  )
  output_tree: Tree[Any, Any] = group(
    solver_vars,
    solver_vars.relabel("lam:"),
    arg("lam_eq", TensorType((n_eq,))),
    arg("lam_ineq", TensorType((n_ineq,))),
  )
  descriptor = SolverDescriptor(
    name=name,
    backend=backend.name,
    n=n,
    n_eq=n_eq,
    n_ineq=n_ineq,
    input_signature=tuple(zip(input_tree.names, input_tree.shapes, strict=True)),
    output_signature=tuple(zip(output_tree.names, output_tree.shapes, strict=True)),
    param_names=problem.params.names,
    n_var_blocks=problem.vars.size,
    oracle=oracle,
    compile_options=tuple(sorted(compile_options.items())),
    runtime_options=solver_options(resolved_options),
    oracle_output_names=tuple(oracle_names),
    P_sparsity=P_sp,
    A_sparsity=A_sp,
    G_sparsity=G_sp,
  )
  return descriptor_function(descriptor, input_tree, output_tree)


def qp_problem(n: int, n_eq: int, n_ineq: int) -> Problem[VectorXd, Dual[QPData[Expr], QPData[np.ndarray]]]:
  """Return the typed matrix-data form of a quadratic problem."""
  type Objective = Tup[Annotated[MatrixXd, (n, n), "P"], Annotated[VectorXd, n, "c"]]
  type Equalities = Tup[Annotated[MatrixXd, (n_eq, n), "A"], Annotated[VectorXd, n_eq, "b"]]
  type Inequalities = Tup[Annotated[MatrixXd, (n_ineq, n), "G"], Annotated[VectorXd, n_ineq, "g_lb"], Annotated[VectorXd, n_ineq, "g_ub"]]

  @problem
  def qp(x: Annotated[VectorXd, n], params: Tup[Objective, Equalities, Inequalities]) -> ProblemSpec[Expr]:
    (P, c), (A, b), (G_mat, g_lb, g_ub) = params
    return ProblemSpec(
      minimize=0.5 * (x @ P @ x) + c @ x,
      eq=(A @ x - b,),
      ineq=(bounded(G_mat @ x, g_lb, g_ub, name="g"),),
    )

  return qp
