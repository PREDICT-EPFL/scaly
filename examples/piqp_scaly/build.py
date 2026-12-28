"""``build_solver``: a backend's ``setup``, ``solve`` and ``update`` for one problem structure, generated as three separate Functions, each its own C entry point.

The generated code keeps nothing between calls, so the caller holds the solver's state: ``setup``
returns it, ``solve`` reads it and ``update`` returns a new one. The state is what the iterations
only read, ``solver.params_fields``, and the cost scaling ``c``, which ``update`` reuses.
"""

from __future__ import annotations

from typing import Annotated
import dataclasses
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
from scipy import sparse

import scaly as sc

from .backend import Backend
from .data import Problem, SolverVars
from .kkt import KKT
from .kkt_system import KKTSystem
from .results import Info, Result, Status
from .settings import Settings
from .setup import setup as setup_impl
from .solver import params_fields
from .solver import solve as solve_impl
from .update import update as update_impl
from .utils import F64, I32, INF, Layout, const_int, fresh_names, get_fields, set_fields
from .variables import Variables

RAW_INPUTS = ("P", "c", "A", "b", "G", "h_l", "h_u", "x_l", "x_u")
SOLUTION_FIELDS = tuple(f.name for f in dataclasses.fields(Variables))
INFO_FIELDS = tuple(f.name for f in dataclasses.fields(Info) if f.name != "status")

# PIQP's final status as the backend-neutral ScalySolveStatus code the generated solve returns
TO_SCALY_STATUS = {
  Status.SOLVED: sc.ScalySolveStatus.OK,
  Status.MAX_ITER_REACHED: sc.ScalySolveStatus.MAX_ITER,
  Status.PRIMAL_INFEASIBLE: sc.ScalySolveStatus.PRIMAL_INFEASIBLE,
  Status.DUAL_INFEASIBLE: sc.ScalySolveStatus.DUAL_INFEASIBLE,
  Status.NUMERICS: sc.ScalySolveStatus.NUMERICS,
}
FROM_SCALY_STATUS = {scaly: piqp for piqp, scaly in TO_SCALY_STATUS.items()}


class Solver(NamedTuple):
  """The generated Functions and the inputs they take.

  ``inputs`` names what ``setup`` takes, in order, and ``update_inputs`` what ``update`` takes after
  the state. ``values`` turns NumPy and SciPy data into those inputs.
  """

  setup: sc.Function
  solve: sc.Function
  update: sc.Function
  inputs: tuple[str, ...]
  update_inputs: tuple[str, ...]
  types: dict[str, sc.TensorType]

  def values(self, names: tuple[str, ...] | None = None, **parts: Any) -> Any:
    """The inputs ``names`` (``inputs`` by default) from ``parts``, nested as ``setup`` and ``update`` take them: a matrix as the backend stores it, row by row, a vector as is."""
    names = names or self.inputs
    return Layout(names, ()).pack({name: _raw_value(name, parts[name], self.types[name]) for name in names})


def build_solver(
  P: Any,
  A: Any = None,
  G: Any = None,
  h_l: Any = None,
  h_u: Any = None,
  x_l: Any = None,
  x_u: Any = None,
  *,
  settings: Settings,
  backend: Backend,
  update_parts: tuple[str, ...] = RAW_INPUTS,
  name: str | None = None,
) -> Solver:
  """The generated ``setup``, ``solve`` and ``update`` for the structure of this problem.

  Only the structure is read, never the values: the shapes, the patterns of ``P`` (its upper
  triangle), ``A`` and ``G`` for a sparse backend, and which entries of each bound are finite,
  below ``INF`` in magnitude. A bound left out is absent and not an input. ``update_parts`` names
  the parts the generated ``update`` replaces; the others keep their values, as in PIQP's update.

  From NumPy and SciPy data::

    state = solver.setup(solver.values(P=P, c=c, A=A, ...))
    status, solution, info = solver.solve(state)
    error, state = solver.update(state, solver.values(solver.update_inputs, P=P, c=c, ...))

  ``status`` is a ``ScalySolveStatus`` code, ``solution`` holds ``SOLUTION_FIELDS`` and ``info``
  ``INFO_FIELDS``. ``update`` returns ``ScalySolveStatus.ERROR`` when the new bounds are not finite
  exactly where setup's were, and ``OK`` otherwise. The C entry points are ``{name}_setup``,
  ``{name}_solve`` and ``{name}_update``.
  """
  with fresh_names():
    return _build_solver(P, A, G, h_l, h_u, x_l, x_u, settings=settings, backend=backend, update_parts=update_parts, name=name)


def _build_solver(
  P: Any,
  A: Any,
  G: Any,
  h_l: Any,
  h_u: Any,
  x_l: Any,
  x_u: Any,
  *,
  settings: Settings,
  backend: Backend,
  update_parts: tuple[str, ...],
  name: str | None,
) -> Solver:
  """`build_solver`, its Functions named from zero."""
  name = name or f"piqp_{backend.name}"
  P = sparse.csr_array(P)
  n = P.shape[0]
  A = None if A is None else sparse.csr_array(A)
  G = None if G is None else sparse.csr_array(G)
  bounds = {"h_l": h_l, "h_u": h_u, "x_l": x_l, "x_u": x_u}
  idx = {f"{key}_idx": np.flatnonzero(np.abs(np.asarray(bound, dtype=np.float64)) < INF) for key, bound in bounds.items() if bound is not None}

  dense = not backend.problem.stores_pattern
  matrix = lambda M: sc.TensorType(M.shape, F64) if dense else sc.TensorType(M.shape, F64, pattern=_pattern(M))  # noqa: E731
  vector = lambda size: sc.TensorType((size,), F64)  # noqa: E731
  types = {"P": matrix(P if dense else sparse.triu(P, format="csr")), "c": vector(n)}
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

  # setup is traced twice: the first trace gives the state's fields, their types and the problem
  # whose structure solve and update rebuild their objects from; the second declares the state as
  # setup's named outputs
  traced: dict[str, Any] = {}

  def setup_body(tree: Any) -> Any:
    given: dict[str, Any] = {**raw.unpack(tree), **idx}  # the values and the indexes of the finite bounds
    objects = _objects(*setup_impl(**given, settings=settings, backend=backend))
    values = get_fields(objects, _state_fields(objects.problem, objects.kkt))
    traced.setdefault("state", Layout.of(values))
    traced.setdefault("problem", objects.problem)
    return traced["state"].pack(values)

  sc.Function.build(setup_body, (raw.annotation(),), None, f"{name}_setup")
  state, template = traced["state"], traced["problem"]
  setup = sc.Function.build(setup_body, (raw.annotation(),), state.annotation(), f"{name}_setup")

  solution = Layout(SOLUTION_FIELDS, tuple(vector(size) for size in _solution_sizes(template)), "result_")
  info = Layout(INFO_FIELDS, tuple(sc.TensorType((), I32 if f in _INTEGER_INFO else F64) for f in INFO_FIELDS), "info_")

  def solve_body(state_tree: Any) -> Any:
    objects = _restore(backend, template, state.unpack(state_tree))
    result, solver_vars = Result(), SolverVars()
    result.resize(*template.variable_sizes())
    solver_vars.resize(template)
    status = solve_impl(objects.problem, result, solver_vars, objects.preconditioner, objects.kkt_system, objects.kkt, settings)
    stats = {f: getattr(result.info, f) for f in INFO_FIELDS}
    return _scaly_status(status), solution.pack({f: getattr(result, f) for f in SOLUTION_FIELDS}), info.pack(stats)

  updated = Layout(state.names, state.types, "updated_")

  def update_body(state_tree: Any, raw_tree: Any) -> Any:
    objects = _restore(backend, template, state.unpack(state_tree))
    given: dict[str, Any] = raw_update.unpack(raw_tree)
    given |= {key: value for key, value in idx.items() if key[:-4] in given}
    kept = update_impl(objects.problem, objects.preconditioner, objects.kkt_system, objects.kkt, **given, settings=settings)
    error = sc.where(kept, const_int(int(sc.ScalySolveStatus.OK)), const_int(int(sc.ScalySolveStatus.ERROR)))
    return error, updated.pack(get_fields(objects, _state_fields(objects.problem, objects.kkt)))

  solve = sc.Function.build(
    solve_body,
    (state.annotation(),),
    sc.Tup.of(Annotated[sc.DenseTensor, sc.TensorType((), I32), "status"], solution.annotation(), info.annotation()),
    f"{name}_solve",
  )
  update = sc.Function.build(
    update_body,
    (state.annotation(), raw_update.annotation()),
    sc.Tup.of(Annotated[sc.DenseTensor, sc.TensorType((), I32), "error"], updated.annotation()),
    f"{name}_update",
  )
  return Solver(setup, solve, update, inputs, update_inputs, types)


_INTEGER_INFO = frozenset({"iter", "factor_retries", "no_primal_update", "no_dual_update"})


def _state_fields(problem: Problem, kkt: KKT) -> dict[str, tuple[str, ...]]:
  """The state passed from one call to the next: what the iterations only read, and the cost scaling ``c``, which ``update`` reuses."""
  fields = params_fields(problem, kkt)
  return {**fields, "preconditioner": ("c", *fields["preconditioner"])}


def _objects(problem: Problem, result: Result, solver_vars: SolverVars, preconditioner: Any, kkt_system: KKTSystem, kkt: KKT) -> SimpleNamespace:
  return SimpleNamespace(problem=problem, preconditioner=preconditioner, kkt_system=kkt_system, kkt=kkt)


def _restore(backend: Backend, template: Problem, values: dict[str, sc.Expr]) -> SimpleNamespace:
  """The solver's objects again, from the state: what setup fixed at generation from ``template``, the rest from ``values``.

  The objects are built as setup builds them, then the state's values replace what they compute.
  What they compute is then unused, so it is not in the generated code.
  """
  problem = backend.problem()
  problem.resize(template.n, template.p, template.m)
  for key, value in vars(template).items():
    if not isinstance(value, sc.Expr):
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


def _solution_sizes(problem: Problem) -> tuple[int, ...]:
  """The sizes of ``SOLUTION_FIELDS``, as ``restore_dual`` leaves them: an inequality side with no finite bound has no entries."""
  n, p = problem.n, problem.p
  m_l, m_u = (problem.m if n_h > 0 else 0 for n_h in (problem.n_h_l, problem.n_h_u))
  return (n, p, m_l, m_u, n, n, m_l, m_u, n, n)


def _scaly_status(status: sc.Expr) -> sc.Expr:
  """PIQP's final status as its ``ScalySolveStatus`` code, ``ERROR`` for any other."""
  out = const_int(int(sc.ScalySolveStatus.ERROR))
  for piqp, scaly in TO_SCALY_STATUS.items():
    out = sc.where(sc.equal(status, const_int(int(piqp))), const_int(int(scaly)), out)
  return out


def _pattern(M: Any) -> Any:
  M = sparse.coo_array(M)
  return sc.SparsityPattern(M.shape, rows=tuple(M.row.tolist()), cols=tuple(M.col.tolist())).canonicalize()[0]


def _raw_value(name: str, value: Any, type_: sc.TensorType) -> np.ndarray:
  """One input as the generated code takes it: a sparse matrix's stored values row by row on the built pattern, a dense matrix row-major, a vector as is."""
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
