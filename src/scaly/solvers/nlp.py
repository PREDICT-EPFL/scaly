"""Build NLP solver descriptors from typed backend-free problems."""

from __future__ import annotations

from typing import Any

from ..function.annotated import Dual
from .model import SolverDescriptor, SolverFunction, descriptor_function, solver_options, solver_signature
from .problem import Problem, _value_order
from .registry import NlpSolverBackend
from ._stage import stage_oracles


def build_nlp[V: Dual[Any, Any], P: Dual[Any, Any]](
  problem: Problem[V, P],
  backend: NlpSolverBackend,
  *,
  name: str,
  options: dict[str, str | int | float] | None,
) -> SolverFunction[V, P]:
  """Build a typed plain Function around an NLP plugin descriptor."""
  compile_options, resolved_options = backend.prepare_options(options or {})
  nlp = problem._nlp
  staged = stage_oracles(problem) if getattr(backend, "stage_oracles", False) and problem.stage_functions is not None else None
  hess_fn = nlp.hess(backend.hess_triangle) if staged is None else None
  hess_sparsity = _value_order(hess_fn) if hess_fn is not None else None

  input_spec, output_spec = solver_signature(problem.vars, problem.params, problem.n_eq, problem.n_ineq)
  descriptor = SolverDescriptor(
    name=name,
    backend=backend.name,
    n=nlp.x.size,
    n_eq=problem.n_eq,
    n_ineq=problem.n_ineq,
    input_signature=tuple(zip(input_spec.names, input_spec.shapes, strict=True)),
    output_signature=tuple(zip(output_spec.names, output_spec.shapes, strict=True)),
    param_names=problem.params.names,
    n_var_blocks=problem.vars.size,
    base=nlp.base,
    grad=staged.grad if staged is not None else nlp.grad,
    jac=nlp.jac if staged is None else None,
    hess=hess_fn,
    bounds=nlp.bounds,
    jac_sparsity=nlp.jac_sparsity if staged is None else None,
    hess_sparsity=hess_sparsity,
    _stage_layout=problem.stage_layout,
    stage_oracles=staged,
    compile_options=tuple(sorted(compile_options.items())),
    runtime_options=solver_options(resolved_options),
  )
  return descriptor_function(descriptor, input_spec, output_spec)
