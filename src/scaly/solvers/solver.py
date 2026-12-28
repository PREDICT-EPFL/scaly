"""Select a solver plugin for a typed backend-free problem and wrap the result in ``Solver``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast, overload

import numpy as np

from ..function.annotated import Dual
from ..function.spec import Array, _Spec, _Tuple
from ..ir.expr import Expr
from .generated import build_generated, is_generated_backend
from .model import SolverFunction
from .nlp import build_nlp
from .qp import build_qp
from .problem import Problem
from .registry import get_backend, require_backend
from .stats import SolverStats

if TYPE_CHECKING:

  class _SolverCalls[SV, NV, SP, NP]:
    @overload
    def __call__(self, params: NP, /, *, x0: NV | None = None, warm: tuple[NV, NV, Array, Array] | None = None) -> tuple[NV, NV, Array, Array]: ...

    @overload
    def __call__(self, params: SP, /, *, x0: SV | None = None, warm: tuple[SV, SV, Expr, Expr] | None = None) -> tuple[SV, SV, Expr, Expr]: ...

    def __call__(self, params: Any, /, *, x0: Any = None, warm: Any = None) -> Any: ...

  class _SolverCall:
    @overload
    def __get__[SV, NV, SP, NP](self, instance: Solver[Dual[SV, NV], Dual[SP, NP]], owner: object = None) -> _SolverCalls[SV, NV, SP, NP]: ...

    @overload
    def __get__(self, instance: object, owner: object = None) -> object: ...

    def __get__(self, instance: object, owner: object = None) -> object: ...


def _zeros(declaration: _Spec, symbolic: bool) -> Any:
  leaves = tuple(np.zeros(shape) for shape in declaration.shapes)
  return declaration.unflatten(tuple(Expr.const(leaf) for leaf in leaves) if symbolic else leaves)


@dataclass(frozen=True, slots=True)
class Solver[V, P]:
  """A compiled solver called with its parameters. The initial point and multipliers default to zero.

  ``function`` is the plain ``Function`` with the full five-argument signature, for code generation
  and symbolic composition. Its four outputs are its first four
  inputs, so passing a previous result as ``warm`` warm-starts the next call.
  """

  if TYPE_CHECKING:

    def __init__(self, function: SolverFunction[Any, Any]) -> None: ...

    @property
    def function(self) -> SolverFunction[V, P]: ...

    __call__ = _SolverCall()
  else:
    function: SolverFunction[Any, Any]

    def __call__(self, params: Any, /, *, x0: Any = None, warm: Any = None) -> Any:
      """Solve for ``params`` from ``warm``, or from ``x0`` and zero multipliers, or from zero."""
      if x0 is not None and warm is not None:
        raise TypeError("pass either x0 or warm, not both")
      parts = cast(_Tuple, self.function.instantiate().input_spec).parts
      symbolic = parts[4].is_symbolic(params)
      if warm is None:
        warm = (_zeros(parts[0], symbolic) if x0 is None else x0, *(_zeros(part, symbolic) for part in parts[1:4]))
      return self.function(*warm, params)

  def stats(self) -> SolverStats:
    """The statistics of the latest numerical call."""
    return self.function.solver_stats()


def solver[V: Dual[Any, Any], P: Dual[Any, Any]](
  problem: Problem[V, P],
  backend: str,
  /,
  *,
  name: str | None = None,
  options: dict[str, Any] | None = None,
) -> Solver[V, P]:
  """Build a typed ``Solver`` for one backend-free problem.

  Options are checked at construction. Runtime tuning is supplied to each numerical
  call and shares the generated module and cache entry. PIQP's ``sparse`` and SQP's
  ``qp`` select a fixed compiled matrix interface.
  """
  solver_name = name or f"{problem.name}_{backend}"
  if is_generated_backend(backend):
    return cast(Solver[V, P], build_generated(problem, backend, name=solver_name, options=options))
  selected = get_backend(backend)
  if selected.kind == "nlp":
    nlp_backend = require_backend(backend, "nlp")
    return Solver(build_nlp(problem, nlp_backend, name=solver_name, options=options))
  if selected.kind == "qp":
    return Solver(build_qp(problem, require_backend(backend, "qp"), name=solver_name, options=options))
  raise ValueError(f"solver plugin {backend!r} has unknown kind {selected.kind!r}")
