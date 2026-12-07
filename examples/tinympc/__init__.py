"""Box-constrained TinyMPC ADMM solver generated with Scaly.

Matches ``piqp_scaly``'s ``build_solver`` / ``Solver`` interface: ``build_solver`` returns a
``Solver`` holding a plain ``sc.Function`` (``solve``) whose Riccati cache is baked as constants
and whose warm-start state passes in and back out.
"""

from .solver import INFO_FIELDS, SOLUTION_FIELDS, STATE_FIELDS, RiccatiCache, Settings, Solver, build_solver, reference_solve, riccati_cache

__all__ = [
  "INFO_FIELDS",
  "SOLUTION_FIELDS",
  "STATE_FIELDS",
  "RiccatiCache",
  "Settings",
  "Solver",
  "build_solver",
  "reference_solve",
  "riccati_cache",
]
