"""Registry of core generated solvers written in Scaly (``qp_ipm``, ``nlp_ipm``, ``nlp_sqp``)."""

from __future__ import annotations

from typing import Any

from ..problem import Problem

GENERATED_BACKENDS: frozenset[str] = frozenset({"qp_ipm", "nlp_ipm", "nlp_sqp"})


def is_generated_backend(name: str) -> bool:
  return name in GENERATED_BACKENDS


def build_generated(problem: Problem[Any, Any], backend: str, *, name: str, options: dict[str, Any] | None = None) -> Any:
  if backend == "qp_ipm":
    from .qp_ipm import build_qp_ipm

    return build_qp_ipm(problem, name=name, options=options)
  if backend == "nlp_ipm":
    from .nlp_ipm import build_nlp_ipm

    return build_nlp_ipm(problem, name=name, options=options)
  if backend == "nlp_sqp":
    from .nlp_sqp import build_nlp_sqp

    return build_nlp_sqp(problem, name=name, options=options)
  raise KeyError(f"unknown generated solver backend {backend!r}")
