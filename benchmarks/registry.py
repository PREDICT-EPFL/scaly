"""Every benchmark case by name, gathered from the ``CASES`` of each module in ``benchmarks/problems``, and their selection.

A package states its cases in its ``cases`` module if it has one, and in its ``__init__`` otherwise.

The registry sits outside ``benchmarks.problems`` and the harness, so the command line and the tests
reach every case here without importing a problem module, and the harness never imports one.
"""

from __future__ import annotations

from fnmatch import fnmatchcase
import importlib
import importlib.util
import pkgutil

import benchmarks.problems
from benchmarks.harness.case import Case


def _load() -> dict[str, Case]:
  cases: dict[str, Case] = {}
  for module in pkgutil.iter_modules(benchmarks.problems.__path__):
    name = f"benchmarks.problems.{module.name}"
    if module.ispkg and importlib.util.find_spec(f"{name}.cases"):
      name += ".cases"
    for case in importlib.import_module(name).CASES:
      if len(case.name.split("/")) != 3 or case.name in cases:
        raise ValueError(f"{module.name}: case names are unique <problem>/<kernel>/<implementation>, got {case.name!r}")
      cases[case.name] = case
  return cases


CASES = _load()


def _matches(pattern: str, name: str) -> bool:
  parts = name.split("/")
  return any(fnmatchcase("/".join(parts[:end]), pattern) for end in range(1, len(parts) + 1))


def select(selectors: list[str]) -> list[tuple[Case, tuple[int, ...]]]:
  """The cases each selector names, with their sizes, in the order the selectors first name them.

  A selector is a case name, a prefix of one ending at a ``/``, or a glob over either, optionally
  followed by ``:`` and comma-separated sizes, which replace the case's own.
  """
  chosen: dict[str, set[int]] = {}
  for selector in selectors:
    pattern, _, sizes = selector.partition(":")
    matched = [name for name in CASES if _matches(pattern, name)]
    if not matched:
      raise ValueError(f"{selector!r} selects no case; the cases are:\n  " + "\n  ".join(CASES))
    for name in matched:
      chosen.setdefault(name, set()).update(map(int, sizes.split(",")) if sizes else CASES[name].sizes)
  return [(CASES[name], tuple(sorted(sizes))) for name, sizes in chosen.items()]
