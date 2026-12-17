"""Every benchmark case by name, gathered from the ``CASES`` of each module in ``benchmarks/problems``, and their selection.

The registry sits outside ``benchmarks.problems`` and the harness, so the command line and the tests
reach every case here without importing a problem module, and the harness never imports one.
"""

from __future__ import annotations

from fnmatch import fnmatchcase
import importlib
import pkgutil

import benchmarks.problems
from benchmarks.harness.case import Case


def _load() -> dict[str, Case]:
  cases: dict[str, Case] = {}
  for module in pkgutil.iter_modules(benchmarks.problems.__path__):
    for case in importlib.import_module(f"benchmarks.problems.{module.name}").CASES:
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
    if sizes and not all(size.isdecimal() for size in sizes.split(",")):
      raise ValueError(f"{selector!r}: sizes are comma-separated integers")
    for name in matched:
      chosen.setdefault(name, set()).update(map(int, sizes.split(",")) if sizes else CASES[name].sizes)
  return [(CASES[name], tuple(sorted(sizes))) for name, sizes in chosen.items()]
