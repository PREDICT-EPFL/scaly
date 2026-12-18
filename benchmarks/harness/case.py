"""What a problem gives the harness: named cases, each a sized Function with sampled inputs and a check."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from scaly.function.concrete import ConcreteFunction


@dataclass(frozen=True, eq=False)
class Sample:
  """Input sets in the function's input order and a check that raises on a wrong output for one set.

  ``state_bytes`` counts solver state the sampler prepared outside the timed call. ``columns`` gives
  values for the case's own CSV columns, which the harness copies into the row without reading them.
  """

  inputs: tuple[tuple[np.ndarray, ...], ...]
  check: Callable[[int, tuple[np.ndarray, ...]], None]
  state_bytes: int = 0
  columns: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class Case:
  """One benchmarked Function, named ``<problem>/<kernel>/<implementation>``.

  ``build`` maps a size to an ``sc.Function`` and ``sample`` maps the size and the built function to a
  ``Sample``. Each cell runs in a fresh process that receives the case by pickling, so both are
  module-level functions or partials of them. ``solvers`` names the solver plugins the case needs; a
  cell whose plugin does not load is skipped.
  """

  name: str
  sizes: tuple[int, ...]
  build: Callable[[int], Any]
  sample: Callable[[int, ConcreteFunction], Sample]
  solvers: tuple[str, ...] = ()
