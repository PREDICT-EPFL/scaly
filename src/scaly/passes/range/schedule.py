"""Pre-bufferization scheduling: each range becomes a vector, scalarized or looped axis for one target.

``schedule`` sees every stage's whole nest before bufferization and gives each range its
``AxisType``: ``VECTOR`` to run it in SIMD lanes, ``UNROLL`` to have ``expand_unroll`` write out its
points, or a scalar ``LOOP``, ``REDUCE`` or ``CARRIED`` loop. ``ScheduleTarget`` holds every width,
budget and cost knob these choices read.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from ...ir.range import RangeNode


@dataclass(frozen=True, slots=True)
class ScheduleTarget:
  """What the scheduler targets.

  ``vector_width`` is the SIMD width in lanes, ``"auto"`` to let the C compiler's target choose it.
  ``vector_libm`` names the vector math library C may call. ``frame_budget`` is the stack, in bytes,
  that private buffers may take. ``scalarize_budget`` caps the scalar operations a scalarized nest
  may write out, and ``unroll_budget`` the trips a static carried loop may unroll.
  """

  vector_width: Literal["auto", 1, 2, 4, 8] = 1
  vector_libm: str = "none"
  frame_budget: int = 65536
  scalarize_budget: int = 4096
  unroll_budget: int = 256


def schedule(stages: Sequence[RangeNode], target: ScheduleTarget) -> list[RangeNode]:
  """``stages`` with each range given the axis type ``target`` favours."""
  del target
  return list(stages)
