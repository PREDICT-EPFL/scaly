"""Process environment and platform facts scaly reads.

A leaf: it imports nothing from scaly, so the pieces that need an environment variable or a
shared-library suffix — AD, solver-library discovery, the JIT — can share one definition without
depending on each other.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Literal


LOADED_AT_NS = time.time_ns()
"""When this process loaded scaly: a source file changed since may not be the code it runs."""


class ToolchainError(RuntimeError):
  """Raised when native compiler/header/library discovery fails."""


def env(name: str, default: str | None = None) -> str | None:
  return os.environ.get(name, default)


def env_bool(name: str, default: bool = False) -> bool:
  raw = os.environ.get(name)
  if raw is None or raw == "":
    return default
  val = raw.strip().lower()
  if val in {"1", "true", "yes", "on"}:
    return True
  if val in {"0", "false", "no", "off"}:
    return False
  raise ToolchainError(f"{name} must be a boolean (1/0, true/false, yes/no, on/off), got {raw!r}")


def env_path(name: str) -> Path | None:
  raw = os.environ.get(name)
  return Path(raw).expanduser() if raw else None


def _experiment_int(suffix: str, default: int, minimum: int = 0, maximum: int | None = None) -> int:
  name = f"SCALY_EXP_{suffix}"
  raw = env(name)
  try:
    value = int(raw) if raw else default
    if value >= minimum and (maximum is None or value <= maximum):
      return value
  except ValueError:
    pass
  interval = f"{minimum} to {maximum}" if maximum is not None else f"at least {minimum}"
  raise ToolchainError(f"{name} must be an integer ({interval}), got {raw!r}")


def _probe_parameters() -> tuple[int, int]:
  return _experiment_int("PROBE_COUNT", 2, maximum=2), _experiment_int("PROBE_MIN_LENGTH", 8)


def _scan_fusion_live_values() -> int:
  return _experiment_int("SCAN_FUSION_LIVE_VALUES", 16)


def _assume_disjoint_arguments_enabled() -> bool:
  """Allow fusion to use the generated entry points' buffer separation contract."""
  return env_bool("SCALY_EXP_ASSUME_DISJOINT_ARGUMENTS", default=True)


def _identity_copy_min_size() -> int:
  return _experiment_int("IDENTITY_COPY_MIN_SIZE", 16)


def _extrema_short_axis_bound() -> int:
  return _experiment_int("EXTREMA_SHORT_AXIS_BOUND", 8)


def _unswitch_max_nodes() -> int:
  return _experiment_int("UNSWITCH_MAX_NODES", 96)


def _output_tile_width() -> int:
  return _experiment_int("OUTPUT_TILE_WIDTH", 4, minimum=1)


def _cholesky_column_tile_width() -> int:
  if not env_bool("SCALY_EXP_TILE_CHOLESKY_COLUMN"):
    return 1
  return _experiment_int("CHOLESKY_COLUMN_TILE_WIDTH", 4, minimum=1, maximum=8)


def _sink_partial_max_lanes() -> int:
  return _experiment_int("SINK_PARTIAL_MAX_LANES", 8)


def _sink_partial_max_operand_bytes() -> int:
  return _experiment_int("SINK_PARTIAL_MAX_OPERAND_BYTES", 40_960)


def _demand_max_coords() -> int:
  return _experiment_int("DEMAND_MAX_COORDS", 8192)


def _demand_max_rounds() -> int:
  return _experiment_int("DEMAND_MAX_ROUNDS", 4)


def _demand_max_visits(vector: bool) -> int:
  return _experiment_int("DEMAND_MAX_VECTOR_VISITS", 150_000) if vector else _experiment_int("DEMAND_MAX_VISITS", 80_000)


def _demand_max_expressions() -> int:
  return _experiment_int("DEMAND_MAX_EXPRESSIONS", 1_000_000)


def _static_pieces_limits() -> tuple[int, int, int, int, int, int, int]:
  return (
    _experiment_int("STATIC_PIECES_MAX_TRIPS", 256),
    _experiment_int("STATIC_PIECES_MAX_BOX", 4096),
    _experiment_int("STATIC_PIECES_MAX_PIECES", 8),
    _experiment_int("STATIC_PIECES_MAX_BODY", 768),
    _experiment_int("STATIC_PIECES_MAX_GROWTH", 224),
    _experiment_int("STATIC_PIECES_MAX_PROC_GROWTH", 576),
    _experiment_int("STATIC_PIECES_MAX_PERIOD", 32),
  )


def _probe_thresholds_enabled() -> bool:
  return env_bool("SCALY_EXP_PROBE_THRESHOLDS", default=True)


def _local_carries_enabled() -> bool:
  return env_bool("SCALY_EXP_LOCAL_CARRIES", default=True)


def _local_carry_lanes() -> int:
  """Lane limit shared by local scan carries and scan producer fusion."""
  return _experiment_int("LOCAL_CARRY_LANES", 8)


def _guard_identity_copies_enabled() -> bool:
  return env_bool("SCALY_EXP_GUARD_IDENTITY_COPIES", default=True)


def _fuse_clip_dual_enabled() -> bool:
  return env_bool("SCALY_EXP_FUSE_CLIP_DUAL", default=True)


def _share_across_fills_enabled() -> bool:
  return env_bool("SCALY_EXP_SHARE_ACROSS_FILLS", default=True)


def _guard_producers_enabled() -> bool:
  return env_bool("SCALY_EXP_GUARD_PRODUCERS", default=True)


def _fuse_into_scans_enabled() -> bool:
  return env_bool("SCALY_EXP_FUSE_INTO_SCANS", default=True)


def _vector_extrema_enabled() -> bool:
  return env_bool("SCALY_EXP_VECTOR_EXTREMA", default=True)


def _extrema_no_unroll_mode() -> Literal["1", "short-inner", "long-only"] | None:
  if not _vector_extrema_enabled():
    return None
  name = "SCALY_EXP_EXTREMA_NO_UNROLL"
  mode = (env(name) or "long-only").strip().lower()
  if mode in ("short-inner", "long-only"):
    return mode
  return "1" if env_bool(name) else None


def _shift_scan_consumers_mode() -> Literal["1", "unroll2"] | None:
  if not _fuse_into_scans_enabled():
    return None
  name = "SCALY_EXP_SHIFT_SCAN_CONSUMERS"
  if (env(name) or "").strip().lower() == "unroll2":
    return "unroll2"
  return "1" if env_bool(name, default=True) else None


def _guard_ratio_min_enabled() -> bool:
  return env_bool("SCALY_EXP_GUARD_RATIO_MIN", default=True)


def _demanded_coords_enabled() -> bool:
  return env_bool("SCALY_EXP_DEMANDED_COORDS", default=True)


def _split_static_pieces_enabled() -> bool:
  return env_bool("SCALY_EXP_SPLIT_STATIC_PIECES", default=True)


def _restrict_internal_level() -> Literal["1", "public"] | None:
  name = "SCALY_EXP_RESTRICT_INTERNAL"
  if (env(name) or "").strip().lower() == "public":
    return "public"
  return "1" if env_bool(name, default=True) else None


def _sink_partial_stores_enabled() -> bool:
  return env_bool("SCALY_EXP_SINK_PARTIAL_STORES", default=True)


def _unswitch_selects_enabled() -> bool:
  return env_bool("SCALY_EXP_UNSWITCH_SELECTS", default=True)


def _drop_dead_fills_enabled() -> bool:
  return env_bool("SCALY_EXP_DROP_DEAD_FILLS", default=True)


def _tile_outputs_enabled() -> bool:
  return env_bool("SCALY_EXP_TILE_OUTPUTS", default=True)


def _demanded_coords_vector_enabled() -> bool:
  return env_bool("SCALY_EXP_DEMANDED_COORDS_VECTOR", default=True)


def _compiler_experiment_key() -> tuple[tuple[str, tuple[int | bool | str, ...]], ...]:
  """The enabled experiments and their active settings, for the JIT and its in-process memo."""
  settings: list[tuple[str, tuple[int | bool | str, ...]]] = []
  local, scan, clip = _local_carries_enabled(), _fuse_into_scans_enabled(), _fuse_clip_dual_enabled()
  scalar_demand, vector_demand = _demanded_coords_enabled(), _demanded_coords_vector_enabled()
  dead_fills = _drop_dead_fills_enabled()
  for name, enabled in (
    ("local-carries", local),
    ("fuse-clip-dual", clip),
    ("share-across-fills", _share_across_fills_enabled()),
    ("guard-producers", _guard_producers_enabled()),
    ("vector-extrema", _vector_extrema_enabled()),
    ("guard-ratio-min", _guard_ratio_min_enabled()),
    ("demanded-coords", scalar_demand),
    ("demanded-coords-vector", vector_demand),
    ("drop-dead-fills", dead_fills),
  ):
    if enabled:
      settings.append((name, ()))
  if _probe_thresholds_enabled():
    settings.append(("probe-thresholds", _probe_parameters()))
  if local or scan:
    settings.append(("local-carry-lanes", (_local_carry_lanes(),)))
  if _guard_identity_copies_enabled():
    settings.append(("guard-identity-copies", (_identity_copy_min_size(),)))
  if scan:
    settings.append(("fuse-into-scans", (_scan_fusion_live_values(),)))
  if scan or clip:
    settings.append(("assume-disjoint-arguments", (_assume_disjoint_arguments_enabled(),)))
  if mode := _extrema_no_unroll_mode():
    bound = () if mode == "1" else (_extrema_short_axis_bound(),)
    settings.append(("extrema-no-unroll", (mode, *bound)))
  if shift := _shift_scan_consumers_mode():
    settings.append(("shift-scan-consumers", (shift,)))
  if scalar_demand or vector_demand or dead_fills:
    settings.append(("demand-budget", (_demand_max_coords(), _demand_max_visits(vector_demand), _demand_max_expressions())))
  if scalar_demand or vector_demand:
    settings.append(("demand-rounds", (_demand_max_rounds(),)))
    if vector_demand and dead_fills:
      settings.append(("dead-fill-visits", (_demand_max_visits(False),)))
  if _split_static_pieces_enabled():
    settings.append(("split-static-pieces", _static_pieces_limits()))
  if restrict := _restrict_internal_level():
    settings.append(("restrict-internal", (restrict,)))
  if _sink_partial_stores_enabled():
    settings.append(("sink-partial-stores", (_sink_partial_max_lanes(), _sink_partial_max_operand_bytes())))
  if _unswitch_selects_enabled():
    settings.append(("unswitch-selects", (_unswitch_max_nodes(),)))
  if _tile_outputs_enabled():
    settings.append(("tile-outputs", (_output_tile_width(),)))
  if (width := _cholesky_column_tile_width()) > 1:
    settings.append(("tile-cholesky-column", (width,)))
  return tuple(settings)


def shared_lib_ext() -> str:
  if sys.platform == "darwin":
    return ".dylib"
  if sys.platform == "win32":
    return ".dll"
  return ".so"


def shared_lib_flag() -> str:
  return "-dynamiclib" if sys.platform == "darwin" else "-shared"
