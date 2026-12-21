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


def _probe_thresholds_enabled() -> bool:
  return env_bool("SCALY_EXP_PROBE_THRESHOLDS")


def _local_carries_enabled() -> bool:
  return env_bool("SCALY_EXP_LOCAL_CARRIES")


def _local_carry_lanes() -> int:
  """Lane limit shared by local scan carries and scan producer fusion."""
  return int(os.environ.get("SCALY_EXP_LOCAL_CARRY_LANES") or "8")


def _guard_identity_copies_enabled() -> bool:
  return env_bool("SCALY_EXP_GUARD_IDENTITY_COPIES")


def _fuse_clip_dual_enabled() -> bool:
  """Opt in to fusion for callers with disjoint external input, output and workspace buffers."""
  return env_bool("SCALY_EXP_FUSE_CLIP_DUAL")


def _share_across_fills_enabled() -> bool:
  return env_bool("SCALY_EXP_SHARE_ACROSS_FILLS")


def _guard_producers_enabled() -> bool:
  return env_bool("SCALY_EXP_GUARD_PRODUCERS")


def _fuse_into_scans_enabled() -> bool:
  """Opt in to scan fusion for callers with disjoint external input, output and workspace buffers."""
  return env_bool("SCALY_EXP_FUSE_INTO_SCANS")


def _vector_extrema_enabled() -> bool:
  return env_bool("SCALY_EXP_VECTOR_EXTREMA")


def _extrema_no_unroll_mode() -> Literal["1", "short-inner"] | None:
  if not _vector_extrema_enabled():
    return None
  name = "SCALY_EXP_EXTREMA_NO_UNROLL"
  if (env(name) or "").strip().lower() == "short-inner":
    return "short-inner"
  return "1" if env_bool(name) else None


def _shift_scan_consumers_mode() -> Literal["1", "unroll2"] | None:
  if not _fuse_into_scans_enabled():
    return None
  name = "SCALY_EXP_SHIFT_SCAN_CONSUMERS"
  if (env(name) or "").strip().lower() == "unroll2":
    return "unroll2"
  return "1" if env_bool(name) else None


def _guard_ratio_min_enabled() -> bool:
  return env_bool("SCALY_EXP_GUARD_RATIO_MIN")


def _demanded_coords_enabled() -> bool:
  return env_bool("SCALY_EXP_DEMANDED_COORDS")


def _split_static_pieces_enabled() -> bool:
  return env_bool("SCALY_EXP_SPLIT_STATIC_PIECES")


def _restrict_internal_level() -> Literal["1", "public"] | None:
  name = "SCALY_EXP_RESTRICT_INTERNAL"
  if (env(name) or "").strip().lower() == "public":
    return "public"
  return "1" if env_bool(name) else None


def _sink_partial_stores_enabled() -> bool:
  return env_bool("SCALY_EXP_SINK_PARTIAL_STORES")


def _unswitch_selects_enabled() -> bool:
  return env_bool("SCALY_EXP_UNSWITCH_SELECTS")


def _drop_dead_fills_enabled() -> bool:
  return env_bool("SCALY_EXP_DROP_DEAD_FILLS")


def _tile_outputs_enabled() -> bool:
  return env_bool("SCALY_EXP_TILE_OUTPUTS")


def _demanded_coords_vector_enabled() -> bool:
  return env_bool("SCALY_EXP_DEMANDED_COORDS_VECTOR")


def shared_lib_ext() -> str:
  if sys.platform == "darwin":
    return ".dylib"
  if sys.platform == "win32":
    return ".dll"
  return ".so"


def shared_lib_flag() -> str:
  return "-dynamiclib" if sys.platform == "darwin" else "-shared"
