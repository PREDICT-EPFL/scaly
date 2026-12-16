from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import subprocess
from typing import TypedDict

from benchmarks.harness import NATIVE_CFLAGS, compiler_version, gbench, math_flags, vector_libm


def _run(args: list[str], root: Path) -> str:
  return subprocess.run(args, cwd=root, check=True, text=True, capture_output=True).stdout.strip()


class CpuSettings(TypedDict):
  """Frequency policies, boost state and the process's CPU affinity."""

  policies: dict[str, dict[str, str]]
  boost_enabled: bool | None
  affinity: list[int] | None


def cpu_settings(root: Path = Path("/sys/devices/system/cpu")) -> CpuSettings:
  """Read frequency policy and boost settings for reproducible timings."""
  policies = {}
  for policy in sorted((root / "cpufreq").glob("policy*")):
    policies[policy.name] = {
      name: (policy / name).read_text().strip()
      for name in ("scaling_driver", "scaling_governor", "energy_performance_preference", "scaling_min_freq", "scaling_max_freq")
      if (policy / name).exists()
    }
  boost = root / "cpufreq/boost"
  no_turbo = root / "intel_pstate/no_turbo"
  enabled = bool(int(boost.read_text())) if boost.exists() else (not bool(int(no_turbo.read_text())) if no_turbo.exists() else None)
  return {"policies": policies, "boost_enabled": enabled, "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}


def require_headline_settings(expected_boost: bool) -> CpuSettings:
  """Reject headline timings without the requested frequency policy."""
  settings = cpu_settings()
  policies = settings["policies"]
  if not policies:
    raise RuntimeError("--headline requires Linux cpufreq controls; on macOS or unsupported hosts, run without --headline")
  if any(policy.get("scaling_governor") != "performance" for policy in policies.values()):
    raise RuntimeError("headline runs require the performance governor on every CPU policy")
  if settings["boost_enabled"] != expected_boost:
    raise RuntimeError(f"headline runs require boost {'enabled' if expected_boost else 'disabled'}")
  return settings


def collect(root: Path, compiler: str | tuple[str, ...], cli_args: list[str]) -> dict[str, object]:
  command = (compiler,) if isinstance(compiler, str) else compiler
  try:
    commit = _run(["git", "rev-parse", "HEAD"], root)
    dirty = bool(_run(["git", "status", "--porcelain"], root))
  except (FileNotFoundError, subprocess.CalledProcessError):
    commit, dirty = "unknown", None
  try:
    cxx_version = compiler_version(*command)
  except (FileNotFoundError, subprocess.CalledProcessError, IndexError):
    cxx_version = "unknown"
  try:
    casadi_version = importlib.metadata.version("casadi")
  except importlib.metadata.PackageNotFoundError:
    casadi_version = "not installed"
  cxx_math = math_flags(*command)
  cc = gbench.c_compiler()
  return {
    "git_commit": commit,
    "git_dirty": dirty,
    "scaly_version": importlib.metadata.version("scaly"),
    "casadi_version": casadi_version,
    "compiler": cxx_version,
    "compiler_commands": {
      "kernel": {"compiler": cc, "version": compiler_version(*cc), "cflags": gbench.kernel_flags()},
      "sweep": {"compiler": compiler, "cflags": ["-O3", *NATIVE_CFLAGS, *cxx_math[0], "-std=c++17"], "math_libs": [*cxx_math[1], "-lm"]},
    },
    "vector_libm": vector_libm(),
    "glibc": platform.libc_ver(),
    "native_cflags": list(NATIVE_CFLAGS),
    "scaly_vector_libm_override": os.environ.get("SCALY_VECTOR_LIBM"),
    "platform": platform.platform(),
    "cpu_settings": cpu_settings(),
    "compilation_caches": {"SCALY_CACHE_DIR": "scaly-cache under each cell directory (empty at start)"},
    "python_version": platform.python_version(),
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "cli_args": cli_args,
  }


def write(path: Path, data: dict[str, object]) -> Path:
  sidecar = Path(f"{path}.provenance.json")
  sidecar.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
  return sidecar
