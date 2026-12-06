"""Native C compiler discovery, JIT cache location, and the toolchain diagnostics report.

Scaly's normal Python workflow is controlled by a small set of environment variables, registered
in ``utils/env.py``. Solver library and header discovery lives in ``solvers/paths.py``; this
module reads it for the report and nothing else depends on that direction.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import shlex
import subprocess
import sys
import tempfile
from functools import lru_cache
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..solvers.paths import SolverLibraryError, backend_compile_flags, solver_discoverable, solver_loadable, solver_paths
from ..utils.env import env_bool, env_path


@dataclass(frozen=True, slots=True)
class Compiler:
  """The command the JIT runs as its C compiler, and the setting that supplied it."""

  command: tuple[str, ...]
  source: str


AVX512 = env_bool("SCALY_AVX512")
"""Whether ``native`` x86-64 builds may use AVX-512, read once when scaly is imported.

Off by default for correctness: on Zen 4, a VEX load into one half of a register xmm16 to xmm31,
which GCC emits for ordinary scalar code once AVX-512 is enabled, sometimes merges the wrong half.
"""

_ZIG_AVX512 = (
  "-avx512bf16-avx512bitalg-avx512bw-avx512cd-avx512dq-avx512er-avx512f-avx512fp16-avx512ifma-avx512pf"
  "-avx512vbmi-avx512vbmi2-avx512vl-avx512vnni-avx512vp2intersect-avx512vpopcntdq-avx10_1-avx10_2-amx_avx512"
)
"""zig cc ignores ``-mno-avx512f`` and keeps any feature that implies AVX-512F, so it loses them all."""

CPU_LEVELS = ("generic", "native", "x86-64-v3", "x86-64-v4", "apple-m4")
type CpuLevel = Literal["generic", "native", "x86-64-v3", "x86-64-v4", "apple-m4"]
type LaneCount = Literal["auto"] | Literal[1, 2, 4, 8]
type CDialect = Literal["gnu", "c"]
type VectorLibm = Literal["none", "glibc"]


def _arm() -> bool:
  return platform.machine().lower() in ("arm64", "aarch64")


@dataclass(frozen=True, slots=True)
class BuildRecipe:
  """CPU baseline, render policy, and compiler flags for one generated module."""

  cpu: CpuLevel = "generic"
  lanes: LaneCount = "auto"
  dialect: CDialect = "gnu"
  vector_libm: VectorLibm = "none"
  reciprocal: bool = False
  frame_budget: int = 65536

  def __post_init__(self) -> None:
    if type(self.frame_budget) is not int or self.frame_budget < 0:
      raise ValueError("frame_budget must be a nonnegative integer of bytes")
    if self.cpu not in CPU_LEVELS:
      raise ValueError(f"cpu must be one of {CPU_LEVELS}, got {self.cpu!r}")
    if self.lanes != "auto" and (type(self.lanes) is not int or self.lanes not in (1, 2, 4, 8)):
      raise ValueError("lanes must be 'auto', 1, 2, 4, or 8")
    if self.dialect not in ("gnu", "c"):
      raise ValueError("dialect must be 'gnu' or 'c'")
    if self.vector_libm not in ("none", "glibc"):
      raise ValueError("vector_libm must be 'none' or 'glibc'")
    if self.dialect == "c" and self.vector_libm != "none":
      raise ValueError("vector_libm='glibc' requires dialect='gnu'")

  @property
  def cpu_flags(self) -> tuple[str, ...]:
    """Target flags shared by GCC and Clang for the selected CPU baseline."""
    if self.cpu == "native":
      if _arm():
        return ("-mcpu=native",)
      return ("-march=native",) if AVX512 else ("-march=x86-64-v3", "-mtune=native") if _avx10_host() else ("-march=native", "-mno-avx512f")
    return {
      "generic": (),
      "x86-64-v3": ("-march=x86-64-v3",),
      "x86-64-v4": ("-march=x86-64-v4",),
      "apple-m4": ("-mcpu=apple-m4",),
    }[self.cpu]

  @property
  def link_flags(self) -> tuple[str, ...]:
    """Additional libraries required by the selected math implementation."""
    return ("-lmvec",) if self.vector_libm == "glibc" else ()

  def comment(self, source_name: str) -> str:
    """Describe the CPU contract and exact object-build commands for generated source."""
    baseline = "host-local native CPU" if self.cpu == "native" else self.cpu
    libc = "glibc x86-64; tanh requires glibc >= 2.35" if self.vector_libm == "glibc" else "scalar libm"
    flags = ("-O3", *self.cpu_flags, "-fno-math-errno")
    veclib = ("-fveclib=libmvec",) if self.vector_libm == "glibc" else ()
    commands = [shlex.join(("gcc", *flags, "-c", source_name)), shlex.join(("clang", *flags, *veclib, "-c", source_name))]
    return "\n".join(
      (
        "/* Scaly build recipe",
        f" * CPU baseline: {baseline}",
        f" * lanes={self.lanes}, dialect={self.dialect}, vector_libm={self.vector_libm}, reciprocal={self.reciprocal}, frame_budget={self.frame_budget}",
        f" * Math library: {libc}",
        *(f" * {command}" for command in commands),
        " * Link with: " + " ".join((*self.link_flags, "-lm")),
        " */",
        "",
      )
    )


_AVX10_PROBE = "#include <cpuid.h>\nint main(void) { unsigned a, b, c, d; return !(__get_cpuid_count(7, 1, &a, &b, &c, &d) && d >> 19 & 1); }\n"
"""Exits 0 when CPUID leaf 7, subleaf 1 sets the AVX10 bit, EDX bit 19."""


@lru_cache(maxsize=1)
def _avx10_host() -> bool:
  """Whether this x86-64 CPU has AVX10, read by a CPUID program that the default C compiler builds.

  ``-mno-avx512f`` cannot remove the AVX-512 that AVX10 brings: GCC 14 and 15 and Clang keep it,
  GCC 14.3 and 15 warn about the ``-mavx10.1`` that ``-march=native`` adds, and Clang about the
  features left. The program asks the CPU, so a compiler too old to know AVX10 still finds it.
  """
  if (compiler := find_c_compiler()) is None:
    return False
  with tempfile.TemporaryDirectory() as tmp:
    probe = str(Path(tmp) / "avx10.exe")
    try:
      subprocess.run([*compiler.command, "-x", "c", "-", "-o", probe], input=_AVX10_PROBE, text=True, capture_output=True, check=True)
      return subprocess.run([probe], capture_output=True).returncode == 0
    except (OSError, subprocess.CalledProcessError):
      return False


def _native_macros(command: tuple[str, ...]) -> str:
  """The compiler's predefined macros for the native CPU: its target features and its version."""
  return subprocess.run(
    [*command, *BuildRecipe(cpu="native").cpu_flags, *((_zig_cpu(),) if _is_zig(command) and not _arm() else ()), "-dM", "-E", "-x", "c", "-"],
    input="",
    text=True,
    capture_output=True,
    check=True,
  ).stdout


@lru_cache(maxsize=8)
def native_recipe(command: tuple[str, ...]) -> BuildRecipe:
  """Resolve fixed host lanes and the available native math library for JIT compilation."""
  macros = {
    parts[1]: parts[2] if len(parts) > 2 else "" for line in _native_macros(command).splitlines() if (parts := line.split())[:1] == ["#define"]
  }
  sve256 = macros.get("__ARM_FEATURE_SVE_BITS", "0").isdigit() and int(macros.get("__ARM_FEATURE_SVE_BITS", "0")) >= 256
  lanes = 8 if "__AVX512F__" in macros else 4 if "__AVX__" in macros or sve256 else 2 if {"__SSE2__", "__aarch64__"} & macros.keys() else 1
  libc, version = platform.libc_ver()
  version_parts = tuple(int(part) for part in version.split(".")[:2]) if version and all(p.isdigit() for p in version.split(".")[:2]) else ()
  vector_libm = "glibc" if "__x86_64__" in macros and libc == "glibc" and version_parts >= (2, 35) and lanes > 1 else "none"
  return BuildRecipe(cpu="native", lanes=lanes, vector_libm=vector_libm)


def _is_zig(command: tuple[str, ...]) -> bool:
  return Path(command[0]).stem == "zig"


def _zig_cpu() -> str:
  """zig cc's native x86-64 CPU: it ignores ``-m`` feature flags and takes features in ``-mcpu`` instead."""
  return "-mcpu=native+prefer_no_gather+prefer_no_scatter" + ("" if AVX512 else _ZIG_AVX512)


@lru_cache(maxsize=8)
def no_gather_flags(command: tuple[str, ...]) -> tuple[str, ...]:
  """Flags that stop a Clang-family compiler from vectorizing strided loads into x86 gathers.

  LLVM turns the generated matrix-vector loops into AVX-512 gathers, which made closed-loop function
  evaluation up to 1.5x slower than gcc's scalar loops on Zen 4. ``zig cc`` ignores ``-mno-gather``
  and takes the tuning as CPU features instead, with AVX-512 removed unless ``SCALY_AVX512`` is set;
  a clang too old for the flags gets none.
  """
  macros = _native_macros(command)
  if "__clang__" not in macros or "__x86_64__" not in macros:
    return ()
  if _is_zig(command):
    return (_zig_cpu(),)
  flags = ("-mno-gather", "-mno-scatter")
  return flags if subprocess.run([*command, *flags, "-E", "-x", "c", "-"], input="", capture_output=True).returncode == 0 else ()


@lru_cache(maxsize=8)
def vector_libm_flags(command: tuple[str, ...], vector_libm: VectorLibm) -> tuple[str, ...]:
  """Clang's ``-fveclib=libmvec`` under glibc vector math, so LLVM vectorizes scalar math loops into libmvec calls.

  GCC has no such flag; it reaches libmvec only through the explicit vector calls Scaly emits.
  """
  return ("-fveclib=libmvec",) if vector_libm == "glibc" and "__clang__" in _native_macros(command) else ()


def compiler_fingerprint(command: tuple[str, ...]) -> str:
  """Hash what decides the machine code ``command`` emits on this host, for the JIT cache key.

  Covers the command, its executable's real path, size and modification time, its ``--version``
  output, and its native target macros, so a wrapper, a patched compiler at the same path or another
  CPU misses the cache. The compiler runs again only when its executable changes.
  """
  executable = Path(shutil.which(command[0]) or command[0]).resolve()
  stat = executable.stat()
  return _executable_fingerprint(command, str(executable), stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=8)
def _executable_fingerprint(command: tuple[str, ...], executable: str, size: int, mtime_ns: int) -> str:
  version = subprocess.run([*command, "--version"], text=True, capture_output=True, check=True).stdout
  parts = [command, executable, size, mtime_ns, version, _native_macros(command)]
  return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def cache_root() -> Path:
  """Return ``SCALY_CACHE_DIR``, else ``$XDG_CACHE_HOME/scaly/jit``, else ``~/.cache/scaly/jit``.

  Windows returns an absolute extended path so deeply nested caches work beyond the legacy path limit.
  """
  override = env_path("SCALY_CACHE_DIR")
  xdg = env_path("XDG_CACHE_HOME")
  base = xdg if xdg is not None else Path.home() / ".cache"
  root = override if override is not None else base / "scaly" / "jit"
  if sys.platform == "win32":
    # Repeated benchmark runs nest the cache deeply enough to exceed legacy MAX_PATH.
    path = str(root.resolve())
    if not path.startswith("\\\\?\\"):
      path = "\\\\?\\UNC\\" + path[2:] if path.startswith("\\\\") else "\\\\?\\" + path
    return Path(path)
  return root


def _zig_bin_executable() -> str | None:
  """The ``zig`` executable the ``zig-bin`` distribution installed, read from its ``RECORD``."""
  try:
    dist = importlib.metadata.distribution("zig-bin")
  except importlib.metadata.PackageNotFoundError:
    return None
  for path, *_ in csv.reader((dist.read_text("RECORD") or "").splitlines()):
    if path.endswith(("bin/zig", "Scripts/zig.exe")):
      return shutil.which(os.path.normpath(str(dist.locate_file(path))))
  return None


def _command(value: str) -> tuple[str, ...] | None:
  """Resolve a compiler setting: an executable name or path, or a command with arguments such as ``zig cc``."""
  if (found := shutil.which(value)) is not None:
    return (found,)
  command = [part.strip('"') for part in shlex.split(value, posix=sys.platform != "win32")]
  found = shutil.which(command[0]) if command else None
  return (found, *command[1:]) if found is not None else None


def find_c_compiler() -> Compiler | None:
  """Find the C compiler the JIT uses: ``SCALY_CC``, else ``zig cc`` from the ``zig-bin`` package, else ``CC``, else ``cc`` on ``PATH``.

  Returns the compiler command and which of those settings supplied it, or ``None`` if nothing is found.
  """
  if override := os.environ.get("SCALY_CC"):
    command = _command(override)
    return Compiler(command, "SCALY_CC") if command is not None else None
  if (zig := _zig_bin_executable()) is not None:
    return Compiler((zig, "cc"), "zig-bin")
  if override := os.environ.get("CC"):
    command = _command(override)
    return Compiler(command, "CC") if command is not None else None
  found = shutil.which("cc")
  return Compiler((found,), "PATH") if found is not None else None


def _format_report() -> str:
  paths = solver_paths(required=False)
  compiler = find_c_compiler()
  lines = ["Scaly native toolchain", f"  cache root: {cache_root()}"]
  lines.append(f"  cc: {shlex.join(compiler.command)} ({compiler.source})" if compiler is not None else "  cc: <missing>")
  if compiler is not None:
    lines.extend(("  native build recipe:", native_recipe(compiler.command).comment("module.c").rstrip()))
  lines += [
    f"  solver source: {paths.source}",
    f"  include dirs: {', '.join(str(p) for p in paths.include_dirs) or '<none>'}",
    f"  lib dirs: {', '.join(str(p) for p in paths.lib_dirs) or '<none>'}",
  ]
  for name in sorted(paths.loads):
    lines += [
      f"  {name}: {paths.loads[name] or '<missing>'}",
      f"  {name} discoverable: {solver_discoverable(name)}",
      f"  {name} loadable: {solver_loadable(name)}",
    ]
  try:
    lines.append("  native solver consumer flags: " + " ".join(backend_compile_flags(tuple(sorted(paths.loads)))))
  except SolverLibraryError as exc:
    lines.append("  native solver consumer flags: <unavailable>")
    lines.append("  reason: " + str(exc).splitlines()[0])
  return "\n".join(lines)


def main() -> None:
  print(_format_report())


@dataclass(frozen=True, slots=True)
class LinkedLibrary:
  """A named dependency resolved for one compiler, with its content identity and linker flags."""

  name: str
  path: str
  identity: str
  flags: tuple[str, ...]


@lru_cache(maxsize=128)
def _library_content(path: str, size: int, mtime_ns: int) -> str:
  with open(path, "rb") as stream:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve_library(name: str, command: tuple[str, ...]) -> LinkedLibrary:
  """Resolve a library name through the selected compiler's search path, including macOS SDK stubs."""
  import ctypes.util

  found = ctypes.util.find_library(name)
  candidates = tuple(dict.fromkeys(filter(None, (found, f"lib{name}.so", f"lib{name}.dylib", f"lib{name}.dll.a", f"{name}.lib", f"lib{name}.a"))))
  search_dirs = [Path(part[2:]) for part in command if part.startswith("-L") and len(part) > 2]
  search_dirs += [Path(command[i + 1]) for i, part in enumerate(command[:-1]) if part == "-L"]
  explicit = [directory / candidate for directory in search_dirs for candidate in candidates if not Path(candidate).is_absolute()]
  for candidate in (*explicit, *candidates):
    path = Path(candidate)
    if not path.is_absolute() or not path.is_file():
      reported = subprocess.run([*command, f"-print-file-name={candidate}"], text=True, capture_output=True, check=True).stdout.strip()
      path = Path(reported) if reported else path
    if path.is_file():
      path = path.resolve()
      stat = path.stat()
      identity = _library_content(str(path), stat.st_size, stat.st_mtime_ns)
      return LinkedLibrary(
        name,
        str(path),
        identity,
        (path.as_posix(), *((f"-Wl,-rpath,{path.parent.as_posix()}",) if sys.platform != "win32" and path.suffix != ".a" else ())),
      )
  if sys.platform == "darwin":
    sdk = subprocess.run(["xcrun", "--show-sdk-path"], capture_output=True, text=True, check=True).stdout.strip()
    path = Path(sdk) / "usr" / "lib" / f"lib{name}.tbd"
    if path.is_file():
      stat = path.stat()
      identity = _library_content(str(path), stat.st_size, stat.st_mtime_ns)
      return LinkedLibrary(name, str(path), identity, (f"-l{name}",))
  raise FileNotFoundError(f"C toolchain cannot resolve library {name!r}")


def directory_fingerprint(directory: Path) -> bytes:
  """Hash the names and contents of readable native files, following links without revisiting ancestors."""
  h = hashlib.sha256(os.fsencode(directory) + b"\0")
  for root, subdirs, files in os.walk(directory, followlinks=True):
    root_path = Path(root)
    ancestors = {(directory / parent).resolve() for parent in root_path.relative_to(directory).parents}
    ancestors.add(root_path.resolve())
    subdirs[:] = sorted(name for name in subdirs if (root_path / name).resolve() not in ancestors)
    for filename in sorted(files):
      path = root_path / filename
      if not path.is_file():
        continue
      h.update(os.fsencode(path.relative_to(directory)))
      h.update(b"\0")
      try:
        with path.open("rb") as stream:
          h.update(b"\1" + hashlib.file_digest(stream, "sha256").digest())
      except PermissionError:
        h.update(b"\0")
  return h.digest()


if __name__ == "__main__":
  main()
