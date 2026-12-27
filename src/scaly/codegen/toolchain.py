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
from ..utils.env import env, env_bool, env_path


@dataclass(frozen=True, slots=True)
class Compiler:
  """The command the JIT runs as its C compiler, and the setting that supplied it."""

  command: tuple[str, ...]
  source: str


def _avx512_env() -> bool | None:
  """Read ``SCALY_AVX512`` as a tri-state override: True, False, or None for the CPUID policy."""
  return env_bool("SCALY_AVX512") if env("SCALY_AVX512") else None


AVX512: bool | None = _avx512_env()
"""Override for native x86-64 AVX-512, read once when scaly is imported.

``None`` (default) enables AVX-512 only on allowlisted non-emulated processors with native 512-bit
execution, keeping it off on AMD Zen 4 (where GCC's AVX-512 code computed wrong values because a
half-register load into xmm16 to xmm31 can merge the wrong half), processors that split 512-bit
operations across 256-bit units, Intel chips that reduce clock speed under 512-bit code, and QEMU
TCG software emulation. ``True`` forces it on; ``False`` forces it off everywhere.
"""

_ZIG_AVX512 = (
  "-avx512bf16-avx512bitalg-avx512bw-avx512cd-avx512dq-avx512er-avx512f-avx512fp16-avx512ifma-avx512pf"
  "-avx512vbmi-avx512vbmi2-avx512vl-avx512vnni-avx512vp2intersect-avx512vpopcntdq-avx10_1-avx10_2-amx_avx512"
)
"""zig cc ignores ``-mno-avx512f`` and keeps any feature that implies AVX-512F, so it loses them all."""

CPU_LEVELS = ("generic", "native", "x86-64-v3", "x86-64-v4", "apple-m4")
type CpuLevel = Literal["generic", "native", "x86-64-v3", "x86-64-v4", "apple-m4"]
type VectorWidth = Literal["auto"] | Literal[1, 2, 4, 8]
type CDialect = Literal["gnu", "c"]
type VectorLibm = Literal["none", "glibc"]


def _arm() -> bool:
  return platform.machine().lower() in ("arm64", "aarch64")


@dataclass(frozen=True, slots=True)
class BuildRecipe:
  """CPU baseline, render policy, and compiler flags for one generated module."""

  cpu: CpuLevel = "generic"
  vector_width: VectorWidth = "auto"
  dialect: CDialect = "gnu"
  vector_libm: VectorLibm = "none"
  reciprocal: bool = False
  frame_budget: int = 65536

  def __post_init__(self) -> None:
    if type(self.frame_budget) is not int or self.frame_budget < 0:
      raise ValueError("frame_budget must be a nonnegative integer of bytes")
    if self.cpu not in CPU_LEVELS:
      raise ValueError(f"cpu must be one of {CPU_LEVELS}, got {self.cpu!r}")
    if self.vector_width != "auto" and (type(self.vector_width) is not int or self.vector_width not in (1, 2, 4, 8)):
      raise ValueError("vector_width must be 'auto', 1, 2, 4, or 8")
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
      cpu = _host_cpu()
      # On AVX10 hosts, -mno-avx512f cannot remove AVX10's AVX-512 and GCC 14.3/15 warn on the
      # -mavx10.1 that -march=native adds, so use an explicit baseline with -mtune=native when the
      # OS has enabled the corresponding XCR0 register state.
      if _use_avx512():
        return ("-march=x86-64-v4", "-mtune=native") if cpu is not None and cpu.avx10_512 and cpu.os_avx512 else ("-march=native",)
      return ("-march=x86-64-v3", "-mtune=native") if cpu is not None and cpu.avx10 and cpu.os_avx else ("-march=native", "-mno-avx512f")
    return {
      "generic": (),
      "x86-64-v3": ("-march=x86-64-v3",),
      "x86-64-v4": ("-march=x86-64-v4",),
      "apple-m4": ("-mcpu=apple-m4",),
    }[self.cpu]

  @property
  def release_flags(self) -> tuple[str, ...]:
    """Target and math flags for compiling generated code with assertions disabled."""
    return ("-DNDEBUG", *self.cpu_flags, "-fno-math-errno")

  @property
  def link_flags(self) -> tuple[str, ...]:
    """Additional libraries required by the selected math implementation."""
    return ("-lmvec",) if self.vector_libm == "glibc" else ()

  def comment(self, source_name: str) -> str:
    """Describe the CPU contract and exact object-build commands for generated source."""
    baseline = "host-local native CPU" if self.cpu == "native" else self.cpu
    libc = "glibc x86-64; tanh requires glibc >= 2.35" if self.vector_libm == "glibc" else "scalar libm"
    flags = ("-O3", *self.release_flags)
    veclib = ("-fveclib=libmvec",) if self.vector_libm == "glibc" else ()
    commands = [shlex.join(("gcc", *flags, "-c", source_name)), shlex.join(("clang", *flags, *veclib, "-c", source_name))]
    avx512 = self.cpu == "x86-64-v4" or self.cpu == "native" and not _arm() and _use_avx512()
    return "\n".join(
      (
        "/* Scaly build recipe",
        f" * CPU baseline: {baseline}",
        f" * vector_width={self.vector_width}, dialect={self.dialect}, vector_libm={self.vector_libm}, reciprocal={self.reciprocal}, frame_budget={self.frame_budget}",
        f" * Math library: {libc}",
        *(f" * {command}" for command in commands),
        *([" * GCC before 13.4 and from 14.0 to 14.2 miscompiles AVX-512 shuffles: add -mno-avx512f."] if avx512 else []),
        " * Link with: " + " ".join((*self.link_flags, "-lm")),
        " */",
        "",
      )
    )


@dataclass(frozen=True, slots=True)
class _HostCpu:
  """x86-64 CPUID facts read once per compiler to decide native AVX-512 support."""

  vendor: str
  family: int
  model: int
  avx512f: bool
  os_avx: bool
  os_avx512: bool
  avx10: bool
  avx10_512: bool
  tcg: bool


_CPUID_PROBE = """#include <cpuid.h>
#include <stdio.h>
#include <string.h>
int main(void) {
  unsigned a, b, c, d, max = __get_cpuid_max(0, NULL);
  char vendor[13] = {0}, hv[13] = {0};
  __cpuid(0, a, b, c, d);
  memcpy(vendor, &b, 4); memcpy(vendor + 4, &d, 4); memcpy(vendor + 8, &c, 4);
  unsigned fam = 0, mod = 0, avx512f = 0, os_avx = 0, os_avx512 = 0, avx10 = 0, avx10_512 = 0, tcg = 0;
  if (max >= 1) {
    __cpuid(1, a, b, c, d);
    unsigned bf = a >> 8 & 0xf, bm = a >> 4 & 0xf;
    fam = bf == 0xf ? bf + (a >> 20 & 0xff) : bf;
    mod = (bf == 6 || bf == 0xf) ? (a >> 16 & 0xf) << 4 | bm : bm;
    if (c >> 27 & 1) {
      unsigned lo, hi;
      __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
      os_avx = (lo & 0x6u) == 0x6u;
      os_avx512 = (lo & 0xe6u) == 0xe6u;
    }
    if (c >> 31 & 1) {
      __cpuid(0x40000000u, a, b, c, d);
      memcpy(hv, &b, 4); memcpy(hv + 4, &c, 4); memcpy(hv + 8, &d, 4);
      tcg = memcmp(hv, "TCGTCGTCGTCG", 12) == 0;
    }
  }
  if (max >= 7) {
    __cpuid_count(7, 0, a, b, c, d);
    avx512f = b >> 16 & 1;
    __cpuid_count(7, 1, a, b, c, d);
    avx10 = d >> 19 & 1;
    if (avx10 && max >= 0x24) {
      __cpuid_count(0x24, 0, a, b, c, d);
      avx10_512 = b >> 18 & 1;
    }
  }
  printf("%u %u %u %u %u %u %u %u %s\\n", fam, mod, avx512f, os_avx, os_avx512, avx10, avx10_512, tcg, vendor);
  return 0;
}
"""
"""Queries CPUID leaves 0, 1, 7, 0x24, and 0x40000000 plus XCR0."""


def _run_cpuid_probe(command: tuple[str, ...], parent: Path | None) -> str:
  if parent is not None:
    parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=parent) as tmp:
    probe = str(Path(tmp) / "cpuid.exe")
    subprocess.run([*command, "-x", "c", "-", "-o", probe], input=_CPUID_PROBE, text=True, capture_output=True, check=True)
    return subprocess.run([probe], text=True, capture_output=True, check=True).stdout.strip()


@lru_cache(maxsize=4)
def _probe_host_cpu(command: tuple[str, ...]) -> _HostCpu | None:
  """Build and run ``_CPUID_PROBE`` with ``command``, asking the CPU directly so compilers that predate AVX10 still find it.

  Retries under ``cache_root()`` when the default temp directory is mounted ``noexec``. Returns
  ``None`` if the probe cannot be built or run, so callers fall back without surfacing a probe error
  before normal JIT error handling.
  """
  try:
    try:
      out = _run_cpuid_probe(command, None)
    except PermissionError:
      out = _run_cpuid_probe(command, cache_root())
    parts = out.split(maxsplit=8)
    fam, mod, avx512f, os_avx, os_avx512, avx10, avx10_512, tcg = (int(v) for v in parts[:8])
    return _HostCpu(
      vendor=parts[8] if len(parts) == 9 else "",
      family=fam,
      model=mod,
      avx512f=bool(avx512f),
      os_avx=bool(os_avx),
      os_avx512=bool(os_avx512),
      avx10=bool(avx10),
      avx10_512=bool(avx10_512),
      tcg=bool(tcg),
    )
  except (OSError, subprocess.CalledProcessError, ValueError):
    return None


def _host_cpu() -> _HostCpu | None:
  """Read host x86-64 CPUID facts via the default C compiler, caching per compiler command."""
  return None if (compiler := find_c_compiler()) is None else _probe_host_cpu(compiler.command)


def _native_avx512_supported(cpu: _HostCpu | None) -> bool:
  """Whether ``cpu`` is an allowlisted non-emulated processor with native 512-bit AVX-512."""
  if cpu is None or cpu.tcg or not (cpu.avx512f and cpu.os_avx512):
    return False
  if cpu.avx10 and not cpu.avx10_512:
    return False
  if cpu.vendor == "AuthenticAMD":
    # Exclude Zen 4 (family 0x19, EVEX vmov{h,l}p{s,d} erratum and 256-bit split FPU) and mobile
    # Zen 5 parts with 256-bit FPUs (Strix Point 0x20-0x3f, Krackan 0x60-0x6f / 0x80-0x8f).
    # Allowlist native 512-bit Zen 5: Turin (0x00-0x1f), Granite Ridge (0x40-0x4f), Strix Halo (0x70-0x7f).
    return cpu.family == 0x1A and (cpu.model <= 0x1F or 0x40 <= cpu.model <= 0x4F or 0x70 <= cpu.model <= 0x7F)
  if cpu.vendor == "GenuineIntel":
    # Exclude Skylake-X/Cascade Lake (0x55, clock throttling) and client AVX-512; allowlist server
    # Xeons (Ice Lake-SP/D, Sapphire/Emerald/Granite/Diamond Rapids).
    return (cpu.family == 0x06 and cpu.model in {0x6A, 0x6C, 0x8F, 0xCF, 0xAD, 0xAE}) or (cpu.family == 0x13 and cpu.model == 0x01)
  return False


def _use_avx512() -> bool:
  return _native_avx512_supported(_host_cpu()) if AVX512 is None else AVX512


@dataclass(frozen=True, slots=True)
class _CompilerInputs:
  command: tuple[str, ...]
  executable: str
  size: int
  mtime_ns: int
  file_identity: tuple[int, int, int]
  cwd: str
  environment: frozenset[tuple[str, str]]


def _compiler_inputs(command: tuple[str, ...]) -> _CompilerInputs:
  executable = Path(shutil.which(command[0]) or command[0]).resolve()
  stat = executable.stat()
  # Wrappers can read arbitrary environment variables or resolve relative paths.
  return _CompilerInputs(
    command, str(executable), stat.st_size, stat.st_mtime_ns, (stat.st_dev, stat.st_ino, stat.st_ctime_ns), os.getcwd(), frozenset(os.environ.items())
  )


def _native_flags(command: tuple[str, ...]) -> tuple[str, ...]:
  return (*BuildRecipe(cpu="native").cpu_flags, *((_zig_cpu(),) if _is_zig(command) and not _arm() else ()))


def _native_macros(command: tuple[str, ...]) -> str:
  return _probe_native_macros(_compiler_inputs(command), _native_flags(command))


@lru_cache(maxsize=8)
def _probe_native_macros(inputs: _CompilerInputs, flags: tuple[str, ...]) -> str:
  return subprocess.run(
    [*inputs.command, *flags, "-dM", "-E", "-x", "c", "-"],
    input="",
    text=True,
    capture_output=True,
    check=True,
    cwd=inputs.cwd,
    env=dict(inputs.environment),
  ).stdout


@lru_cache(maxsize=8)
def _macro_values(macros: str) -> dict[str, str]:
  return {parts[1]: parts[2] if len(parts) > 2 else "" for line in macros.splitlines() if (parts := line.split())[:1] == ["#define"]}


def native_recipe(command: tuple[str, ...]) -> BuildRecipe:
  """Resolve the fixed host vector width and the available native math library for JIT compilation."""
  return _native_recipe(_native_macros(command), AVX512)


@lru_cache(maxsize=8)
def _native_recipe(raw_macros: str, avx512: bool | None) -> BuildRecipe:
  macros = _macro_values(raw_macros)
  sve256 = macros.get("__ARM_FEATURE_SVE_BITS", "0").isdigit() and int(macros.get("__ARM_FEATURE_SVE_BITS", "0")) >= 256
  vector_width = (
    8
    if "__AVX512F__" in macros and not _gcc_avx512_workaround(macros, avx512)
    else 4
    if "__AVX__" in macros or sve256
    else 2
    if {"__SSE2__", "__aarch64__"} & macros.keys()
    else 1
  )
  libc, version = platform.libc_ver()
  version_parts = tuple(int(part) for part in version.split(".")[:2]) if version and all(p.isdigit() for p in version.split(".")[:2]) else ()
  vector_libm = "glibc" if "__x86_64__" in macros and libc == "glibc" and version_parts >= (2, 35) and vector_width > 1 else "none"
  return BuildRecipe(cpu="native", vector_width=vector_width, vector_libm=vector_libm)


def _is_zig(command: tuple[str, ...]) -> bool:
  return Path(command[0]).stem == "zig"


def _zig_cpu() -> str:
  """zig cc's native x86-64 CPU: it ignores ``-m`` feature flags and takes features in ``-mcpu`` instead."""
  return "-mcpu=native+prefer_no_gather+prefer_no_scatter" + ("" if _use_avx512() else _ZIG_AVX512)


def no_gather_flags(command: tuple[str, ...]) -> tuple[str, ...]:
  """Flags that stop a Clang-family compiler from vectorizing strided loads into x86 gathers.

  LLVM turns the generated matrix-vector loops into AVX-512 gathers, which made closed-loop function
  evaluation up to 1.5x slower than gcc's scalar loops on Zen 4. ``zig cc`` ignores ``-mno-gather``
  and takes the tuning as CPU features instead, with AVX-512 removed when native AVX-512 is off;
  a clang too old for the flags gets none.
  """
  macros = _native_macros(command)
  if "__clang__" not in macros or "__x86_64__" not in macros:
    return ()
  if _is_zig(command):
    return (_zig_cpu(),)
  return _probe_no_gather_flags(_compiler_inputs(command))


@lru_cache(maxsize=8)
def _probe_no_gather_flags(inputs: _CompilerInputs) -> tuple[str, ...]:
  flags = ("-mno-gather", "-mno-scatter")
  probe = subprocess.run([*inputs.command, *flags, "-E", "-x", "c", "-"], input="", capture_output=True, cwd=inputs.cwd, env=dict(inputs.environment))
  return flags if probe.returncode == 0 else ()


def no_avx512_flags(command: tuple[str, ...]) -> tuple[str, ...]:
  """``-mno-avx512f`` for GCC before 13.4 and from 14.0 to 14.2, unless ``SCALY_AVX512`` forces AVX-512 on.

  They turn a shuffle that moves entries of a 512-bit vector between pairs into ``vpermilpd``,
  which cannot, and their own vectorizer writes such shuffles.
  """
  return ("-mno-avx512f",) if _gcc_avx512_workaround(_macro_values(_native_macros(command)), AVX512) else ()


def _gcc_avx512_workaround(macros: dict[str, str], avx512: bool | None) -> bool:
  if avx512 or "__clang__" in macros or not {"__GNUC__", "__x86_64__"} <= macros.keys():
    return False
  version = int(macros["__GNUC__"]), int(macros["__GNUC_MINOR__"])
  return version < (13, 4) or (14, 0) <= version < (14, 3)


def no_slp_flags(command: tuple[str, ...]) -> tuple[str, ...]:
  """``-fno-slp-vectorize`` for LLVM 17 and 18, whose SLP vectorizer miscompiles generated code.

  When it builds a vector from two gathers with a repeated index, as in the Ruiz equilibration of
  the multistage PIQP setup, it leaves lanes undefined and the solver returns a wrong solution.
  LLVM 19 fixed it. Apple Clang numbers its versions differently, so it is left alone.
  """
  macros = _macro_values(_native_macros(command))
  llvm = "__clang__" in macros and "__apple_build_version__" not in macros
  return ("-fno-slp-vectorize",) if llvm and macros.get("__clang_major__") in ("17", "18") else ()


def no_if_convert_flags(command: tuple[str, ...]) -> tuple[str, ...]:
  """``-fno-tree-loop-if-convert`` for GCC 12 and 13 with SVE or AVX-512, whose vectorizer miscompiles masked loads.

  When it splits a conditional load into several vectors, every vector takes the first one's mask,
  so lanes of the others read zero. The multistage PIQP factorization returned wrong solutions on
  128-bit SVE. Without loop if-conversion, conditional loads never become masked loads. GCC 14
  fixed it. ``internal/notes/gcc13_masked_load_2026_12_14`` holds the reproducer.
  """
  macros = _macro_values(_native_macros(command))
  masked = "__ARM_FEATURE_SVE" in macros or "__AVX512F__" in macros
  gcc = "__clang__" not in macros and macros.get("__GNUC__") in ("12", "13")
  return ("-fno-tree-loop-if-convert",) if masked and gcc else ()


def vector_libm_flags(command: tuple[str, ...], vector_libm: VectorLibm) -> tuple[str, ...]:
  """Clang's ``-fveclib=libmvec`` under glibc vector math, so LLVM vectorizes scalar math loops into libmvec calls.

  GCC has no such flag; it reaches libmvec only through the explicit vector calls Scaly emits.
  """
  return ("-fveclib=libmvec",) if vector_libm == "glibc" and "__clang__" in _native_macros(command) else ()


def compiler_fingerprint(command: tuple[str, ...]) -> str:
  """Hash what decides the machine code ``command`` emits on this host, for the JIT cache key.

  Covers the command, its executable's real path, size and modification time, its ``--version``
  output, and its native target macros, so a wrapper, a patched compiler at the same path or another
  CPU misses the cache. The probes are reused for the same executable and invocation inputs.
  """
  return _executable_fingerprint(_compiler_inputs(command), _native_flags(command))


@lru_cache(maxsize=8)
def _executable_fingerprint(inputs: _CompilerInputs, flags: tuple[str, ...]) -> str:
  version = subprocess.run(
    [*inputs.command, "--version"], text=True, capture_output=True, check=True, cwd=inputs.cwd, env=dict(inputs.environment)
  ).stdout
  parts = [inputs.command, inputs.executable, inputs.size, inputs.mtime_ns, version, _probe_native_macros(inputs, flags)]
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
