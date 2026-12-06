from __future__ import annotations


import importlib
import os
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scaly.codegen import aot
from scaly.solvers import paths as solver_paths_module


@pytest.fixture
def two_solver_backends(monkeypatch):
  from scaly.solvers import registry

  backends = {
    name: SimpleNamespace(name=name, lib_stem=stem, header=f"{name}/solver.h", link_flags=(f"-l{stem}",))
    for name, stem in (("piqp", "piqpc"), ("second", "second"))
  }
  monkeypatch.setattr(solver_paths_module, "_backends", lambda: backends)
  monkeypatch.setattr(solver_paths_module, "_plugin_solver_paths", lambda: [])
  monkeypatch.setattr(registry, "get_backend", backends.__getitem__)


@pytest.mark.parametrize("setting", ["SCALY_CC"])
def test_compiler_command_accepts_zig_subcommand(tmp_path, monkeypatch, setting) -> None:
  from scaly.codegen import toolchain

  executable = tmp_path / "compiler tools" / ("zig.exe" if sys.platform == "win32" else "zig")
  executable.parent.mkdir()
  executable.write_text("")
  executable.chmod(0o755)
  monkeypatch.delenv("SCALY_CC", raising=False)
  monkeypatch.setattr(toolchain, "_zig_bin_executable", lambda: None)
  monkeypatch.setenv(setting, f'"{executable}" cc')
  compiler = toolchain.find_c_compiler()
  assert compiler is not None
  assert compiler.command == (str(executable), "cc")
  assert compiler.source == setting


@pytest.mark.parametrize("filename", ["piqpc.dll", "libpiqpc.dll"])
def test_windows_solver_link_flags_omit_rpath(tmp_path, monkeypatch, filename) -> None:
  include, lib = tmp_path / "include", tmp_path / "lib"
  (include / "piqp").mkdir(parents=True)
  lib.mkdir()
  (include / "piqp" / "piqp.h").write_text("// piqp")
  (lib / filename).write_text("")
  monkeypatch.setattr(solver_paths_module.sys, "platform", "win32")
  monkeypatch.setenv("SCALY_SOLVER_INCLUDE_DIR", str(include))
  monkeypatch.setenv("SCALY_SOLVER_LIB_DIR", str(lib))
  flags = solver_paths_module.backend_compile_flags(("piqp",))
  assert "-lpiqpc" in flags
  assert not any("rpath" in flag for flag in flags)


def test_solver_dir_override_discovery_and_flags(tmp_path, monkeypatch, two_solver_backends) -> None:
  include = tmp_path / "include"
  lib = tmp_path / "lib"
  (include / "piqp").mkdir(parents=True)
  (include / "second").mkdir(parents=True)
  lib.mkdir(parents=True)
  (include / "piqp" / "solver.h").write_text("// piqp")
  (include / "second" / "solver.h").write_text("// second")
  (lib / solver_paths_module._lib_filename("piqpc")).write_text("")
  (lib / solver_paths_module._lib_filename("second")).write_text("")

  monkeypatch.setenv("SCALY_SOLVER_INCLUDE_DIR", str(include))
  monkeypatch.setenv("SCALY_SOLVER_LIB_DIR", str(lib))
  paths = solver_paths_module.solver_paths()
  assert paths.include_dirs[0] == include
  assert paths.lib_dirs[0] == lib
  assert solver_paths_module.solver_discoverable("piqp")
  assert solver_paths_module.solver_discoverable("second")
  assert not solver_paths_module.solver_loadable("piqp")
  assert not solver_paths_module.solver_loadable("second")
  assert solver_paths_module.solver_header_include("piqp") == "piqp/solver.h"
  assert solver_paths_module.solver_header_include("second") == "second/solver.h"

  flags = solver_paths_module.backend_compile_flags(("piqp", "second"))
  assert f"-I{include}" in flags
  assert f"-L{lib}" in flags
  assert (f"-Wl,-rpath,{lib}" in flags) == (sys.platform != "win32")
  assert "-lpiqpc" in flags
  assert "-lsecond" in flags


def test_solver_paths_required_needs_both_libraries(tmp_path, monkeypatch, two_solver_backends) -> None:
  include = tmp_path / "include"
  lib = tmp_path / "lib"
  empty_pkg = tmp_path / "empty_pkg"
  (include / "piqp").mkdir(parents=True)
  lib.mkdir(parents=True)
  empty_pkg.mkdir(parents=True)
  (include / "piqp" / "solver.h").write_text("// piqp")
  (lib / solver_paths_module._lib_filename("piqpc")).write_text("")

  monkeypatch.setattr(solver_paths_module, "_package_root", lambda: empty_pkg)
  monkeypatch.setattr(solver_paths_module, "_plugin_solver_paths", lambda: [])
  monkeypatch.setenv("SCALY_SOLVER_SYSTEM_FALLBACK", "0")
  monkeypatch.setenv("SCALY_SOLVER_INCLUDE_DIR", str(include))
  monkeypatch.setenv("SCALY_SOLVER_LIB_DIR", str(lib))
  with pytest.raises(solver_paths_module.SolverLibraryError):
    solver_paths_module.solver_paths(required=True)


def test_aot_cli_writes_the_module_pair(tmp_path, monkeypatch, capsys) -> None:
  (tmp_path / "scaly_aot_cli_target.py").write_text(
    "import scaly as sc\n\n\ndef build():\n  @sc.function(sc.arg('x', 2), outputs=sc.arg('y'), name='aot_cli')\n  def f(x):\n    return x * x\n\n  return f\n"
  )
  monkeypatch.syspath_prepend(str(tmp_path))
  out = tmp_path / "generated"
  aot.main(["scaly_aot_cli_target:build", "-o", str(out), "--frame-budget", "0"])
  assert "#define aot_cli_WORKSPACE_BYTES 0" in (out / "aot_cli.h").read_text()
  source = (out / "aot_cli.c").read_text()
  assert source.startswith("/* Scaly build recipe")
  assert '#include "aot_cli.h"' in source
  assert "sz_w: 0" in capsys.readouterr().out

  # The documented invocation goes through codegen/__main__.py. Running aot itself would re-execute
  # an already-imported module (RuntimeWarning, two copies of its render-observer list), so -W error
  # is what pins the shim in place.
  env_vars = {**os.environ, "PYTHONPATH": str(tmp_path)}
  argv = [
    sys.executable,
    "-W",
    "error::RuntimeWarning",
    "-m",
    "scaly.codegen",
    "scaly_aot_cli_target:build",
    "-o",
    str(tmp_path / "cli"),
    "--frame-budget",
    "0",
  ]
  proc = subprocess.run(argv, check=False, capture_output=True, text=True, env=env_vars)
  assert proc.returncode == 0, proc.stderr
  assert (tmp_path / "cli" / "aot_cli.h").read_text() == (out / "aot_cli.h").read_text()


def test_compiler_order_prefers_zig_after_scaly_cc(tmp_path, monkeypatch, capsys) -> None:
  from scaly.codegen import toolchain

  exe = ".exe" if sys.platform == "win32" else ""

  def fake_cc(name: str) -> str:
    path = tmp_path / "bin" / f"{name}{exe}"
    path.parent.mkdir(exist_ok=True)
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    return str(path)

  monkeypatch.delenv("SCALY_CC", raising=False)
  monkeypatch.delenv("CC", raising=False)
  monkeypatch.setenv("PATH", str(tmp_path / "bin"))
  monkeypatch.setenv("PATHEXT", exe)
  real_zig_bin = toolchain._zig_bin_executable
  monkeypatch.setattr(toolchain, "_zig_bin_executable", lambda: None)
  assert toolchain.find_c_compiler() is None
  cc = fake_cc("cc")
  assert toolchain.find_c_compiler() == toolchain.Compiler((cc,), "PATH")
  monkeypatch.setenv("CC", fake_cc("from-cc"))
  assert toolchain.find_c_compiler() == toolchain.Compiler((os.environ["CC"],), "CC")
  monkeypatch.setattr(sys, "path", [str(tmp_path / "site"), *sys.path])
  monkeypatch.setattr(toolchain, "_zig_bin_executable", real_zig_bin)
  stray = tmp_path / "scripts" / f"zig{exe}"
  stray.parent.mkdir()
  stray.write_text("#!/bin/sh\n")
  stray.chmod(0o755)
  info = tmp_path / "site" / "zig_bin-0.17.0.dist-info"
  info.mkdir(parents=True)
  (info / "METADATA").write_text("Metadata-Version: 2.1\nName: zig-bin\nVersion: 0.17.0\n")
  script = "Scripts/zig.exe" if sys.platform == "win32" else "bin/zig"
  bin_zig = tmp_path / "my,env" / script
  bin_zig.parent.mkdir(parents=True)
  bin_zig.write_text("#!/bin/sh\n")
  bin_zig.chmod(0o755)
  (info / "RECORD").write_text(f'zig_bin-0.17.0.dist-info/METADATA,,\n"../my,env/{script}",,\n')
  importlib.invalidate_caches()
  assert toolchain.find_c_compiler() == toolchain.Compiler((str(bin_zig), "cc"), "zig-bin")
  monkeypatch.setattr(toolchain, "native_recipe", lambda command: toolchain.BuildRecipe())
  toolchain.main()
  assert f"cc: {shlex.join((str(bin_zig), 'cc'))} (zig-bin)" in capsys.readouterr().out
  monkeypatch.setenv("SCALY_CC", fake_cc("from-scaly-cc"))
  assert toolchain.find_c_compiler() == toolchain.Compiler((os.environ["SCALY_CC"],), "SCALY_CC")


def test_toolchain_extra_compiles_a_jit_function(tmp_path, monkeypatch) -> None:
  import numpy as np
  import scaly as sc
  from scaly.codegen import toolchain

  monkeypatch.delenv("SCALY_CC", raising=False)
  monkeypatch.setenv("SCALY_CACHE_DIR", str(tmp_path))
  compiler = toolchain.find_c_compiler()
  if compiler is None or compiler.source != "zig-bin":
    pytest.skip("the toolchain extra is not installed")
  assert compiler.command[1:] == ("cc",)

  @sc.function(sc.arg("x", 3), outputs=sc.arg("y", 3), name="zig_jit")
  def fn(x):
    return x.sin() * x

  xv = np.array([0.1, -0.7, 2.5])
  np.testing.assert_allclose(fn(xv), np.sin(xv) * xv)


@pytest.mark.parametrize(
  "command,macros,accepts,expected",
  [
    (("/usr/bin/gcc",), "#define __x86_64__ 1\n", True, ()),
    (("/usr/bin/clang",), "#define __clang__ 1\n#define __x86_64__ 1\n", True, ("-mno-gather", "-mno-scatter")),
    (("/usr/bin/clang",), "#define __clang__ 1\n#define __x86_64__ 1\n", False, ()),
    (("/usr/bin/clang",), "#define __clang__ 1\n#define __aarch64__ 1\n", True, ()),
    (("/env/bin/zig", "cc"), "#define __clang__ 1\n#define __x86_64__ 1\n", True, ("-mcpu=native+prefer_no_gather+prefer_no_scatter",)),
  ],
  ids=["gcc", "clang", "old-clang", "clang-aarch64", "zig"],
)
def test_no_gather_flags_target_clang_on_x86(monkeypatch, command, macros: str, accepts: bool, expected) -> None:
  from scaly.codegen import toolchain

  toolchain.no_gather_flags.cache_clear()
  monkeypatch.setattr(toolchain, "AVX512", False)
  monkeypatch.setattr(toolchain, "_native_macros", lambda command: macros)
  monkeypatch.setattr(toolchain.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 0 if accepts else 1, "", ""))
  assert toolchain.no_gather_flags(command) == tuple(flag + toolchain._ZIG_AVX512 if flag.startswith("-mcpu") else flag for flag in expected)
  toolchain.no_gather_flags.cache_clear()


def _make_host_cpu(cpu_spec):
  from scaly.codegen import toolchain

  if cpu_spec is None:
    return None
  vendor, family, model, extra = cpu_spec
  return toolchain._HostCpu(
    vendor=vendor,
    family=family,
    model=model,
    avx512f=extra.get("avx512f", True),
    os_avx512=extra.get("os_avx512", True),
    avx10=extra.get("avx10", False),
    avx10_512=extra.get("avx10_512", False),
    tcg=extra.get("tcg", False),
  )


@pytest.mark.parametrize(
  "cpu_spec,expected_avx512,expected_flags",
  [
    # Allowlisted native 512-bit processors (non-AVX10)
    (("AuthenticAMD", 0x1A, 0x02, {}), True, ("-march=native",)),  # Zen 5 Turin
    (("AuthenticAMD", 0x1A, 0x44, {}), True, ("-march=native",)),  # Zen 5 Granite Ridge
    (("AuthenticAMD", 0x1A, 0x70, {}), True, ("-march=native",)),  # Zen 5 Strix Halo
    (("GenuineIntel", 0x06, 0x6A, {}), True, ("-march=native",)),  # Ice Lake-SP
    (("GenuineIntel", 0x06, 0x8F, {}), True, ("-march=native",)),  # Sapphire Rapids
    (("GenuineIntel", 0x06, 0xCF, {}), True, ("-march=native",)),  # Emerald Rapids
    # Allowlisted native 512-bit processors with AVX10
    (("GenuineIntel", 0x06, 0xAD, {"avx10": True, "avx10_512": True}), True, ("-march=x86-64-v4", "-mtune=native")),  # Granite Rapids
    (("GenuineIntel", 0x13, 0x01, {"avx10": True, "avx10_512": True}), True, ("-march=x86-64-v4", "-mtune=native")),  # Diamond Rapids
    # Excluded: Zen 4 erratum, double-pumped Zen 5 mobile, throttled/client Intel, no AVX512F, 256-bit AVX10, TCG, disabled XCR0, probe failure
    (("AuthenticAMD", 0x19, 0x74, {}), False, ("-march=native", "-mno-avx512f")),  # Zen 4 Phoenix
    (("AuthenticAMD", 0x1A, 0x24, {}), False, ("-march=native", "-mno-avx512f")),  # Zen 5 Strix Point
    (("AuthenticAMD", 0x1A, 0x80, {}), False, ("-march=native", "-mno-avx512f")),  # Zen 5 Krackan
    (("GenuineIntel", 0x06, 0x55, {}), False, ("-march=native", "-mno-avx512f")),  # Skylake-X
    (("GenuineIntel", 0x06, 0x7E, {}), False, ("-march=native", "-mno-avx512f")),  # Ice Lake client
    (("AuthenticAMD", 0x1A, 0x44, {"avx512f": False}), False, ("-march=native", "-mno-avx512f")),  # No AVX-512F
    (("GenuineIntel", 0x06, 0xAD, {"avx10": True, "avx10_512": False}), False, ("-march=x86-64-v3", "-mtune=native")),  # AVX10 256-bit only
    (("GenuineIntel", 0x06, 0x8F, {"tcg": True}), False, ("-march=native", "-mno-avx512f")),  # QEMU TCG emulation
    (("GenuineIntel", 0x06, 0x8F, {"os_avx512": False}), False, ("-march=native", "-mno-avx512f")),  # OS XCR0 off
    (None, False, ("-march=native", "-mno-avx512f")),  # Probe failed
  ],
  ids=[
    "zen5-turin",
    "zen5-granite-ridge",
    "zen5-strix-halo",
    "intel-icelake-sp",
    "intel-sapphire-rapids",
    "intel-emerald-rapids",
    "intel-granite-rapids-avx10",
    "intel-diamond-rapids-avx10",
    "zen4-phoenix",
    "zen5-strix-point",
    "zen5-krackan",
    "intel-skylake-x",
    "intel-icelake-client",
    "no-avx512f",
    "avx10-256-only",
    "qemu-tcg",
    "xcr0-disabled",
    "probe-failed",
  ],
)
def test_native_x86_flags_follow_cpuid_policy(monkeypatch, cpu_spec, expected_avx512: bool, expected_flags) -> None:
  from scaly.codegen import toolchain

  monkeypatch.setattr(toolchain, "AVX512", None)
  monkeypatch.setattr(toolchain.platform, "machine", lambda: "x86_64")
  monkeypatch.setattr(toolchain, "_host_cpu", lambda: _make_host_cpu(cpu_spec))
  assert toolchain.BuildRecipe(cpu="native").cpu_flags == expected_flags
  assert ("-avx512f-" in toolchain._zig_cpu()) is not expected_avx512
  assert toolchain.BuildRecipe(cpu="x86-64-v4").cpu_flags == ("-march=x86-64-v4",)


@pytest.mark.parametrize(
  "cpu_spec,override,expected_flags",
  [
    (("AuthenticAMD", 0x1A, 0x44, {}), False, ("-march=native", "-mno-avx512f")),
    (("GenuineIntel", 0x06, 0xAD, {"avx10": True, "avx10_512": True}), False, ("-march=x86-64-v3", "-mtune=native")),
    (("AuthenticAMD", 0x19, 0x74, {}), True, ("-march=native",)),
    (("GenuineIntel", 0x06, 0xAD, {"avx10": True, "avx10_512": True}), True, ("-march=x86-64-v4", "-mtune=native")),
    (("GenuineIntel", 0x06, 0xAD, {"avx10": True, "avx10_512": False}), True, ("-march=native",)),
  ],
  ids=["off-on-zen5", "off-on-avx10", "on-on-zen4", "on-on-avx10-512", "on-on-avx10-256"],
)
def test_native_x86_flags_honor_avx512_override(monkeypatch, cpu_spec, override: bool, expected_flags) -> None:
  from scaly.codegen import toolchain

  monkeypatch.setattr(toolchain, "AVX512", override)
  monkeypatch.setattr(toolchain.platform, "machine", lambda: "x86_64")
  monkeypatch.setattr(toolchain, "_host_cpu", lambda: _make_host_cpu(cpu_spec))
  assert toolchain.BuildRecipe(cpu="native").cpu_flags == expected_flags
  assert ("-avx512f-" in toolchain._zig_cpu()) is not override


@pytest.mark.parametrize("raw,expected", [(None, None), ("", None), ("0", False), ("1", True)])
def test_scaly_avx512_env_is_tristate(monkeypatch, raw: str | None, expected: bool | None) -> None:
  from scaly.codegen import toolchain

  if raw is None:
    monkeypatch.delenv("SCALY_AVX512", raising=False)
  else:
    monkeypatch.setenv("SCALY_AVX512", raw)
  assert toolchain._avx512_env() is expected


@pytest.mark.parametrize("override", [False, None], ids=["forced-off", "auto"])
def test_the_compiler_matches_native_avx512_policy(monkeypatch, override: bool | None) -> None:
  """Native x86-64 builds compile cleanly under -Werror and match the CPUID policy or SCALY_AVX512=0."""
  from scaly.codegen import toolchain

  compiler = toolchain.find_c_compiler()
  if compiler is None or toolchain._arm():
    pytest.skip("needs an x86-64 C compiler")
  monkeypatch.setattr(toolchain, "AVX512", override)
  toolchain._host_cpu.cache_clear()
  toolchain.no_gather_flags.cache_clear()
  toolchain.native_recipe.cache_clear()
  flags = (*toolchain.BuildRecipe(cpu="native").cpu_flags, *toolchain.no_gather_flags(compiler.command))
  macros = subprocess.run(
    [*compiler.command, *flags, "-Werror", "-dM", "-E", "-x", "c", "-"], input="", text=True, capture_output=True, check=True
  ).stdout
  lanes = toolchain.native_recipe(compiler.command).lanes
  cpu = toolchain._host_cpu()
  if override is None:
    assert cpu is not None and cpu.vendor and cpu.family > 0
  expected_avx512 = toolchain._native_avx512_supported(cpu) if override is None else False
  toolchain._host_cpu.cache_clear()
  toolchain.no_gather_flags.cache_clear()
  toolchain.native_recipe.cache_clear()
  if expected_avx512:
    assert "__AVX512F__" in macros
    assert lanes == 8
  else:
    assert "__AVX512F__" not in macros and "__AVX10_1" not in macros
    assert lanes != 8


@pytest.mark.parametrize(
  "command,macros,vector_libm,expected",
  [
    (("/usr/bin/gcc",), "#define __x86_64__ 1\n", "glibc", ()),
    (("/usr/bin/clang",), "#define __clang__ 1\n#define __x86_64__ 1\n", "glibc", ("-fveclib=libmvec",)),
    (("/usr/bin/clang",), "#define __clang__ 1\n#define __x86_64__ 1\n", "none", ()),
  ],
  ids=["gcc", "clang", "clang-scalar"],
)
def test_vector_libm_flags_select_libmvec_for_clang(monkeypatch, command, macros: str, vector_libm: str, expected) -> None:
  from scaly.codegen import toolchain

  toolchain.vector_libm_flags.cache_clear()
  monkeypatch.setattr(toolchain, "_native_macros", lambda command: macros)
  assert toolchain.vector_libm_flags(command, vector_libm) == expected
  toolchain.vector_libm_flags.cache_clear()


def test_build_recipe_validates_render_controls() -> None:
  from scaly.codegen.toolchain import BuildRecipe

  for build in (
    lambda: BuildRecipe(cpu="avx"),  # ty: ignore[invalid-argument-type]
    lambda: BuildRecipe(lanes=3),  # ty: ignore[invalid-argument-type]
    lambda: BuildRecipe(lanes=True),  # ty: ignore[invalid-argument-type]
    lambda: BuildRecipe(dialect="cpp"),  # ty: ignore[invalid-argument-type]
    lambda: BuildRecipe(vector_libm="sleef"),  # ty: ignore[invalid-argument-type]
    lambda: BuildRecipe(dialect="c", vector_libm="glibc"),
  ):
    with pytest.raises(ValueError):
      build()
  recipe = BuildRecipe(cpu="x86-64-v3", lanes=4, vector_libm="glibc")
  assert recipe.cpu_flags == ("-march=x86-64-v3",)
  assert recipe.link_flags == ("-lmvec",)
  assert "gcc -O3 -march=x86-64-v3 -fno-math-errno -c kernel.c" in recipe.comment("kernel.c")
  assert "clang -O3 -march=x86-64-v3 -fno-math-errno -fveclib=libmvec -c kernel.c" in recipe.comment("kernel.c")
  assert "clang -O3 -fno-math-errno -c kernel.c" in BuildRecipe().comment("kernel.c")
  assert "glibc >= 2.35" in recipe.comment("kernel.c")


@pytest.mark.parametrize("macros,expected", [("__AVX512F__", 8), ("__AVX__", 4), ("__SSE2__", 2), ("__aarch64__", 2), ("", 1)])
def test_native_recipe_uses_compiler_target_macros(monkeypatch, macros: str, expected: int) -> None:
  from scaly.codegen import toolchain

  toolchain.native_recipe.cache_clear()
  commands = []

  def preprocess(command, **kwargs):
    commands.append(command)
    return subprocess.CompletedProcess(command, 0, f"#define {macros} 1\n" if macros else "", "")

  monkeypatch.setattr(toolchain, "_host_cpu", lambda: None)
  monkeypatch.setattr(toolchain.subprocess, "run", preprocess)
  monkeypatch.setattr(toolchain.platform, "libc_ver", lambda: ("", ""))
  recipe = toolchain.native_recipe(("cc",))
  assert recipe.lanes == expected
  assert recipe.vector_libm == "none"
  assert commands[0][-5:] == ["-dM", "-E", "-x", "c", "-"]
  toolchain.native_recipe.cache_clear()


@pytest.mark.parametrize("libc,version,expected", [("glibc", "2.35", "glibc"), ("glibc", "2.34", "none"), ("musl", "1.2", "none")])
def test_native_recipe_checks_vector_libm_host(monkeypatch, libc: str, version: str, expected: str) -> None:
  from scaly.codegen import toolchain

  toolchain.native_recipe.cache_clear()
  monkeypatch.setattr(toolchain, "_host_cpu", lambda: None)
  monkeypatch.setattr(
    toolchain.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 0, "#define __AVX__ 1\n#define __x86_64__ 1\n", "")
  )
  monkeypatch.setattr(toolchain.platform, "libc_ver", lambda: (libc, version))
  assert toolchain.native_recipe(("cc",)).vector_libm == expected
  toolchain.native_recipe.cache_clear()


def test_native_recipe_uses_fixed_sve_width(monkeypatch):
  from scaly.codegen import toolchain

  toolchain.native_recipe.cache_clear()
  monkeypatch.setattr(toolchain, "_host_cpu", lambda: None)
  monkeypatch.setattr(
    toolchain.subprocess,
    "run",
    lambda command, **kwargs: subprocess.CompletedProcess(command, 0, "#define __ARM_FEATURE_SVE_BITS 256\n#define __aarch64__ 1\n", ""),
  )
  monkeypatch.setattr(toolchain.platform, "libc_ver", lambda: ("", ""))
  assert toolchain.native_recipe(("cc",)).lanes == 4
  toolchain.native_recipe.cache_clear()


@pytest.mark.parametrize("change", ["command", "version", "macros", "real path", "executable"])
def test_compiler_fingerprint_changes_with_the_compiler_and_host(tmp_path, monkeypatch, change: str) -> None:
  from scaly.codegen import toolchain

  outputs = {"version": "cc 1.0\n", "macros": "#define __AVX__ 1\n"}
  monkeypatch.setattr(toolchain, "_host_cpu", lambda: None)
  monkeypatch.setattr(
    toolchain.subprocess,
    "run",
    lambda command, **kwargs: subprocess.CompletedProcess(command, 0, outputs["version" if command[-1] == "--version" else "macros"], ""),
  )
  first, second = tmp_path / "cc-1", tmp_path / "cc-2"
  first.write_text("compiler")
  second.write_text("compiler")
  os.utime(second, ns=(first.stat().st_atime_ns, first.stat().st_mtime_ns))
  cc = first if sys.platform == "win32" else tmp_path / "cc"
  if sys.platform != "win32":
    cc.symlink_to(first)
  command = (str(cc),)

  before = toolchain.compiler_fingerprint(command)
  toolchain._executable_fingerprint.cache_clear()
  assert toolchain.compiler_fingerprint(command) == before
  if change == "command":
    command = (str(cc), "-fwrapv")
  elif change in outputs:
    outputs[change] += "patched\n"
    toolchain._executable_fingerprint.cache_clear()
  elif change == "real path":
    if sys.platform == "win32":
      monkeypatch.setattr(toolchain.shutil, "which", lambda command: str(second))
    else:
      cc.unlink()
      cc.symlink_to(second)
  else:
    first.write_text("patched compiler")
  assert toolchain.compiler_fingerprint(command) != before
  toolchain._executable_fingerprint.cache_clear()


def test_plain_c_module_header_compiles_as_c99(tmp_path):
  import scaly as sc
  from tests.compilers import c_compiler

  compiler = c_compiler()

  @sc.function(sc.arg("x", 5), outputs=sc.arg("y", 5), name="plain_c99")
  def fun(x: sc.Expr) -> sc.Expr:
    return x.sin() * x

  module = aot.write_module(fun, tmp_path, dialect="c")
  result = subprocess.run(
    [*compiler, "-std=c99", "-pedantic-errors", "-c", str(tmp_path / module.source_name), "-o", str(tmp_path / "kernel.o")],
    capture_output=True,
    text=True,
  )
  assert result.returncode == 0, result.stderr


def test_explicit_library_directory_wins_over_the_system_copy(tmp_path):
  from scaly.codegen.toolchain import resolve_library
  from tests.compilers import c_compiler

  local = tmp_path / "libm.so"
  local.write_bytes(b"a local library identity")
  library = resolve_library("m", (*c_compiler(), "-L" + str(tmp_path)))
  assert library.path == str(local.resolve())
