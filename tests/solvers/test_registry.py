"""Structural tests for the solver plugin protocol (docs/dev/solver_plugins.md).

These exercise the registry gates and the core/plugin codegen handoff with a
fake in-test backend — no C toolchain or vendored solver library involved.
"""

from __future__ import annotations

import sys
from types import ModuleType
from typing import Annotated
from pathlib import Path

import numpy as np
import pytest

from scaly.function.model import as_concrete
import scaly as sc
from scaly.codegen import solver
from scaly.solvers import registry
from scaly.solvers.registry import SOLVER_PLUGIN_PROTOCOL_VERSION, SolverPluginError
from scaly.solvers.model import ExternalOracle, SolverDescriptor, descriptor_function
from scaly.solvers.graph import solver_descriptor


@pytest.fixture(autouse=True)
def _uncached_backends():
  """Clear ``get_backend``'s cache around each test, so a fake backend one test loads never answers another."""
  get_backend = registry.get_backend
  get_backend.cache_clear()
  yield
  get_backend.cache_clear()


class _FakeEntryPoint:
  def __init__(self, backend: object) -> None:
    self._backend = backend

  def load(self) -> object:
    return self._backend


class _FakeBackend:
  name = "fake"
  kind = "qp"
  protocol_version = SOLVER_PLUGIN_PROTOCOL_VERSION
  lib_stem = "fake"
  link_flags: tuple[str, ...] = ("-lfake",)
  header = "fake/fake.h"

  def include_dir(self) -> Path:
    return Path("/nonexistent/include")

  def lib_dir(self) -> Path:
    return Path("/nonexistent/lib")

  def prepare_options(self, options):
    return {}, dict(options)

  def render_wrapper(self, fun, ctx):  # noqa: ANN001, ANN201 - protocol mirror
    inputs = ", ".join(f"const double* in{i}" for i in range(len(solver_descriptor(as_concrete(fun)).input_signature)))
    outputs = ", ".join(f"double* out{i}" for i in range(len(solver_descriptor(as_concrete(fun)).output_signature)))
    return [
      f"static void {ctx.raw_symbol}({inputs}, {outputs}, {', '.join([*ctx.workspace_declarations, 'const scaly_solver_option* options'])}) {{",
      f"  {ctx.stats_symbol}.version = SCALY_SOLVER_STATS_VERSION;",
      "}",
    ]


def test_entry_point_name_mismatch_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(registry, "available_backends", lambda: {"other": _FakeEntryPoint(_FakeBackend())})
  with pytest.raises(SolverPluginError, match="must equal the entry-point name"):
    registry.get_backend("other")


@pytest.mark.parametrize("hook", ["prepare_options", "render_wrapper"])
def test_missing_backend_hook_is_rejected(monkeypatch: pytest.MonkeyPatch, hook: str) -> None:
  backend = _FakeBackend()
  monkeypatch.setattr(backend, hook, None)
  monkeypatch.setattr(registry, "available_backends", lambda: {"fake": _FakeEntryPoint(backend)})
  with pytest.raises(SolverPluginError, match=hook):
    registry.get_backend("fake")


def test_broken_path_provider_does_not_hide_other_plugins(monkeypatch: pytest.MonkeyPatch) -> None:
  class _BrokenPaths(_FakeBackend):
    def include_dir(self):  # noqa: ANN201
      raise OSError("boom")

    def lib_dir(self):  # noqa: ANN201
      raise OSError("boom")

  with pytest.warns(RuntimeWarning, match="could not inspect solver plugin 'broken'"):
    paths = registry.installed_backend_paths({"fake": _FakeBackend(), "broken": _BrokenPaths()})
  assert len(paths) == 1


def test_loaded_backends_skips_version_mismatch_with_warning(monkeypatch: pytest.MonkeyPatch) -> None:
  class _Stale(_FakeBackend):
    protocol_version = SOLVER_PLUGIN_PROTOCOL_VERSION - 1

  monkeypatch.setattr(registry, "available_backends", lambda: {"fake": _FakeEntryPoint(_FakeBackend()), "stale": _FakeEntryPoint(_Stale())})
  with pytest.warns(RuntimeWarning, match="could not load solver plugin 'stale'"):
    backends = registry.loaded_backends()
  assert list(backends) == ["fake"]


def test_generic_lib_env_var_override(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
  from scaly.solvers import paths as solver_paths_module
  from scaly.utils import env

  lib = tmp_path / f"libfake{env.shared_lib_ext()}"
  lib.write_text("")
  monkeypatch.setattr(solver_paths_module, "loaded_backends", lambda: {"fake": _FakeBackend()})
  monkeypatch.setenv("SCALY_FAKE_LIB", str(lib))
  paths = solver_paths_module.solver_paths()
  assert paths.loads["fake"] == str(lib)
  assert paths.source == "SCALY_FAKE_LIB"


def test_solver_path_discovery_reads_entry_points_once_and_sees_installs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  from scaly.solvers.paths import solver_discoverable, solver_paths

  plugin = ModuleType("_solver_discovery_test")
  monkeypatch.setitem(sys.modules, plugin.__name__, plugin)
  entry_points = registry.entry_points
  probes = 0

  def discover(**kwargs):
    nonlocal probes
    probes += 1
    return entry_points(**kwargs)

  monkeypatch.setattr(registry, "entry_points", discover)

  def install(root: Path, name: str) -> None:
    backend = _FakeBackend()
    backend.name = name
    setattr(plugin, name, backend)
    info = root / f"{name}-1.0.dist-info"
    info.mkdir(parents=True)
    (info / "entry_points.txt").write_text(f"[scaly.solvers]\n{name} = {plugin.__name__}:{name}\n")

  site = tmp_path / "site"
  install(site, "fake_first")
  monkeypatch.syspath_prepend(str(site))
  lib = tmp_path / "fake-library"
  lib.touch()
  header = tmp_path / _FakeBackend.header
  header.parent.mkdir()
  header.touch()
  monkeypatch.setenv("SCALY_FAKE_FIRST_LIB", str(lib))
  monkeypatch.setenv("SCALY_SOLVER_INCLUDE_DIR", str(tmp_path))
  assert solver_discoverable("fake_first")
  assert probes == 1

  install(site, "fake_installed")
  assert "fake_installed" in solver_paths().loads
  assert probes == 2

  other_site = tmp_path / "other_site"
  install(other_site, "fake_on_path")
  monkeypatch.syspath_prepend(str(other_site))
  assert "fake_on_path" in solver_paths().loads
  assert probes == 3


def test_kind_mismatch_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(registry, "get_backend", lambda name: _FakeBackend())
  with pytest.raises(SolverPluginError, match="solves qp problems, not nlp"):
    registry.require_backend("fake", "nlp")


def test_nlp_backend_must_declare_a_hessian_triangle(monkeypatch: pytest.MonkeyPatch) -> None:
  class _MissingTriangle(_FakeBackend):
    kind = "nlp"
    hess_triangle = None

  monkeypatch.setattr(registry, "get_backend", lambda name: _MissingTriangle())
  with pytest.raises(SolverPluginError, match="must declare hess_triangle"):
    registry.require_backend("fake", "nlp")


@pytest.mark.parametrize("value", [None, 1])
def test_nlp_backend_stage_oracles_flag_must_be_boolean(monkeypatch: pytest.MonkeyPatch, value) -> None:
  class _NlpBackend(_FakeBackend):
    kind = "nlp"
    hess_triangle = "lower"

  backend = _NlpBackend()
  monkeypatch.setattr(backend, "stage_oracles", value, raising=False)
  monkeypatch.setattr(registry, "get_backend", lambda name: backend)
  with pytest.raises(SolverPluginError, match="stage_oracles.*boolean"):
    registry.require_backend("fake", "nlp")


def test_external_oracle_source_and_symbol_cross_the_plugin_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
  oracle = ExternalOracle(
    name="foreign_base",
    raw_symbol="foreign_base_raw",
    source="static void foreign_base_raw(const double* x, double* y, double* w) { y[0] = x[0]; (void)w; }",
    input_signature=(("x", (1,)),),
    output_signature=(("f", ()),),
  )
  desc = SolverDescriptor(
    name="external_qp",
    backend="fake",
    n=1,
    n_eq=0,
    n_ineq=0,
    input_signature=(("x0", (1,)), ("lam_eq0", (0,)), ("lam_ineq0", (0,))),
    output_signature=(("x", (1,)),),
    param_names=(),
    n_var_blocks=0,
    base=oracle,
  )

  class _ExternalBackend(_FakeBackend):
    def render_wrapper(self, fun, ctx):  # noqa: ANN001, ANN201
      assert ctx.raw_symbol_of(solver_descriptor(as_concrete(fun)).base) == "foreign_base_raw"
      return super().render_wrapper(fun, ctx)

  monkeypatch.setattr(registry, "get_backend", lambda name: _ExternalBackend())
  source = "\n".join(solver.render_solver_raw(descriptor_function(desc).instantiate()))
  assert oracle.source in source
  assert source.index(oracle.source) < source.index("static scaly_solver_stats external_qp_stats_data;")


def test_external_oracle_workspace_is_part_of_solver_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
  oracle = ExternalOracle(
    name="foreign_base",
    raw_symbol="foreign_base_raw",
    source="static void foreign_base_raw(const double* x, double* y, double* w) { w[6] = x[0]; y[0] = w[6]; }",
    input_signature=(("x", (1,)),),
    output_signature=(("f", ()),),
    workspace_size=7,
  )
  desc = SolverDescriptor(
    name="external_workspace",
    backend="fake",
    n=1,
    n_eq=0,
    n_ineq=0,
    input_signature=(("x0", (1,)), ("lam_eq0", (0,)), ("lam_ineq0", (0,))),
    output_signature=(("x", (1,)),),
    param_names=(),
    n_var_blocks=0,
    base=oracle,
  )
  monkeypatch.setattr(registry, "get_backend", lambda name: _FakeBackend())
  from scaly.codegen.aot import render_c_module

  header = render_c_module(descriptor_function(desc)).header
  assert "#define external_workspace_WORKSPACE_BYTES 64" in header


def _external_solver(name: str, oracle: ExternalOracle) -> sc.Function:
  return descriptor_function(
    SolverDescriptor(
      name=name,
      backend="fake",
      n=1,
      n_eq=0,
      n_ineq=0,
      input_signature=(("x0", (1,)), ("lam_eq0", (0,)), ("lam_ineq0", (0,))),
      output_signature=(("x", (1,)),),
      param_names=(),
      n_var_blocks=0,
      base=oracle,
    )
  )


def test_external_oracle_source_is_deduplicated_across_solver_wrappers(monkeypatch: pytest.MonkeyPatch) -> None:
  source = "static void shared_raw(const double* x, double* y, double* w) { y[0] = x[0]; (void)w; }"
  oracle = ExternalOracle("shared", "shared_raw", source, (("x", (1,)),), (("f", ()),))
  monkeypatch.setattr(registry, "get_backend", lambda name: _FakeBackend())
  left, right = _external_solver("left_solver", oracle), _external_solver("right_solver", oracle)
  args = [sc.const(np.zeros(1)), sc.const(np.zeros(0)), sc.const(np.zeros(0))]

  @sc.function("two_external_solvers")
  def host() -> Annotated[sc.Vector1d, "x"]:
    return left(*args) + right(*args)

  monkeypatch.setattr(registry, "get_backend", lambda name: _FakeBackend())

  from scaly.codegen.aot import render_c_module

  module = render_c_module(host)
  assert len(module._libraries) == 2
  assert all(dict(library.sources).popitem()[1].count(source) == 1 for library in module._libraries)


def test_static_external_oracle_symbols_are_local_to_each_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
  first = ExternalOracle("first", "shared_raw", "static void shared_raw(void) {}", (), ())
  second = ExternalOracle("second", "shared_raw", "static void shared_raw(int x) { (void)x; }", (), ())
  monkeypatch.setattr(registry, "get_backend", lambda name: _FakeBackend())
  left, right = _external_solver("left_conflict", first), _external_solver("right_conflict", second)
  args = [sc.const(np.zeros(1)), sc.const(np.zeros(0)), sc.const(np.zeros(0))]

  @sc.function("conflicting_external_solvers")
  def host() -> Annotated[sc.Vector1d, "x"]:
    return left(*args) + right(*args)

  monkeypatch.setattr(registry, "get_backend", lambda name: _FakeBackend())

  from scaly.codegen.aot import render_c_module

  assert len(render_c_module(host)._libraries) == 2


def test_stats_abi_v3_layout_is_additive() -> None:
  """The v3 diagnostics tail appends after the v2 fields — never reorders them —
  and keeps the struct 8-aligned (four doubles at offset 96, two int32)."""
  import ctypes

  from scaly.solvers.stats import SCALY_SOLVER_STATS_VERSION, STATS_FIELDS, CSolverStats

  assert SCALY_SOLVER_STATS_VERSION == 3
  names = [name for name, _ in STATS_FIELDS]
  assert names[:17] == [
    "version", "status", "native_status", "iter",
    "obj", "t_total", "t_fe", "t_solver", "t_qp", "t_globalization", "t_glue",
    "n_eval_f", "n_eval_grad_f", "n_eval_g", "n_eval_jac_g", "n_eval_h", "_pad0",
  ]  # fmt: skip
  assert names[17:] == ["primal_viol", "step_inf", "alpha", "merit_penalty", "backtracks", "qp_iter"]
  assert CSolverStats.primal_viol.offset == 96
  assert ctypes.sizeof(CSolverStats) == 136
