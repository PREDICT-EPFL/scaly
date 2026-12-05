from collections.abc import Iterator
from typing import Any
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

NODEID_BASELINE = Path(__file__).resolve().parent / "tests" / "baseline" / "pytest_nodeids.txt"
_XDIST_NODEID_CHECKED = False


def _is_full_suite(config) -> bool:
  if Path.cwd().resolve() != Path(config.rootpath).resolve():
    return False
  if any(Path(arg.split("::", 1)[0]).exists() for arg in config.invocation_params.args if not arg.startswith("-")):
    return False
  if getattr(config.option, "markexpr", "") or getattr(config.option, "keyword", ""):
    return False
  return not any(
    getattr(config.option, name, False) for name in ("lf", "failedfirst", "newfirst", "stepwise", "sw", "deselect", "ignore", "ignore_glob")
  )


def _check_nodeid_baseline(config, nodeids) -> None:
  if not _is_full_suite(config):
    return
  if not NODEID_BASELINE.is_file():
    raise pytest.UsageError(f"pytest node-ID baseline is missing: {NODEID_BASELINE}")
  expected = sorted(line.strip() for line in NODEID_BASELINE.read_text().splitlines() if line.strip())
  actual = sorted(nodeids)
  if actual == expected:
    return
  missing = sorted(set(actual) - set(expected))
  extra = sorted(set(expected) - set(actual))
  raise pytest.UsageError(
    "pytest node-ID baseline is stale: "
    f"{len(missing)} collected node IDs are missing and {len(extra)} baseline IDs are extra. "
    "Regenerate it with the safe recipe in docs/dev/contributing.md; the initial collection "
    "may exit nonzero while this baseline is stale."
  )


def pytest_collection_finish(session) -> None:
  """Reject a stale full-suite pytest node-ID baseline."""
  config = session.config
  if getattr(config, "workerinput", None) is not None:
    return
  if getattr(config.option, "numprocesses", None) not in (None, 0) and not getattr(config.option, "collectonly", False):
    return
  _check_nodeid_baseline(config, (item.nodeid for item in session.items))


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_node_collection_finished(node, ids) -> None:
  """Check the full collection reported by xdist workers once."""
  global _XDIST_NODEID_CHECKED
  if _XDIST_NODEID_CHECKED or not ids:
    return
  _XDIST_NODEID_CHECKED = True
  _check_nodeid_baseline(node.config, ids)


from scaly.solvers.paths import solver_diagnostic, solver_loadable  # noqa: E402 -- needs the path above


def pytest_collection_modifyitems(items) -> None:
  """Make `@pytest.mark.solver("piqp")` both select and skip.

  CI splits the suite with `-m solver` / `-m "not solver"`, so the marker decides which
  job a test runs in; deriving the skip from the same marker means a test cannot land in
  the solver job while silently erroring in the core one. The solver job sets
  SCALY_REQUIRE_SOLVERS=1 to require every marked solver, or a comma-separated list to require
  only the supported backends. Missing required libraries fail collection instead of skipping.
  """
  require = os.environ.get("SCALY_REQUIRE_SOLVERS", "")
  required = set(require.split(",")) if require else set()
  missing = set()
  for item in items:
    for mark in item.iter_markers(name="solver"):
      name = mark.args[0]
      available = solver_loadable(name)
      diagnostic = solver_diagnostic(name) if not available else ""
      if not available:
        missing.add(name)
        if require != "1" and name not in required:
          item.add_marker(pytest.mark.skip(reason=diagnostic))
  missing = missing if require == "1" else missing & required
  if missing:
    raise pytest.UsageError(f"SCALY_REQUIRE_SOLVERS={require} but not loadable: {', '.join(sorted(missing))}\n\n{solver_diagnostic()}")


def pytest_addoption(parser) -> None:
  parser.addoption("--range-ir", action="store_true", help="compile every function through the Range IR lowering in passes/range")
  parser.addoption("--vector-width", choices=("1", "2", "4", "8", "auto"), help="with --range-ir, the vector width of JIT builds a test does not set")


def _route_range_ir(monkeypatch: pytest.MonkeyPatch, width: str | None = None) -> None:
  """Lower JIT and module renders through ``lower_function_range``, with JIT builds at ``width`` lanes when given."""
  from dataclasses import replace

  import scaly.codegen.aot as aot
  import scaly.codegen.jit as jit
  import scaly.passes.range as range_ir
  from scaly.passes.lowering import calls

  def lower(fun, *, lanes=1, **kwargs):
    return range_ir.lower_function_range(fun, vector_width=lanes, **kwargs)

  monkeypatch.setattr(aot, "lower_function", lower)
  # A test that lowers the default lowering's static-loop budget lowers Range IR's with it.
  target = range_ir.ScheduleTarget

  def budgeted(**kwargs: Any) -> Any:
    kwargs.setdefault("unroll_budget", calls.STATIC_LOOP_BUDGET)
    return target(**kwargs)

  monkeypatch.setattr(range_ir, "ScheduleTarget", budgeted)
  if width is not None:
    native = jit.native_recipe

    def recipe(command):
      host = native(command)
      # glibc's eight-lane vector math needs AVX-512, which the host recipe may not enable.
      return replace(host, lanes=width if width == "auto" else int(width), vector_libm="none" if width == "8" else host.vector_libm)

    monkeypatch.setattr(jit, "native_recipe", recipe)
  # The index keys on the source and graph, not the lowering, so Range IR builds get keys of their own.
  index_key = jit._index_key
  monkeypatch.setattr(jit, "_index_key", lambda fun, compiler: None if (key := index_key(fun, compiler)) is None else f"{key}-range")


@pytest.fixture
def range_ir(monkeypatch: pytest.MonkeyPatch) -> None:
  _route_range_ir(monkeypatch)


@pytest.fixture(autouse=True)
def _range_ir_option(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
  if request.config.getoption("range_ir"):
    if (mark := request.node.get_closest_marker("default_lowering")) is not None:
      pytest.skip(f"default lowering only: {mark.args[0]}")
    _route_range_ir(monkeypatch, request.config.getoption("vector_width"))


@pytest.fixture
def isolated_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
  import scaly.codegen.jit as jit

  monkeypatch.setenv("SCALY_CACHE_DIR", str(tmp_path))
  # Drop any process-local artifacts so the cache key derivation runs fresh.
  jit._artifact_cache.clear()
  jit._cache_epochs.clear()
  yield tmp_path
