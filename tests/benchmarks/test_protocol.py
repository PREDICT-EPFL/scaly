"""Frequency-policy gates and aggregation of independent timing processes."""

from typing import Annotated
import csv
from pathlib import Path

import pytest

from benchmarks.harness import provenance
from benchmarks.harness.sweep import summarize_runs


def test_vector_math_policy_matches_supported_compiler_flags(monkeypatch: pytest.MonkeyPatch) -> None:
  from benchmarks import harness
  from scaly.codegen.toolchain import BuildRecipe, Compiler

  monkeypatch.setattr(harness, "compiler_version", lambda *command: command[0])
  monkeypatch.setenv("SCALY_VECTOR_LIBM", "glibc")
  assert harness.math_flags("clang version 20") == (("-fveclib=libmvec",), ("-lmvec",))
  assert harness.math_flags("gcc version 13") == ((), ("-lmvec",))
  monkeypatch.setenv("SCALY_VECTOR_LIBM", "none")
  assert harness.math_flags("clang version 20") == ((), ())
  assert harness.math_flags("gcc version 13") == ((), ())
  monkeypatch.delenv("SCALY_VECTOR_LIBM")
  monkeypatch.setattr(harness, "find_c_compiler", lambda: Compiler(("gcc",), "CC"))
  monkeypatch.setattr(harness, "native_recipe", lambda compiler: BuildRecipe(vector_libm="none"))
  harness.configure_math_policy()
  assert harness.vector_libm() == "none"
  monkeypatch.setenv("SCALY_VECTOR_LIBM", "glibc")
  with pytest.raises(ValueError, match="glibc x86-64 host"):
    harness.configure_math_policy()


def test_sweep_render_uses_the_selected_math_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  import scaly as sc
  from benchmarks.harness.sweep import function_kernel

  @sc.function("math_policy")
  def kernel(x: sc.Vector4d) -> Annotated[sc.Vector4d, "y"]:
    return x.sin()

  for policy in ("glibc", "none"):
    monkeypatch.setenv("SCALY_VECTOR_LIBM", policy)
    info = function_kernel(kernel, tmp_path, build_ms=0.0)
    assert f"vector_libm={policy}" in (tmp_path / info["source"]).read_text()


def test_headline_settings_reject_powersave_and_wrong_boost(monkeypatch: pytest.MonkeyPatch) -> None:
  settings = {"policies": {"policy0": {"scaling_governor": "powersave"}}, "boost_enabled": True}
  monkeypatch.setattr(provenance, "cpu_settings", lambda: settings)
  with pytest.raises(RuntimeError, match="performance governor"):
    provenance.require_headline_settings(True)
  settings["policies"]["policy0"]["scaling_governor"] = "performance"
  with pytest.raises(RuntimeError, match="boost disabled"):
    provenance.require_headline_settings(False)
  assert provenance.require_headline_settings(True) == settings
  settings["policies"] = {}
  with pytest.raises(RuntimeError, match="Linux cpufreq controls"):
    provenance.require_headline_settings(True)


def test_cpu_settings_reads_linux_policies_and_boost(tmp_path: Path) -> None:
  policy = tmp_path / "cpufreq/policy0"
  policy.mkdir(parents=True)
  (policy / "scaling_governor").write_text("performance\n")
  (tmp_path / "cpufreq/boost").write_text("0\n")
  settings = provenance.cpu_settings(tmp_path)
  assert settings["policies"] == {"policy0": {"scaling_governor": "performance"}}
  assert settings["boost_enabled"] is False


def test_dispersion_uses_successful_processes_and_keeps_failure_counts(tmp_path: Path) -> None:
  rows = [
    dict(problem="fixture", size=2, backend="scaly", input_index=0, runtime_status=status, runtime_ns=runtime)
    for status, runtime in [("ok", "10"), ("ok", "20"), ("correctness_fail", "1000")]
  ]
  rows.append(dict(rows[0], input_index=1, runtime_ns="50"))
  out = tmp_path / "summary.csv"
  summarize_runs(rows, out)
  with out.open() as fp:
    summary, other_input = csv.DictReader(fp)
  assert other_input["input_index"] == "1" and float(other_input["runtime_ns_mean"]) == 50
  assert summary["attempts"] == "3" and summary["successful"] == "2"
  assert float(summary["runtime_ns_mean"]) == 15
  assert float(summary["runtime_ns_stdev"]) == pytest.approx(50**0.5)
  assert float(summary["runtime_ns_cv"]) == pytest.approx(50**0.5 / 15)
  summarize_runs(rows[:1], out)
  with out.open() as fp:
    assert next(csv.DictReader(fp))["runtime_ns_stdev"] == ""


def test_cpu_provenance_without_linux_interfaces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.delattr(provenance.os, "sched_getaffinity", raising=False)
  settings = provenance.cpu_settings(tmp_path)
  assert settings == {"policies": {}, "boost_enabled": None, "affinity": None}
  monkeypatch.setattr(provenance, "cpu_settings", lambda: settings)
  with pytest.raises(RuntimeError, match="on macOS or unsupported hosts, run without --headline"):
    provenance.require_headline_settings(False)


def test_intel_boost_uses_the_inverse_no_turbo_flag(tmp_path: Path) -> None:
  turbo = tmp_path / "intel_pstate/no_turbo"
  turbo.parent.mkdir()
  for disabled in (0, 1):
    turbo.write_text(str(disabled))
    assert provenance.cpu_settings(tmp_path)["boost_enabled"] is (not bool(disabled))


def test_smoke_skips_a_comparison_backend_over_the_compile_budget(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
  from benchmarks import run

  timeout = {"compile_status": "timeout", "runtime_status": "skipped", "runtime_ns": "", "note": "compile > 180s (kernel_compile_ms)"}
  ok = {"compile_status": "ok", "runtime_status": "ok", "runtime_ns": 1.0, "note": ""}
  info = {"nnz": 1, "workspace_bytes": 0, "n_rows": 2, "n_cols": 2}
  monkeypatch.setattr(run, "SMOKE_CELLS", {"npmpc_jac": (("scaly", 6), ("casadi_sx", 6))})
  monkeypatch.setattr(run, "run_cell", lambda problem, size, backend, *a, **k: ([dict(ok if backend == "scaly" else timeout)], info))
  run._problem_cells("npmpc_jac", full=True)
  assert "backend=casadi_sx: skipped (compile > 180s" in capsys.readouterr().out
  monkeypatch.setattr(run, "run_cell", lambda *a, **k: ([dict(timeout)], info))
  with pytest.raises(RuntimeError, match="npmpc_jac scaly size=6 smoke failed"):
    run._problem_cells("npmpc_jac", full=True)


def test_problem_checks_compile_at_O0(monkeypatch: pytest.MonkeyPatch) -> None:
  from types import SimpleNamespace

  from benchmarks import run
  from scaly.codegen.jit import opt_flag

  flags = []
  monkeypatch.setenv("SCALY_CC_OPT", "-O2")
  monkeypatch.setattr(run, "QUICK_CHECKS", {"toy": "gate"})
  monkeypatch.setattr(run.importlib, "import_module", lambda name: SimpleNamespace(CHECKS={"gate": (lambda: flags.append(opt_flag()), None, False)}))
  run._problem_checks("toy", full=True)
  assert flags == ["-O0"]


def test_smoke_runs_cells_before_the_checks_of_the_selected_problems(monkeypatch: pytest.MonkeyPatch) -> None:
  from concurrent.futures import ThreadPoolExecutor
  from types import SimpleNamespace

  from benchmarks import run

  calls = []

  def pool(*, mp_context, max_tasks_per_child):
    # a fresh process per problem keeps the checks' -O0 out of every other problem's cells
    assert (mp_context.get_start_method(), max_tasks_per_child) == ("spawn", 1)
    return ThreadPoolExecutor(1)

  monkeypatch.delenv("SCALY_REQUIRE_SOLVERS", raising=False)
  monkeypatch.setattr(run, "ProcessPoolExecutor", pool)
  monkeypatch.setattr(run, "_problem_cells", lambda problem, full: calls.append(("cells", problem, full)))
  monkeypatch.setattr(run, "_problem_checks", lambda problem, full: calls.append(("checks", problem, full)))
  assert run.smoke(SimpleNamespace(problems=["npmpc", "cholesky"], full=True))
  assert calls == [("cells", "npmpc", True), ("checks", "npmpc", True), ("cells", "cholesky", True)]


def test_smoke_runs_an_unlisted_problem_on_scaly_at_its_smallest_size(monkeypatch: pytest.MonkeyPatch) -> None:
  from benchmarks import run

  cells = []
  ok = {"compile_status": "ok", "runtime_status": "ok", "runtime_ns": 1.0, "note": ""}
  monkeypatch.setattr(run, "run_cell", lambda problem, size, backend, *a, **k: cells.append((problem, size, backend)) or ([ok], None))
  run._problem_cells("npmpc_decoder", full=False)
  assert cells == [("npmpc_decoder", 16, "scaly")]


@pytest.mark.parametrize("required,missing", [("1", "ipopt"), ("piqp,sqp", "piqp")])
def test_smoke_enforces_the_required_solver_list(required: str, missing: str, monkeypatch: pytest.MonkeyPatch) -> None:
  from benchmarks import run

  monkeypatch.setenv("SCALY_REQUIRE_SOLVERS", required)
  monkeypatch.setattr(run, "solver_loadable", lambda name: name != missing)
  with pytest.raises(RuntimeError, match=f"required.*{missing}"):
    run.smoke(None)


@pytest.mark.parametrize("required", ["piqp,sqp"])
def test_required_problem_checks_do_not_skip_missing_casadi(required: str, monkeypatch: pytest.MonkeyPatch) -> None:
  from types import SimpleNamespace
  from benchmarks import run

  monkeypatch.setenv("SCALY_REQUIRE_SOLVERS", required)
  monkeypatch.setenv("SCALY_CC_OPT", "-O2")  # _problem_checks sets -O0 in os.environ, which monkeypatch then undoes
  monkeypatch.setattr(run, "solver_loadable", lambda name: True)
  monkeypatch.setattr(run.importlib.util, "find_spec", lambda name: None)
  monkeypatch.setattr(run.importlib, "import_module", lambda name: SimpleNamespace(CHECKS={"sqp": (lambda: None, "sqp", True)}))
  with pytest.raises(RuntimeError, match="unexpectedly skipped: casadi"):
    run._problem_checks("toy", full=True)


@pytest.mark.parametrize("required", ["", "piqp,sqp"])
def test_optional_sqp_can_skip_but_required_sqp_fails(required: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
  from types import SimpleNamespace
  from benchmarks import run

  monkeypatch.setenv("SCALY_REQUIRE_SOLVERS", required)
  monkeypatch.setenv("SCALY_CC_OPT", "-O2")  # _problem_checks sets -O0 in os.environ, which monkeypatch then undoes
  monkeypatch.setattr(run, "solver_loadable", lambda name: name != "sqp")
  monkeypatch.setattr(run.importlib, "import_module", lambda name: SimpleNamespace(CHECKS={"gate": (lambda: pytest.fail("SQP ran"), "sqp", False)}))
  if required:
    with pytest.raises(RuntimeError, match="required.*sqp"):
      run._problem_checks("toy", full=True)
  else:
    run._problem_checks("toy", full=True)
    assert "skipped: SQP plugin not loadable" in capsys.readouterr().out
