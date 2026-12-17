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
  from scaly.function.model import as_concrete
  from benchmarks.harness.cell import render

  @sc.function("math_policy")
  def kernel(x: sc.Vector4d) -> Annotated[sc.Vector4d, "y"]:
    return x.sin()

  for policy in ("glibc", "none"):
    monkeypatch.setenv("SCALY_VECTOR_LIBM", policy)
    rendered = render(as_concrete(kernel), tmp_path)
    assert f"vector_libm={policy}" in (tmp_path / rendered.sources[0][0]).read_text()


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
    dict(case="fixture/kernel/scaly", size=2, input_index=0, runtime_status=status, runtime_ns=runtime)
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


def _smoke(monkeypatch: pytest.MonkeyPatch, cells, results):
  from concurrent.futures import ThreadPoolExecutor

  from benchmarks import run

  def pool(*, mp_context, max_tasks_per_child):
    # each cell runs in a fresh spawned process, as in the sweep
    assert (mp_context.get_start_method(), max_tasks_per_child) == ("spawn", 1)
    return ThreadPoolExecutor(1)

  ran = []
  monkeypatch.setattr(run, "ProcessPoolExecutor", pool)
  monkeypatch.setattr(run, "_smoke_cell", lambda case, size: ran.append((case.name, size)) or [dict(results[case.name])])
  return run.smoke(cells), ran


OK = {"compile_status": "ok", "runtime_status": "ok", "runtime_ns": 1.0, "note": ""}


def test_smoke_runs_each_case_at_its_smallest_size(monkeypatch: pytest.MonkeyPatch) -> None:
  from benchmarks import registry

  monkeypatch.delenv("SCALY_REQUIRE_SOLVERS", raising=False)
  cells = registry.select(["npmpc_decoder/jac/scaly", "chain/hess/casadi_sx:9,5"])
  passed, ran = _smoke(monkeypatch, cells, {"npmpc_decoder/jac/scaly": OK, "chain/hess/casadi_sx": OK})
  assert passed and ran == [("npmpc_decoder/jac/scaly", 16), ("chain/hess/casadi_sx", 5)]


@pytest.mark.parametrize("status", ["timeout", "skipped_size", "codegen_timeout", "compile_error"])
def test_smoke_fails_a_case_over_its_budget(status: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
  from benchmarks import registry

  monkeypatch.delenv("SCALY_REQUIRE_SOLVERS", raising=False)
  over = {"compile_status": status, "runtime_status": "skipped", "runtime_ns": "", "note": "over budget"}
  cells = registry.select(["race_cars/jac/scaly:5", "race_cars/jac/casadi_sx:5"])
  passed, _ = _smoke(monkeypatch, cells, {"race_cars/jac/scaly": OK, "race_cars/jac/casadi_sx": over})
  assert not passed
  assert f"smoke failed: race_cars/jac/casadi_sx size=5: {status}/skipped" in capsys.readouterr().out


@pytest.mark.parametrize("required", ["", "sqp"])
def test_a_case_whose_solver_does_not_load_is_skipped_unless_required(required: str, monkeypatch: pytest.MonkeyPatch) -> None:
  from benchmarks import run
  from benchmarks.harness.case import Case

  monkeypatch.setenv("SCALY_REQUIRE_SOLVERS", required)
  monkeypatch.setattr(run, "solver_loadable", lambda name: name != "piqp")
  case = Case("fixture/solve/scaly", (3,), lambda size: pytest.fail("built"), lambda size, function: pytest.fail("sampled"), solvers=("piqp",))
  skipped = {"compile_status": "skipped_solver", "runtime_status": "skipped", "runtime_ns": "", "note": "solver plugin not loadable: piqp"}
  passed, ran = _smoke(monkeypatch, [(case, (3,))], {case.name: skipped})
  assert passed and ran == [(case.name, 3)]
  monkeypatch.setenv("SCALY_REQUIRE_SOLVERS", "1")
  with pytest.raises(RuntimeError, match="required solvers not loadable: piqp"):
    run.smoke([(case, (3,))])
  monkeypatch.setenv("SCALY_REQUIRE_SOLVERS", "ipopt,piqp")
  with pytest.raises(RuntimeError, match="required solvers not loadable: piqp"):
    run.smoke([(case, (3,))])


def test_a_selector_that_matches_nothing_lists_the_cases() -> None:
  from benchmarks import registry

  with pytest.raises(ValueError, match=r"(?s)'chain/hessian' selects no case.*chain/hess/scaly.*oscillating_masses/solve/scaly_sparse"):
    registry.select(["chain/hessian"])
  assert [case.name for case, _ in registry.select(["chain/*/scaly", "*/casadi_map_sx:9", "chain"])][:4] == [
    "chain/hess/scaly",
    "chain/jac/scaly",
    "chain/hess/casadi_map_sx",
    "chain/jac/casadi_map_sx",
  ]
  sizes = dict((case.name, sizes) for case, sizes in registry.select(["chain/hess/casadi_map_sx:9", "chain/hess:3"]))
  assert sizes["chain/hess/casadi_map_sx"] == (3, 9) and sizes["chain/hess/scaly"] == (3,)
