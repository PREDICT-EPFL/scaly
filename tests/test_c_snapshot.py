"""Generated-C snapshots: the gate that says a refactor did not change what scaly emits.

A refactor of the IR, the passes or the renderer must leave the generated C identical, so this
pins it byte for byte. Each corpus entry covers one lowering path — a forward function in float64 and in float32, a dense
Jacobian, a compact sparse Jacobian, a VMAP workload, a wide function using most of the math surface, a workspace spill, and a solver-bearing graph — and every run re-renders and diffs
against the recorded source and header. A diff means something semantic moved with the code. Byte
equality also keeps the JIT cache key stable: it hashes the source, and the header pins the ABI
signature that goes in with it.

Take a fresh snapshot before starting a refactor and leave it alone until the work lands:
regenerating a baseline mid-flight is the defect, not the fix, because it is the one thing that can
turn a real behavior change green. After a *deliberate* codegen change, regenerate in the same diff
and review what moved: ``uv run python -m tests.test_c_snapshot``.
"""

from __future__ import annotations

import sys
from pathlib import Path

from scaly.ir.expr import _scatter_zero

import numpy as np
import pytest

import scaly as sc
from tests.solvers.problem_helpers import build_qp
from scaly.codegen import render_c_api_header, render_c_source, render_c_module
from scaly.solvers.registry import available_backends

BASELINE = Path(__file__).resolve().parent / "baseline" / "c"
N_STAGES = 3
WEIGHTS = (np.arange(40 * 40, dtype=np.float64).reshape(40, 40) % 7 - 3.0) / 11.0


def _dynamics(dtype: str = "float64") -> sc.Function:
  """Elementwise math, slicing, a reduction and a concat."""
  z, u = (sc.TensorType((n,), dtype=sc.dtypes.from_name(dtype)) for n in (4, 2))

  @sc.function(sc.group(sc.arg("z", z), sc.arg("u", u)), outputs=sc.arg("znext"), name="dynamics" if dtype == "float64" else f"dynamics_{dtype}")
  def dynamics(inputs: tuple[sc.Expr, sc.Expr]) -> sc.Expr:
    z, u = inputs
    pos, vel = z[:2], z[2:]
    drag = 0.1 * sc.sumsqr(vel)
    return sc.concat([pos + 0.05 * vel, vel + 0.05 * (u - drag * vel)])

  return dynamics


def _shooting() -> sc.Function:
  """Multiple shooting defect over ``N_STAGES`` VMAP iterations."""

  @sc.function(sc.group(sc.arg("z", 4 * (N_STAGES + 1)), sc.arg("u", 2 * N_STAGES)), outputs=sc.arg("eq"), name="shooting")
  def shooting(inputs: tuple[sc.Expr, sc.Expr]) -> sc.Expr:
    z, u = inputs
    return sc.vmap(_dynamics(), N_STAGES)((sc.window(z, 0, 4), u)).ravel() - z[4:]

  return shooting


def _wide() -> sc.Function:
  """Two outputs, a 40x40 matmul either way round, the transcendental surface, and a scatter."""

  @sc.function(sc.group(sc.arg("x", 40), sc.arg("y", 40)), outputs=sc.group(sc.arg("z"), sc.arg("tail")), name="wide")
  def wide(inputs: tuple[sc.Expr, sc.Expr]) -> tuple[sc.Expr, sc.Expr]:
    x, y = inputs
    h = sc.const(WEIGHTS) @ x
    a = sc.maximum(h, 0.0) - sc.minimum(h, 0.0) * 0.5
    b = sc.atan2(a, y) + (a**2.5) / (1.0 + y.abs())
    trig = a.sin() * b.cos() + a.tan() + (a * 0.1).asin() + (b * 0.1).acos() + b.atan()
    hyp = a.sinh() + b.cosh() + b.tanh() + a.erf()
    c = (a.exp() + b.sqrt().log()) * (trig + hyp) + (a.floor() + b.ceil())
    z = sc.const(WEIGHTS).T @ (c / (1.0 + y * y))
    return (z, _scatter_zero(z[:4], np.array([3, 1, 2, 0]), (4,)))

  return wide


def _multi_output_vmap() -> sc.Function:
  @sc.function(sc.arg("x", 2), outputs=sc.group(sc.arg("vector"), sc.arg("total")))
  def pair(x: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    return x.sin().block(), x.sum().block()

  @sc.function(sc.arg("xs", (5, 2)), outputs=sc.group(sc.arg("vectors"), sc.arg("totals")))
  def multi_output(xs: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    return sc.vmap(pair, 5)(xs)

  return multi_output


def _workspace() -> sc.Function:
  """A shared intermediate large enough to spill after expression normalization."""

  @sc.function(sc.arg("x", 16384), outputs=sc.group(sc.arg("sum"), sc.arg("sumsqr")), name="workspace")
  def workspace(x: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    value = x.sin()
    return (value.sum(), (value * value).sum())

  return workspace


def _seed_pairs() -> sc.Function:
  mask = (np.arange(12)[:, None] % 4 == np.arange(4)).astype(float)

  @sc.function(sc.arg("x", 4), sc.arg("d", (12, 4)), outputs=sc.arg("y"), name="seed_pair_stage")
  def stage(x: sc.Expr, d: sc.Expr) -> sc.Expr:
    return (d * x.cos()).sum(axis=1).block()

  @sc.function(sc.arg("x", (3, 4)), sc.arg("d", (3, 12, 4)), outputs=sc.arg("y"), name="seed_pair_map")
  def mapped(x: sc.Expr, d: sc.Expr) -> sc.Expr:
    return sc.vmap(stage, 3)(x, d * sc.const(mask))

  return mapped


def _qp_host() -> sc.Function:
  """A host function whose graph reaches a solver through a nested call."""

  @sc.function(sc.arg("mu", 2), outputs=sc.arg("cost"), name="qp_host")
  def qp_host(mu: sc.Expr) -> sc.Expr:
    qp = build_qp(P=sc.const(np.eye(2)), c=-mu, name="corpus_qp")
    return sc.sumsqr(qp(mu)[0])

  return qp_host


CORPUS = {
  "forward": _dynamics,
  "float32": lambda: _dynamics("float32"),
  "jac": lambda: sc.jacobian(_dynamics(), "znext", "z"),
  "vmap": _shooting,
  "vmap_multi": _multi_output_vmap,
  "spjac": lambda: sc.sparse_jacobian(_shooting(), "eq", "z"),
  "wide": _wide,
  "workspace": _workspace,
  "seed_pairs": _seed_pairs,
}
SOLVER_CORPUS = {"solver": _qp_host}


def _rendered(fun: sc.Function) -> dict[str, str]:
  result = {".c": render_c_source(fun), ".h": render_c_api_header(fun)}
  libraries = render_c_module(fun)._libraries
  if libraries:
    result[".extern.c"] = "\n".join(source for library in libraries for _, source in library.sources)
  return result


@pytest.mark.default_lowering("the snapshots are regenerated from Range IR in #562")
@pytest.mark.parametrize("name", sorted(CORPUS))
def test_generated_c_matches_snapshot(name: str) -> None:
  for suffix, text in _rendered(CORPUS[name]()).items():
    assert text == (BASELINE / f"{name}{suffix}").read_text(), f"{name}{suffix} moved"


@pytest.mark.default_lowering("the snapshots are regenerated from Range IR in #562")
@pytest.mark.solver("piqp")
@pytest.mark.parametrize("name", sorted(SOLVER_CORPUS))
def test_generated_solver_c_matches_snapshot(name: str) -> None:
  for suffix, text in _rendered(SOLVER_CORPUS[name]()).items():
    assert text == (BASELINE / f"{name}{suffix}").read_text(), f"{name}{suffix} moved"


def test_baseline_holds_exactly_the_corpus() -> None:
  """A dropped corpus entry is a silently narrower gate, and an orphan baseline is never read."""
  expected = {f"{name}{suffix}" for name in (*CORPUS, *SOLVER_CORPUS) for suffix in (".c", ".h")}
  expected.update(f"{name}.extern.c" for name in SOLVER_CORPUS)
  assert {p.name for p in BASELINE.iterdir()} == expected


def main() -> int:
  BASELINE.mkdir(parents=True, exist_ok=True)
  builders = dict(CORPUS)
  if "piqp" in available_backends():
    builders |= SOLVER_CORPUS
  else:
    print("skipping the solver entry: the scaly-piqp plugin is not installed")
  for name, build in sorted(builders.items()):
    fun = build()
    for suffix, text in _rendered(fun).items():
      path = BASELINE / f"{name}{suffix}"
      changed = not path.exists() or path.read_text() != text
      path.write_text(text)
      print(f"{'CHANGED' if changed else 'unchanged'}: {path.name} ({len(text.splitlines())} lines)")
  for path in sorted(BASELINE.iterdir()):
    if path.name not in {f"{name}{suffix}" for name in (*CORPUS, *SOLVER_CORPUS) for suffix in (".c", ".h", ".extern.c")}:
      path.unlink()
      print(f"removed orphan: {path.name}")
  print("\nA CHANGED line during phases 1-6 of the restructure is a bug in the refactor, not an update.")
  return 0


if __name__ == "__main__":
  sys.exit(main())
