"""Generated-source gates on the benchmark kernels: source size must not grow with the horizon or the
decoder width, and workspace must stay near its recorded baseline. Code generation only, no compile."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Annotated

import pytest

import scaly as sc
from scaly.codegen.c import render_program_c
from scaly.function.concrete import ConcreteFunction
from scaly.function.model import as_concrete
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.passes.range import lower_function, main_proc
from benchmarks import registry
from benchmarks.harness.cell import render
from benchmarks.harness.dispatch import dispatch_metrics

pytestmark = pytest.mark.slow


@dataclass
class _Kernel:
  function: ConcreteFunction
  source: str
  workspace_bytes: int
  dispatch_arithmetic: int | str

  @property
  def source_lines(self) -> int:
    return self.source.count("\n") + 1


def _build(tmp_path: Path, case: str, size: int) -> _Kernel:
  out = tmp_path / case.replace("/", "_") / str(size)
  out.mkdir(parents=True)
  function = as_concrete(registry.CASES[case].build(size))
  rendered = render(function, out)
  return _Kernel(function, (out / rendered.sources[0][0]).read_text(), rendered.workspace_bytes, rendered.dispatch[2])


def test_race_cars_jacobian_preserves_the_horizon_loop(tmp_path: Path) -> None:
  small, large = (_build(tmp_path, "race_cars/jac/scaly", size) for size in (5, 50))
  assert large.source_lines < 1.2 * small.source_lines
  assert large.workspace_bytes <= 8 * 3 * 2100


def test_race_cars_jacobian_range_stage_computes_its_shared_values_once(tmp_path: Path) -> None:
  # #596: Range IR names what the stage's stores share, runs the stage's invariants such as dt / 6
  # before the stage loop, and broadcasts each parameter instead of filling lanes one by one.
  kernel = _build(tmp_path, "race_cars/jac/scaly", 50).function
  ranged = lower_function(kernel, vector_width=4)
  # The retired Program IR lowering did 470 operations per stage; Range IR may do at most 5% more.
  ops = dispatch_metrics(kernel, ranged)[2]
  assert isinstance(ops, int) and ops <= 493
  stage = max((n for n in walk_program(ranged) if n.op == ProgramOp.FOR and n.attrs.get("vector_mapped")), key=lambda n: len(list(walk_program(n))))
  assert not [n for n in walk_program(stage) if n.op == ProgramOp.DIV and n.args[1].attrs.get("value") in (2.0, 6.0)]
  helper = re.search(rf"void {stage.attrs['vector_helper']}\(.*?\n}}", render_program_c(ranged, kernel), re.DOTALL)
  assert helper is not None and re.search(r"\bp\[", helper.group()) and not re.search(r"\[k\] = p\[", helper.group())


def test_chain_jacobian_preserves_the_mass_loop(tmp_path: Path) -> None:
  lines = []
  for size in (33, 65):
    source = _build(tmp_path, "chain/jac/scaly", size).source
    bodies = re.findall(rf"^static[^\n]+ chain_ode_M{size}_fwd_\w+\([^\n]*\) \{{\n.*?^\}}", source, re.MULTILINE | re.DOTALL)
    assert bodies
    lines.append(sum(len(body.splitlines()) for body in bodies))
  assert lines[1] < 1.2 * lines[0]


def test_npmpc_jacobian_source_is_independent_of_horizon_and_width(tmp_path: Path) -> None:
  small, large, wide = (
    _build(tmp_path, "npmpc/jac/scaly", 6),
    _build(tmp_path, "npmpc/jac/scaly", 100),
    _build(tmp_path, "npmpc_decoder/jac/scaly", 128),
  )
  assert large.source_lines < 1.2 * small.source_lines
  assert wide.source_lines < 1.2 * small.source_lines
  assert small.workspace_bytes == large.workspace_bytes == 0


def test_npmpc_lagrangian_hessian_source_is_independent_of_horizon_and_width(tmp_path: Path) -> None:
  # This is the kernel that caught an unrolled objective: a cost built as a Python loop over stages
  # grows the Hessian source linearly and, past roughly 75 stages, exceeds the Program IR passes'
  # recursion depth. Scanning the cost keeps it constant, so the gate is on the horizon as well as the width.
  small, large, wide = (
    _build(tmp_path, "npmpc/hess/scaly", 6),
    _build(tmp_path, "npmpc/hess/scaly", 100),
    _build(tmp_path, "npmpc_decoder/hess/scaly", 128),
  )
  assert large.source_lines < 1.2 * small.source_lines
  nnz = [kernel.function.output_spec.types[0].storage_size for kernel in (small, large)]
  assert nnz[0] < nnz[1], "the Hessian pattern must grow with the horizon even though its source does not"
  assert wide.source_lines < 1.2 * small.source_lines


def test_chain_hessian_workspace_reads_its_transposed_blocks_in_place(tmp_path: Path) -> None:
  # The stacked stage Hessians are scattered into the dense assembly through a transpose; read in
  # place, that transpose holds no copy (109,944 doubles before #69, 66,744 after).
  assert _build(tmp_path, "chain/hess/scaly", 5).workspace_bytes < 8 * 100_000


def test_race_cars_lagrangian_hessian_needs_no_workspace(tmp_path: Path) -> None:
  assert _build(tmp_path, "race_cars/hess/scaly", 5).workspace_bytes == 0


def test_chain_hessian_assembly_forms_no_dense_buffer(tmp_path: Path) -> None:
  # #427: the recovery gather reads the stage and cost blocks where they are stored, instead of a
  # dense buffer of one row per color, 24 x 981 doubles at M=5, that they are first added into.
  built = _build(tmp_path, "chain/hess/scaly", 5)
  seen: dict[str, ProgramNode] = {}
  lower_function(built.function, observe=seen.__setitem__)
  width = built.function.output_coloring_widths[0]
  assert width is not None
  dense = width * built.function.input_spec.types[0].storage_size
  assert not [b for b in walk_program(main_proc(seen["lowered"])) if b.op == ProgramOp.BUFFER and math.prod(b.attrs["shape"]) == dense]


def test_chain_m9_hessian_stage_reaches_the_october_operation_count(tmp_path: Path) -> None:
  # #427's gate: at most about 47,000 operations per stage and 1.65 MB of C with default budgets,
  # where 58,541 and 2.32 MB came from stage-independent terminal entries keeping the stage whole.
  # Range IR does 47,017, against 46,736 for the October lowering: 540 more additions, 226 fewer
  # multiplications and 33 fewer divisions.
  built = _build(tmp_path, "chain/hess/scaly", 9)
  assert isinstance(built.dispatch_arithmetic, int) and built.dispatch_arithmetic <= 47_100
  assert len(built.source.encode()) <= 1_650_000


def test_a_scalar_hint_makes_the_mapped_stage_hessian_straight_line() -> None:
  """A ``.scalar()`` hint on a mapped stage's output makes the stage of the Lagrangian Hessian
  straight-line code, with no loop and no call left, as in the chain benchmark's equality stage."""
  nx, nu, horizon = 6, 2, 4
  nz = nx + nu
  type State = Annotated[sc.VectorXd, nx]
  type Physics = Annotated[sc.DenseTensor, sc.TensorType((2,), diff=False)]

  @sc.function("hint_gate_ode")
  def ode(x: State, u: Annotated[sc.VectorXd, nu], params: Physics) -> Annotated[State, "dx"]:
    position, velocity = x[:3], x[3:]
    return sc.concat([velocity, -params[0] * position.sin() * (position @ position) + params[1] * sc.concat([u, u[:1]])])

  @sc.function("hint_gate_stage")
  def stage(z: Annotated[sc.VectorXd, nz], xnext: State, params: Physics) -> Annotated[State, "eq"]:
    x, u = z[:nx], z[nx:]
    k1 = ode(x, u, params)
    k2 = ode(x + 0.05 * k1, u, params)
    return (x + 0.1 * k2 - xnext).scalar()

  type Parameters = Annotated[sc.DenseTensor, sc.TensorType((nx + 2,), diff=False)]
  type Multipliers = Annotated[sc.DenseTensor, sc.TensorType((nx * (horizon + 1),), diff=False)]

  @sc.function("hint_gate_hessian")
  def hessian(z: Annotated[sc.VectorXd, horizon * nz + nx], p: Parameters, lam: Multipliers) -> Annotated[sc.VectorXd, "h"]:
    mapped = sc.vmap(stage, horizon)(sc.window(z, 0, nz), sc.window(z, nz, nz), sc.window(p, nx, 0)).ravel()
    eq = sc.concat([z[:nx] - p[:nx], mapped])
    return sc.values(sc.sparse_hessian(lam @ eq, z, triangle="lower"))

  proc = main_proc(lower_function(hessian))
  stages = [n for n in proc.args if n.op == ProgramOp.FOR and n.args[0].attrs.get("mapped")]
  assert len(stages) == 1, [n.args[0].attrs for n in proc.args if n.op == ProgramOp.FOR]
  assert not any(n.op in (ProgramOp.FOR, ProgramOp.CALL) for stmt in stages[0].args[1:] for n in walk_program(stmt)), (
    "the hinted stage Hessian keeps a loop or a call"
  )
