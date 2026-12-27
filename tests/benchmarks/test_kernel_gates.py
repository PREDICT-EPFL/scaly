"""Generated-source gates on the benchmark kernels: source size must not grow with the horizon or the
decoder width, and workspace must stay near its recorded baseline. Code generation only, no compile."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Annotated

import numpy as np
import pytest

import scaly as sc
from scaly.codegen import render_c_module, render_c_source
from scaly.codegen.c import render_program_c
from scaly.function.concrete import ConcreteFunction
from scaly.function.model import as_concrete
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.passes.range import lower_function, main_proc
from benchmarks import registry
from benchmarks.harness.cell import render
from benchmarks.harness.dispatch import dispatch_metrics
from tests.passes.range.counting import executed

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


@pytest.mark.parametrize(("case", "size", "multiplies"), [("npmpc/jac/scaly", 12, 85_400), ("npmpc_decoder/jac/scaly", 64, 293_000)])
def test_npmpc_jacobian_tests_no_support_at_run_time(case: str, size: int, multiplies: int) -> None:
  counts = executed(lower_function(as_concrete(registry.CASES[case].build(size))))
  assert counts[ProgramOp.SELECT] <= 540
  assert counts[ProgramOp.MUL] <= multiplies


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


@pytest.mark.parametrize(("case", "size"), [("race_cars/hess/scaly", 400), *(("chain/hess/scaly", size) for size in (3, 5, 9))])
def test_a_lagrangian_hessian_needs_no_workspace(case: str, size: int) -> None:
  program = lower_function(as_concrete(registry.CASES[case].build(size)), vector_width=4)
  assert main_proc(program).attrs["sz_w"] == 0


def test_race_cars_hessian_scratch_is_the_same_at_every_horizon() -> None:
  scratch = []
  for horizon in (40, 80):
    program = lower_function(as_concrete(registry.CASES["race_cars/hess/scaly"].build(horizon)), vector_width=4)
    buffers = [n for n in walk_program(main_proc(program)) if n.op == ProgramOp.BUFFER and n.attrs.get("address_space") == "private"]
    scratch.append(sorted(int(np.prod(n.attrs["shape"])) for n in buffers))
  assert scratch[0] == scratch[1]


def test_chain_jacobian_needs_no_buffer() -> None:
  program = lower_function(as_concrete(registry.CASES["chain/jac/scaly"].build(3)), vector_width=4)
  assert not [n for n in walk_program(main_proc(program)) if n.op == ProgramOp.BUFFER and n.attrs.get("address_space") == "private"]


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


def _unbumpercars_hessian(ncars: int) -> ConcreteFunction:
  return as_concrete(registry.CASES["unbumpercars/hess/scaly"].build(ncars))


def test_unbumpercars_scalar_hessian_stays_within_its_source_and_workspace_budgets() -> None:
  # The scalar lowering of the typed problem's Hessian takes 92 KB of C and 8 KB of workspace. A call
  # boundary that materializes the batched forward-mode seed tables would exceed the bounds.
  module = render_c_module(_unbumpercars_hessian(2), vector_width=1)
  assert len(module.body.encode()) < 200_000
  assert module.workspace_size < 100_000


def test_unbumpercars_hessian_keeps_its_car_and_pair_loops() -> None:
  # Range IR inlines the row functions, so the step and wall rows become a loop over the cars and the
  # pair rows a loop over the pairs. The source-line bound is what catches unrolled wall rows, since
  # the car loops include the step. Storage for every car grows with C, so the loops are compared by
  # how many loops and buffers they hold, not by their shapes. With four cars some loops are too short for lanes.
  lines, families = [], []
  for ncars in (8, 16):
    module = render_c_module(_unbumpercars_hessian(ncars))
    lines.append(len(module.body.splitlines()))
    family_of = {ncars: "car", ncars * (ncars - 1) // 2: "pair"}
    found = []
    for node in walk_program(main_proc(module.program)):
      if node.op != ProgramOp.FOR:
        continue
      if node.attrs.get("vector_mapped"):
        trips = int(node.attrs["vector_count"])
      elif node.args[0].attrs.get("mapped"):
        trips = int(node.args[0].args[1].attrs["value"])
      else:
        continue
      body = list(walk_program(node))[1:]
      found.append((family_of.get(trips, str(trips)), sum(n.op == ProgramOp.FOR for n in body), sum(n.op == ProgramOp.BUFFER for n in body)))
    assert {"pair", "car"} <= {family for family, _, _ in found}, f"the Hessian lost a mapped row family at C={ncars}: {found}"
    families.append(sorted(found))
  assert lines[1] - lines[0] < 100, f"the Hessian source grew with the car count from C=8 to C=16: {lines}"
  assert families[0] == families[1], f"the Hessian's car and pair loops changed between C=8 and C=16: {families}"


def test_unbumpercars_c32_hessian_assembly_reads_narrow_index_tables() -> None:
  """The C=32 Hessian assembly loops, over 3,379 and 3,441 positions, read their 24 index tables at the width the entries need."""
  program = lower_function(_unbumpercars_hessian(32), vector_width="auto")
  tables = {n.attrs["name"]: n for n in walk_program(program) if n.op == ProgramOp.BUFFER and n.attrs.get("index_table")}
  # A vectorized loop records its trip count; a scalar one has it as the stop of its range.
  assembly = [
    n
    for n in walk_program(program)
    if n.op == ProgramOp.FOR and (n.attrs.get("vector_count") or n.args[0].args[1].attrs.get("value")) in (3379, 3441)
  ]
  read = {v.attrs["buffer"] for loop in assembly for v in walk_program(loop) if v.op == ProgramOp.VIEW and v.attrs["buffer"] in tables}
  size = sum(len(tables[name].attrs["values"]) * tables[name].dtype.itemsize for name in read)
  assert len(read) == 24 and size <= 204_600, f"{len(read)} assembly tables take {size} bytes"


def test_gathered_pair_rows_keep_their_loops_in_the_sparse_jacobian() -> None:
  """Rows over every pair of bodies, gathered from a mapped step's output, and rows per body stay
  loops in the sparse Jacobian, so its source does not grow with the number of bodies. This is the
  shape of a centralized one-step barrier filter."""
  type Body = Annotated[sc.VectorXd, 3]

  @sc.function("pair_gate_step")
  def body_step(x: Body, u: Annotated[sc.VectorXd, 2]) -> Annotated[Body, "next"]:
    return sc.stack([x[0] + 0.1 * x[2].cos() * u[0], x[1] + 0.1 * x[2].sin() * u[0], x[2] + 0.1 * u[1]])

  @sc.function("pair_gate_pair")
  def pair_row(xi: Body, xj: Body, xi_next: Body, xj_next: Body) -> Annotated[sc.Vector1d, "g"]:
    d, d_prev = xj_next[:2] - xi_next[:2], xj[:2] - xi[:2]
    return sc.stack([(sc.dot(d, d) + 0.01).sqrt() ** 0.84 - 0.5 * (sc.dot(d_prev, d_prev) + 0.01).sqrt()])

  @sc.function("pair_gate_wall")
  def wall_rows(x: Body, x_next: Body) -> Annotated[sc.Vector2d, "g"]:
    return sc.stack([x_next[0] - 0.5 * x[0], 10.0 - x_next[1] * x_next[2].cos()])

  def jacobian_lines(n: int) -> int:
    n_pairs = n * (n - 1) // 2
    idx_i, idx_j = [np.concatenate([np.arange(3) + 3 * k for k in bodies]) for bodies in np.triu_indices(n, k=1)]

    @sc.function(f"pair_gate_rows_{n}")
    def rows(
      u: Annotated[sc.VectorXd, 2 * n], x: Annotated[sc.DenseTensor, sc.TensorType((3 * n,), diff=False)]
    ) -> Annotated[sc.VectorXd, n_pairs + 2 * n, "g"]:
      x_next = sc.vmap(body_step, n)(x, u).ravel()
      pairs = sc.vmap(pair_row, n_pairs)(sc.gather(x, idx_i), sc.gather(x, idx_j), sc.gather(x_next, idx_i), sc.gather(x_next, idx_j)).ravel()
      return sc.concat([pairs, sc.vmap(wall_rows, n)(x, x_next).ravel()])

    return len(render_c_source(rows.factory(f"pair_gate_jac_{n}", ["u", "x"], [sc.factory.SpJac("g", "u")])).splitlines())

  lines = [jacobian_lines(n) for n in (4, 8)]
  assert lines[1] - lines[0] < 100, f"the Jacobian source grew with the number of bodies from 4 to 8: {lines}"
