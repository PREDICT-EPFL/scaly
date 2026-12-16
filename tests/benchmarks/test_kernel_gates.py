"""Generated-source gates on the benchmark kernels: source size must not grow with the horizon or the
decoder width, and workspace must stay near its recorded baseline. Code generation only, no compile."""

from __future__ import annotations

import math
from pathlib import Path
import re

import pytest

from benchmarks.harness.sweep import PROBLEMS, _dispatch_metrics
from scaly.codegen.c import render_program_c
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.passes.range import lower_function, main_proc

pytestmark = pytest.mark.slow


def _build(tmp_path: Path, problem: str, size: int) -> dict:
  out = tmp_path / f"{problem}_{size}"
  out.mkdir()
  return PROBLEMS[problem].build(size, "scaly", out)


def test_race_cars_jacobian_preserves_the_horizon_loop(tmp_path: Path) -> None:
  small, large = (_build(tmp_path, "race_cars_jac", size) for size in (5, 50))
  assert large["source_lines"] < 1.2 * small["source_lines"]
  assert int(large["workspace_bytes"]) <= 8 * 3 * 2100


def test_race_cars_jacobian_range_stage_computes_its_shared_values_once(tmp_path: Path) -> None:
  # #596: Range IR names what the stage's stores share, runs the stage's invariants such as dt / 6
  # before the stage loop, and broadcasts each parameter instead of filling lanes one by one.
  kernel = _build(tmp_path, "race_cars_jac", 50)["callable"]
  ranged = lower_function(kernel, vector_width=4)
  # The retired Program IR lowering did 470 operations per stage; Range IR may do at most 5% more.
  ops = _dispatch_metrics(kernel, ranged)[2]
  assert isinstance(ops, int) and ops <= 493
  stage = max((n for n in walk_program(ranged) if n.op == ProgramOp.FOR and n.attrs.get("vector_mapped")), key=lambda n: len(list(walk_program(n))))
  assert not [n for n in walk_program(stage) if n.op == ProgramOp.DIV and n.args[1].attrs.get("value") in (2.0, 6.0)]
  helper = re.search(rf"void {stage.attrs['vector_helper']}\(.*?\n}}", render_program_c(ranged, kernel), re.DOTALL)
  assert helper is not None and re.search(r"\bp\[", helper.group()) and not re.search(r"\[k\] = p\[", helper.group())


def test_chain_jacobian_preserves_the_mass_loop(tmp_path: Path) -> None:
  lines = []
  for size in (33, 65):
    _build(tmp_path, "chain_jac", size)
    source = next((tmp_path / f"chain_jac_{size}").glob("*.c")).read_text()
    bodies = re.findall(rf"^static[^\n]+ chain_ode_M{size}_fwd_\w+\([^\n]*\) \{{\n.*?^\}}", source, re.MULTILINE | re.DOTALL)
    assert bodies
    lines.append(sum(len(body.splitlines()) for body in bodies))
  assert lines[1] < 1.2 * lines[0]


def test_npmpc_jacobian_source_is_independent_of_horizon_and_width(tmp_path: Path) -> None:
  small, large, wide = _build(tmp_path, "npmpc_jac", 6), _build(tmp_path, "npmpc_jac", 100), _build(tmp_path, "npmpc_decoder_jac", 128)
  assert large["source_lines"] < 1.2 * small["source_lines"]
  assert wide["source_lines"] < 1.2 * small["source_lines"]
  assert int(small["workspace_bytes"]) == int(large["workspace_bytes"]) == 0


def test_npmpc_lagrangian_hessian_source_is_independent_of_horizon_and_width(tmp_path: Path) -> None:
  # This is the kernel that caught an unrolled objective: a cost built as a Python loop over stages
  # grows the Hessian source linearly and, past roughly 75 stages, exceeds the Program IR passes'
  # recursion depth. Scanning the cost keeps it constant, so the gate is on the horizon as well as the width.
  small, large, wide = _build(tmp_path, "npmpc", 6), _build(tmp_path, "npmpc", 100), _build(tmp_path, "npmpc_decoder", 128)
  assert large["source_lines"] < 1.2 * small["source_lines"]
  assert small["nnz"] < large["nnz"], "the Hessian pattern must grow with the horizon even though its source does not"
  assert wide["source_lines"] < 1.2 * small["source_lines"]


def test_chain_hessian_workspace_reads_its_transposed_blocks_in_place(tmp_path: Path) -> None:
  # The stacked stage Hessians are scattered into the dense assembly through a transpose; read in
  # place, that transpose holds no copy (109,944 doubles before #69, 66,744 after).
  assert int(_build(tmp_path, "chain", 5)["workspace_bytes"]) < 8 * 100_000


def test_race_cars_lagrangian_hessian_needs_no_workspace(tmp_path: Path) -> None:
  assert int(_build(tmp_path, "race_cars", 5)["workspace_bytes"]) == 0


def test_chain_hessian_assembly_forms_no_dense_buffer(tmp_path: Path) -> None:
  # #427: the recovery gather reads the stage and cost blocks where they are stored, instead of a
  # dense buffer of one row per color, 24 x 981 doubles at M=5, that they are first added into.
  built = _build(tmp_path, "chain", 5)
  seen: dict[str, ProgramNode] = {}
  lower_function(built["callable"], observe=seen.__setitem__)
  dense = built["coloring_width"] * built["n_cols"]
  assert not [b for b in walk_program(main_proc(seen["lowered"])) if b.op == ProgramOp.BUFFER and math.prod(b.attrs["shape"]) == dense]


def test_chain_m9_hessian_stage_reaches_the_october_operation_count(tmp_path: Path) -> None:
  # #427's gate: at most about 47,000 operations per stage and 1.65 MB of C with default budgets,
  # where 58,541 and 2.32 MB came from stage-independent terminal entries keeping the stage whole.
  # Range IR does 47,017, against 46,736 for the October lowering: 540 more additions, 226 fewer
  # multiplications and 33 fewer divisions.
  built = _build(tmp_path, "chain", 9)
  assert built["dispatch_arithmetic"] <= 47_100
  assert built["source_bytes"] <= 1_650_000
