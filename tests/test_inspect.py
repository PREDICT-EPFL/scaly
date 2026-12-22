"""``scaly.inspect``: the compiler report's pass times, stage listings and per-procedure counts on small functions."""

from __future__ import annotations

from typing import Annotated
import numpy as np
import pytest

import scaly as sc
from scaly.codegen.toolchain import VectorWidth
from scaly.inspect import inspect_function, main
from scaly.utils.env import (
  _demanded_coords_enabled,
  _demanded_coords_vector_enabled,
  _drop_dead_fills_enabled,
  _restrict_internal_level,
  _sink_partial_stores_enabled,
  _split_static_pieces_enabled,
)

_scaled = sc.Function.build(lambda x: (x.sin() * 2.0 + 1.0).block(), (Annotated[sc.Expr[np.ndarray], 16, "x"],), name="scaled")
_copied = sc.Function.build(lambda a: a[:, 9:18].block(), (Annotated[sc.Expr[np.ndarray], (7, 27), "a"],), name="copied")
_padded = sc.Function.build(lambda x: sc.pad(x.sin(), (0, 12)).block(), (Annotated[sc.Vector4d, "x"],), name="padded")
_square = sc.Function.build(lambda x: (lambda t: (t @ t).block())((x @ x).sin()), (Annotated[sc.Expr[np.ndarray], (8, 8), "x"],), name="square")
_paired = sc.Function.build(lambda x: sc.pad(x[1:3], (0, 2)).scalar(), (Annotated[sc.Vector4d, "x"],), name="paired")
_masked = sc.Function.build(lambda x: (x * sc.const(np.array([1.0, 0.0, 1.0, 0.0]))).scalar(), (Annotated[sc.Vector4d, "x"],), name="masked")
_spilled = sc.Function.build(lambda x: ((x @ x).sin() @ (x @ x).sin()).block(), (Annotated[sc.Expr[np.ndarray], (3, 3), "x"],), name="spilled")
_scratch = sc.extern(sc.CLibrary("scratch"), "scratch", inputs=(Annotated[sc.Vector2d, "x"],), outputs=Annotated[sc.Vector2d, "y"], workspace=9)
_host = sc.Function.build(lambda x: _scratch(x), (Annotated[sc.Vector2d, "x"],), name="host")
_twice = sc.Function.build(lambda x: (_square(x) + _square(x.cos())).block(), (Annotated[sc.Expr[np.ndarray], (8, 8), "x"],), name="twice")

_RANGE_PASSES = ["rangeify", "inline_stores", "scalarize", "schedule"]


def test_every_pass_that_runs_is_timed_and_leaves_a_stage() -> None:
  report = inspect_function(_scaled, vector_width=4)
  program_passes = ["prune_procedures", "merge_procedures"]
  if _split_static_pieces_enabled():
    program_passes.append("static_pieces")
  program_passes.append("pack_masks")
  if _demanded_coords_enabled() or _demanded_coords_vector_enabled():
    program_passes.append("demanded_coords")
  if _drop_dead_fills_enabled():
    program_passes.append("drop_dead_fills")
  program_passes.extend(["pack_workspace", "coalesce_stores", "prepare_scalar", "narrow_tables"])
  if _restrict_internal_level() or _sink_partial_stores_enabled():
    program_passes.append("restrict_internal")

  passes = ["normalize", *_RANGE_PASSES, "verify_range", "bufferize", "fold_reorders", "verify_program", *program_passes, "render_c"]
  assert set(report.seconds) == {*passes, "total"}
  assert all(seconds >= 0 for seconds in report.seconds.values())
  assert report.seconds["total"] >= sum(report.seconds[name] for name in passes)
  summary = report.summary()
  assert all(name in summary for name in passes)
  assert list(report.stages) == ["normalized", *_RANGE_PASSES, "lowered", *program_passes, "c"]


def test_a_diff_shows_what_a_pass_changed() -> None:
  diff = inspect_function(_scaled, vector_width=4).diff("scalarize", "schedule").splitlines()
  assert diff[:2] == ["--- scalarize", "+++ schedule"]
  assert "-  %r0 = range.range dense<16> {axis=loop} : int64" in diff


@pytest.mark.parametrize(
  ("fun", "vector_width", "counts"),
  [
    (_scaled, 1, {"ops": 3, "copies": 0, "zero_fills": 0, "vector_loops": 0}),
    (_scaled, 4, {"ops": 3, "vector_loops": 1, "vector_entries": 16}),
    (_copied, 1, {"ops": 0, "copies": 1, "copied": 63}),
    (_padded, 1, {"ops": 1, "zero_fills": 1, "zeroed": 12}),
    (_paired, 1, {"copies": 1, "copied": 2, "zero_fills": 1, "zeroed": 2}),
    (_masked, 1, {"copies": 2, "copied": 2, "zero_fills": 2, "zeroed": 2}),
  ],
)
def test_a_procedure_counts_its_operations_copies_zero_fills_and_vector_loops(fun, vector_width: VectorWidth, counts: dict[str, int]) -> None:
  (procedure,) = inspect_function(fun, vector_width=vector_width).procedures
  assert {key: getattr(procedure, key) for key in counts} == counts


def test_a_procedure_c_size_covers_its_definition_and_its_vector_helpers() -> None:
  report = inspect_function(_scaled, vector_width=4)
  source = report.source
  start = source.index("static inline __attribute__((always_inline)) void ")
  end = source.index("\n}\n", source.index("void SCALY_KERNEL_scaled(")) + 3
  assert report.procedures[-1].c_bytes == end - start


def test_the_call_tree_shows_each_callee_and_the_workspace_it_adds() -> None:
  report = inspect_function(_twice, vector_width=1, frame_budget=0)
  square, twice = report.procedures
  assert twice.calls == (("square", 2),)
  assert square.workspace == square.own_workspace > 0
  assert square.c_bytes > 0
  assert twice.workspace == twice.own_workspace + square.workspace
  lines = report.summary().splitlines()
  caller = max(i for i, line in enumerate(lines) if line.startswith("twice "))
  assert lines[caller + 1].startswith(" ") and "square" in lines[caller + 1]


def test_own_workspace_includes_alignment_and_external_callees_appear_in_the_tree() -> None:
  (spilled,) = inspect_function(_spilled, vector_width=1, frame_budget=0).procedures
  assert spilled.own_workspace == spilled.workspace == 128
  report = inspect_function(_host, frame_budget=0)
  assert report.externs == {"scratch": 72}
  assert report.procedures[-1].calls == (("scratch", 1),)
  assert any(line.startswith("  scratch") for line in report.summary().splitlines())


def test_the_command_line_prints_a_summary_a_listing_or_a_diff(capsys: pytest.CaptureFixture[str]) -> None:
  target = ["tests.test_inspect:_scaled", "--vector-width", "4"]
  main(target)
  assert capsys.readouterr().out.startswith("scaled: vector_width=4\n")
  main([*target, "--listing", "schedule"])
  assert capsys.readouterr().out.startswith("range.func @scaled(")
  main([*target, "--diff", "scalarize", "schedule"])
  assert "+  %r0 = range.range dense<16> {axis=vector, vector_width=4} : int64" in capsys.readouterr().out
  with pytest.raises(SystemExit):
    main([*target, "--listing", "vectorize"])
  assert "the stages are normalized, rangeify" in capsys.readouterr().err
