"""Range IR against default lowering on ``race_cars_jac`` at four lanes: dispatch operations per stage,
the stage loop's parameter reads, and whether ``dt / 6`` and ``dt / 2`` run inside the stage loop.

Run from the repository root: ``uv run internal/notes/range_shared_values_2026_12_08/race_cars_jac.py``.
"""

import os
import re
import sys

sys.path.insert(0, os.getcwd())

from benchmarks.harness.sweep import _descriptor_kernel, _dispatch_metrics
from benchmarks.problems.race_cars.closed_loop import EpisodeConfig, _race_car_nlp
from scaly.codegen.c import render_program_c
from scaly.ir.program import ProgramOp, walk_program
from scaly.passes.lowering import lower_function, main_proc
from scaly.passes.range import lower_function_range

print("N,range_ops,default_ops,ratio,range_frame_bytes,default_frame_bytes,lane_loops_reading_p,p_reads,dt_divisions_in_stage_loop")
for horizon in (5, 50, 400):
  kernel = _descriptor_kernel(_race_car_nlp(EpisodeConfig(horizon=horizon)), "jac")[0]
  ranged, default = lower_function_range(kernel, vector_width=4), lower_function(kernel, lanes=4)
  range_ops, default_ops = _dispatch_metrics(kernel, ranged)[2], _dispatch_metrics(kernel, default)[2]
  assert isinstance(range_ops, int) and isinstance(default_ops, int)
  stage = max((n for n in walk_program(ranged) if n.op == ProgramOp.FOR and n.attrs.get("vector_mapped")), key=lambda n: len(list(walk_program(n))))
  inside = sum(n.op == ProgramOp.DIV and n.args[1].attrs.get("value") in (2.0, 6.0) for n in walk_program(stage))
  helper = re.search(rf"void {stage.attrs['vector_helper']}\(.*?\n}}", render_program_c(ranged, kernel), re.DOTALL)
  assert helper is not None
  lane_loops, reads = len(re.findall(r"\[k\] = p\[", helper.group())), len(re.findall(r"\bp\[", helper.group()))
  frames = main_proc(ranged).attrs["frame_bytes"], main_proc(default).attrs["frame_bytes"]
  print(f"{horizon},{range_ops},{default_ops},{range_ops / default_ops:.3f},{frames[0]},{frames[1]},{lane_loops},{reads},{inside}")
