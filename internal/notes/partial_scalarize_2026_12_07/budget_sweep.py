import sys
import scaly.passes.range as pr
from scaly.passes.range.schedule import ScheduleTarget
from scaly.ir.program import ProgramOp
from tests.passes.range.counting import executed
from benchmarks.harness.sweep import _descriptor_kernel
from benchmarks.problems.race_cars.closed_loop import EpisodeConfig, _race_car_nlp
fun = _descriptor_kernel(_race_car_nlp(EpisodeConfig(horizon=5)), "hess")[0]
for budget in map(int, sys.argv[1:]):
  pr.ScheduleTarget = lambda budget=budget, **kw: ScheduleTarget(**kw, scalarize_budget=budget)
  counts = executed(pr.lower_function_range(fun, vector_width=1))
  print(budget, counts[ProgramOp.MUL], counts[ProgramOp.DIV], counts[ProgramOp.STORE], flush=True)
