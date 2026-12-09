import sys
import scaly, scaly.passes.range as pr
from scaly.ir.program import ProgramOp
from tests.passes.range.counting import executed
from scaly.passes.range.inline_stores import _EXPENSIVE
from benchmarks.harness.sweep import _descriptor_kernel, _npmpc_cell
from benchmarks.problems.race_cars.closed_loop import EpisodeConfig, _race_car_nlp
from benchmarks.problems import chain, npmpc
from benchmarks.problems.unbumpercars.common import ClosedLoopConfig, FilterConfig
from benchmarks.problems.unbumpercars.filters import build_scaly_nlp
print("# scaly from", scaly.__file__, file=sys.stderr)
cases = []
for kind in ("hess", "jac"):
  for n in (5, 10, 20, 40):
    cases.append((f"race_cars {kind} N={n}", lambda n=n, kind=kind: _descriptor_kernel(_race_car_nlp(EpisodeConfig(horizon=n)), kind)[0]))
  for m in (3, 5, 8, 12):
    cases.append((f"chain {kind} M={m}", lambda m=m, kind=kind: _descriptor_kernel(chain.chain_nlp(m, chain.HORIZON), kind)[0]))
  for n in (10, 20):
    cases.append((f"npmpc {kind} N={n}", lambda n=n, kind=kind: _descriptor_kernel(npmpc.npmpc_nlp(*_npmpc_cell("npmpc", n)[:2]), kind)[0]))
for c in (2,):
  cases.append((f"unbumpercars hess C={c}", lambda c=c: _descriptor_kernel(build_scaly_nlp(ClosedLoopConfig(ncars=c), FilterConfig(model="dt")), "hess")[0]))
for name, build in cases:
  for width in (1,):
    k = executed(pr.lower_function_range(build(), vector_width=width))
    print(f"{name}\tw={width}\t{k[ProgramOp.MUL]}\t{k[ProgramOp.DIV]}\t{k[ProgramOp.ADD]+k[ProgramOp.SUB]}\t{k[ProgramOp.SELECT]}\t{sum(k[op] for op in _EXPENSIVE)}\t{k[ProgramOp.STORE]}", flush=True)
