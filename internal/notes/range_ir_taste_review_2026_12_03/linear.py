import sys, time, scaly as sc
from scaly.passes.range import lower_function_range

def chain(depth, tag):
  @sc.function(sc.arg("x", 4), name=f"twice_{tag}_{depth}")
  def f(x):
    for _ in range(depth):
      x = (x * 1.01).sin() + x
    return x
  return f

def cheap(depth, tag):
  @sc.function(sc.arg("x", 4), name=f"cheap_{tag}_{depth}")
  def f(x):
    for _ in range(depth):
      x = x[::-1] * 1.01 + x
    return x
  return f

sys.setrecursionlimit(100000)
for build in (chain, cheap):
  times = {}
  for d in (200, 2000):
    best = 1e9
    for rep in range(3):
      fn = build(d, rep)
      t = time.perf_counter(); lower_function_range(fn); best = min(best, time.perf_counter() - t)
    times[d] = best
  print(build.__name__, {k: round(v, 3) for k, v in times.items()}, "ratio", round(times[2000] / times[200], 1))
