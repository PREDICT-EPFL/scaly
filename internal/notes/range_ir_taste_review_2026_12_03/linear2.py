import sys, time, cProfile, pstats, scaly as sc
from scaly.passes.range import lower_function_range
from scaly.passes.lowering import lower_function

def cheap(depth, tag):
  @sc.function(sc.arg("x", 4), name=f"cheap_{tag}_{depth}")
  def f(x):
    for _ in range(depth):
      x = x[::-1] * 1.01 + x
    return x
  return f

sys.setrecursionlimit(100000)
for d in (100, 200, 400, 800):
  fn = cheap(d, "a")
  t = time.perf_counter(); lower_function_range(fn); tr = time.perf_counter() - t
  print("depth", d, "range", round(tr, 3))
for d in (10, 14, 18):
  fn = cheap(d, "d")
  t = time.perf_counter(); lower_function(fn); print("depth", d, "default", round(time.perf_counter() - t, 3))
fn = cheap(600, "p")
pr = cProfile.Profile(); pr.enable(); lower_function_range(fn); pr.disable()
st = pstats.Stats(pr); st.sort_stats("cumulative").print_stats(18)
