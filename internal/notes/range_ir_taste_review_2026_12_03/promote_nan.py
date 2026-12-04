import sys, numpy as np, scaly as sc
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import use_range, use_default

def build(kind, tag):
  step = {"max": sc.maximum, "min": sc.minimum}[kind]
  @sc.function(sc.arg("c", ()), sc.arg("a", ()), name=f"{kind}_step_{tag}")
  def body(c, a):
    return step(c, a)
  @sc.function(sc.arg("c0", ()), sc.arg("a", 5), name=f"running_{kind}_{tag}")
  def running(c0, a):
    return sc.scan(body, c0, (a,), length=5)[0]
  return running

for kind in ("max", "min"):
  for a in (np.array([1.0, np.nan, 3.0, -2.0, 0.5]), np.array([1.0, 2.0, 3.0, -2.0, np.nan]), np.array([-0.0, 0.0, -0.0, 0.0, -0.0])):
    for c0 in (0.0, np.nan):
      use_default(); d = build(kind, "d")(np.array(c0), a)
      use_range(); r = build(kind, "r")(np.array(c0), a)
      print(kind, a, c0, "default", d, "range", r, "SAME" if (np.array_equal(d, r, equal_nan=True) and np.signbit(d) == np.signbit(r)) else "DIFF")
