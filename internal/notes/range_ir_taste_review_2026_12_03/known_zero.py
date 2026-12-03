import sys, numpy as np, scaly as sc
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import use_range, use_default

mask = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
scale = np.array([[2.0, np.nan, 3.0], [np.inf, 5.0, np.nan]])

def build(hint, tag, shape=(2, 3)):
  m = np.resize(mask, shape); s = np.resize(scale, shape)
  @sc.function(sc.arg("x", shape), outputs=sc.arg("y", shape), name=f"kz_{hint}_{tag}_{shape[0]}")
  def fn(x):
    product = (x * sc.const(m)) * sc.const(s)
    return getattr(product, hint)() if hint != "none" else product
  return fn

for shape in ((2, 3), (40, 30)):
  data = np.full(shape, -0.3)
  for hint in ("scalar", "block", "none"):
    for mode, use in (("default", use_default), ("range", use_range)):
      use()
      out = np.asarray(build(hint, mode[0], shape)(data))
      print(shape, hint, mode, "nan count", int(np.isnan(out).sum()))
