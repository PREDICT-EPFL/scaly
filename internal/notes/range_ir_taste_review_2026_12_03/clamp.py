import sys, re, numpy as np, scaly as sc
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import use_range, use_default
from scaly.codegen.aot import render_c_source
from scaly import linalg

def gathered(tag):
  @sc.function(sc.arg("x", 100), sc.arg("i", sc.TensorType((40,), sc.dtypes.int64)), name=f"promised_{tag}")
  def f(x, i):
    return (sc.gather(x, i) * 2.0).block()
  return f

for mode, use in (("default", use_default), ("range", use_range)):
  use()
  src = render_c_source(gathered(mode[0]), lanes=1)
  loops = [l for l in src.split("\n") if "for (" in l or "out" in l and "=" in l and "[" in l]
  print("==", mode); print("\n".join(loops[:6]))

rng = np.random.default_rng(0)
n = 40
mask = np.tril(rng.random((n, n)) < 0.15) | np.eye(n, dtype=bool)
mask = mask | mask.T
pat = sc.SparsityPattern(mask.shape, *np.nonzero(mask)).canonicalize()[0]
for mode, use in (("default", use_default), ("range", use_range)):
  use()
  @sc.function(sc.arg("a", sc.TensorType(mask.shape, pattern=pat)), sc.arg("b", n), name=f"solve_{mode}")
  def solve(a, b):
    x, status = linalg.solve(a, b, assume="pos")
    return x
  src = render_c_source(solve, lanes=1)
  print(mode, "bytes", len(src), "clamp-like ternaries:", len(re.findall(r"\? [^:;]+ : ", src)), "lines with '< 0' or '> ':", sum(1 for l in src.split("\n") if re.search(r"\(\(.*[<>] .*\) \?", l)))
for mode, use in (("default", use_default), ("range", use_range)):
  use()
  src = render_c_source(gathered(mode[0] + "2"), lanes=1)
  i = src.index("for (")
  print("==", mode); print(src[i:i + 420])
use_range()
src = render_c_source(solve, lanes=1)
tern = [l.strip() for l in src.split("\n") if re.search(r"\? [^:;]+ : ", l)]
print("range solve sample ternaries:"); print("\n".join(tern[:6]))
