"""Compare the bits Range IR and the default lowering compute on edge cases of #558 (run with uv run)."""

from typing import Annotated
import numpy as np
import scaly as sc
import scaly.codegen.aot as aot
import scaly.codegen.jit as jit
from scaly.passes.range import lower_function_range, Unsupported

default = aot.lower_function


def both(name, args, *specs, body):
  out = []
  for k, low in enumerate((default, lambda fun, *, lanes=1, **kw: lower_function_range(fun, vector_width=lanes, **kw))):
    aot.lower_function = low
    jit._index_key = (lambda fun, compiler: None) if k else jit._index_key
    f = sc.Function.build(body, (*specs,), name=f"{name}_{k}")
    try:
      out.append(np.asarray(f(*args)))
    except Unsupported as e:
      out.append(f"unsupported {e}")
  same = isinstance(out[1], np.ndarray) and out[0].dtype == out[1].dtype and out[0].tobytes() == out[1].tobytes()
  print(f"{name:28} {'same bits' if same else 'DIFF'}", "" if same else out)


x = np.array([-0.0, 1.5, -2.0, np.nan, 3.0])
i32 = sc.TensorType((5,), sc.dtypes.int32)
f32 = sc.TensorType((5,), sc.dtypes.float32)
both("fill gather", (x,), Annotated[sc.Vector5d, "x"], body=lambda x: sc.gather(x, np.array([-1, 0, 4, 5, 9]), mode="fill", fill_value=7.0))
both(
  "runtime fill gather",
  (x, np.array([-1, 0, 4, 5, 9])),
  Annotated[sc.Vector5d, "x"],
  Annotated[sc.DenseTensor, sc.TensorType((5,), sc.dtypes.int64), "i"],
  body=lambda x, i: sc.gather(x, i, mode="fill", fill_value=7.0),
)
both(
  "int32 table",
  (np.arange(5, dtype=np.int32),),
  Annotated[sc.Expr[np.ndarray], i32, "x"],
  body=lambda x: x + sc.const(np.array([1, -2, 3, -4, 5], dtype=np.int32)),
)
both(
  "float32 table",
  (np.arange(5, dtype=np.float32),),
  Annotated[sc.Expr[np.ndarray], f32, "x"],
  body=lambda x: x * sc.const(np.array([1.5, -2, 3, -0.0, 5], dtype=np.float32)),
)
both("signed zero copy", (x,), Annotated[sc.Vector5d, "x"], body=lambda x: x[::-1].block())
both("scatter set", (x,), Annotated[sc.Vector5d, "x"], body=lambda x: sc.scatter(sc.const(np.ones(6)), np.array([1, 1, 3, 0, 5]), x, combine="set"))
both(
  "scatter max nan", (x,), Annotated[sc.Vector5d, "x"], body=lambda x: sc.scatter(sc.const(np.zeros(4)), np.array([1, 1, 1, 0, 2]), x, combine="max")
)
both(
  "scatter min base",
  (x, np.array([0.5, -1.0, 2.0])),
  Annotated[sc.Vector5d, "x"],
  Annotated[sc.Vector3d, "b"],
  body=lambda x, b: sc.scatter(b, np.array([1, 1, 1, 0, 2]), x, combine="min"),
)
both("max reduce nan", (x.reshape(1, 5),), Annotated[sc.Expr[np.ndarray], (1, 5), "x"], body=lambda x: x.max(axis=1))
both("empty axis sum", (np.zeros((0, 3)),), Annotated[sc.Expr[np.ndarray], (0, 3), "x"], body=lambda x: x.sum(axis=0))
both("bool where", (x,), Annotated[sc.Vector5d, "x"], body=lambda x: sc.where(x > 0, x, -x))
both("int floor div", (np.array([-7, 7, -1, 0, 5]),), Annotated[sc.DenseTensor, sc.TensorType((5,), sc.dtypes.int64), "x"], body=lambda x: x // 2)
both("neg step slice 2d", (np.arange(12.0).reshape(3, 4),), Annotated[sc.Expr[np.ndarray], (3, 4), "x"], body=lambda x: x[::-2, 3:0:-2].block())
