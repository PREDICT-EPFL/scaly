"""Compare the default lowering and Range IR on #558's examples: loops, divisions, buffers and C.

Run: uv run internal/notes/range_ir_2026_12_02/examples_558.py > internal/notes/range_ir_2026_12_02/examples_558.txt
"""

from typing import Annotated
import numpy as np

import scaly as sc
from scaly.codegen import aot
from scaly.codegen import render_c_source
from scaly.ir.program import ProgramOp, walk_program
from scaly.ir.types import CanonicalPattern, TensorType, dtypes
from scaly.passes.lowering import lower_function, main_proc
from scaly.passes.range import lower_function_range

P = CanonicalPattern((3, 3), (0, 0, 1, 2, 2), (0, 2, 1, 0, 2))
S = TensorType((3, 3), dtypes.float64, pattern=P)
M, NX = 9, 3
N = NX * (M + 1)
BLOCK = np.arange(2 * NX)
PLACES = [((k * NX + BLOCK)[:, None] * N + k * NX + BLOCK).ravel() for k in range(M)]
DENSE = np.zeros((N, N), dtype=bool)
for place in PLACES:
  DENSE.flat[place] = True
CSC = np.flatnonzero(DENSE.T)


def chain(h):
  total = sc.scatter(sc.const(np.zeros(N * N)), PLACES[0], h[0].ravel(), combine="add")
  for k in range(1, M):
    total = total + sc.scatter(sc.const(np.zeros(N * N)), PLACES[k], h[k].ravel(), combine="add")
  return 2.0 * sc.gather(total.reshape((N, N)).T, CSC)


EXAMPLES = {
  "slice_copy": sc.Function.build(lambda a: a[:, 9:18].block(), (Annotated[sc.Expr[np.ndarray], (7, 27), "a"],), name="slice_copy"),
  "bcast_mul": sc.Function.build(
    lambda a, b: (a * b).block(),
    (
      Annotated[sc.Expr[np.ndarray], (7, 9), "a"],
      Annotated[sc.Expr[np.ndarray], (7, 1), "b"],
    ),
    name="bcast_mul",
  ),
  "slice_sin": sc.Function.build(lambda a: a[:, 9:18].sin().block(), (Annotated[sc.Expr[np.ndarray], (7, 27), "a"],), name="slice_sin"),
  "demanded_slice": sc.Function.build(
    lambda x: sc.gather(x[:, 6:12], np.r_[3:22, 5]), (Annotated[sc.Expr[np.ndarray], (5, 18), "x"],), name="demanded_slice"
  ),
  "gather_scatter_fused": sc.Function.build(
    lambda v: (2.0 * sc.gather(sc.scatter(sc.const(np.zeros(20)), np.array([0, 4, 7, 4, 15, 19]), v, combine="add"), np.array([0, 4, 15]))).block(),
    (Annotated[sc.Expr[np.ndarray], 6, "v"],),
    name="gather_scatter_fused",
  ),
  "chain_m9_hessian": sc.Function.build(chain, (Annotated[sc.Expr[np.ndarray], (M, 2 * NX, 2 * NX), "h"],), name="chain_m9_hessian"),
  "csr_to_csc": sc.Function.build(
    lambda x: (2.0 * x.sin().tanh()).block(),
    (Annotated[sc.AnyTensor, S, "x", sc.CSR],),
    outputs=Annotated[sc.AnyTensor, S, "y", sc.CSC],
    name="csr_to_csc",
  ),
}


def stats(program) -> str:
  proc = main_proc(program)
  nodes = list(walk_program(proc))
  divisions = sum(n.op in (ProgramOp.DIV, ProgramOp.MOD, ProgramOp.FLOORDIV, ProgramOp.FLOORMOD) and n.dtype.is_integer for n in nodes)
  buffers = [n for n in nodes if n.op == ProgramOp.BUFFER]
  private = [n.attrs["shape"] for n in buffers if n.attrs["address_space"] == "private"]
  tables = [n.attrs["shape"] for n in buffers if n.attrs["address_space"] == "constant"]
  loops = sum(n.op == ProgramOp.FOR for n in nodes)
  return f"loops {loops}, integer divisions {divisions}, private buffers {private}, constant tables {tables}"


def kernel(fn) -> str:
  source = render_c_source(fn)
  start = source.index("static inline void SCALY_KERNEL")
  return source[start : source.index("\n}\n", start) + 2]


for name, fn in EXAMPLES.items():
  print(f"## {name}\n")
  print(f"main:   {stats(lower_function(fn))}")
  print(f"branch: {stats(lower_function_range(fn))}\n")
  print(kernel(fn))
  aot.lower_function = lambda fun, *, lanes=1, **kwargs: lower_function_range(fun, vector_width=lanes, **kwargs)
  print(kernel(fn))
  aot.lower_function = lower_function
