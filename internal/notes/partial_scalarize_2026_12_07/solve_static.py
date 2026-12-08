"""Static shape of the PIQP multistage sparse solve kernel through Range IR: statement and operation counts."""
import hashlib
import importlib
import sys
from collections import Counter

import scaly as sc
import scaly.passes.range as pr
from scaly.ir.program import ProgramOp, walk_program

print("# scaly from", sc.__file__, file=sys.stderr)
from tests.integration.test_piqp_multistage import chain_mass

backends = importlib.import_module("piqp_multistage.backends")
settings = importlib.import_module("piqp_sparse").Settings(eps_abs=1e-6, eps_rel=1e-6)
for M, N in ((2, 15), (3, 10)):
  matrices = chain_mass.ChainMassScenarioProblem(M=M, Ns=1, N=N).matrices
  functions = backends.build_solver(matrices["P"], matrices["A"], matrices["G"], settings, backend="sparse", name=f"graphs_{M}_{N}")
  for at, fun in enumerate(functions):
    for width in (1, 4):
      program = pr.lower_function_range(fun, vector_width=width)
      nodes = list(walk_program(program))
      ops = Counter(n.op for n in nodes)
      text = hashlib.sha256(repr(program).encode()).hexdigest()[:12]
      print(
        f"M={M} N={N} function {at} w={width}\tnodes {len(nodes)}\tFOR {ops[ProgramOp.FOR]}\tSTORE {ops[ProgramOp.STORE]}\tMUL {ops[ProgramOp.MUL]}\tDIV {ops[ProgramOp.DIV]}\tprocs {ops[ProgramOp.PROC]}\thash {text}",
        flush=True,
      )
