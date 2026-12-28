from __future__ import annotations

import ast
import importlib.util
import inspect
import os
import subprocess
import sys
from pathlib import Path
from collections.abc import Sequence
from typing import get_type_hints

import pytest

import scaly as sc
import scaly.codegen as codegen
from scaly.codegen import aot
from scaly.codegen.toolchain import BuildRecipe
from scaly.function.factory import Adj, DerivSpec, Fwd, Grad, Hess, Jac, SpHess, SpJac
from scaly.function.model import Function
from scaly.ir import range as range_ir
from scaly.ir.expr import Expr, ExprOp
from scaly.ir.expr_spec import spec_expr
from scaly.ir.program import ProgramNode, ProgramOp
from scaly.ir.program_spec import spec_program_full
from scaly.ir.range_spec import spec_range
from scaly.ir.spec import Rule, Spec, VerifyError
from scaly.linalg.dense import lu_factor
from scaly.passes.range import lower_function
from scaly.linalg.entry import cholesky, ldl, permutation, solve, solve_triangular
from scaly.solvers.paths import SolverLibraryError
from scaly.solvers.ocp import DiscreteOCP, StageConstraint
from scaly.solvers.problem import NO_LB, NO_UB, Bounded, Problem, ProblemSpec
from scaly.solvers.qp import NotQuadratic, QPData, qp_problem
from scaly.solvers.solver import Solver


def test_scipy_sparse_loads_on_demand(tmp_path: Path) -> None:
  script = """\
from __future__ import annotations

import sys
from typing import Annotated, get_args

import numpy as np
import scaly as sc
from scaly.ir.layout import SparseArray

assert "scipy.sparse" not in sys.modules

type Vector = Annotated[sc.AnyTensor, sc.TensorType((3,))]

@sc.function
def dense(x: Vector) -> sc.Vector3d:
  return x + sc.const(np.ones(3))

@sc.function
def negate(x: sc.SparseTensor) -> sc.SparseTensor:
  return -x

x = np.arange(3.0)
np.testing.assert_array_equal(dense(x), x + 1)
assert "scipy.sparse" not in sys.modules

from scipy import sparse

assert set(get_args(SparseArray.__value__)) == {sparse.coo_array, sparse.csr_array, sparse.csc_array}

class SparseMatrix(sparse.coo_matrix):
  pass

class SparseArraySubclass(sparse.coo_array):
  pass

for constructor in (SparseMatrix, SparseArraySubclass):
  value = constructor(([2.0, 3.0], ([0, 0], [1, 1])), shape=(1, 3))
  np.testing.assert_array_equal(negate(value).toarray(), [[0.0, -5.0, 0.0]])
  assert sc.const(value).type.pattern.nnz == 1
"""
  result = subprocess.run(
    [sys.executable, "-c", script], env={**os.environ, "SCALY_CACHE_DIR": str(tmp_path)}, capture_output=True, text=True, timeout=300
  )
  assert result.returncode == 0, result.stderr


def test_public_exports_are_canonical() -> None:
  program = __import__("scaly.ir.program", fromlist=["ProgramNode"])
  from scaly.ir.expr import matmul, segment_sum, stop_gradient

  assert sc.matmul is matmul
  assert "matmul" in sc.__all__
  assert sc.stop_gradient is stop_gradient
  assert "stop_gradient" in sc.__all__
  from scaly.ir import text

  for name in ("render_expr_assembly", "render_range_assembly", "render_program_assembly"):
    assert getattr(sc, name) is getattr(text, name)
    assert name in sc.__all__

  assert sc.segment_sum is segment_sum
  assert "segment_sum" in sc.__all__
  for name in ("segment_max", "take", "dynamic_slice", "index_add", "index_set"):
    assert name in sc.__all__
    assert getattr(sc, name).__module__ == "scaly.ir.expr"
  for name in ("squeeze", "expand_dims", "broadcast_to", "flip", "pad", "swapaxes", "moveaxis"):
    assert name in sc.__all__
    assert getattr(sc, name).__module__ == "scaly.ir.expr"
  assert sc.Expr is Expr
  assert sc.ExprOp is ExprOp
  from scaly.function.extern import CLibrary, extern

  assert sc.CLibrary is CLibrary
  assert sc.extern is extern
  assert {"CLibrary", "extern"} <= set(sc.__all__)
  assert sc.Function is Function
  assert all(not hasattr(sc, name) for name in ("arg", "group", "Tree"))
  assert not hasattr(sc.Function, "from_trees")
  assert sc.Bounded is Bounded
  assert sc.Problem is Problem
  assert sc.DiscreteOCP is DiscreteOCP
  assert sc.StageConstraint is StageConstraint
  assert sc.ProblemSpec is ProblemSpec
  assert sc.NotQuadratic is NotQuadratic
  assert sc.NO_LB is NO_LB
  assert sc.NO_UB is NO_UB
  assert sc.QPData is QPData
  assert sc.qp_problem is qp_problem
  assert sc.Solver is Solver
  assert sc.SolverLibraryError is SolverLibraryError
  assert callable(sc.bounded) and callable(sc.problem) and callable(sc.solver)
  assert {
    "Bounded",
    "DiscreteOCP",
    "NO_LB",
    "NO_UB",
    "NotQuadratic",
    "Problem",
    "ProblemSpec",
    "QPData",
    "Solver",
    "SolverLibraryError",
    "StageConstraint",
    "bounded",
    "problem",
    "qp_problem",
    "solver",
  } <= set(sc.__all__)
  assert not hasattr(sc, "nlp")
  assert {"max", "min", "ravel", "argmax", "argmin", "norm_inf", "norm_1"} <= set(sc.__all__)
  assert not hasattr(sc, "qp")
  assert not hasattr(sc, "SolverFunction")
  assert not hasattr(sc, "Buffer")
  assert {
    "Bare",
    "CStruct",
    "Layout",
    "ColumnMajor",
    "RowMajor",
    "CSR",
    "CSC",
    "Dual",
    "Seeded",
    "Symbolic",
    "SparseTensor",
    "Tup",
    "tup",
    "NumericalArray",
  } <= set(sc.__all__)
  assert {"AnyTensor", "DenseTensor", "Scalar32", "Scalar64"} <= set(sc.__all__)
  for stem in ("VectorX", "Vector1", "Vector2", "Vector3", "Vector4", "Vector5", "MatrixX", "Matrix22", "Matrix33", "Matrix44"):
    assert {stem + "f", stem + "d"} <= set(sc.__all__)
  function_module = __import__("scaly.function", fromlist=["Tree"])
  assert not hasattr(function_module, "Tree")
  # The call surface is the symbolic and numerical methods plus the dispatching __call__; the flat leaf
  # seams under them are private and must not reappear as public names.
  assert not hasattr(Function, "call")
  assert not hasattr(Function, "eval_list")
  assert all(callable(getattr(Function, name)) for name in ("__call__", "symbolic_call", "numerical_call"))
  assert all(callable(getattr(Function, name)) for name in ("symbolic_call", "instantiate"))
  factory_hints = get_type_hints(Function.factory)
  assert factory_hints["outputs"] == Sequence[str | DerivSpec]
  assert factory_hints["return"] is Function
  assert not hasattr(sc, "Port")
  assert sc.factory.DerivSpec is DerivSpec
  assert sc.factory.Jac is Jac
  assert sc.factory.Grad is Grad
  assert sc.factory.Hess is Hess
  assert sc.factory.SpJac is SpJac
  assert sc.factory.SpHess is SpHess
  assert sc.factory.Fwd is Fwd
  assert sc.factory.Adj is Adj
  assert sc.factory.__all__ == ["Jac", "Grad", "Hess", "SpJac", "SpHess", "Fwd", "Adj", "DerivSpec"]
  assert sc.linalg.__all__ == ["Factorization", "analyze", "cholesky", "ldl", "lu_factor", "permutation", "solve", "solve_triangular"]
  assert sc.linalg.analyze is __import__("scaly.linalg.analyze", fromlist=["analyze"]).analyze
  assert sc.linalg.ldl is ldl and sc.linalg.lu_factor is lu_factor
  assert sc.linalg.solve is solve and sc.linalg.cholesky is cholesky and sc.linalg.solve_triangular is solve_triangular
  assert sc.linalg.permutation is permutation
  assert sc.Rule is Rule
  assert sc.Spec is Spec
  assert sc.VerifyError is VerifyError
  assert program.ProgramNode is ProgramNode
  assert program.ProgramOp is ProgramOp
  assert codegen.render_c_source is aot.render_c_source
  assert all(callable(getattr(sc, name)) for name in ("vmap", "broadcast", "window"))
  assert {"vmap", "broadcast", "window"} <= set(sc.__all__)
  assert not hasattr(sc, "ConcreteFunction")
  assert not hasattr(sc, "map_")
  assert all(
    not hasattr(sc, name)
    for name in ("DerivSpec", "expr_jacobian", "expr_gradient", "expr_hessian", "jac", "grad", "hess", "spjac", "sphess", "spjacobian", "sphessian")
  )
  assert {"ExprOp", "Rule", "Spec", "VerifyError"} <= set(sc.__all__)
  assert {"pack", "values", "to_dense", "from_dense", "sparsify", "SparsityPattern", "TensorType"} <= set(sc.__all__)
  assert "vmap" in sc.__all__
  assert {"scan", "while_loop"} <= set(sc.__all__)
  assert "map_" not in sc.__all__
  assert {"Ops", "VerifyRule", "spec_semantic", "spec_semantic_shared"}.isdisjoint(sc.__all__)
  assert not hasattr(sc, "vjp_many") and not hasattr(sc.ad, "vjp_many")


def test_every_dialect_uses_the_shared_spec_types() -> None:
  assert all(isinstance(spec, Spec) for spec in (spec_expr, spec_range, spec_program_full))
  assert all(
    type(rule) is Rule
    for spec in (spec_expr, spec_range, spec_program_full)
    for rule in (*spec.any, *(r for rules in spec.by_op.values() for r in rules))
  )
  assert __import__("scaly.ir.expr_spec", fromlist=["VerifyError"]).VerifyError is VerifyError
  assert __import__("scaly.ir.program_spec", fromlist=["VerifyError"]).VerifyError is VerifyError
  assert __import__("scaly.ir.range_spec", fromlist=["VerifyError"]).VerifyError is VerifyError


def test_obsolete_module_paths_and_vocabulary_are_absent() -> None:
  obsolete_modules = (
    "scaly.abi",
    "scaly.api",
    "scaly.assembly",
    "scaly.codegen.program_c",
    "scaly.codegen.solver_c",
    "scaly.expr",
    "scaly.jit",
    "scaly.lowering",
    "scaly.ops",
    "scaly.passes.affine",
    "scaly.passes.lowering",
    *(
      f"scaly.passes.program.{name}"
      for name in ("fold_arith", "fold_tiles", "fuse_ranges", "hoist_invariant", "scalarize", "unroll_unit_loops", "widen_ranges")
    ),
    "scaly.passes.range.remove_stage",
    "scaly.program",
    "scaly.rewrite",
    "scaly.sparse",
    "scaly.sparsity",
    "scaly.spec",
    "scaly.toolchain",
    "scaly.types",
    "scaly.viz._recording",
  )
  assert all(importlib.util.find_spec(module) is None for module in obsolete_modules)
  assert not hasattr(sc, "Ops")
  assert not hasattr(sc, "VerifyRule")
  program = __import__("scaly.ir.program", fromlist=["ProgramNode"])
  assert not hasattr(program, "PNode")
  assert not hasattr(program, "POps")
  assert not hasattr(range_ir.RangeOp, "STAGE")
  assert not hasattr(range_ir, "stage")
  assert not hasattr(range_ir.RangeGraph, "stages")
  for entry in (BuildRecipe, codegen.render_c_module, codegen.render_c_source, lower_function):
    assert "vector_width" in inspect.signature(entry).parameters and "lanes" not in inspect.signature(entry).parameters
  with pytest.raises(SystemExit):
    aot.main(["model:kernel", "--lanes", "4"])


def test_tests_do_not_import_benchmark_problems() -> None:
  violations = []
  root = Path(__file__).resolve().parent
  for path in root.rglob("*.py"):
    for node in ast.walk(ast.parse(path.read_text())):
      if isinstance(node, ast.Import):
        names = [alias.name for alias in node.names]
      elif isinstance(node, ast.ImportFrom):
        names = [node.module or "", *(f"{node.module}.{alias.name}" for alias in node.names)]
      else:
        continue
      if any(name == "benchmarks.problems" or name.startswith("benchmarks.problems.") for name in names):
        violations.append(f"{path.relative_to(root)}:{node.lineno}")
  assert not violations, "Benchmark problem imports belong in problem checks: " + ", ".join(violations)
