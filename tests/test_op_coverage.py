"""Pin expression operation coverage and keep generic passes independent of elementwise members."""

from __future__ import annotations

import ast
from collections import Counter
import inspect
from pathlib import Path

from scaly.ad import forward, reverse, sparsity
from scaly.ir.expr import CALLEE_OPS, COMMON_ELEMENTWISE_BINARY, COMMON_ELEMENTWISE_TERNARY, COMMON_ELEMENTWISE_UNARY, OP_INFO, ExprOp
from scaly.ir.expr_spec import spec_expr
from scaly.passes.range.rangeify import _CONTROL, _RULES

ROOT = Path(__file__).resolve().parents[1] / "src" / "scaly"
ELEMENTWISE = COMMON_ELEMENTWISE_UNARY | COMMON_ELEMENTWISE_BINARY | COMMON_ELEMENTWISE_TERNARY

# The elementwise table names every member once; elsewhere only arithmetic identities may.
EXISTING_ELEMENTWISE_REFERENCES = {
  ("ad/rules.py", "ELEMENTWISE"): " ".join(op.name for op in ELEMENTWISE),
  ("passes/expr.py", "_structural_key"): "ADD MUL",
  ("passes/expr.py", "SIMPLIFY_PATTERNS"): "ADD SUB MUL MUL DIV NEG POW",
  # The masked cotangent a select sends, and the one op whose dtype is its own target.
  ("ad/rules.py", "_mask_of"): "SELECT",
  ("ad/rules.py", "_extremum_partial"): "MAXIMUM",
  ("ir/expr_spec.py", "_elementwise_shape_dtype"): "CAST",
  ("ad/sparse.py", "_changes_float_dtype"): "CAST",
  # Loop adjoints drop activity masks, so eligible operations need finite partials at finite primal values.
  ("ad/sparse.py", "_REVERSE_LOOP_BODY_OPS"): "ADD SUB MUL NEG SIN COS MINIMUM MAXIMUM",
  # A sum of scatters accumulates into one buffer at lowering.
  ("passes/range/rangeify.py", "_terms"): "ADD",
}


# These source checks assume enum-based dispatch, not string comparisons or dynamic op lookup.
def _dispatch_ops(*functions) -> set[ExprOp]:
  ops = set()
  families = {
    "COMMON_ELEMENTWISE_UNARY": COMMON_ELEMENTWISE_UNARY,
    "COMMON_ELEMENTWISE_BINARY": COMMON_ELEMENTWISE_BINARY,
    "COMMON_ELEMENTWISE_TERNARY": COMMON_ELEMENTWISE_TERNARY,
    "ELEMENTWISE": ELEMENTWISE,
  }
  for fn in functions:
    for node in ast.walk(ast.parse(inspect.getsource(fn))):
      if not isinstance(node, ast.If):
        continue
      for condition in ast.walk(node.test):
        if isinstance(condition, ast.Call) and isinstance(condition.func, ast.Name) and condition.func.id == "callees_of":
          ops.update(CALLEE_OPS - {ExprOp.EXTERN})
        if isinstance(condition, ast.Call) and isinstance(condition.func, ast.Name) and condition.func.id == "is_map":
          ops.add(ExprOp.LOOP)
        if not isinstance(condition, ast.Compare) or ast.unparse(condition.left) not in {"expr.op", "op"}:
          continue
        for comparator in condition.comparators:
          for member in ast.walk(comparator):
            if isinstance(member, ast.Attribute) and isinstance(member.value, ast.Name) and member.value.id == "ExprOp":
              ops.add(ExprOp[member.attr])
            elif isinstance(member, ast.Name) and member.id in families:
              ops.update(families[member.id])
  return ops


def _elementwise_references() -> dict[tuple[str, str], Counter[str]]:
  references = {}
  paths = [ROOT / "ir" / "expr_spec.py", *(ROOT / "ad").rglob("*.py"), *(ROOT / "passes").rglob("*.py")]
  for path in paths:
    for statement in ast.parse(path.read_text()).body:
      if isinstance(statement, ast.FunctionDef | ast.ClassDef):
        scope = statement.name
      elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
        scope = statement.target.id
      elif isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Name):
        scope = statement.targets[0].id
      else:
        scope = "<module>"
      members = Counter(
        node.attr
        for node in ast.walk(statement)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "ExprOp" and ExprOp[node.attr] in ELEMENTWISE
      )
      if members:
        key = (path.relative_to(ROOT).as_posix(), scope)
        references.setdefault(key, Counter()).update(members)
  return references


def test_every_expr_op_is_classified_in_every_pass() -> None:
  classifications = {
    "verifier": set(spec_expr.by_op),
    "forward AD": _dispatch_ops(forward._pushforward, forward._pushforward_rule),
    "reverse AD": _dispatch_ops(reverse.vjp, reverse._local_vjp),
    "sparsity": _dispatch_ops(sparsity._jac_mask_uncached),
    # Inputs and constants are read in place, PACK and VALUES reindex, and normalization drops STOP_GRADIENT.
    "lowering": set(_RULES) | ELEMENTWISE | _CONTROL | {ExprOp.INPUT, ExprOp.CONST, ExprOp.PACK, ExprOp.VALUES, ExprOp.STOP_GRADIENT},
    "support": {op for op, info in OP_INFO.items() if info.pattern_rule or info.support_rule}
    | {ExprOp.INPUT, ExprOp.COS, ExprOp.ACOS, ExprOp.COSH, ExprOp.EXP, ExprOp.LOG, ExprOp.POW, ExprOp.ATAN2, ExprOp.EXTERN}
    | {ExprOp.LE, ExprOp.EQ, ExprOp.NOT, ExprOp.ISFINITE},
    # Add graph_digest here in #64. It must cover set(ExprOp).
  }
  for name, classified in classifications.items():
    assert classified == set(ExprOp), f"{name}: missing {set(ExprOp) - classified}, extra {classified - set(ExprOp)}"
  expected = {key: Counter(names.split()) for key, names in EXISTING_ELEMENTWISE_REFERENCES.items()}
  assert _elementwise_references() == expected, "individual elementwise references changed outside the pinned formulas, identities and tables"
