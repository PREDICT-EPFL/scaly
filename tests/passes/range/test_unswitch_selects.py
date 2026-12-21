"""Loop-invariant select specialization preserves the access order and selected bits."""

import numpy as np
import pytest

from scaly.ir import program as p
from scaly.ir.program import ProgramNode, ProgramOp as Op, walk_program
from scaly.ir.types import dtypes
from scaly.passes.program.unswitch_selects import unswitch_select
from scaly.passes.range import lower_function
from tests.codegen.test_float32 import _run_raw
from tests.passes.range.test_identity_copies import _bits, _guards, _loop
from tests.passes.range.test_rangeify import needs_cc
from tests.passes.range.test_restrict_internal import _buffer, _view


def _case(case):
  x, a, b = (_buffer(name, 5) for name in ("x", "a", "b"))
  rng = p.range_("i", 0, 4)
  i = p.var("i")
  test = ProgramNode(Op.LT, (p.const_float(0.0), p.load(_view(b))), dtype=dtypes.bool_)
  if case == "destination":
    test = ProgramNode(Op.LT, (p.const_float(0.0), p.load(_view(x))), dtype=dtypes.bool_)
  elif case == "varying":
    test = ProgramNode(Op.LT, (p.const_float(0.0), p.load(_view(b, i))), dtype=dtypes.bool_)
  old = p.load(_view(x, p.add(i, p.const_int(1))) if case == "shifted" else _view(x, i))
  alt = p.load(_view(a, i))
  value = ProgramNode(Op.SELECT, (test, alt, old), dtype=x.dtype)
  body = [p.store(_view(x, i), value)]
  if case == "integer":
    div = ProgramNode(Op.FLOORDIV, (p.const_int(1), i), dtype=dtypes.int64)
    body.insert(0, p.assign("unused", div, declare=True))
  if case == "size":
    body[:0] = [p.assign(f"v{k}", p.const_float(float(k)), declare=True) for k in range(50)]
  if case == "many":
    other = ProgramNode(Op.LT, (p.load(_view(a)), p.const_float(99.0)), dtype=dtypes.bool_)
    body.insert(0, p.store(_view(a, i), ProgramNode(Op.SELECT, (other, old, alt), dtype=x.dtype)))
  return rng, body, (x, a, b)


@pytest.mark.parametrize(
  "case,reason",
  [
    ("destination", "predicate may alias the destination"),
    ("varying", "loop-dependent predicate"),
    ("shifted", "shifted self-copy"),
    ("integer", "integer division"),
    ("many", "body"),
    ("possible alias", "predicate may alias the destination"),
    ("aliased half", "predicate may alias the destination"),
    ("size", "size"),
  ],
)
def test_retains_unproved_selects(case, reason):
  rng, body, _ = _case(case)
  aliases = {"x": "b"} if case == "aliased half" else None
  assert unswitch_select(rng, body, set() if case == "possible alias" else {"b"}, aliases) == (None, reason)


@needs_cc
@pytest.mark.parametrize("cond", [False, True])
def test_identity_arm_preserves_nan_payload_and_signed_zero(tmp_path, cond):
  rng, body, params = _case("same")
  split, reason = unswitch_select(rng, body, {"b"})
  assert split is not None and reason == "identity branch"
  C, yes, no = split
  assert yes and not no
  observed = []
  for mode, stmt in (("off", p.for_(rng, body)), ("on", p.if_(C, [p.for_(rng, yes)]))):
    path = tmp_path / mode
    path.mkdir()
    x, a = _bits((5,), 11), _bits((5,), 23)
    b = np.full(5, 1.0 if cond else -1.0)
    _run_raw(p.program([p.proc("copy", params, (stmt,))]), path, [x, a, b], [])
    observed.append(x.tobytes())
  assert observed[0] == observed[1]


def test_n_can_lower_the_identity_copy_before_lane_helpers(monkeypatch):
  monkeypatch.setenv("SCALY_EXP_GUARD_IDENTITY_COPIES", "0")
  monkeypatch.setenv("SCALY_EXP_UNSWITCH_SELECTS", "1")
  prog = lower_function(_loop(False), vector_width=2)
  assert any("identity branch" == reason for reason, _ in prog.attrs.get("unswitch_counts", ()))
  assert any(not stmt.args[2].args and not any(n.op == Op.SELECT for n in walk_program(stmt)) for stmt in _guards(prog))


@needs_cc
def test_new_switches_independently_partition_the_cache(monkeypatch, isolated_cache):
  fn = _loop(True).instantiate()
  keys = set()
  for a, b in ("00", "01", "10", "11"):
    monkeypatch.setenv("SCALY_EXP_UNSWITCH_SELECTS", a)
    monkeypatch.setenv("SCALY_EXP_DROP_DEAD_FILLS", b)
    keys.add(fn._compile().lib_path)
  assert len(keys) == 4
