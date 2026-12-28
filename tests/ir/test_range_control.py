"""Range control boundaries verify their result buffers, domains and nested graphs."""

from dataclasses import replace

import pytest

from scaly.ir.range import AxisType, Carried, Dense, Mapped, RangeGraph, RangeNode, RangeOp, const, index, param, range_, store
from scaly.ir.range_spec import spec_range, verify_range
from scaly.ir.spec import Rule, VerifyError
from scaly.ir.types import dtypes

F64 = dtypes.float64
X = param("x", 4, F64, "input")
T = param("t", 4, F64, "private")
U = param("u", 4, F64, "private")
Y = param("y", 4, F64, "output")
AXIS = range_(1, Dense(4))
G = RangeGraph((X,), (Y,), (store(Y, AXIS, index(X, AXIS), (AXIS,)),))


def _call(**attrs) -> RangeNode:
  return RangeNode(
    RangeOp.CALL, (X,), {"invocation": "invoke", "kind": "call", "callee": "f", "outputs": ((0, T),), "output": 0, "size": 4, **attrs}, dtype=F64
  )


def _write(value: RangeNode) -> RangeNode:
  return store(Y, AXIS, index(value, AXIS), (AXIS,))


def _loop(mapped: bool) -> RangeNode:
  rng = range_(2, Mapped(3) if mapped else Carried(3), axis_type=AxisType.LOOP if mapped else AxisType.CARRIED)
  return RangeNode(
    RangeOp.CALL if mapped else RangeOp.CARRIED_LOOP,
    (X,),
    {
      "invocation": "loop",
      "kind": "loop",
      "range": rng,
      "body": G,
      "cond": None,
      "n_carry": 0 if mapped else 1,
      "length": 3,
      "index": False,
      "reverse": False,
      "starts": (0,) if mapped else (),
      "strides": (0,) if mapped else (),
      "sizes": (4,),
      "outputs": ((0, T),),
      "output": 0,
      "size": 4,
    },
    dtype=F64,
  )


def test_a_conditional_verifies_each_branch_graph() -> None:
  selector = param("flag", 1, dtypes.bool_, "input")
  attrs = {**_call().attrs, "kind": "cond", "branches": (G, G), "branch_symbols": ("left", "right")}
  call = RangeNode(RangeOp.CALL, (selector, X), attrs, dtype=F64)
  verify_range((_write(call),))
  invalid = replace(G, stores=(store(Y, AXIS, index(X, AXIS), ()),))
  call = RangeNode(call.op, call.args, {**attrs, "branches": (G, invalid)}, dtype=F64)
  with pytest.raises(VerifyError, match="range-scope"):
    verify_range((_write(call),))


@pytest.mark.parametrize("formal", [param("x", 8, F64, "input"), param("x", 4, dtypes.float32, "input")], ids=["size", "dtype"])
def test_a_conditional_branch_takes_its_operands_size_and_dtype(formal: RangeNode) -> None:
  branch = RangeGraph((formal,), (Y,), (store(Y, AXIS, index(formal, AXIS), (AXIS,)),))
  call = RangeNode(
    RangeOp.CALL,
    (param("flag", 1, dtypes.bool_, "input"), X),
    {**_call().attrs, "kind": "cond", "branches": (branch,), "branch_symbols": ("only",)},
    dtype=F64,
  )
  with pytest.raises(VerifyError, match="must match its operands in number, dtype and size"):
    verify_range((_write(call),))


@pytest.mark.parametrize(
  "attrs",
  [
    {"output": 1},
    {"size": 3},
    {"outputs": ((0, Y),)},
    {"outputs": ((0, T), (0, T))},
    {"callee": 3},
    {"kind": "cond", "branches": ()},
    {"kind": "print", "format": "{}", "shapes": ()},
  ],
)
def test_a_malformed_call_reports_its_boundary_rule(attrs: dict) -> None:
  with pytest.raises(VerifyError, match="call-operands"):
    verify_range((_write(_call(**attrs)),))


@pytest.mark.parametrize(
  "args,attrs,dtype,diagnostic",
  [
    ((const(0.0, F64),), {}, F64, "control inputs must be buffers or stored results"),
    ((X,), {"callee": 3}, F64, "CALL requires a callee symbol"),
    ((X,), {"outputs": ((0, T), (1.0, U))}, F64, "control outputs must pair distinct integer slots"),
    (
      (X,),
      {"outputs": ((0, T), (1, RangeNode(RangeOp.PARAM, attrs={"kind": "private", "size": 4}, dtype=F64)))},
      F64,
      "control output buffers must have valid PARAM attributes",
    ),
    ((X,), {"output": 2}, F64, "control result must select one of the distinct output slots"),
    ((X,), {"size": 3}, F64, "control result dtype and size must match its selected buffer"),
    ((X,), {}, dtypes.float32, "control result dtype and size must match its selected buffer"),
  ],
  ids=["operands", "callee", "slot-type", "output-buffer", "result-slot", "result-size", "result-dtype"],
)
def test_invalid_second_call_result_keeps_its_diagnostic(args, attrs, dtype, diagnostic) -> None:
  first = _call(outputs=((0, T), (1, U)))
  second = RangeNode(first.op, args, {**first.attrs, "output": 1, **attrs}, dtype=dtype)
  with pytest.raises(VerifyError, match=f"call-operands.*{diagnostic}"):
    verify_range((_write(first), _write(second)))


def test_second_conditional_result_checks_its_branch_arguments() -> None:
  selector = param("flag", 1, dtypes.bool_, "input")
  other = param("other", 4, F64, "output")
  branch = replace(G, outputs=(Y, other), stores=(*G.stores, store(other, AXIS, index(X, AXIS), (AXIS,))))
  first = RangeNode(
    RangeOp.CALL,
    (selector, X),
    {**_call().attrs, "kind": "cond", "outputs": ((0, T), (1, U)), "branches": (branch,), "branch_symbols": ("only",)},
    dtype=F64,
  )
  bad_branch = replace(branch, inputs=(param("wide", 8, F64, "input"),))
  second = RangeNode(first.op, first.args, {**first.attrs, "output": 1, "branches": (bad_branch,)}, dtype=F64)
  with pytest.raises(VerifyError, match="call-operands.*conditional branch arguments must match its operands in number, dtype and size"):
    verify_range((_write(first), _write(second)))


def test_range_spec_check_override_runs_for_each_result(monkeypatch: pytest.MonkeyPatch) -> None:
  spec = spec_range.merge()
  rule = Rule(RangeOp.CALL, "custom-call-check", lambda n: "second result rejected" if n.attrs["output"] == 1 else None)
  check = spec.check
  first, second = (_call(outputs=((0, T), (1, U)), output=i) for i in range(2))

  def check_override(n: RangeNode) -> tuple[Rule, str] | None:
    if rule.applies(n) and (diagnostic := rule.check(n)) is not None:
      return rule, diagnostic
    return check(n)

  monkeypatch.setattr(spec, "check", check_override)
  with pytest.raises(VerifyError, match="custom-call-check.*second result rejected"):
    verify_range((_write(first), _write(second)), spec)


def test_a_carried_loop_rejects_a_mapped_domain() -> None:
  loop = _loop(False)
  loop = RangeNode(loop.op, loop.args, {**loop.attrs, "range": range_(2, Mapped(3))}, dtype=F64)
  with pytest.raises(VerifyError, match="carried-loop-operands"):
    verify_range((_write(loop),))


@pytest.mark.parametrize(
  "domain,axis,args",
  [
    (Mapped(-1), AxisType.LOOP, ()),
    (Carried(3), AxisType.LOOP, ()),
    (Carried(3), AxisType.VECTOR, ()),
    (Carried(3, trip=True), AxisType.CARRIED, (const(1.0, F64),)),
  ],
)
def test_invalid_control_domains_fail(domain, axis, args) -> None:
  r = range_(10, domain, *args, axis_type=axis)
  with pytest.raises(VerifyError, match="range-attrs"):
    verify_range((store(Y, r, const(0.0, F64), (r,)),))
