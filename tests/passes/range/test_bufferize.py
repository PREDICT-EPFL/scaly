"""Range IR bufferization of #561's examples: results written into their destinations and carries updated in place."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest

import scaly as sc
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.ir.types import CanonicalPattern
from scaly.passes.lowering import LoweringError, main_proc
from scaly.passes.range import lower_function_range
from tests.passes.range.counting import executed
from tests.passes.range.test_rangeify import needs_cc

_I64 = sc.TensorType((), sc.dtypes.int64)
_DIAGONAL = CanonicalPattern((32, 32), tuple(range(32)), tuple(range(32)))


def _privates(prog: ProgramNode) -> list[ProgramNode]:
  return [n for n in walk_program(main_proc(prog)) if n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "private"]


@sc.function(sc.arg("x", 32), outputs=sc.arg("y", 32), name="stage")
def stage(x):
  return (x * x + 1.0).sin().block()


@sc.function(sc.arg("x", 32), outputs=sc.arg("y", 32), name="other")
def other(x):
  return (x + 2.0).cos().block()


@sc.function(sc.arg("x", 32), outputs=sc.arg("y", 32), name="third")
def third(x):
  return (x * 3.0).exp().block()


@sc.function(sc.arg("x", 32), outputs=sc.arg("d", sc.TensorType((32, 32), pattern=_DIAGONAL)), name="diagonal")
def diagonal(x):
  return sc.pack(stage(x), _DIAGONAL)


def _np_stage(x):
  return np.sin(x * x + 1.0)


def _np_other(x):
  return np.cos(x + 2.0)


@sc.function(sc.arg("z", (8, 32)), name="viewed_vmap")
def viewed_vmap(z):
  return sc.vmap(stage, 8)(z)


@sc.function(sc.arg("x", 32), name="viewed_reshape")
def viewed_reshape(x):
  return stage(x).reshape((4, 8))


@sc.function(sc.arg("x", 32), name="viewed_slice")
def viewed_slice(x):
  return sc.concat([stage(x), other(x), third(x)])[32:96]


@sc.function(sc.arg("x", 32), name="viewed_concat")
def viewed_concat(x):
  return sc.concat([stage(x), other(x)])


@sc.function(sc.arg("x", 32), name="viewed_stack")
def viewed_stack(x):
  return sc.stack([stage(x), other(x)])


@sc.function(sc.arg("x", 32), name="viewed_pack")
def viewed_pack(x):
  return sc.pack(stage(x), _DIAGONAL)


@sc.function(sc.arg("x", 32), name="viewed_values")
def viewed_values(x):
  return sc.concat([sc.values(diagonal(x)), other(x)])


@sc.function(sc.arg("x", 32), name="viewed_call")
def viewed_call(x):
  return sc.concat([other(x), stage(x)])


@sc.function(sc.arg("s", sc.TensorType((), sc.dtypes.bool_)), sc.arg("x", 32), name="viewed_cond")
def viewed_cond(s, x):
  return sc.concat([sc.cond(s, (other, stage), x), other(x)])


_VIEWS = {
  "vmap": (viewed_vmap, lambda z: _np_stage(z)),
  "reshape": (viewed_reshape, lambda x: _np_stage(x).reshape(4, 8)),
  "slice": (viewed_slice, lambda x: np.concatenate([_np_other(x), np.exp(x * 3.0)])),
  "concat": (viewed_concat, lambda x: np.concatenate([_np_stage(x), _np_other(x)])),
  "stack": (viewed_stack, lambda x: np.stack([_np_stage(x), _np_other(x)])),
  "pack": (viewed_pack, lambda x: np.diag(_np_stage(x))),
  "values": (viewed_values, lambda x: np.concatenate([_np_stage(x), _np_other(x)])),
  "call": (viewed_call, lambda x: np.concatenate([_np_other(x), _np_stage(x)])),
  "cond": (viewed_cond, lambda x: np.concatenate([_np_stage(x), _np_other(x)])),
}


@needs_cc
@pytest.mark.parametrize("vector_width", [1, 4])
@pytest.mark.parametrize("name", _VIEWS)
def test_a_stored_result_is_written_into_its_output_view(name: str, vector_width: Literal[1, 4], range_ir) -> None:
  fn, reference = _VIEWS[name]
  prog = lower_function_range(fn, vector_width=vector_width)
  assert _privates(prog) == []
  # Vector helpers run a group of lanes per store, so only the scalar build counts stores.
  if name != "cond" and vector_width == 1:
    root = main_proc(prog)
    outputs = [n for n in root.args if n.op == ProgramOp.BUFFER][root.attrs["input_count"] :]
    assert executed(prog)[ProgramOp.STORE] == sum(int(np.prod(n.attrs["shape"])) for n in outputs)
  rng = np.random.default_rng(561)
  x = rng.normal(size=(8, 32) if name == "vmap" else 32)
  args = (np.array(True), x) if name == "cond" else (x,)
  result = fn(*args)
  np.testing.assert_allclose(result.toarray() if hasattr(result, "toarray") else result, reference(x), rtol=1e-14)


_SIZE = 100_000


def _bump(update: str) -> sc.Function:
  @sc.function(sc.arg("carry", _SIZE), sc.arg("k", _I64), name=f"bump_{update}")
  def bump(carry, k):
    at = sc.stack([k, k + 7])
    return sc.index_add(carry, at, sc.const(np.ones(2))) if update == "add" else sc.index_set(carry, at, sc.const(np.full(2, 3.0)))

  return bump


def _scanned(update: str, calls: int = 1) -> sc.Function:
  bump = _bump(update)

  @sc.function(sc.arg("initial", _SIZE), sc.arg("ks", sc.TensorType((50,), sc.dtypes.int64)), name=f"scanned_{update}_{calls}")
  def scanned(initial, ks):
    carry = initial
    for _ in range(calls):
      carry = sc.scan(bump, carry, (ks,), length=50, in_place=(0,))[0]
    return carry

  return scanned


def _np_scanned(update: str, initial: np.ndarray, ks: np.ndarray, calls: int = 1) -> np.ndarray:
  carry = initial.copy()
  for _ in range(calls):
    for k in ks:
      for at in (k, k + 7):
        if 0 <= at < _SIZE:
          carry[at] = carry[at] + 1.0 if update == "add" else 3.0
  return carry


@needs_cc
@pytest.mark.parametrize("update", ["add", "set"])
def test_a_fill_mode_update_runs_in_place_and_matches_numpy(update: str, range_ir) -> None:
  fn = _scanned(update)
  # One copy of the initial value into the result, then two writes per step.
  assert executed(lower_function_range(fn))[ProgramOp.STORE] <= _SIZE + 50 * 4
  rng = np.random.default_rng(376)
  initial = rng.normal(size=_SIZE)
  ks = np.concatenate([rng.integers(0, _SIZE - 7, size=44), [-7, -3, _SIZE - 7, _SIZE - 1, _SIZE, -100]]).astype(np.int64)
  np.testing.assert_array_equal(fn(initial, ks), _np_scanned(update, initial, ks))


def test_two_in_place_scans_of_one_body_share_its_procedure(range_ir) -> None:
  prog = lower_function_range(_scanned("add", calls=2))
  assert sum(proc.attrs["name"].startswith("bump") for proc in prog.args) <= 1


@sc.function(sc.arg("carry", 16), sc.arg("k", _I64), name="rereads")
def rereads(carry, k):
  return sc.index_add(carry, sc.stack([k]), sc.const(np.ones(1))) + carry.sum()


@sc.function(sc.arg("initial", 16), sc.arg("ks", sc.TensorType((5,), sc.dtypes.int64)), name="rereading_scan")
def rereading_scan(initial, ks):
  return sc.scan(rereads, initial, (ks,), length=5, in_place=(0,))[0]


@sc.function(sc.arg("carry", 16), sc.arg("k", _I64), name="doubles")
def doubles(carry, k):
  return carry * 2.0


@sc.function(sc.arg("initial", 16), sc.arg("ks", sc.TensorType((5,), sc.dtypes.int64)), name="doubling_scan")
def doubling_scan(initial, ks):
  return sc.scan(doubles, initial, (ks,), length=5, in_place=(0,))[0]


@pytest.mark.parametrize("fn", [rereading_scan, doubling_scan], ids=["reread", "elementwise"])
def test_an_unprovable_in_place_carry_says_why(fn: sc.Function) -> None:
  with pytest.raises(LoweringError, match=r"cannot prove in_place carry 'carry' of '\w+' because \w+"):
    lower_function_range(fn)
