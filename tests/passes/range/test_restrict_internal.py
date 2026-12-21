"""Restrictions on generated pointers follow storage and all callers."""

from __future__ import annotations

import re

import numpy as np
import pytest

import scaly as sc
from scaly.codegen import render_c_module
from scaly.function.model import as_concrete
from scaly.ir import program as p
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.ir.types import dtypes
from scaly.passes.program import optimize_program
from scaly.passes.program.restrict_internal import restrict_internal
from tests.codegen.test_float32 import _run_raw
from tests.passes.range.test_rangeify import needs_cc


def _buffer(name, size, *, private=False, intent=None):
  return p.buffer(name, dtypes.float64, (size,), address_space="private" if private else "global", intent=intent)


def _view(buf, offset=0):
  return p.view(buf, (p.const_int(offset) if isinstance(offset, int) else offset,))


def _copy(name, size=1, *, inout=False):
  source, dest = _buffer("source", size), _buffer("dest", size, intent="inout" if inout else None)
  i = p.var("i")
  body = [p.for_(p.range_("i", 0, size), (p.store(_view(dest, i), p.add(p.load(_view(source, i)), p.const_float(1.0))),))]
  proc = p.proc(name, (source, dest), body)
  return ProgramNode(proc.op, proc.args, {**proc.attrs, "input_count": 2 if inout else 1}, dtype=proc.dtype)


def _invoke(name, *args, inout=False):
  call = p.call(name, args)
  return ProgramNode(
    call.op,
    call.args,
    {**call.attrs, "n_in": 2 if inout else len(args) - 1, "n_out": int(not inout), "inout": (1,) if inout else ()},
    dtype=call.dtype,
  )


def _optimize(monkeypatch, prog, mode, *, frame_budget=65536):
  monkeypatch.setenv("SCALY_EXP_RESTRICT_INTERNAL", mode)
  return optimize_program(prog, frame_budget=frame_budget)


def _qualified(prog, name):
  proc = next(n for n in prog.args if n.attrs["name"] == name)
  return proc.attrs.get("restrict_params", ())


@needs_cc
@pytest.mark.parametrize("mode", ["1", "public"])
def test_writable_inout_cannot_restrict_same_actual(monkeypatch, tmp_path, mode):
  x, out = _buffer("x", 1), _buffer("out", 1)
  entry = p.proc("entry", (x, out), (_invoke("update", x, x, inout=True), p.store(_view(out), p.load(_view(x)))))
  prog = p.program((_copy("update", inout=True), entry))
  values = []
  for setting in ("0", mode):
    inp, result = np.array([4.0]), np.zeros(1)
    optimized = _optimize(monkeypatch, prog, setting)
    path = tmp_path / setting
    path.mkdir()
    source = _run_raw(optimized, path, [inp], [result])
    assert not _qualified(optimized, "update")
    signature = re.search(r"void update_raw\(([^\n]+)", source)
    assert signature is not None and "SCALY_RESTRICT" not in signature[1]
    values.append((inp.tobytes(), result.tobytes()))
  assert values[0] == values[1] == (np.array([5.0]).tobytes(),) * 2


@needs_cc
@pytest.mark.parametrize("overlap", [False, True])
def test_merged_callee_uses_every_callers_slice(monkeypatch, tmp_path, overlap):
  x = _buffer("x", 6)
  calls = (_invoke("copy_first", _view(x, 0), _view(x, 2)), _invoke("copy_second", _view(x, 2), _view(x, 3 if overlap else 4)))
  prog = p.program((_copy("copy_first", 2), _copy("copy_second", 2), p.proc("entry", (x,), calls)))
  results = []
  for mode in ("0", "1"):
    values = np.arange(6.0)
    optimized = _optimize(monkeypatch, prog, mode)
    callees = [n.attrs["callee"] for n in walk_program(optimized.args[-1]) if n.op == ProgramOp.CALL]
    assert len(callees) == 2 and len(set(callees)) == 1
    assert _qualified(optimized, callees[0]) == ((0, 1) if mode == "1" and not overlap else ())
    path = tmp_path / mode
    path.mkdir()
    _run_raw(optimized, path, [], [values])
    results.append(values.tobytes())
  expected = [0, 1, 1, 2, 3, 5] if overlap else [0, 1, 1, 2, 2, 3]
  assert results[0] == results[1] == np.array(expected, dtype=float).tobytes()


@pytest.mark.parametrize("overlap", [False, True])
def test_packed_workspace_ranges(monkeypatch, overlap):
  slot = _buffer("scratch", 8, private=True)
  body = (slot, _invoke("copy_slice", _view(slot, 0), _view(slot, 1 if overlap else 2)))
  prog = p.program((_copy("copy_slice", 2), p.proc("entry", (), body)))
  packed = _optimize(monkeypatch, prog, "1", frame_budget=0)
  assert packed.args[-1].attrs["workspace_layout"]
  assert _qualified(packed, "copy_slice") == (() if overlap else (0, 1))


@needs_cc
def test_internal_level_preserves_public_leaf_overlap(monkeypatch, tmp_path):
  source, dest = _buffer("source", 4), _buffer("dest", 4)
  prog = p.program((_copy("shift", 4), p.proc("entry", (source, dest), (_invoke("shift", source, dest),))))
  results = []
  for mode in ("0", "1"):
    values = np.arange(5.0) ** 2
    optimized = _optimize(monkeypatch, prog, mode)
    assert not _qualified(optimized, "shift")
    assert not _qualified(optimized, "entry")
    path = tmp_path / mode
    path.mkdir()
    _run_raw(optimized, path, [values[:4]], [values[1:]])
    results.append(values.tobytes())
  assert results[0] == results[1] == np.arange(5.0).tobytes()
  public = _optimize(monkeypatch, prog, "public")
  assert _qualified(public, "shift") == _qualified(public, "entry") == (0, 1)


@needs_cc
def test_readonly_arguments_can_share_storage(monkeypatch, tmp_path):
  a, b, out = (_buffer(name, 1) for name in ("a", "b", "out"))
  add = p.proc("sum_values", (a, b, out), (p.store(_view(out), p.add(p.load(_view(a)), p.load(_view(b)))),))
  x = _buffer("x", 2)
  prog = p.program((add, p.proc("entry", (x,), (_invoke("sum_values", x, x, _view(x, 1)),))))
  # Pass a one-element view for each formal to give both reads the same extent.
  values = np.array([3.0, -1.0])
  optimized = _optimize(monkeypatch, prog, "1")
  assert _qualified(optimized, "sum_values") == (0, 1, 2)
  _run_raw(optimized, tmp_path, [], [values])
  np.testing.assert_array_equal(values, [3, 6])


def test_forwarded_workspace_slot_stays_aliased(monkeypatch):
  source, dest = _buffer("source", 1), _buffer("dest", 1)
  bridge = p.proc("bridge", (source, dest), (_invoke("copy_leaf", source, dest),))
  work = _buffer("work", 4, private=True)
  body = (work, _invoke("bridge", _view(work, 2), _view(work, 2)))
  prog = p.program((_copy("copy_leaf"), bridge, p.proc("entry", (), body)))
  packed = _optimize(monkeypatch, prog, "1", frame_budget=0)
  assert packed.args[-1].attrs["workspace_layout"]
  assert _qualified(packed, "bridge") == _qualified(packed, "copy_leaf") == ()


@needs_cc
def test_generated_lane_captures_follow_the_public_level(monkeypatch):
  @sc.function("restrict_lanes")
  def fun(x: sc.Vector4d):
    return (x + 1.0).block()

  sources = []
  for mode in ("0", "1", "public"):
    monkeypatch.setenv("SCALY_EXP_RESTRICT_INTERNAL", mode)
    module = render_c_module(fun, vector_width=2)
    signatures = re.findall(r"^static [^\n]*void lanes_\w+\(([^\n]+)", module.body, re.M)
    assert signatures
    sources.append(signatures)
    assert any("SCALY_RESTRICT" in signature for signature in signatures) == (mode == "public")
    np.testing.assert_array_equal(fun(np.arange(4.0)), np.arange(1.0, 5.0))
  assert sources[0] == sources[1]


@needs_cc
def test_experiment_levels_invalidate_the_jit_memo(monkeypatch):
  @sc.function("restrict_cache_modes")
  def fun(x: sc.Scalar64):
    return (x + 2.0).scalar()

  fn = as_concrete(fun)
  compiled = []
  for mode, sink in (("0", "0"), ("1", "0"), ("public", "0"), ("0", "1"), ("0", "0")):
    monkeypatch.setenv("SCALY_EXP_RESTRICT_INTERNAL", mode)
    monkeypatch.setenv("SCALY_EXP_SINK_PARTIAL_STORES", sink)
    np.testing.assert_equal(fun(np.array(3.0)), np.array(5.0))
    compiled.append(fn._compile())
  assert len({id(handle) for handle in compiled}) == 5
  keys = [handle._artifact.key for handle in compiled]
  assert len(set(keys)) == 4 and keys[0] == keys[-1]


def test_forwarded_argument_can_overlap_callee_workspace():
  dtype = dtypes.float64
  arg = _buffer("arg", 1)
  scratch = _buffer("scratch", 4, private=True)
  scratch = ProgramNode(scratch.op, (), {**scratch.attrs, "workspace_offset": 0}, dtype=dtype)
  body = (scratch, p.store(_view(scratch), p.load(_view(arg))))
  leaf = p.proc("leaf", (arg,), body)
  leaf = ProgramNode(leaf.op, leaf.args, {**leaf.attrs, "workspace_layout": ((dtype, 4),)}, dtype=dtype)
  # This is already-packed IR. The implicit workspace argument and the explicit
  # input slice both start at byte zero of the caller's workspace.
  call = _invoke("leaf", _view(scratch))
  call = ProgramNode(call.op, call.args, {**call.attrs, "workspace_offsets": ((dtype, 0),)}, dtype=dtype)
  entry = p.proc("entry", (), (scratch, call))
  entry = ProgramNode(entry.op, entry.args, {**entry.attrs, "workspace_layout": ((dtype, 4),)}, dtype=dtype)
  marked = restrict_internal(p.program((leaf, entry)))
  assert _qualified(marked, "entry") == (0,)
  assert _qualified(marked, "leaf") == ()
