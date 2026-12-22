"""Unit tests for the Program IR optimization passes (``scaly.passes.program``).

These exercise the passes directly on lowered Program IR (structural assertions) plus a couple of
end-to-end numeric checks under the Program IR renderer. See ``docs/how_it_works/lowering.md``
for the pipeline order and pass contracts.
"""

from __future__ import annotations

from typing import Annotated
import re

from scaly.ir.expr import _scatter_zero

import numpy as np
import pytest

from scaly.function.model import as_concrete
from scaly.function.sugar import _mapped_call
import scaly as sc
from scaly.codegen.aot import render_c_source
from scaly.codegen.toolchain import find_c_compiler
from scaly.passes.range import lower_function, main_proc
from scaly.passes import program as program_passes
from scaly.passes.program import PassTimer
from scaly.passes.program._common import prune_procedures
from scaly.utils.names import NameScope
from scaly.utils.env import _vector_extrema_enabled
from scaly.ir import program as p
from scaly.ir.program_spec import verify_program
from scaly.passes.program.pack_workspace import pack_workspace
from scaly.ir.program import (
  ProgramNode,
  ProgramOp,
  add,
  buffer,
  const_float,
  const_int,
  for_,
  load,
  mul,
  proc as proc_,
  program,
  range_,
  store,
  var,
  view,
  walk_program,
)
from scaly.ir.types import dtypes
from tests.passes.range.counting import executed

_HAVE_CC = find_c_compiler() is not None


def _main_body(fn: sc.Function) -> list:
  proc = main_proc(lower_function(fn))
  pc = int(proc.attrs["param_count"])
  return list(proc.args[pc:])


def _private_buffers(body: tuple[ProgramNode, ...]) -> list[ProgramNode]:
  return [s for s in body if s.op == ProgramOp.BUFFER and s.attrs.get("address_space") == "private"]


def _sz_w(fn: sc.Function, **options) -> int:
  return int(main_proc(lower_function(fn, **options)).attrs.get("sz_w", 0))


# --- fusion ---------------------------------------------------------------------


def _long_scalar_chain(length: int, *, scalar: bool = False) -> sc.Function:
  """``x[0]*1 + x[1]*2 + ...`` accumulated as a left fold, so the expression is ``length`` deep."""

  @sc.function(f"fold{length}")
  def fn(x: sc.Vector4d) -> Annotated[sc.AnyTensor, "y"]:
    acc = sc.const(0.0)
    for i in range(length):
      acc = acc + x[i % 4] * float(i + 1)
    out = acc.reshape((1,))
    return out.scalar() if scalar else out

  return fn


def _long_scalar_chain_numpy(length: int, x: np.ndarray) -> float:
  return sum(x[i % 4] * float(i + 1) for i in range(length))


def _flat_stage_fold(stages: int, n: int = 4) -> sc.Function:
  """Per-stage ``slice * weights`` products summed flat, one term at a time, as a left fold."""

  @sc.function(f"stages{stages}")
  def fn(inputs: sc.Tup[Annotated[sc.VectorXd, stages * n, "x"], Annotated[sc.VectorXd, n, "w"]]) -> Annotated[sc.AnyTensor, "y"]:
    x, w = inputs
    terms = [(x[i * n : (i + 1) * n] * w)[k] for i in range(stages) for k in range(n)]
    return sum(terms, sc.const(0.0)).reshape((1,))

  return fn


@pytest.mark.skipif(not _HAVE_CC, reason="no C compiler for the deep-fold witnesses")
@pytest.mark.parametrize("length", [400, 3000])
def test_deep_scalar_fold_lowers_renders_and_runs(length: int) -> None:
  """Depth in the expression must not become depth on the Python stack or in the C source: the
  passes and renderer are iterative, and the renderer splits trees at ``MAX_SCALAR_DEPTH``."""
  f = _long_scalar_chain(length)
  assert re.search(r"double v\d+ = ", render_c_source(f, vector_width=1))
  x = np.arange(1.0, 5.0)
  np.testing.assert_allclose(f(x), _long_scalar_chain_numpy(length, x), rtol=1e-12)


@pytest.mark.skipif(not _HAVE_CC, reason="no C compiler for the deep-fold witnesses")
def test_deep_scalar_fold_through_scalarize_runs() -> None:
  f = _long_scalar_chain(3000, scalar=True)
  assert main_proc(lower_function(f)).attrs.get("scalarized")
  x = np.arange(1.0, 5.0)
  np.testing.assert_allclose(f(x), _long_scalar_chain_numpy(3000, x), rtol=1e-12)


@pytest.mark.skipif(not _HAVE_CC, reason="no C compiler for the deep-fold witnesses")
def test_flat_per_stage_fold_at_a_hundred_stages_runs() -> None:
  """The NPMPC-shaped objective written as a flat Python fold over per-stage products."""
  f = _flat_stage_fold(100)
  x = np.linspace(-1.0, 1.0, 400)
  w = np.arange(1.0, 5.0)
  np.testing.assert_allclose(f((x, w)), (x.reshape(100, 4) * w).sum(), rtol=1e-12)


# --- unit-loop unrolling ---------------------------------------------------------


def test_unit_loop_unrolls_scalar_elementwise_output() -> None:
  @sc.function("scalar_add")
  def f(inputs: sc.Tup[Annotated[sc.Vector1d, "x"], Annotated[sc.Vector1d, "y"]]) -> Annotated[sc.AnyTensor, "out0"]:
    x, y = inputs
    return x + y

  assert all(s.op != ProgramOp.FOR for s in _main_body(f))


def test_procedure_pruning_keeps_entry_calls_in_order() -> None:
  leaf = proc_("leaf", [], [])
  dead = proc_("dead", [], [])
  call = ProgramNode(ProgramOp.CALL, (), {"callee": "leaf", "n_in": 0, "n_out": 0, "returns": ()}, dtype=dtypes.float64)
  entry = proc_("entry", [], [call])
  prog = ProgramNode(ProgramOp.PROGRAM, (leaf, dead, entry), {"proc_count": 3}, dtype=dtypes.float64)
  result = prune_procedures(prog)
  assert [proc.attrs["name"] for proc in result.args] == ["leaf", "entry"]


def test_generated_name_reserves_raw_and_c_identifier_collisions() -> None:
  from scaly.utils.names import c_ident

  used = {c_ident(name) for name in ("split-name", "split_name_2")}
  assert NameScope(used).allocate("split_name") == "split_name_3"


def test_generated_names_do_not_rescan_the_namespace(monkeypatch: pytest.MonkeyPatch) -> None:
  from scaly.utils import names

  calls = 0
  c_ident = names.c_ident

  def counted(name: str) -> str:
    nonlocal calls
    calls += 1
    return c_ident(name)

  monkeypatch.setattr(names, "c_ident", counted)
  spellings = {f"input_{i}" for i in range(1000)}
  scope = NameScope(spellings)
  for i in range(100):
    assert scope.allocate(f"output_{i}") == f"output_{i}"
  assert calls <= 200


# --- contiguous-slice aliasing --------------------------------------------------


def test_contiguous_slice_aliases_source() -> None:
  """The callee reads a contiguous slice directly from the source buffer."""

  @sc.function("slc_inner")
  def g(v: sc.Vector4d) -> Annotated[sc.AnyTensor, "w"]:
    return v.sin()

  @sc.function("slc")
  def f(x: Annotated[sc.VectorXd, 8]) -> Annotated[sc.AnyTensor, "out0"]:
    return g(x[2:6]) * 2.0

  prog = lower_function(f)
  root = main_proc(prog)
  (call,) = (n for n in root.args if n.op == ProgramOp.CALL)
  assert call.args[0].attrs["name"] == "x"
  callee = next(pr for pr in prog.args if pr.attrs["name"] == call.attrs["callee"])
  param = callee.args[0].attrs["name"]
  reads = [n.args[0] for n in walk_program(callee) if n.op == ProgramOp.LOAD and n.args[0].attrs["buffer"] == param]
  assert sorted(view.args[0].attrs["value"] for view in reads) == [2, 3, 4, 5]


# --- workspace packing / spilling -----------------------------------------------


def test_no_spill_when_temps_small() -> None:
  @sc.function("small")
  def f(inputs: sc.Tup[Annotated[sc.VectorXd, 8, "x"], Annotated[sc.VectorXd, 8, "y"]]) -> Annotated[sc.AnyTensor, "out0"]:
    x, y = inputs
    return (x.sin() + y).tanh()

  assert _sz_w(f) == 0  # everything stays on the stack


@pytest.mark.skipif(not _HAVE_CC, reason="no C compiler for mapped workspace lifetimes")
@pytest.mark.parametrize("per_call", [False, True])
def test_mapped_workspace_reuses_temporaries_but_preserves_inputs_and_live_outputs(tmp_path, per_call):
  import ctypes
  import subprocess

  from scaly.codegen.c import _includes, _render_raw_callee
  from scaly.utils.env import shared_lib_ext, shared_lib_flag
  from tests.compilers import c_compiler

  x, y = buffer("x", dtypes.float64, (16,)), buffer("y", dtypes.float64, (12,))

  def scratch(name, size=4):
    buf = buffer(name, dtypes.float64, (size,), address_space="private")
    return ProgramNode(buf.op, buf.args, {**buf.attrs, "per_call": per_call}, dtype=buf.dtype)

  fixed, history, a, b, c, d = (scratch(name, 12 if name == "history" else 4) for name in ("fixed", "history", "a", "b", "c", "d"))
  k, stage = var("k"), var("stage")
  at = lambda buf, index=k: view(buf, [index])
  kernel = lambda stmt, size=4: for_(range_("k", 0, size), [stmt])
  offset = add(mul(stage, const_int(4)), k)
  value = load(at(x, add(const_int(4), offset)))
  body = [
    kernel(store(at(a), add(value, load(at(fixed))))),
    kernel(store(at(b), mul(load(at(a)), const_float(2)))),
    kernel(store(at(history, offset), load(at(b)))),
    kernel(store(at(c), p.sub(value, load(at(fixed))))),
    kernel(store(at(d), mul(load(at(c)), const_float(3)))),
    kernel(store(at(y, offset), add(load(at(d)), load(at(fixed))))),
  ]
  axis = range_("stage", 0, 3)
  axis = ProgramNode(axis.op, axis.args, {**axis.attrs, "mapped": True}, dtype=axis.dtype)
  statements = [fixed, history, a, b, c, d, kernel(store(at(fixed), load(at(x)))), for_(axis, body)]
  statements.append(kernel(store(at(y), add(load(at(y)), load(at(history)))), 12))
  root = proc_("root", [x, y], statements)
  root = ProgramNode(root.op, root.args, {**root.attrs, "input_count": 1}, dtype=root.dtype)
  packed = pack_workspace(program([root]))
  verify_program(packed)
  slots = [node for node in packed.args[0].args[2:] if node.op == ProgramOp.BUFFER]
  assert len(slots) == (4 if per_call else 6)
  source = "\n".join([*_includes(prog=packed), *_render_raw_callee(packed.args[0])])
  path, library = tmp_path / "mapped.c", tmp_path / ("mapped" + shared_lib_ext())
  path.write_text(source + "\nvoid run(double *x, double *y) { root_raw(x, y); }\n")
  subprocess.run([*c_compiler(), "-O2", "-fPIC", shared_lib_flag(), str(path), "-lm", "-o", str(library)], check=True)
  run = ctypes.CDLL(str(library)).run
  ptr = ctypes.POINTER(ctypes.c_double)
  run.argtypes, run.restype = [ptr, ptr], None
  data, out = np.random.default_rng(225).normal(size=16), np.empty(12)
  run(data.ctypes.data_as(ptr), out.ctypes.data_as(ptr))
  np.testing.assert_allclose(out, 5 * data[4:], atol=1e-14)


@pytest.mark.skipif(not _HAVE_CC, reason="no C compiler for the numeric workspace collision check")
def test_workspace_slots_do_not_collide_with_output_names() -> None:
  @sc.function("slot_collision")
  def f(x: sc.Vector4d) -> sc.Tup[Annotated[sc.Matrix22d, "s1"], Annotated[sc.Matrix22d, "s2"]]:
    matrix = x.reshape((2, 2))
    square = matrix @ matrix
    cube = square @ matrix
    return sc.tup(square + cube, square - cube)

  data = np.arange(1.0, 5.0)
  square_ref = data.reshape((2, 2)) @ data.reshape((2, 2))
  cube_ref = square_ref @ data.reshape((2, 2))
  got_sum, got_difference = f(data)
  np.testing.assert_allclose(got_sum, square_ref + cube_ref)
  np.testing.assert_allclose(got_difference, square_ref - cube_ref)


@pytest.mark.parametrize("names", [("a", "b"), ("b", "a")])
def test_a_call_output_avoids_the_slots_of_its_input_producers(names) -> None:
  # the Apple-clang miscompile in internal/notes/macos_clang_call_miscompile.md: an inlined callee whose output
  # reuses the slot of a buffer that produced one of its inputs
  x, y = (buffer(name, dtypes.float64, (3,)) for name in ("x", "y"))
  producer, a, b, result = (buffer(name, dtypes.float64, (3,), address_space="private") for name in ("producer", *names, "result"))
  at = lambda buf: view(buf, [const_int(0)])
  copy = lambda dst, src: store(at(dst), load(at(src)))
  call = ProgramNode(ProgramOp.CALL, (b, result), {"callee": "consumer", "n_in": 1, "n_out": 1, "returns": ()}, dtype=dtypes.float64)
  body = [
    producer,
    a,
    b,
    result,
    copy(producer, x),
    copy(a, producer),
    for_(range_("i", 0, 1), [copy(b, a), copy(a, x)]),
    call,
    copy(y, result),
  ]
  from scaly.passes.program.pack_workspace import _plan_pack

  plan = _plan_pack(proc_("root", [x, y], body))
  # ``b`` came from ``a``, which came from ``producer``: the output takes neither's slot
  assert plan.rename["result"] not in {plan.rename["producer"], plan.rename[names[0]]}


def test_a_mapped_call_output_avoids_the_slots_of_its_input_producers():
  from scaly.passes.program.pack_workspace import _plan_pack

  def temp(name):
    buf = buffer(name, dtypes.float64, (3,), address_space="private")
    return ProgramNode(buf.op, buf.args, {**buf.attrs, "per_call": True}, dtype=buf.dtype)

  x, y = (buffer(name, dtypes.float64, (3,)) for name in ("x", "y"))
  producer, base, result, later = map(temp, ("producer", "base", "result", "later"))
  at = lambda buf: view(buf, [const_int(0)])
  copy = lambda dst, src: store(at(dst), load(at(src)))
  axis = range_("i", 0, 3)
  axis = ProgramNode(axis.op, axis.args, {**axis.attrs, "mapped": True}, dtype=axis.dtype)
  call = ProgramNode(ProgramOp.CALL, (base, result), {"callee": "consumer", "n_in": 1, "n_out": 1, "returns": ()}, dtype=dtypes.float64)
  body = [call, copy(later, x), store(view(y, [var("i")]), add(load(at(later)), load(at(result))))]
  root = proc_("root", [x, y], [producer, base, result, later, copy(producer, x), copy(base, producer), for_(axis, body)])
  plan = _plan_pack(root)
  assert plan.rename["producer"] != plan.rename["result"]


def test_a_temporary_dead_before_a_loop_lends_its_slot_to_the_loop():
  # a solver's setup temporaries are dead once its main loop starts, even though they produced the loop's state,
  # but not to a call output fed from them
  from scaly.passes.program.pack_workspace import _plan_pack

  x, y = (buffer(name, dtypes.float64, (3,)) for name in ("x", "y"))
  producer, state, scratch, result = (
    buffer(name, dtypes.float64, (3,), address_space="private") for name in ("producer", "state", "scratch", "result")
  )
  at = lambda buf: view(buf, [const_int(0)])
  copy = lambda dst, src: store(at(dst), load(at(src)))
  axis = range_("i", 0, 4)
  axis = ProgramNode(axis.op, axis.args, {**axis.attrs, "carried": True}, dtype=axis.dtype)
  call = ProgramNode(ProgramOp.CALL, (state, result), {"callee": "iteration", "n_in": 1, "n_out": 1, "returns": ()}, dtype=dtypes.float64)
  loop = for_(axis, [call, copy(scratch, result), copy(state, scratch)])
  # ``result`` is declared first, so only the guard stops it from taking the producer's slot
  plan = _plan_pack(proc_("root", [x, y], [producer, state, result, scratch, copy(producer, x), copy(state, producer), loop, copy(y, state)]))
  assert plan.rename["scratch"] == plan.rename["producer"]
  # the Apple-clang guard holds for a call inside the loop too
  assert plan.rename["result"] != plan.rename["producer"]


def test_a_call_output_avoids_a_producer_that_reaches_it_after_several_iterations():
  # the producer feeds ``a``, which reaches the call's input ``c`` only on the third trip, through ``b``
  from scaly.passes.program.pack_workspace import _plan_pack

  x, y = (buffer(name, dtypes.float64, (3,)) for name in ("x", "y"))
  producer, a, b, c, result = (buffer(name, dtypes.float64, (3,), address_space="private") for name in ("producer", "a", "b", "c", "result"))
  at = lambda buf: view(buf, [const_int(0)])
  copy = lambda dst, src: store(at(dst), load(at(src)))
  axis = range_("i", 0, 4)
  axis = ProgramNode(axis.op, axis.args, {**axis.attrs, "carried": True}, dtype=axis.dtype)
  call = ProgramNode(ProgramOp.CALL, (c, result), {"callee": "iteration", "n_in": 1, "n_out": 1, "returns": ()}, dtype=dtypes.float64)
  loop = for_(axis, [call, copy(y, result), copy(c, b), copy(b, a)])
  prelude = [copy(b, x), copy(c, x), copy(producer, x), copy(a, producer)]
  plan = _plan_pack(proc_("root", [x, y], [producer, a, b, c, result, *prelude, loop]))
  assert plan.rename["result"] != plan.rename["producer"]


def test_user_callee_named_like_a_forward_helper_stays_inline() -> None:
  @sc.function("car_fwd")
  def car_fwd(x: sc.Vector2d) -> Annotated[sc.AnyTensor, "y"]:
    return x.sin()

  @sc.function("outer")
  def outer(z: sc.Vector2d) -> Annotated[sc.AnyTensor, "out"]:
    return car_fwd(z) + 1.0

  source = render_c_source(outer, vector_width=1)
  assert "static inline void car_fwd_raw" in source
  assert "noinline" not in source


@pytest.mark.parametrize("count", [2, 8])
def test_slice_gradient_combines_pads(count: int) -> None:
  @sc.function("slice_cost")
  def f(x: Annotated[sc.VectorXd, 4 * count]) -> Annotated[sc.AnyTensor, "cost"]:
    return sum(((x[2 * i : 2 * i + 3] ** 2).sum() for i in range(count)), start=sc.const(0.0))

  grad = f.factory("slice_grad", ["x"], [sc.factory.Grad("cost", "x")])
  seen = {}
  final = lower_function(grad, observe=seen.__setitem__)
  for lowered in (seen["lowered"], final):
    proc = main_proc(lowered)
    compute = _private_buffers(proc.args[proc.attrs["param_count"] :])
    assert not [b for b in compute if b.attrs["shape"] == (4 * count,)]
    assert executed(lowered)[ProgramOp.STORE] == 4 * count
  data = np.linspace(-1.0, 2.0, 4 * count)
  expected = np.zeros_like(data)
  for i in range(count):
    expected[2 * i : 2 * i + 3] += 2 * data[2 * i : 2 * i + 3]
  np.testing.assert_allclose(grad(data), expected)


@pytest.mark.parametrize("shared", [False, True])
def test_scatter_sum_preserves_overlaps_and_shared_outputs(shared: bool) -> None:

  output_spec = (
    sc.Tup.of(Annotated[sc.Expr[np.ndarray], "sum"], Annotated[sc.Expr[np.ndarray], "a"]) if shared else Annotated[sc.Expr[np.ndarray], "sum"]
  )

  def f_body(x):
    a = _scatter_zero(x, [1, 3, 5], 8)
    b = _scatter_zero(2 * x, [3, 5, 7], 8)
    c = _scatter_zero(-x, [0, 3, 7], 8)
    return (a + (b + c), a) if shared else a + (b + c)

  f = sc.Function.build(f_body, (Annotated[sc.Vector3d, "x"],), outputs=output_spec, name="scatter_sum")

  data = np.array([-1.5, 2.0, 0.25])
  expected = np.zeros(8)
  expected[[1, 3, 5]] += data
  expected[[3, 5, 7]] += 2 * data
  expected[[0, 3, 7]] -= data
  result = f(data)
  np.testing.assert_allclose(result[0] if shared else result, expected)
  if shared:
    original = np.zeros(8)
    original[[1, 3, 5]] = data
    np.testing.assert_array_equal(result[1], original)


@pytest.mark.parametrize("left_associated", [False, True])
def test_scatter_sum_preserves_addition_grouping(left_associated: bool) -> None:

  @sc.function("grouped_scatter")
  def f(x: sc.Vector3d) -> Annotated[sc.AnyTensor, "sum"]:
    a, b, c = (_scatter_zero(x[i : i + 1], [1], 4) for i in range(3))
    return (a + b) + c if left_associated else a + (b + c)

  np.testing.assert_array_equal(f(np.array([1e16, -1e16, 1.0])), [0, 1 if left_associated else 0, 0, 0])


def test_scatter_sum_combines_reshaped_scatters() -> None:
  """The chain Hessian sums flat scatters through a reshape: same size, different declared shape."""

  index_sets = [[0, 3, 6], [1, 4, 7], [2, 5, 6], [0, 1, 2]]

  @sc.function("reshaped_scatter_sum")
  def f(x: sc.Vector3d) -> Annotated[sc.MatrixXd, (2, 4), "sum"]:
    terms = [_scatter_zero((i + 1) * x, idx, 8).reshape((2, 4)) for i, idx in enumerate(index_sets)]
    return sum(terms[1:], start=terms[0])

  seen = {}
  lower_function(f, observe=seen.__setitem__)
  assert executed(seen["lowered"])[ProgramOp.STORE] == 8
  data = np.array([-1.5, 2.0, 0.25])
  expected = np.zeros(8)
  for i, idx in enumerate(index_sets):
    expected[idx] += (i + 1) * data
  np.testing.assert_allclose(f(data), expected.reshape(2, 4))


@pytest.mark.parametrize("shared", [False, True])
def test_scatter_sum_combines_accumulate_loops(shared: bool) -> None:
  output_spec = (
    sc.Tup.of(Annotated[sc.Expr[np.ndarray], "sum"], Annotated[sc.Expr[np.ndarray], "a"]) if shared else Annotated[sc.Expr[np.ndarray], "sum"]
  )

  def f_body(x):
    a = _scatter_zero(x, [1, 3, 1, 1, 0], 8)
    b = _scatter_zero(2 * x, [2, 4, 2, 4, 6], 8)
    c = _scatter_zero(-x, [0, 3, 7, 5, 2], 8)
    return (a + b + c, a) if shared else a + b + c

  f = sc.Function.build(f_body, (Annotated[sc.Vector5d, "x"],), outputs=output_spec, name="f")

  if not shared:
    seen = {}
    lower_function(f, observe=seen.__setitem__)
    assert not _private_buffers(main_proc(seen["lowered"]).args)
    assert executed(seen["lowered"])[ProgramOp.STORE] == 8

  data = np.array([-1.5, 2.0, 0.25, 0.5, 3.0])
  terms = []
  for ids, values in (([1, 3, 1, 1, 0], data), ([2, 4, 2, 4, 6], 2 * data), ([0, 3, 7, 5, 2], -data)):
    term = np.zeros(8)
    np.add.at(term, ids, values)
    terms.append(term)
  result = f(data)
  np.testing.assert_array_equal(result[0] if shared else result, terms[0] + terms[1] + terms[2])
  if shared:
    np.testing.assert_array_equal(result[1], terms[0])


# --- loop-invariant hoisting ---------------------------------------------------------


def _mapped_mlp(stages: int, *, broadcast: bool) -> tuple[sc.Function, np.ndarray, np.ndarray]:
  """``sin(exp(W) @ x_i)`` per stage; ``W`` is one broadcast matrix or a fresh one per stage."""

  @sc.function("hoist_stage")
  def stage(inputs: sc.Tup[Annotated[sc.Vector3d, "x"], Annotated[sc.VectorXd, 9, "w"]]) -> Annotated[sc.AnyTensor, "y"]:
    x, w = inputs
    return (w.reshape((3, 3)).exp() @ x).sin()

  @sc.function(f"hoist_map_{broadcast}")
  def fn(
    inputs: sc.Tup[Annotated[sc.VectorXd, 3 * stages, "z"], Annotated[sc.Expr[np.ndarray], 9 if broadcast else 9 * stages, "weights"]],
  ) -> Annotated[sc.AnyTensor, "y"]:
    z, weights = inputs
    return _mapped_call(stage, stages, [(z, 0, 3), (weights, 0, 0 if broadcast else 9)])

  weights = as_concrete(fn).inputs[1]
  rng = np.random.default_rng(3)
  return fn, rng.normal(size=3 * stages), rng.normal(size=weights.shape[0])


def _proc_names(fn: sc.Function) -> list[str]:
  prog = lower_function(fn)
  return [pr.attrs["name"] for pr in prog.args[: int(prog.attrs["proc_count"])]]


@pytest.mark.skipif(not _HAVE_CC, reason="no C compiler")
def test_hoist_moves_broadcast_argument_work_before_the_mapped_loop() -> None:
  fn, z, w = _mapped_mlp(5, broadcast=True)
  body = _main_body(fn)
  (loop,) = (s for s in body if s.op == ProgramOp.FOR)
  assert sum(n.op == ProgramOp.EXP for s in body[: body.index(loop)] for n in walk_program(s)) == 9
  ops = {n.op for n in walk_program(loop)}
  assert ProgramOp.SIN in ops and ProgramOp.EXP not in ops and ProgramOp.CALL not in ops
  expected = np.sin(np.exp(w.reshape(3, 3)) @ z.reshape(5, 3).T).T.reshape(-1)
  np.testing.assert_allclose(fn((z, w)), expected, rtol=1e-14, atol=1e-14)


@pytest.mark.skipif(not _HAVE_CC, reason="no C compiler")
def test_hoist_leaves_per_trip_arguments_in_the_loop() -> None:
  fn, z, w = _mapped_mlp(5, broadcast=False)
  assert _proc_names(fn) == ["hoist_map_False"]
  expected = np.sin(np.einsum("sij,sj->si", np.exp(w.reshape(5, 3, 3)), z.reshape(5, 3))).reshape(-1)
  np.testing.assert_allclose(fn((z, w)), expected, rtol=1e-14, atol=1e-14)


@pytest.mark.skipif(not _HAVE_CC, reason="no C compiler")
def test_hoist_names_each_invariant_position_set_of_one_callee() -> None:
  """Hoist the work on a different operand at each map of the same callee."""

  @sc.function("hoist_two")
  def stage(inputs: sc.Tup[Annotated[sc.Vector3d, "x"], Annotated[sc.VectorXd, 9, "w"]]) -> Annotated[sc.AnyTensor, "y"]:
    x, w = inputs
    return (w.reshape((3, 3)).exp() @ x.exp()).sin()

  @sc.function("hoist_two_map")
  def fn(inputs: sc.Tup[Annotated[sc.VectorXd, 12, "z"], Annotated[sc.VectorXd, 36, "weights"]]) -> Annotated[sc.VectorXd, 12, "y"]:
    z, weights = inputs
    first = _mapped_call(stage, 4, [(z, 0, 3), (weights, 0, 0)])
    second = _mapped_call(stage, 4, [(z, 0, 0), (weights, 0, 9)])
    return first + second

  body = _main_body(fn)
  first, second = [s for s in body if s.op == ProgramOp.FOR][:2]
  assert sum(n.op == ProgramOp.EXP for s in body[: body.index(first)] for n in walk_program(s)) == 9
  assert sum(n.op == ProgramOp.EXP for s in body[body.index(first) + 1 : body.index(second)] for n in walk_program(s)) == 3
  for loop, operand in ((first, "z"), (second, "weights")):
    exps = [n for n in walk_program(loop) if n.op == ProgramOp.EXP]
    assert exps and all(n.args[0].args[0].attrs["buffer"] == operand for n in exps)
  zv, wv = np.random.default_rng(5).normal(size=12), np.random.default_rng(6).normal(size=36)
  ew, ex = np.exp(wv.reshape(4, 3, 3)), np.exp(zv.reshape(4, 3))
  expected = np.sin(ew[0] @ ex.T).T + np.sin(np.einsum("sij,j->si", ew, ex[0]))
  np.testing.assert_allclose(fn((zv, wv)), expected.reshape(-1), rtol=1e-14, atol=1e-14)


@pytest.mark.xfail(strict=True, reason="no issue yet: hoisting does not see through nested pure callees")
def test_hoist_recognizes_generated_pure_callees_in_nested_maps() -> None:
  @sc.function("nested_inner")
  def inner(inputs: sc.Tup[Annotated[sc.Vector1d, "x"], Annotated[sc.Vector1d, "w"]]) -> Annotated[sc.AnyTensor, "y"]:
    x, w = inputs
    return x * w.sin()

  @sc.function("nested_middle")
  def middle(inputs: sc.Tup[Annotated[sc.Vector2d, "z"], Annotated[sc.Vector1d, "w"]]) -> Annotated[sc.AnyTensor, "y"]:
    z, w = inputs
    return _mapped_call(inner, 2, [(z, 0, 1), (w, 0, 0)]).block()

  @sc.function("nested_root")
  def root(inputs: sc.Tup[Annotated[sc.VectorXd, 6, "z"], Annotated[sc.Vector1d, "w"]]) -> Annotated[sc.VectorXd, 6, "y"]:
    z, w = inputs
    return _mapped_call(middle, 3, [(z, 0, 2), (w, 0, 0)])

  assert executed(lower_function(root))[ProgramOp.SIN] == 1
  values = np.arange(6.0)
  np.testing.assert_allclose(root((values, np.array([0.3]))), values * np.sin(0.3))


def test_scatter_sum_preserves_repeated_leaf_grouping() -> None:
  @sc.function
  def f(x: sc.Vector3d) -> Annotated[sc.AnyTensor, "sum"]:
    return _scatter_zero(x[:1], [1], 4) + _scatter_zero(x[1:], [1, 1], 4)

  np.testing.assert_array_equal(f(np.array([1e16, -1e16, 1.0])), [0, 0, 0, 0])


def test_joint_mapped_products_reuse_scalar_invariants_against_numpy():
  @sc.function("invariant_joint_stage")
  def stage(inputs: sc.Tup[Annotated[sc.Vector2d, "x"], Annotated[sc.Vector2d, "p"]]) -> Annotated[sc.AnyTensor, "y"]:
    x, params = inputs
    coefficient = params[0].exp() * params[1].sin()
    return sc.stack([coefficient * x[0].sin() + x[1], coefficient * x[0] * x[1]])

  @sc.function("invariant_joint_map")
  def products(inputs: sc.Tup[Annotated[sc.VectorXd, 10, "z"], Annotated[sc.Vector2d, "p"]]) -> Annotated[sc.MatrixXd, (3, 10), "dy"]:
    z, params = inputs
    return sc.jvp_many(_mapped_call(stage, 5, [(z, 0, 2), (params, 0, 0)]), z, sc.const(np.arange(30.0).reshape(3, 10) / 17))

  z, params = np.linspace(-0.6, 0.8, 10), np.array([0.3, 0.7])
  seeds = np.arange(30.0).reshape(3, 10) / 17
  coefficient = np.exp(params[0]) * np.sin(params[1])
  expected = np.empty((3, 10))
  for it in range(5):
    x, dx = z[2 * it : 2 * it + 2], seeds[:, 2 * it : 2 * it + 2]
    expected[:, 2 * it] = coefficient * np.cos(x[0]) * dx[:, 0] + dx[:, 1]
    expected[:, 2 * it + 1] = coefficient * (x[1] * dx[:, 0] + x[0] * dx[:, 1])
  np.testing.assert_allclose(products((z, params)), expected, rtol=1e-13, atol=1e-13)


def test_scalar_schedule_names_a_product_used_twice_outside_lanes():
  from scaly.passes.program.scheduling import ScalarNameAllocator, schedule_values

  a, b = p.var("a", dtypes.float64), p.var("b", dtypes.float64)
  product = p.mul(a, b)
  roots = [p.add(product, a), p.sub(product, b)]
  declarations, _ = schedule_values(roots, ScalarNameAllocator({"a", "b"}))
  assert not declarations
  declarations, scheduled = schedule_values(roots, ScalarNameAllocator({"a", "b"}), lanes=False)
  assert [d.args[0] for d in declarations] == [product]
  assert product not in {n for root in scheduled for n in walk_program(root)}
  source = p.buffer("source", dtypes.float64, (2,))
  loaded_product = p.mul(p.load(p.view(source, [p.const_int(0)])), b)
  declarations, _ = schedule_values([p.add(loaded_product, a), p.sub(loaded_product, b)], ScalarNameAllocator({"a", "b", "source"}))
  assert declarations


def _written(root, counted):
  """How often the C writes a matching node: interned nodes repeat in the tree."""
  count, stack = 0, [root]
  while stack:
    node = stack.pop()
    count += counted(node)
    stack.extend(node.args)
  return count


@pytest.mark.parametrize(("width", "products"), [(4, 2), (1, 1)])
def test_lanes_keep_a_product_used_twice_and_scalar_loops_name_it(width, products):
  @sc.function
  def stage(x: sc.Vector2d) -> Annotated[sc.AnyTensor, "y"]:
    product = x[0] * x[1]
    return sc.stack([product - x[0], product + x[1]])

  @sc.function
  def horizon(xs: Annotated[sc.VectorXd, 32]) -> Annotated[sc.AnyTensor, "ys"]:
    return sc.vmap(stage, 16)(xs.reshape((16, 2))).ravel()

  def written(node):
    return _written(node, lambda n: n.op == ProgramOp.MUL and n.dtype.is_floating)

  loops = [n for n in walk_program(lower_function(horizon, vector_width=width)) if n.op == ProgramOp.FOR]
  assert loops and all(written(loop) == products for loop in loops if any(written(a) for a in loop.args[1:]))


@pytest.mark.parametrize(("width", "products"), [(4, 2), (1, 1)])
def test_a_loop_body_with_lanes_keeps_a_product_used_twice(width, products):
  @sc.function
  def scaled(
    inputs: sc.Tup[Annotated[sc.VectorXd, 1000, "x"], Annotated[sc.Vector1d, "s"]],
  ) -> sc.Tup[Annotated[sc.VectorXd, 1000, "y"], Annotated[sc.Vector1d, "a"], Annotated[sc.Vector1d, "b"]]:
    x, s = inputs

    @sc.function(bare=True)
    def step(v, a, b):
      tenfold = a * 10.0
      return v * a, tenfold - b, tenfold + b

    (v, a, b), _ = sc.scan(step, (x, s, s), length=5)
    return sc.tup(v, a, b)

  def tenfold(n):
    return n.op == ProgramOp.MUL and any(a.op == ProgramOp.CONST_FLOAT and a.attrs["value"] == 10.0 for a in n.args)

  # The scalar update shares its loop with the lanes of ``v * a``, so the product stays at both uses there.
  assert _written(lower_function(scaled, vector_width=width), tenfold) == products


def test_a_scalar_reduction_names_a_term_it_writes_twice():
  @sc.function
  def largest(x: Annotated[sc.VectorXd, 40]) -> Annotated[sc.AnyTensor, "y"]:
    return x.abs().max()

  @sc.function
  def ratio(inputs: sc.Tup[Annotated[sc.VectorXd, 6, "x"], Annotated[sc.VectorXd, 6, "y"]]) -> Annotated[sc.AnyTensor, "z"]:
    x, y = inputs
    return ((x * y - x) / (x * y + y)).sum().block()

  reduced = lower_function(largest, vector_width=1)
  if _vector_extrema_enabled():
    (fast,) = [n for n in walk_program(reduced) if n.attrs.get("extrema_vector")]
    (replay,) = [n for n in walk_program(reduced) if n.op == ProgramOp.IF and n.attrs.get("unlikely")]
    test, yes, no = replay.args
    (acc, _) = fast.args[-1].args[0].args
    assert test.op == ProgramOp.NE and test.args == (acc, acc)
    assert yes.args[-1].op == ProgramOp.FOR and yes.args[-1].args[0] is fast.args[0]
    assert not no.args
    assert _written(fast, lambda n: n.op == ProgramOp.ABS) == _written(replay, lambda n: n.op == ProgramOp.ABS) == 1
  assert _written(reduced, lambda n: n.op == ProgramOp.ABS) == 1 + _vector_extrema_enabled()
  assert _written(lower_function(ratio, vector_width=1), lambda n: n.op == ProgramOp.MUL and n.dtype.is_floating) == 1


def test_auto_lanes_leave_tiny_structural_rows_to_the_c_compiler():
  @sc.function("tiny_rows")
  def fn(x: Annotated[sc.MatrixXd, (2, 3)]) -> Annotated[sc.MatrixXd, (2, 4), "y"]:
    return sc.concat([x.sin(), x[:, :1]], axis=1)

  result = lower_function(fn, vector_width="auto")
  assert not any(node.op == ProgramOp.RANGE and node.attrs["kind"] == p.RangeKind.VECTOR for node in walk_program(result))
  x = np.linspace(-0.4, 0.7, 6).reshape(2, 3)
  np.testing.assert_allclose(fn(x), np.concatenate([np.sin(x), x[:, :1]], axis=1), rtol=1e-14, atol=1e-14)


def test_a_pass_run_inside_another_counts_toward_itself_only(monkeypatch: pytest.MonkeyPatch) -> None:
  ticks = iter(range(10))
  monkeypatch.setattr(program_passes, "perf_counter", lambda: next(ticks))
  timer = PassTimer()
  timer.run("outer", timer.run, "inner", lambda: None)
  assert timer.seconds == {"inner": 1, "outer": 2}
