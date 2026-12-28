"""Generated symbols and locals stay distinct while preserving Function identity."""

from typing import Annotated
import subprocess

import numpy as np
import pytest

import scaly as sc
from scaly.codegen import render_c_module
from scaly.codegen.jit import JitUnavailable
from scaly.codegen.c import _includes, _render_entry, _render_raw_callee, render_program_c
from scaly.ir import program as p
from scaly.ir.program import ProgramNode, ProgramOp
from scaly.ir.program_spec import verify_program
from scaly.ir.spec import VerifyError
from scaly.ir.types import dtypes
from scaly.passes.program.vector import LaneBuilder
from scaly.passes.range import lower_function
from scaly.solvers.graph import solver_descriptor
from scaly.utils.names import ENTRY_PARAMETERS, NameScope
from tests.compilers import c_compiler, check_c_syntax, cxx_compiler


@pytest.mark.parametrize(
  "first,second",
  [
    ("exit", "exit"),
    ("exit", "buffer"),
    ("exit", "assign"),
    ("exit", "param"),
    ("buffer", "buffer"),
    ("buffer", "assign"),
    ("buffer", "param"),
    ("assign", "assign"),
    ("assign", "param"),
    ("param", "param"),
  ],
)
@pytest.mark.parametrize("names,collide", [(("i.0", "i_0"), True), (("i_0", "j_0"), False)])
def test_program_declaration_collisions_match_c99(tmp_path, first, second, names, collide):
  params, body = [], []
  for kind, name in zip((first, second), names, strict=True):
    if kind == "param":
      params.append(p.buffer(name, dtypes.float64, (1,)))
    elif kind == "buffer":
      body.append(p.buffer(name, dtypes.float64, (1,)))
    elif kind == "assign":
      body.append(p.assign(name, p.const_float(0), declare=True))
    else:
      body.append(p.for_(p.range_(name, 0, 4, carried=True), [], exit_var=True))
  proc = p.proc("declarations", params, body)
  prog = p.program([proc])
  path = tmp_path / "declarations.c"
  path.write_text("\n".join([*_includes(dialect="c", prog=prog), *_render_raw_callee(proc, dialect="c")]))
  result = check_c_syntax(path)
  assert (result.returncode != 0) == collide, result.stderr
  if collide:
    with pytest.raises(VerifyError, match="duplicate C identifier 'i_0'"):
      verify_program(prog)
  else:
    verify_program(prog)


@pytest.mark.parametrize("scope", ["block", "loop", "arms"])
def test_scalar_declarations_follow_c99_block_and_loop_scopes(tmp_path, scope):
  first = p.assign("value.0", p.const_float(0), declare=True)
  second = p.assign("value_0", p.const_float(1), declare=True)
  if scope == "block":
    nested = p.block(p.block(second))
  elif scope == "loop":
    nested = p.for_(p.range_("i", 0, 1), [second])
  else:
    # Each arm is its own block, nested in the procedure's scope.
    nested = p.if_(ProgramNode(ProgramOp.LT, (p.const_float(0), p.const_float(1)), dtype=dtypes.bool_), [second], [second])
  proc = p.proc("scopes", [], [p.block(first), nested])
  prog = p.program([proc])
  path = tmp_path / "scopes.c"
  path.write_text("\n".join([*_includes(dialect="c", prog=prog), *_render_raw_callee(proc, dialect="c")]))
  result = check_c_syntax(path)
  assert (result.returncode != 0) == (scope == "block"), result.stderr
  if scope == "block":
    with pytest.raises(VerifyError, match="duplicate C identifier 'value_0'"):
      verify_program(prog)
  else:
    verify_program(prog)


def test_repeated_local_buffers_and_scalar_updates_are_not_redeclarations(tmp_path):
  buf = p.buffer("value", dtypes.float64, (1,))
  proc = p.proc("repeated", [], [buf, buf, p.assign("scalar", p.const_float(0), declare=True), p.assign("scalar", p.const_float(1))])
  prog = p.program([proc])
  verify_program(prog)
  path = tmp_path / "repeated.c"
  path.write_text("\n".join([*_includes(dialect="c", prog=prog), *_render_raw_callee(proc, dialect="c")]))
  result = check_c_syntax(path)
  assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("kind", ["exit", "buffer", "assign"])
def test_local_declarations_cannot_redefine_a_buffer_parameter(tmp_path, kind):
  if kind == "exit":
    local = p.for_(p.range_("value", 0, 4, carried=True), [], exit_var=True)
  elif kind == "buffer":
    local = p.buffer("value", dtypes.float64, (1,))
  else:
    local = p.assign("value", p.const_float(0), declare=True)
  proc = p.proc("parameter", [p.buffer("value", dtypes.float64, (1,))], [local])
  prog = p.program([proc])
  path = tmp_path / "parameter.c"
  path.write_text("\n".join([*_includes(dialect="c", prog=prog), *_render_raw_callee(proc, dialect="c")]))
  result = check_c_syntax(path)
  assert result.returncode != 0
  with pytest.raises(VerifyError, match="duplicate C identifier 'value'"):
    verify_program(prog)


def _lane_helper_program(kinds, names, *, shadow=False):
  """A procedure whose lane helper captures a buffer or loop variable, or declares a buffer or scalar, per kind."""
  i, out = p.var("i"), p.buffer("out", dtypes.float64, (8,))
  params, loops, first, last = [out], [], [], []
  for kind, name in zip(kinds, names, strict=True):
    if kind == "buffer":
      params.append(p.buffer(name, dtypes.float64, (8,)))
      first.append(p.store(p.view(out, [i]), p.load(p.view(params[-1], [i]))))
    elif kind == "var":
      loops.append(name)
      first.append(p.store(p.view(out, [p.add(i, p.var(name))]), p.const_float(1)))
    elif kind == "local":
      local = p.buffer(name, dtypes.float64, (8,))
      # A second node with the same name is the same C array, which the renderer declares once.
      first += [
        local,
        p.buffer(name, dtypes.float64, (8,), address_space="private"),
        p.store(p.view(local, [i]), p.const_float(2)),
        p.store(p.view(out, [i]), p.load(p.view(local, [i]))),
      ]
    else:
      last += [p.assign(name, p.const_float(3), dtypes.float64, declare=True), p.store(p.view(out, [i]), p.var(name, dtypes.float64))]
  if shadow:
    last = [p.for_(p.range_("j", 0, 1), last)]
  rng = p.range_("i", 0, 8)
  names = NameScope(["i", "j", "out", *names])
  helper, _ = LaneBuilder(names).build(
    ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype), [*first, *last], 8, dtypes.float64, 4, names, lambda _view: None
  )
  for name in loops:
    helper = p.for_(p.range_(name, 0, 1), [helper])
  return p.program([p.proc("kernel", params, [helper])])


def _rejected_dialects(prog, tmp_path):
  failed = set()
  for dialect in ("gnu", "c"):
    path = tmp_path / f"{dialect}.c"
    path.write_text("\n".join([*_includes(dialect=dialect, prog=prog), *_render_raw_callee(prog.args[0], dialect=dialect)]))
    if check_c_syntax(path).returncode != 0:
      failed.add(dialect)
  return failed


@pytest.mark.parametrize(
  "kinds,names,collide",
  [
    *(
      (kinds, ("v.0", "v_0"), True)
      for kinds in (
        ("buffer", "var"),
        ("buffer", "local"),
        ("buffer", "assign"),
        ("var", "var"),
        ("var", "local"),
        ("var", "assign"),
        ("local", "local"),
        ("local", "assign"),
        ("assign", "assign"),
      )
    ),
    *((kinds, ("v_0", "u_0"), False) for kinds in (("buffer", "var"), ("var", "var"), ("local", "local"), ("assign", "assign"))),
  ],
)
def test_lane_helper_declarations_match_c99(tmp_path, kinds, names, collide):
  # Two captured buffers are both procedure parameters, which the procedure-scope test covers.
  prog = _lane_helper_program(kinds, names)
  # Captures and local buffers are the helper's parameters and top-level declarations in both
  # renderings. The GNU rendering also declares the lane body's scalars there, while the scalar C
  # rendering declares them inside its lane loop.
  expected = {"gnu", "c"} if kinds == ("assign", "assign") or "assign" not in kinds else {"gnu"}
  assert _rejected_dialects(prog, tmp_path) == (expected if collide else set())
  if collide:
    with pytest.raises(VerifyError, match="duplicate C identifier 'v_0'"):
      verify_program(prog)
  else:
    verify_program(prog)


def test_lane_helper_nested_loops_may_shadow_helper_declarations(tmp_path):
  prog = _lane_helper_program(("var", "assign"), ("v.0", "v_0"), shadow=True)
  assert _rejected_dialects(prog, tmp_path) == set()
  verify_program(prog)


@sc.function("entry")
def _entry(x: sc.Vector2d) -> Annotated[sc.Vector2d, "out"]:
  return x * 2


@pytest.mark.parametrize(
  "name,rejected",
  [
    *((name, {"casadi"}) for name in ENTRY_PARAMETERS),
    ("x", {"native"}),
    ("y", set()),
  ],
)
def test_main_procedure_declarations_match_both_entries(tmp_path, name, rejected):
  prog, fun = lower_function(_entry), _entry.instantiate()
  main = prog.args[-1]
  assert [param.attrs["name"] for param in main.args[: main.attrs["param_count"]]] == ["x", "out"]
  local = p.assign(name, p.const_float(0), declare=True)
  pc = main.attrs["param_count"]
  main = ProgramNode(main.op, (*main.args[:pc], local, *main.args[pc:]), main.attrs, dtype=main.dtype)
  prog = ProgramNode(prog.op, (*prog.args[:-1], main), prog.attrs, dtype=prog.dtype)
  # The native entry calls the main procedure as a kernel that declares its parameters. The CasADi
  # entry inlines it under the entry's own parameters, which include the solver options when solvers
  # are present.
  casadi = render_program_c(prog, fun, casadi=True)
  plain, with_options = ("\n".join(_render_entry(main, fun, casadi=True, options_count=n)) for n in (0, 1))
  assert plain in casadi
  sources = {
    "native": render_program_c(prog, fun, dialect="c"),
    "casadi": "typedef struct scaly_solver_option scaly_solver_option;\n" + casadi.replace(plain, with_options),
  }
  failed = set()
  for entry, source in sources.items():
    path = tmp_path / f"{entry}.c"
    path.write_text(source)
    if check_c_syntax(path).returncode != 0:
      failed.add(entry)
  assert failed == rejected
  if rejected:
    with pytest.raises(VerifyError, match=f"duplicate C identifier '{name}'"):
      verify_program(prog)
  else:
    verify_program(prog)


def test_declarations_cannot_take_generated_names(tmp_path):
  local = p.assign("SCALY.W.f64", p.const_float(0), declare=True)
  proc = p.proc("generated", [], [local])
  proc = ProgramNode(proc.op, proc.args, {**proc.attrs, "workspace_layout": ((dtypes.float64, 1),)}, dtype=proc.dtype)
  prog = p.program([proc])
  path = tmp_path / "generated.c"
  path.write_text("\n".join([*_includes(dialect="c", prog=prog), *_render_raw_callee(proc, dialect="c")]))
  assert check_c_syntax(path).returncode != 0
  with pytest.raises(VerifyError, match="'SCALY_W_f64' takes the prefix reserved for generated names"):
    verify_program(prog)


def test_lane_body_cannot_break_out_of_its_helper():
  helper = _lane_helper_program(("assign",), ("value",)).args[0].args[1]
  lane = helper.args[1]
  flag = ProgramNode(ProgramOp.LT, (p.const_float(0), p.const_float(1)), dtype=dtypes.bool_)
  lane = ProgramNode(lane.op, (*lane.args, p.break_if(flag)), lane.attrs, dtype=lane.dtype)
  carried = p.range_(helper.args[0].attrs["name"], 0, 8, carried=True)
  helper = ProgramNode(helper.op, (carried, lane), {**helper.attrs, "exit_var": True}, dtype=helper.dtype)
  with pytest.raises(VerifyError, match="BREAK_IF requires the nearest loop"):
    verify_program(p.program([p.proc("kernel", [p.buffer("out", dtypes.float64, (8,))], [helper])]))


def test_raw_callees_do_not_take_a_workspace_named_w(tmp_path):
  callee = p.proc("callee", [p.buffer("value", dtypes.float64, (1,))], [p.assign("w", p.const_float(0), declare=True)])
  prog = p.program([callee, p.proc("main", [], [])])
  path = tmp_path / "callee.c"
  path.write_text("\n".join([*_includes(dialect="c", prog=prog), *_render_raw_callee(callee, dialect="c")]))
  result = check_c_syntax(path)
  assert result.returncode == 0, result.stderr
  verify_program(prog)


def test_same_named_callees_on_same_arguments() -> None:
  @sc.function("same")
  def left(x: sc.Vector3d) -> Annotated[sc.Vector3d, "y"]:
    return (x * x).block()

  @sc.function("same")
  def right(x: sc.Vector3d) -> Annotated[sc.Vector3d, "y"]:
    return (x + 2.0).block()

  @sc.function("host")
  def host(x: sc.Vector3d) -> Annotated[sc.Vector3d, "y"]:
    return (left(x) + right(x)).block()

  x = np.array([1.0, 3.0, -2.0])
  np.testing.assert_array_equal(host(x), x * x + x + 2)
  source = render_c_module(host, vector_width=1).body
  assert "same_raw(" in source
  assert "same_2_raw(" in source


@pytest.mark.parametrize("name", ["logf", "new", "_Upper", "has__reserved", "SCALY_SUCCESS", "k0"])
def test_exported_reserved_symbol_is_a_user_error(name) -> None:
  @sc.function(name)
  def fun(x: sc.Vector2d) -> Annotated[sc.Vector2d, "y"]:
    return x + 1

  with pytest.raises(ValueError, match=name) as error:
    fun(np.ones(2))
  assert not isinstance(error.value, JitUnavailable)
  assert "codegen does not support" not in str(error.value)


@pytest.mark.parametrize("name", ["i_y", "t0", "new", "default", "log", "k0", "v0"])
def test_input_names_do_not_shadow_generated_names(name) -> None:
  @sc.function("locals")
  def fun(x: Annotated[sc.Vector4d, name]) -> Annotated[sc.Vector4d, "y"]:
    return ((x + 1).sin() + x).block()

  @sc.function("call_locals")
  def host(x: sc.Vector4d) -> Annotated[sc.Vector4d, "result"]:
    return fun(x).block()

  x = np.arange(4.0)
  np.testing.assert_allclose(host(x), np.sin(x + 1) + x)


def test_shared_input_output_names_keep_distinct_buffers() -> None:
  @sc.function("shared")
  def fun(x: sc.Vector2d, y: sc.Vector2d) -> sc.Tup[Annotated[sc.Vector2d, "y"], Annotated[sc.Vector2d, "z"]]:
    return sc.tup((x * 3).block(), (y + x).block())

  x, y = np.array([1.0, 2.0]), np.array([5.0, 6.0])
  out, z = fun(x, y)
  np.testing.assert_array_equal(out, 3 * x)
  np.testing.assert_array_equal(z, y + x)
  header = render_c_module(fun).header
  assert "y_in" in header and "y_out" in header


def test_cpp_keyword_inputs_and_self_named_sparse_output(tmp_path) -> None:
  @sc.function("sparse_entry")
  def fun(x: Annotated[sc.Vector2d, "new"], y: Annotated[sc.Vector2d, "default"]) -> Annotated[sc.Vector2d, "y"]:
    return x * y

  sparse = sc.sparse_jacobian(fun, "y", "new", name="spjac_y_new")
  module = render_c_module(sparse, lang="cpp", vector_width=1)
  assert "namespace spjac_y_new_ {" in module.header
  cc, cxx = c_compiler(), cxx_compiler()
  (tmp_path / module.header_name).write_text(module.header)
  (tmp_path / module.source_name).write_text(module.source)
  (tmp_path / "use.cpp").write_text(f'#include "{module.header_name}"\nint main() {{ return 0; }}\n')
  subprocess.run([*cc, "-c", str(tmp_path / module.source_name), "-o", str(tmp_path / "kernel.o")], check=True)
  subprocess.run(
    [*cxx, "-std=c++17", "-pedantic-errors", str(tmp_path / "use.cpp"), str(tmp_path / "kernel.o"), "-lm", "-o", str(tmp_path / "use")], check=True
  )
  subprocess.run([str(tmp_path / "use")], check=True)


def test_internal_raw_symbol_yields_to_exported_entry() -> None:
  @sc.function("inner")
  def inner(x: sc.Vector2d) -> Annotated[sc.Vector2d, "y"]:
    return (x + 2).block()

  @sc.function("inner_raw")
  def host(x: sc.Vector2d) -> Annotated[sc.Vector2d, "y"]:
    return inner(x).block()

  np.testing.assert_array_equal(host(np.array([1.0, 3.0])), [3.0, 5.0])


def test_scope_suffixes_remain_valid_and_children_see_global_names() -> None:
  from scaly.utils.names import NameScope

  names = NameScope()
  names.claim("same")
  with pytest.raises(ValueError, match="exported C identifier 'same'"):
    names.claim("same")
  child = names.child()
  assert child.allocate("same") == "same_2"
  assert child.allocate("new") == "new_"
  assert child.allocate("new") == "new_2"
  assert child.allocate("has__reserved") == "has_reserved"


@pytest.mark.solver("piqp")
def test_solver_oracles_with_same_name_keep_their_identity() -> None:
  from dataclasses import replace

  from scaly.function.model import as_concrete
  from scaly.function.concrete import ConcreteFunction
  from scaly.solvers.model import descriptor_function
  from tests.solvers.problem_helpers import build_qp

  left = build_qp(P=np.eye(2), c=np.array([1.0, 2.0]), name="left_solver").function
  right = build_qp(P=np.eye(2), c=np.array([3.0, 4.0]), name="right_solver").function
  left_desc, right_desc = solver_descriptor(as_concrete(left)), solver_descriptor(as_concrete(right))
  assert left_desc.oracle is not None and right_desc.oracle is not None
  # Rebuild the second oracle under the first's name without changing its expressions.
  oracle = right_desc.oracle
  renamed = ConcreteFunction._from_exprs(left_desc.oracle.name, oracle.inputs, oracle.outputs, oracle.input_names, oracle.output_names)
  left = as_concrete(descriptor_function(left_desc))
  right = as_concrete(descriptor_function(replace(right_desc, oracle=renamed)))

  @sc.function("oracle_host")
  def host() -> Annotated[sc.Vector2d, "sum"]:
    zero, empty = sc.const(np.zeros(2)), sc.const(np.zeros(0))
    return left(zero, zero, empty, empty)[0] + right(zero, zero, empty, empty)[0]

  np.testing.assert_allclose(host(), [-4.0, -6.0], atol=1e-7)
  module = render_c_module(host, vector_width=1)
  assert len(module._libraries) == 2
  sources = ["\n".join(text for _, text in library.sources) for library in module._libraries]
  assert all(f"void {left_desc.oracle.name}_entry_raw(" in source for source in sources)
  assert sources[0] != sources[1]


@pytest.mark.solver("piqp")
def test_solver_bridge_reserves_its_own_raw_symbol() -> None:
  from dataclasses import replace

  from scaly.function.model import as_concrete
  from scaly.solvers.model import descriptor_function
  from tests.solvers.problem_helpers import build_qp

  original = build_qp(P=np.eye(2), c=np.array([1.0, 2.0]))
  descriptor = solver_descriptor(as_concrete(original.function))
  assert descriptor.oracle is not None
  solve = descriptor_function(replace(descriptor, name=descriptor.oracle.name))
  zero, empty = np.zeros(2), np.zeros(0)
  np.testing.assert_allclose(solve(zero, zero, empty, empty)[0], [-1.0, -2.0], atol=1e-7)


def test_header_scope_preserves_library_and_table_names() -> None:
  from scaly.function.concrete import ConcreteFunction
  from scaly.codegen.abi import buffer_idents
  from scaly.function.model import as_concrete

  @sc.function("header_names")
  def fun(a: Annotated[sc.Vector2d, "new"], b: Annotated[sc.Vector2d, "time"], c: Annotated[sc.Vector2d, "k1"]) -> Annotated[sc.Vector2d, "log"]:
    return a * b + c

  assert buffer_idents(as_concrete(fun)) == (["new_2", "time", "k1"], ["log"])
  for lang in ("c", "cpp"):
    header = render_c_module(fun, lang=lang, vector_width=1).header
    for name in ("time", "k1", "log", "new_2"):
      assert f"{name}_t" in header
    assert "new__t" not in header

  sparse = as_concrete(sc.sparse_jacobian(fun, "log", "new"))
  named = ConcreteFunction._from_exprs(
    "header_sparse", sparse.inputs, sparse.outputs, sparse.input_names, ["log"], output_layouts=sparse.output_spec.layouts
  )
  assert "namespace log {" in render_c_module(named, lang="cpp", vector_width=1).header


def test_header_parameters_do_not_shadow_buffer_aliases() -> None:
  from scaly.codegen.abi import buffer_idents
  from scaly.function.model import as_concrete

  @sc.function("alias_names")
  def fun(a: Annotated[sc.Vector2d, "x_t"], b: Annotated[sc.Vector2d, "x"]) -> Annotated[sc.Vector2d, "y"]:
    return a + b

  inputs, outputs = buffer_idents(as_concrete(fun))
  assert inputs == ["x_t", "x_2"]
  assert not set((*inputs, *outputs)) & {f"{name}_t" for name in (*inputs, *outputs)}


def test_workspace_parameter_does_not_shadow_exported_entry(tmp_path) -> None:
  @sc.function("workspace")
  def fun(x: Annotated[sc.VectorXd, 2048, "workspace_2"]) -> sc.Tup[Annotated[sc.AnyTensor, "sum"], Annotated[sc.AnyTensor, "sumsqr"]]:
    value = x.sin()
    return sc.tup(value.sum(), (value * value).sum())

  module = render_c_module(fun, vector_width=1, frame_budget=0)
  assert module.workspace_size > 0
  (tmp_path / module.header_name).write_text(module.header)
  source = tmp_path / module.source_name
  source.write_text(module.source)
  main = tmp_path / "main.c"
  exe = tmp_path / "main"
  main.write_text(
    """
#include <math.h>
#include "workspace.h"

int main(void) {
  workspace_workspace_2_t x = {{0}};
  workspace_sum_t sum = {{0}};
  workspace_sumsqr_t sumsqr = {{0}};
  workspace_workspace_t scratch;
  x.data[0] = 0.5;
  int err = workspace_call(&x, &sum, &sumsqr, &scratch);
  if (err) return err;
  if (fabs(sum.data[0] - sin(0.5)) > 1e-12) return 10;
  if (fabs(sumsqr.data[0] - sin(0.5) * sin(0.5)) > 1e-12) return 11;
  return workspace_call(&x, &sum, &sumsqr, NULL) == SCALY_ERR_NULL_WORK ? 0 : 12;
}
"""
  )
  subprocess.run([*c_compiler(), "-std=c11", "-Wall", "-Wextra", "-Werror", str(main), str(source), "-lm", "-o", str(exe)], check=True)
  subprocess.run([str(exe)], check=True)


@pytest.mark.parametrize("input_name", ["f_y_t", "f_workspace_t"])
def test_c_wrapper_parameters_do_not_hide_later_typedefs(tmp_path, input_name) -> None:
  @sc.function("f")
  def fun(x: Annotated[sc.Vector2d, input_name]) -> sc.Tup[Annotated[sc.AnyTensor, "y"], Annotated[sc.AnyTensor, "z"]]:
    return sc.tup(x * 2, x + 1)

  module = render_c_module(fun, vector_width=1)
  assert module.workspace_size == 0
  (tmp_path / module.header_name).write_text(module.header)
  source = tmp_path / module.source_name
  source.write_text(module.source)
  main = tmp_path / "main.c"
  exe = tmp_path / "main"
  main.write_text(
    f"""
#include "f.h"

int main(void) {{
  f_{input_name}_t x = {{{{2, -3}}}};
  f_y_t first = {{{{0}}}};
  f_z_t second = {{{{0}}}};
  f_workspace_t scratch;
  int err = f_call(&x, &first, &second, &scratch);
  if (err) return err;
  if (first.data[0] != 4 || first.data[1] != -6) return 10;
  if (second.data[0] != 3 || second.data[1] != -2) return 11;
  return f_call(&x, &first, &second, NULL);
}}
"""
  )
  subprocess.run([*c_compiler(), "-std=c11", "-Wall", "-Wextra", "-Werror", str(main), str(source), "-lm", "-o", str(exe)], check=True)
  subprocess.run([str(exe)], check=True)


@pytest.mark.solver("piqp")
def test_host_cannot_use_a_solver_bridge_export_name() -> None:
  from tests.solvers.problem_helpers import build_qp

  solve = build_qp(P=np.eye(2), c=np.array([1.0, 2.0]), name="bridge_clash")

  @sc.function("bridge_clash_solve")
  def host() -> Annotated[sc.Vector2d, "x"]:
    zero, empty = sc.const(np.zeros(2)), sc.const(np.zeros(0))
    return solve.function(zero, zero, empty, empty, ())[0]

  with pytest.raises(ValueError, match="exported C identifier.*clashes"):
    host()


def _macro_named(case: str):
  """A Function ``f`` with one leaf named after a macro its generated header defines."""
  from scaly.function.concrete import ConcreteFunction
  from scaly.function.model import as_concrete

  if case == "solver":
    from tests.solvers.problem_helpers import build_qp

    solve = build_qp(P=np.eye(2), c=np.array([1.0, 2.0]), name="q_t_2")

    # The second and third inputs make the wrapper rename a parameter to the option macro f_OPTIONS_q_t_2.
    @sc.function("f")
    def host(
      c: Annotated[sc.Vector2d, "f_OPTIONS_q_t_2"], a: Annotated[sc.Vector2d, "OPTIONS_q"], b: Annotated[sc.Vector2d, "f_OPTIONS_q_t"]
    ) -> Annotated[sc.Vector2d, "x"]:
      return solve.function(sc.const(np.zeros(2)), c, sc.const(np.zeros(0)), sc.const(np.zeros(0)), ())[0] + a + b

    return host
  if case.startswith("sparse:") or case == "leaf_macro":

    @sc.function("g")
    def g(x: sc.Vector2d, z: sc.Vector2d) -> Annotated[sc.Vector2d, "y"]:
      return x * z

    sparse = as_concrete(sc.sparse_jacobian(g, "y", "x"))
    inputs, outputs = (["x", "f_j_NNZ"], ["j"]) if case == "leaf_macro" else (["x", "z"], [case.removeprefix("sparse:")])
    return ConcreteFunction._from_exprs("f", sparse.inputs, sparse.outputs, inputs, outputs, output_layouts=sparse.output_spec.layouts)

  # The matrix is column-major under casadi=True, so its header also defines f_A_COLUMN_MAJOR.
  @sc.function("f")
  def fun(x: Annotated[sc.Vector2d, case], a: Annotated[sc.MatrixXd, (2, 3), "A"]) -> Annotated[sc.Vector2d, "y"]:
    return x * a.sum()

  return fun


@pytest.mark.parametrize(
  "case,casadi,lang",
  [
    ("f_SZ_ARG", False, "c"),
    ("f_SZ_ARG", False, "cpp"),
    ("NULL", False, "c"),
    ("NULL", False, "cpp"),
    ("casadi_int", True, "c"),
    ("casadi_int", True, "cpp"),
    ("sparse:f_SZ_ARG", False, "c"),
    ("sparse:f_SZ_ARG", False, "cpp"),
    ("sparse:casadi_int", True, "cpp"),
    ("leaf_macro", False, "c"),
    pytest.param("solver", False, "c", marks=pytest.mark.solver("piqp")),
  ],
)
def test_leaf_names_matching_header_macros_compile(tmp_path, lang, case, casadi) -> None:
  import re

  from scaly.codegen.abi import header_macros_of
  from scaly.codegen.casadi import casadi_layout
  from scaly.function.model import as_concrete

  fun = _macro_named(case)
  module = render_c_module(fun, lang=lang, casadi=casadi, vector_width=1)
  defined = set(re.findall(r"#define (\w+)", module.header))
  assert {name for name in defined if not name.startswith("SCALY_")} <= header_macros_of(
    casadi_layout(as_concrete(fun)) if casadi else as_concrete(fun), casadi=casadi
  )
  (tmp_path / module.header_name).write_text(module.header)
  (tmp_path / module.source_name).write_text(module.source)
  subprocess.run([*c_compiler(), "-std=c11", "-c", str(tmp_path / module.source_name), "-o", str(tmp_path / "kernel.o")], check=True)
  if lang == "c":
    (tmp_path / "use.c").write_text(f'#include "{module.header_name}"\nint main(void) {{ return 0; }}\n')
    subprocess.run([*c_compiler(), "-std=c11", "-pedantic-errors", "-c", str(tmp_path / "use.c"), "-o", str(tmp_path / "use.o")], check=True)
  else:
    (tmp_path / "use.cpp").write_text(f'#include "{module.header_name}"\nint main() {{ return 0; }}\n')
    subprocess.run([*cxx_compiler(), "-std=c++17", "-pedantic-errors", "-c", str(tmp_path / "use.cpp"), "-o", str(tmp_path / "use.o")], check=True)


def test_macros_a_header_does_not_define_leave_names_alone() -> None:
  from scaly.codegen.abi import buffer_idents
  from scaly.function.model import as_concrete

  @sc.function("casadi_real")
  def fun(x: Annotated[sc.Vector2d, "casadi_real_SZ_IW"]) -> Annotated[sc.Vector2d, "casadi_real_N_SOLVERS"]:
    return x * 2

  np.testing.assert_array_equal(fun(np.array([2.0, 3.0])), [4.0, 6.0])
  assert buffer_idents(as_concrete(fun)) == (["casadi_real_SZ_IW"], ["casadi_real_N_SOLVERS"])


@pytest.mark.parametrize("symbol,clash", [("f_SZ_ARG", True), ("f_x_t", True), ("f_x_COLUMN_MAJOR", False)])
def test_external_symbol_spelling_a_header_name_is_a_user_error(symbol, clash) -> None:
  source = f"void {symbol}(const double* a, double* b, double* w) {{ (void)w; *b = 2 * *a; }}"
  library = sc.CLibrary(f"macro_extern_{symbol}", sources={f"macro_extern_{symbol}.c": source})
  twice = sc.extern(library, symbol, inputs=(Annotated[sc.Scalar64, "x"],), outputs=Annotated[sc.Scalar64, "y"])

  @sc.function("f")
  def fun(x: sc.Scalar64) -> Annotated[sc.Scalar64, "y"]:
    return twice(x)

  if clash:
    with pytest.raises(ValueError, match=f"external C symbol '{symbol}' clashes with a name of the generated header"):
      render_c_module(fun)
  else:
    assert fun(np.array(1.5)) == 3.0
