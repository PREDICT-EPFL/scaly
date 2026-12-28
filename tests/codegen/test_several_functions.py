"""One C module of several Functions: shared types and procedures, checked by C callers and against each Function's own export."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import re
import subprocess
from typing import Annotated, Any

import numpy as np
import pytest

import scaly as sc
from scaly.codegen import CModule, render_c_module, write_module
from scaly.codegen.aot import main
from tests.compilers import c_compiler, cxx_compiler
from tests.solvers.problem_helpers import build_qp

type Cost = Annotated[sc.Tup[Annotated[sc.Matrix33d, "P"], Annotated[sc.Vector3d, "c"]], sc.CStruct]
type Eq = Annotated[sc.Tup[Annotated[sc.MatrixXd, (2, 3), "A"], Annotated[sc.Vector2d, "b"]], sc.CStruct]
type Data = Annotated[sc.Tup[Cost, Eq], sc.CStruct]


@sc.function
def update_cost(w: sc.Scalar64, scale: sc.Vector3d) -> Cost:
  return sc.tup(sc.diag(w * scale * scale), w * scale)


@sc.function
def solve(data: Data) -> Annotated[sc.Vector3d, "x"]:
  (P, c), (A, b) = data
  return P @ c + A.T @ b


def _run(tmp_path: Path, main: str, *, header: str, compiler: tuple[str, ...] | None = None, suffix: str = "c") -> list[float]:
  """Build ``main`` with every generated source in ``tmp_path``, warnings being errors, and return the numbers it prints."""
  (tmp_path / f"main.{suffix}").write_text(f'#include <stdio.h>\n#include "{header}"\nint main(void) {{\n{main}\n  return 0;\n}}\n')
  objects = []
  for source in sorted(tmp_path.glob("*.c*")):
    compile_ = compiler if compiler and source.name == f"main.{suffix}" else c_compiler()
    objects.append(source.with_suffix(".o").name)
    built = subprocess.run([*compile_, "-O1", "-Wall", "-Werror", "-c", source.name, "-o", objects[-1]], cwd=tmp_path, capture_output=True, text=True)
    assert not built.returncode, built.stderr
  subprocess.run([*c_compiler(), *objects, "-lm", "-o", "main.exe"], cwd=tmp_path, check=True)
  ran = subprocess.run([str(tmp_path / "main.exe")], capture_output=True, text=True, check=True)
  return [float(x) for x in ran.stdout.split()]


def _kernel(module: CModule, name: str) -> str:
  found = re.search(rf"^static [^\n]*void {name}\(.*?^}}", module.body, re.M | re.S)
  assert found
  return found[0]


def _definitions(module: CModule) -> list[str]:
  return re.findall(r"^static (?:inline |__attribute__\(\(noinline\)\) )void (\w+)\(", module.body, re.M)


UPDATE_THEN_SOLVE = """
  static solve_data_t data = {.eq = {.A = {{1, 1, 1, 1, 1, 1}}, .b = {{1, 1}}}};
  static update_cost_workspace_t wu;
  static solve_workspace_t ws;
  update_cost_w_t w = {{2}};
  update_cost_scale_t scale = {{1, 2, 3}};
  solve_x_t x;
  if (update_cost_grouped(&w, &scale, &data.cost, &wu) || solve_grouped(&data, &x, &ws)) return 1;
  printf("%.17g %.17g %.17g", x.data[0], x.data[1], x.data[2]);
"""


@pytest.mark.parametrize("language", ["c", "c++"])
def test_the_struct_one_function_returns_goes_into_the_next_without_a_cast(tmp_path, language):
  module = write_module([update_cost, solve], tmp_path, name="qp")
  assert (module.header_name, module.source_name) == ("qp.h", "qp.c")
  assert sorted(p.name for p in tmp_path.iterdir()) == ["qp.c", "qp.h"]
  got = _run(
    tmp_path, UPDATE_THEN_SOLVE, header="qp.h", compiler=cxx_compiler() if language == "c++" else None, suffix="cc" if language == "c++" else "c"
  )
  scale = np.array([1.0, 2.0, 3.0])
  np.testing.assert_allclose(got, np.diag(2 * scale**2) @ (2 * scale) + np.ones((2, 3)).T @ np.ones(2), rtol=1e-14)


def test_buffers_of_one_format_share_a_type_whatever_their_names(tmp_path):
  @sc.function
  def scale_gradient(g: Annotated[sc.DenseTensor, sc.TensorType((3,), diff=False)]) -> Annotated[sc.Vector3d, "scaled"]:
    return 2.0 * g

  @sc.function
  def transpose(m: Annotated[sc.Matrix33d, sc.ColumnMajor]) -> Annotated[sc.Matrix33d, "mt"]:
    return m.T

  module = write_module([update_cost, solve, scale_gradient, transpose], tmp_path, name="qp")
  got = _run(
    tmp_path,
    """
  static solve_data_t data = {.cost = {.c = {{1, 2, 3}}}};
  static scale_gradient_workspace_t w;
  solve_x_t x;
  scale_gradient(&data.cost.c, &x, &w);
  printf("%.17g %.17g %.17g", x.data[0], x.data[1], x.data[2]);
""",
    header="qp.h",
  )
  assert got == [2.0, 4.0, 6.0]
  # A column-major matrix is another format than a row-major one of the same shape.
  assert re.search(r"typedef struct \{.*double data\[9\]; \} transpose_m_t;", module.header)
  assert "typedef update_cost_P_t transpose_mt_t;" in module.header


def test_structs_of_one_name_and_different_fields_stay_distinct():
  other_cost = sc.Tup.of(Annotated[sc.Vector2d, "q"], Annotated[sc.Vector3d, "c"], name="cost", c_struct=True)
  other = sc.Function.build(lambda cost: cost[0] * cost[1].sum(), (other_cost,), Annotated[sc.Vector2d, "y"], name="other")
  header = render_c_module([update_cost, solve, other], name="qp").header
  assert "typedef update_cost_cost_t solve_cost_t;" in header
  assert "} other_cost_t;" in header


MATRIX = Annotated[sc.MatrixXd, (12, 12)]
VECTOR = Annotated[sc.VectorXd, 12]


@sc.function
def factor_solve(K: MATRIX, b: VECTOR) -> Annotated[VECTOR, "x"]:
  return sc.linalg.solve(K, b, assume="pos")[0]


@sc.function
def scaled_solve(K: MATRIX, b: VECTOR, s: sc.Scalar64) -> Annotated[VECTOR, "x"]:
  return s * sc.linalg.solve(K + np.eye(12), b, assume="pos")[0]


@sc.function
def refine(K: MATRIX, b: VECTOR) -> Annotated[VECTOR, "x"]:
  x = factor_solve(K, b)
  return x + factor_solve(K, b - K @ x)


def _through_pointers(tmp_path: Path, module: CModule, calls: Sequence[tuple[sc.Function[Any, Any], tuple[np.ndarray, ...]]]) -> None:
  """Each entry of ``module`` gives exactly what the Function gives when it is exported alone with the same options."""
  import ctypes

  def load(name: str, m: CModule) -> ctypes.CDLL:
    path = tmp_path / f"{name}.c"
    path.write_text(m.body)
    library = path.with_suffix(".so")
    subprocess.run([*c_compiler(), "-O1", "-ffp-contract=off", "-fPIC", "-shared", str(path), "-lm", "-o", str(library)], check=True)
    return ctypes.CDLL(str(library))

  def run(library: ctypes.CDLL, fun: Any, inputs: tuple[np.ndarray, ...], size: int) -> list[np.ndarray]:
    inputs = tuple(np.ascontiguousarray(x, dtype=np.float64) for x in inputs)
    outputs = [np.full(e.type.storage_shape, np.nan) for e in fun.outputs]
    pointers = [(ctypes.c_void_p * len(xs))(*(x.ctypes.data for x in xs)) for xs in (inputs, outputs)]
    raw = np.full(size + 64, 255, np.uint8)
    offset = -raw.ctypes.data % 64
    assert getattr(library, f"{fun.name}_abi")(*pointers, ctypes.c_void_p(raw.ctypes.data + offset)) == 0
    assert (raw[:offset] == 255).all() and (raw[offset + size :] == 255).all()
    return outputs

  together = load("together", module)
  for fun, inputs in calls:
    instance = fun.instantiate()
    alone = render_c_module(fun, vector_width=1, frame_budget=module.recipe.frame_budget)
    got = run(together, instance, inputs, module.workspace_sizes[instance.name])
    for a, b in zip(got, run(load(instance.name, alone), instance, inputs, alone.workspace_size), strict=True):
      np.testing.assert_array_equal(a, b)


def _system() -> tuple[np.ndarray, np.ndarray]:
  rng = np.random.default_rng(766)
  m = rng.normal(size=(12, 12))
  return m @ m.T + 12 * np.eye(12), rng.normal(size=12)


@pytest.mark.parametrize(("order", "frame_budget"), [((0, 1, 2), 65536), ((2, 1, 0), 0)])
def test_each_entry_is_its_own_export_and_shares_procedures(tmp_path, order, frame_budget):
  K, b = _system()
  calls = [(factor_solve, (K, b)), (scaled_solve, (K, b, np.array(0.5))), (refine, (K, b))]
  module = render_c_module([calls[i][0] for i in order], name="linear", vector_width=1, frame_budget=frame_budget)
  names = _definitions(module)
  assert len(names) == len(set(names))
  (shared,) = (name for name in names if name.startswith("solve_pos_12x12"))
  assert all(f"  {shared}(" in _kernel(module, f"{name}_raw") for name in ("factor_solve", "scaled_solve"))
  assert module.workspace_size == max(module.workspace_sizes.values())
  for fun, _ in calls:
    alone = render_c_module(fun, vector_width=1, frame_budget=frame_budget)
    # ``refine`` calls the copy of ``factor_solve`` that is written for its callers.
    kernel = _kernel(module, f"{fun.name}_raw").replace("factor_solve_2_raw", "factor_solve_raw")
    assert kernel == _kernel(alone, f"SCALY_KERNEL_{fun.name}").replace(f"SCALY_KERNEL_{fun.name}", f"{fun.name}_raw")
    assert module.workspace_sizes[fun.name] == alone.workspace_size
    for macro in ("WORKSPACE_BYTES", "FRAME_BYTES"):
      line = re.search(rf"#define {fun.name}_{macro} \d+\n", alone.header)
      assert line and line[0] in module.header
  _through_pointers(tmp_path, module, calls)


def test_an_entry_too_long_to_write_out_is_defined_once():
  @sc.function
  def stage(x: Annotated[sc.VectorXd, 4096]) -> Annotated[sc.VectorXd, "xnext"]:
    return x + 0.1 * x.sin()

  @sc.function
  def rollout(x: Annotated[sc.VectorXd, 4096]) -> Annotated[sc.VectorXd, "y"]:
    return stage(stage(x))

  for funs in ([stage, rollout], [rollout, stage]):
    module = render_c_module(funs, name="m")
    assert sorted(_definitions(module)) == ["rollout_raw", "stage_raw"]


def test_an_entry_whose_residuals_another_entry_reads(tmp_path):
  @sc.function
  def energy(x: MATRIX) -> Annotated[sc.Scalar64, "y"]:
    return (x * x).sum().sin()

  @sc.function(bare=True)
  def forward(x):
    total = (x * x).sum()
    return total.sin(), (x, total)

  @sc.function(bare=True)
  def backward(residuals, weight):
    x, total = residuals
    return 2.0 * weight * total.cos() * x

  ruled = sc.custom_derivative(energy, fwd=forward, bwd=backward)

  @sc.function
  def twice(x: MATRIX) -> Annotated[sc.Scalar64, "y"]:
    return 2.0 * ruled(x)

  gradient = sc.gradient(twice, "y", "x", name="twice_grad")
  module = render_c_module([ruled, gradient], name="energies", vector_width=1)
  _through_pointers(tmp_path, module, [(ruled, (_system()[0],)), (gradient, (_system()[0],))])


def test_a_list_of_one_function_is_that_function():
  one, listed = render_c_module(solve), render_c_module([solve])
  assert (one.header_name, one.source_name, one.header, one.source) == (listed.header_name, listed.source_name, listed.header, listed.source)


def test_the_module_needs_a_name_and_distinct_symbols():
  @sc.function
  def update(cost_scale: sc.Vector3d) -> Annotated[sc.Vector3d, "y"]:
    return cost_scale * 2.0

  @sc.function
  def solve_raw(x: sc.Vector3d) -> Annotated[sc.Vector3d, "y"]:
    return x * 2.0

  with pytest.raises(ValueError, match="name="):
    render_c_module([update_cost, solve])
  with pytest.raises(ValueError, match="at least one Function"):
    render_c_module([], name="qp")
  with pytest.raises(ValueError, match="'solve' clashes with another declaration"):
    render_c_module([solve, solve], name="qp")
  with pytest.raises(ValueError, match="'update_cost' and 'update' both declare 'update_cost_scale_t'"):
    render_c_module([update_cost, update], name="qp")
  with pytest.raises(ValueError, match="'solve' and 'solve_raw' both declare 'solve_raw'"):
    render_c_module([solve, solve_raw], name="qp")


def test_names_that_meet_only_in_one_module_are_refused():
  scale = sc.Tup.of(Annotated[sc.Vector2d, "q"], name="scale", c_struct=True)
  cost_scale = sc.Tup.of(Annotated[sc.Vector2d, "r"], name="cost_scale", c_struct=True)
  first = sc.Function.build(lambda s: s[0], (scale,), Annotated[sc.Vector2d, "y"], name="update_cost")
  second = sc.Function.build(lambda s: s[0], (cost_scale,), Annotated[sc.Vector2d, "y"], name="update")
  with pytest.raises(ValueError, match="both declare 'update_cost_scale_t'"):
    render_c_module([first, second], name="qp")
  # The struct of ``numbered`` is ``numbered_scale_t_2``, after the type of its output.
  numbered = sc.Function.build(lambda s: s[0], (scale,), Annotated[sc.Vector2d, "scale"], name="numbered")
  assert "} numbered_scale_t_2;" in render_c_module(numbered).header
  with pytest.raises(ValueError, match="both declare 'numbered_scale_t_2'"):
    render_c_module([numbered, sc.Function.build(lambda x: x, (sc.Vector2d,), Annotated[sc.Vector2d, "y"], name="numbered_scale_t_2")], name="qp")
  for name in ("solve_SZ_ARG", "other_raw"):
    other = sc.Function.build(lambda x: 2.0 * x, (Annotated[sc.Vector3d, name],), Annotated[sc.Vector3d, "y"], name="other")
    with pytest.raises(ValueError, match=f"'other' uses '{name}', which its module declares"):
      render_c_module([solve, other], name="qp")
  # ``plain`` has no grouped wrapper for this name to meet.
  plain = sc.Function.build(lambda x: 2.0 * x, (sc.Vector3d,), Annotated[sc.Vector3d, "y"], name="plain")
  render_c_module([plain, sc.Function.build(lambda x: x + 1.0, (sc.Vector3d,), Annotated[sc.Vector3d, "y"], name="plain_grouped")], name="qp")


def test_several_functions_have_the_c_interface_only(tmp_path):
  with pytest.raises(ValueError, match="several Functions has only the C interface, not casadi=True"):
    render_c_module([update_cost, solve], name="qp", casadi=True)
  with pytest.raises(ValueError, match="several Functions has only the C interface, not lang="):
    render_c_module([update_cost, solve], name="qp", lang="cpp")
  qp = build_qp(P=np.eye(2), c=np.zeros(2), name="plugin_qp")
  with pytest.raises(ValueError, match="several Functions cannot call a solver plugin"):
    write_module([solve, qp], tmp_path, name="qp")
  assert not any(tmp_path.iterdir())


def test_the_command_line_takes_several_targets(tmp_path, monkeypatch, capsys):
  (tmp_path / "several_export.py").write_text(
    "import scaly as sc\n"
    "@sc.function\ndef twice(x: sc.Vector3d) -> sc.Vector3d:\n  return 2.0 * x\n"
    "@sc.function\ndef thrice(x: sc.Vector3d) -> sc.Vector3d:\n  return 3.0 * x\n"
  )
  monkeypatch.syspath_prepend(str(tmp_path))
  main(["several_export:twice", "several_export:thrice", "--name", "multiples", "-o", str(tmp_path / "out")])
  assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["multiples.c", "multiples.h"]
  assert "sz_w: twice=0 thrice=0" in capsys.readouterr().out
