"""Exercise the generated buffer contract through compiled C entries."""

import subprocess
from typing import Annotated

import pytest

import scaly as sc
from scaly.codegen import write_module
from tests.compilers import c_compiler, cxx_compiler


@sc.function
def _reverse_add(v: sc.Vector4d):
  return (v + v[::-1]).block()


@sc.function("pair")
def _pair(x: sc.Vector4d, y: sc.Vector4d) -> sc.Tup[Annotated[sc.Vector4d, "total"], Annotated[sc.Vector4d, "diff"]]:
  return sc.tup(_reverse_add((x + y).block()), x - y)


@sc.function("empty_input")
def _empty_input(x: Annotated[sc.VectorXd, 0]):
  return x.sum()


@pytest.mark.parametrize("entry", ["abi", "typed", "casadi"])
def test_entry_buffer_overlap(tmp_path, entry):
  module = write_module(_pair, tmp_path, casadi=entry == "casadi", dialect="c", vector_width=1, frame_budget=0)
  assert 32 < module.workspace_size <= 64
  call = {
    "abi": "const void* arg[] = {x, y}; void* res[] = {total, diff};\n  if (pair_abi(arg, res, w)) return 1;",
    "typed": "pair((const pair_x_t*)x, (const pair_y_t*)y, (pair_total_t*)total, (pair_diff_t*)diff, w);",
    "casadi": "const double* arg[] = {x, y}; double* res[] = {total, diff};\n  if (pair(arg, res, NULL, w, 0)) return 1;",
  }[entry]
  driver = tmp_path / "driver.c"
  driver.write_text(
    '#include "pair.h"\n'
    "int main(int argc, char** argv) {\n"
    "  if (argc != 2) return 2;\n"
    "  char mode = argv[1][0];\n"
    "  SCALY_ALIGNAS(64) double data[24] = {0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8};\n"
    "  const double* x = data + 4;\n"
    "  const double* y = data + (mode == 's' ? 4 : 8);\n"
    "  double* total = data + (mode == 'i' ? 4 : 12);\n"
    "  double* diff = data + (mode == 'r' ? 14 : 16);\n"
    "  pair_workspace_t scratch;\n"
    "  pair_workspace_t* w = mode == 'x' ? (pair_workspace_t*)data : mode == 'd' ? (pair_workspace_t*)(data + 16) : &scratch;\n"
    f"  {call}\n"
    "  return total[0] != (mode == 's' ? 10 : 18) || diff[0] != (mode == 's' ? 0 : -4);\n"
    "}\n"
  )
  exe = tmp_path / "driver.exe"
  subprocess.run([*c_compiler(), "-std=c99", str(driver), str(tmp_path / module.source_name), "-lm", "-o", str(exe)], check=True)
  for mode in ("adjacent", "s"):
    subprocess.run([str(exe), mode], check=True, capture_output=True, cwd=tmp_path, timeout=10)
  for mode, name in (("i", "total"), ("r", "total"), ("x", "workspace"), ("d", "workspace")):
    result = subprocess.run([str(exe), mode], capture_output=True, text=True, cwd=tmp_path, timeout=10)
    assert result.returncode and f"{name} overlaps another buffer" in result.stderr, result


@pytest.mark.parametrize("case", ["no-workspace", "empty-input", "release"])
@pytest.mark.parametrize("lang", ["c", "cpp"])
def test_entry_buffer_check_builds(tmp_path, lang, case):
  fun = _empty_input if case == "empty-input" else _pair
  release = case == "release"
  module = write_module(fun, tmp_path, dialect="c", vector_width=1, frame_budget=0 if release else 65536)
  assert bool(module.workspace_size) == release
  source = tmp_path / f"kernel.{lang}"
  source.write_text(module.source)
  compiler = [*c_compiler(), "-std=c99"] if lang == "c" else [*cxx_compiler(), "-std=c++17"]
  flags = ["-DNDEBUG"] if release else []
  if release:
    preprocessed = subprocess.check_output([*compiler, *flags, "-E", str(source)], text=True)
    assert "SCALY_APART" not in preprocessed and "overlaps another buffer" not in preprocessed
  subprocess.run(
    [*compiler, *flags, "-Wall", "-Wextra", "-Werror", "-pedantic-errors", "-c", str(source), "-o", str(tmp_path / "kernel.o")], check=True
  )


def test_two_generated_sources_compile_as_one(tmp_path):
  for fun in (_pair, _reverse_add):
    write_module(fun, tmp_path, dialect="c", vector_width=1)
  (tmp_path / "both.c").write_text('#include "pair.c"\n#include "_reverse_add.c"\n')
  subprocess.run([*c_compiler(), "-std=c99", "-c", str(tmp_path / "both.c"), "-o", str(tmp_path / "both.o")], check=True)
