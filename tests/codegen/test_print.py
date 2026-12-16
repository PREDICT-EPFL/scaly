"""``sc.print`` end to end: what the JIT prints, where a print runs, and compiling prints out."""

from __future__ import annotations

from typing import Annotated
import subprocess
import sys

import numpy as np
import pytest

import scaly as sc
from scaly.codegen import render_c_module, render_c_source
from scaly.codegen.toolchain import find_c_compiler

pytestmark = pytest.mark.skipif(find_c_compiler() is None, reason="cc is required to run generated C")


@sc.function
def scaled(inputs: sc.Tup[Annotated[sc.Vector2d, "x"], Annotated[sc.Scalar64, "k"]]) -> Annotated[sc.Scalar64, "y"]:
  x, k = inputs
  return (sc.print("x={} k={}", x, k) * k).sum()


def test_print_returns_its_value_and_prints_at_each_call(capfd) -> None:
  x = np.array([1.5, -2.0])
  np.testing.assert_allclose(scaled((x, np.array(3.0))), (x * 3.0).sum())
  # Read straight after the call: C stdout is buffered when it is not a terminal, so the line is
  # only there because the JIT flushed it.
  assert capfd.readouterr().out == "x=[1.5, -2] k=3\n"
  scaled((np.array([0.1, 0.0]), np.array(-1.0)))
  assert capfd.readouterr().out == "x=[0.10000000000000001, 0] k=-1\n"


def _float32_print() -> sc.Function:
  @sc.function("print_float32")
  def diagnostic(x: Annotated[sc.DenseTensor, sc.TensorType((), dtype=sc.dtypes.float32)]) -> Annotated[sc.AnyTensor, "y"]:
    return sc.print("x={}", x)

  return diagnostic


def test_float32_print_evaluates_and_round_trips(capfd) -> None:
  x = np.array(1.23456789, dtype=np.float32)
  result = _float32_print()(x)
  assert result.dtype == np.float32
  np.testing.assert_array_equal(result, x)
  text = capfd.readouterr().out
  assert text == "x=1.23456788\n"
  assert np.float32(text.removeprefix("x=")) == x


def test_c_and_python_output_stay_in_order_through_a_pipe() -> None:
  """Through a pipe both stdouts buffer whole blocks, so the order holds only because the JIT flushes both."""
  script = """
import numpy as np
import scaly as sc

@sc.function
def f(x: sc.Scalar64):
  return sc.print("x={}", x) * 2.0

print("before")
f(np.array(1.0))
print("after")
"""
  out = subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True).stdout
  assert out == "before\nx=1\nafter\n"


def test_format_text_reaches_stdout_unchanged(capfd) -> None:
  @sc.function
  def f(x: sc.Scalar64) -> Annotated[sc.AnyTensor, "y"]:
    return sc.print('100% "{}" \\ {{ok}}\t%s', x) + 1.0

  assert f(np.array(2.5)) == 3.5
  assert capfd.readouterr().out == '100% "2.5" \\ {ok}\t%s\n'


def test_identical_prints_intern_to_one(capfd) -> None:
  @sc.function
  def f(x: sc.Scalar64) -> Annotated[sc.AnyTensor, "y"]:
    return sc.print("x={}", x) * sc.print("x={}", x)

  assert f(np.array(3.0)) == 9.0
  assert capfd.readouterr().out == "x=3\n"


def test_mapped_print_runs_once_per_trip_in_order(capfd) -> None:
  @sc.function
  def stage(z: sc.Scalar64) -> Annotated[sc.AnyTensor, "y"]:
    return sc.print("z={}", z) * 2.0

  @sc.function
  def rollout(z: Annotated[sc.VectorXd, 16]) -> Annotated[sc.VectorXd, 16, "y"]:
    return sc.vmap(stage, 16)(z)

  z = np.arange(16.0)
  np.testing.assert_allclose(rollout(z), 2.0 * z)
  assert capfd.readouterr().out == "".join(f"z={i}\n" for i in range(16))


@sc.function
def gain(p: sc.Scalar64) -> Annotated[sc.AnyTensor, "s"]:
  return sc.print("p={}", p).sin()


@sc.function
def direct_stage(inputs: sc.Tup[Annotated[sc.Vector2d, "z"], Annotated[sc.Scalar64, "p"]]) -> Annotated[sc.Vector2d, "y"]:
  z, p = inputs
  return z * sc.print("p={}", p).sin()


@sc.function
def nested_stage(inputs: sc.Tup[Annotated[sc.Vector2d, "z"], Annotated[sc.Scalar64, "p"]]) -> Annotated[sc.Vector2d, "y"]:
  z, p = inputs
  return z * gain.symbolic_call(p)


@pytest.mark.parametrize("stage", [direct_stage, nested_stage], ids=["direct", "nested"])
def test_loop_invariant_print_runs_every_trip(capfd, stage) -> None:
  """``p`` is the same at every trip, so its ``sin`` is work that could leave the loop. Its print runs at every trip."""

  @sc.function
  def rollout(inputs: sc.Tup[Annotated[sc.MatrixXd, (8, 2), "z"], Annotated[sc.Scalar64, "p"]]) -> Annotated[sc.MatrixXd, (8, 2), "y"]:
    z, p = inputs
    return sc.vmap(stage, 8)((z, sc.broadcast(p)))

  z = np.arange(16.0).reshape(8, 2)
  np.testing.assert_allclose(rollout((z, np.array(0.5))), z * np.sin(0.5))
  assert capfd.readouterr().out == "p=0.5\n" * 8


def test_derivative_prints_when_it_computes_the_primal(capfd) -> None:
  @sc.function
  def f(x: sc.Vector2d) -> sc.AnyTensor:
    return sc.print("x={}", x).sin().sum()

  x = np.array([0.25, -1.0])
  np.testing.assert_allclose(sc.gradient(f, "f", "x")(x), np.cos(x))
  assert capfd.readouterr().out == "x=[0.25, -1]\n"


def test_source_defines_scaly_printf_only_when_it_prints() -> None:
  @sc.function
  def quiet(x: sc.Scalar64) -> Annotated[sc.AnyTensor, "y"]:
    return x * 2.0

  assert "SCALY_PRINTF" not in render_c_source(quiet)
  assert "#ifndef SCALY_PRINTF" in render_c_source(scaled)


@pytest.mark.parametrize(
  ("define", "expected"),
  [
    ((), "x=[0.25, -0.75] k=2\n"),
    (("-DSCALY_PRINTF(...)=",), ""),
    (("-DSCALY_PRINTF=uart_printf", "-include", "uart.h"), "uart: x=[0.25, -0.75] k=2\n"),
  ],
)
def test_scaly_printf_compiles_prints_out_or_reroutes_them(tmp_path, define, expected) -> None:
  module = render_c_module(scaled)
  (tmp_path / module.header_name).write_text(module.header)
  source = tmp_path / module.source_name
  source.write_text(module.source)
  (tmp_path / "uart.h").write_text("int uart_printf(const char* format, ...);\n")
  main = tmp_path / "main.c"
  main.write_text(
    """
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include "scaled.h"
#include "uart.h"

int uart_printf(const char* format, ...) {
  va_list args;
  va_start(args, format);
  fputs("uart: ", stdout);
  int n = vprintf(format, args);
  va_end(args);
  return n;
}

int main(void) {
  scaled_x_t x = {{0.25, -0.75}};
  scaled_k_t k = {{2.0}};
  scaled_y_t y = {{0}};
  int err = scaled_call(&x, &k, &y, NULL);
  if (err) return err;
  return fabs(y.data[0] + 1.0) > 1e-12;
}
"""
  )
  exe = tmp_path / "main"
  compiler = find_c_compiler()
  assert compiler is not None
  subprocess.run(
    [*compiler.command, "-std=c11", "-Wall", "-Wextra", "-Werror", *define, str(main), str(source), "-lm", "-o", str(exe)],
    check=True,
    cwd=tmp_path,
  )
  assert subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout == expected


def test_mapped_function_with_two_used_outputs_prints_once_per_trip(capfd) -> None:

  @sc.function
  def pair(x: sc.Scalar64) -> sc.Tup[Annotated[sc.AnyTensor, "a"], Annotated[sc.AnyTensor, "b"]]:
    x = sc.print("x={}", x)
    return sc.tup(x + 1.0, x + 2.0)

  @sc.function
  def both(x: sc.Vector3d) -> Annotated[sc.Vector3d, "y"]:
    a, b = sc.vmap(pair, 3)(x)
    return a + b

  np.testing.assert_allclose(both(np.arange(3.0)), 2 * np.arange(3.0) + 3.0)
  assert capfd.readouterr().out == "x=0\nx=1\nx=2\n"


def test_distinct_arguments_sharing_a_buffer_are_distinct_invocations(capfd) -> None:
  @sc.function
  def callee(x: sc.Scalar64):
    return sc.print("callee={}", x) + 1.0

  @sc.function
  def outer(x: sc.Scalar64):
    return callee(x) + callee(sc.print("argument={}", x))

  np.testing.assert_allclose(outer(np.array(2.0)), 6.0)
  assert sorted(capfd.readouterr().out.splitlines()) == ["argument=2", "callee=2", "callee=2"]


def test_integers_print_in_full_and_bools_as_words(capfd) -> None:
  @sc.function("print_int_bool")
  def f(x: sc.Vector2d) -> Annotated[sc.AnyTensor, "y"]:
    big = sc.cast(x, "int64") * (2**40)
    return sc.cast(sc.print("i={} b={} n={}", big, x > 0.0, sc.cast(x[0], "int32")), "float64").sum()

  assert f(np.array([3.0, -7.0])) == (3 - 7) * 2.0**40
  assert capfd.readouterr().out == "i=[3298534883328, -7696581394432] b=[True, False] n=3\n"
