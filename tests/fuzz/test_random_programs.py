"""Random programs give what NumPy gives, and derivatives that agree however they are computed.

The programs of the usual suite are the same in every run. ``test_new_programs`` draws new ones each time. A failure prints the source
of a small program that fails in the same way, ready to paste into a test with ``check``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
import itertools
import random
import re
import sys

import numpy as np
import pytest
import scaly as sc
from scaly.codegen.toolchain import find_c_compiler

from . import numpy_scaly
from .programs import Kind, Program, draw
from .run import NATIVE, Job, check, check_derivatives, execute, load, sanitizers
from .shrink import shrink

pytestmark = pytest.mark.skipif(sys.platform == "win32" or find_c_compiler() is None, reason="needs a C compiler and dlopen")


def _hunt(test: Callable[[list[Program]], None], seeds: Iterable[int], *, smooth: bool = False) -> None:
  """Call ``test`` on the programs of some seeds, eight at a time. If one fails, say so with a small one that fails in the same way."""

  def generate(seed: int) -> Program:
    try:
      return draw(seed, smooth=smooth)
    except Exception as error:
      error.add_note(f"Program seed: {seed}")
      raise

  for batch in itertools.batched(map(generate, seeds), 8):
    try:
      test(list(batch))
    except Exception as error:
      for program in batch:
        if _failure(test, program):
          small = shrink(program, lambda p: _failure(test, p))
          pytest.fail(f"{small}\n{_failure(test, small, whole=True)}", pytrace=False)
      error.add_note(f"Program seeds: {[program.seed for program in batch]}")
      raise


def _failure(test: Callable[[list[Program]], None], program: Program, *, whole: bool = False) -> str | None:
  """What goes wrong with ``program``, or only what kind of failure it is."""
  try:
    test([program])
  except Exception as error:
    message = f"{type(error).__name__}: {error}"
    return message if whole else re.sub(r"0x[0-9a-f]+|\d+", "", message.split(" for the inputs")[0])[:200]
  return None


def _values(batch: list[Program]) -> None:
  check(batch, (1, "auto"), NATIVE)


def _addresses(batch: list[Program]) -> None:
  if sanitizers() == NATIVE:
    pytest.skip("this compiler has no sanitizers")
  check(batch, (1, 4), sanitizers())


def _derivatives(batch: list[Program]) -> None:
  check_derivatives(batch, (1,), NATIVE)


@pytest.mark.parametrize("shard", [0, *(pytest.param(i, marks=pytest.mark.slow) for i in range(1, 4))])
@pytest.mark.parametrize("test", [_values, _addresses, _derivatives])
def test_programs(test: Callable[[list[Program]], None], shard: int) -> None:
  _hunt(test, range(24 * shard, 24 * shard + 24), smooth=test is _derivatives)


@pytest.mark.nightly
@pytest.mark.nightly_fuzz
@pytest.mark.parametrize("shard", range(4))
@pytest.mark.parametrize("test", [_values, _addresses, _derivatives])
def test_new_programs(test: Callable[[list[Program]], None], shard: int) -> None:
  start = random.randrange(2**40)
  _hunt(test, range(start, start + 240), smooth=test is _derivatives)


_READS_PAST_THE_END = Program(
  """@sc.function
def zero(a: T((), "float64")):
  return sc.const(np.zeros((), "float64"))


@sc.function
def program(s: T((), "float64"), x: T((2,), "float64")):
  first = sc.gather(sc.where(sc.const(np.zeros((), "bool")), x, x), np.array([0, 0]), axis=0)
  chosen = sc.where(s > 2.0, x, first)
  return sc.where(chosen.abs().max() < 3.0, sc.vmap(zero, 2)(chosen), sc.const(np.zeros((2,), "float64")))""",
  (Kind(()), Kind((2,))),
  (Kind((2,)),),
  seed=0,
)
_RESULT_COMPUTED_FOR_A_CHOICE = Program(
  """@sc.function
def zero(a: T((), "float32"), b: T((), "float32")):
  return sc.const(np.zeros((), "float32"))


@sc.function
def zeros(a: T((), "float32"), b: T((), "float32"), c: T((5,), "float32")):
  return sc.const(np.zeros((5,), "float32"))


@sc.function
def program(s: T((), "float64"), x: T((5,), "float32")):
  copy = sc.where(sc.const(np.zeros((), "bool")), x, x)
  pieces = sc.concat((x[0:2], copy[2:4], x[0:1]), axis=0)
  mapped = sc.vmap(zero, 5)(sc.const(np.zeros((5,), "float32")), pieces)
  size = pieces.abs()
  return sc.tup(mapped, sc.vmap(zeros, 5)(size, sc.where(s < 4.0, copy, mapped), sc.broadcast(size)))""",
  (Kind(()), Kind((5,), dtype="float32")),
  (Kind((5,), dtype="float32"), Kind((5, 5), dtype="float32")),
  seed=0,
)
_GRADIENT_OF_A_CHOICE = Program(
  """@sc.function
def same(a: T((), "float64")):
  return a


@sc.function
def program(x: T((40,), "float64"), y: T((40,), "float64")):
  mapped = sc.vmap(same, 40)(x)
  pieces = sc.concat((mapped[0:7], mapped[7:15], mapped[20:40], y[35:40]), axis=0)
  return sc.where(y.min() > -3.0, x, pieces)""",
  (Kind((40,)), Kind((40,))),
  (Kind((40,)),),
  seed=0,
  smooth=True,
)
_SCATTER_TO_A_DIFFERENT_INDEX_IN_EACH_LANE = Program(
  """@sc.function
def place(value: T((), "float64"), row: T((3,), "float64")):
  return sc.scatter(row, value.cast("int64").abs(), value, axis=0, combine="set")


@sc.function
def program(values: T((2,), "float64")):
  return sc.vmap(place, 2)(values, sc.const(np.zeros((2, 3), "float64")))""",
  (Kind((2,), bound=2),),
  (Kind((2, 3)),),
  seed=834165668187,
)


@pytest.mark.parametrize(
  ("test", "program"),
  [
    pytest.param(_addresses, _READS_PAST_THE_END, id="reads_past_the_end"),
    pytest.param(_values, _RESULT_COMPUTED_FOR_A_CHOICE, id="result_computed_for_a_choice"),
    pytest.param(_derivatives, _GRADIENT_OF_A_CHOICE, id="gradient_of_a_choice"),
    pytest.param(_values, _SCATTER_TO_A_DIFFERENT_INDEX_IN_EACH_LANE, id="scatter_to_a_different_index_in_each_lane"),
  ],
)
def test_programs_that_once_failed(test: Callable[[list[Program]], None], program: Program) -> None:
  test([program])


_CHOICE = Program(
  """@sc.function
def program(x: T((5,), "float64"), y: T((5,), "float64")):
  return sc.where(x > 0.0, x, y)""",
  (Kind((5,)), Kind((5,))),
  (Kind((5,)),),
  seed=0,
)


@pytest.mark.parametrize("compare", [check, check_derivatives])
def test_a_wrong_result_is_reported(compare, monkeypatch: pytest.MonkeyPatch) -> None:
  compare([_CHOICE], (1,), NATIVE)
  monkeypatch.setattr(numpy_scaly, "where", lambda c, yes, no: numpy_scaly.const(np.where(c, no, yes)))
  with pytest.raises(AssertionError, match="NumPy gives|is wrong"):
    compare([_CHOICE], (1,), NATIVE)


def test_the_reference_gives_the_exact_maximum_of_five_ties() -> None:
  """Five fifths of 2 add up to less than 2."""
  source = """@sc.function
def program(x: T((9,), "float64")):
  return x.max()"""
  x = np.array([2.0, 1.0, 2.0, 0.0, 2.0, 1.0, 2.0, 0.0, 2.0])
  (value,), (slope,) = numpy_scaly.along(load(source, numpy_scaly), [x], [np.ones(9)])
  assert value == 2.0 and np.isclose(slope, 1.0)


def test_a_write_past_the_end_is_reported() -> None:
  if sanitizers() == NATIVE:
    pytest.skip("this compiler has no sanitizers")
  point = [np.ones(5), np.ones(5)]
  with pytest.raises(AssertionError, match="heap-buffer-overflow"):
    execute([Job(load(_CHOICE.source, sc), [point], [np.empty(4)], 1)], sanitizers())


def test_a_failure_is_cut_down_to_what_it_needs(monkeypatch: pytest.MonkeyPatch) -> None:
  source = """@sc.function
def f0(x0: T((), "float64")):
  v1 = x0 * x0
  return v1


@sc.function
def program(x: T((5,), "float64"), y: T((5,), "float64")):
  v2 = sc.vmap(f0, 5)(x)
  v3 = (y - x).block()
  v4 = v2 + v3
  v5 = sc.where(v4 > 0.0, v3, y)
  v6 = v5 + v2
  return sc.tup(v2, v6)"""
  monkeypatch.setattr(numpy_scaly, "where", lambda c, yes, no: numpy_scaly.const(np.where(c, no, yes)))
  program = Program(source, (Kind((5,)), Kind((5,))), (Kind((5,)), Kind((5,))), seed=0)
  small = shrink(program, lambda p: _failure(lambda ps: check(ps, (1,), NATIVE), p))
  assert "f0" not in small.source and len(small.outputs) == 1
  assert len(small.source.split("\n")) <= 6 < len(source.split("\n"))
