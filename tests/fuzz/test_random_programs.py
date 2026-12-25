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
  for batch in itertools.batched((draw(seed, smooth=smooth) for seed in seeds), 8):
    try:
      test(list(batch))
    except Exception:
      for program in batch:
        if _failure(test, program):
          small = shrink(program, lambda p: _failure(test, p))
          pytest.fail(f"{small}\n{_failure(test, small, whole=True)}", pytrace=False)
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


@pytest.mark.parametrize("shard", range(4))
@pytest.mark.parametrize("test", [_values, _addresses, _derivatives])
def test_programs(test: Callable[[list[Program]], None], shard: int) -> None:
  _hunt(test, range(24 * shard, 24 * shard + 24), smooth=test is _derivatives)


@pytest.mark.skip(reason="the lowering has three known bugs that new programs run into, listed in internal/notes/fuzzing.md")
@pytest.mark.slow
@pytest.mark.parametrize("shard", range(4))
@pytest.mark.parametrize("test", [_values, _addresses, _derivatives])
def test_new_programs(test: Callable[[list[Program]], None], shard: int) -> None:
  start = random.randrange(2**40)
  _hunt(test, range(start, start + 240), smooth=test is _derivatives)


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
