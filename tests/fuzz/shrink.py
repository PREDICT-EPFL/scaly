"""Cut a failing program down to the statements its failure needs.

A program is text, so this works on lines: values are replaced by zeros or by an earlier value, and what nothing reads is
dropped. The draws could be cut down instead, but a change to one of them changes all the ones after it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace
import re
import sys
import time
from typing import Any

import numpy as np

from .programs import Program
from .run import reference

_NAME = re.compile(r"\b[a-zA-Z]\w*\b")
_VALUE = re.compile(r"\bv\d+\b")
_ZEROS = "sc.const(np.zeros("


def _functions(source: str) -> list[list[str]]:
  """The lines of each function: its decorator, its head, its statements and its return."""
  return [text.split("\n") for text in source.split("\n\n\n")]


def _tidy(functions: list[list[str]]) -> str:
  """The source without the statements and functions that nothing reads."""
  kept: list[str] = []
  called = {"program"}
  for lines in reversed(functions):
    head = lines[1]
    if head[4 : head.index("(")] not in called:
      continue
    read, body = set(_NAME.findall(lines[-1])), [lines[-1]]
    for line in reversed(lines[2:-1]):
      targets, text = line.split(" = ", 1)
      if read & set(_VALUE.findall(targets)):
        read |= set(_NAME.findall(text))
        body.append(line)
    called |= read
    kept.append("\n".join([*lines[:2], *reversed(body)]))
  return "\n\n\n".join(reversed(kept))


def _values(program: Program) -> dict[tuple[str, str], tuple[Any, str, float, int]]:
  """The shape, dtype, largest magnitude and binary digits of each value, by function and name, seen when NumPy runs the program."""
  seen: dict[tuple[str, str], tuple[Any, str, float, int]] = {}

  def watch(frame, event: str, _) -> None:
    if event == "return" and frame.f_code.co_filename == "<string>" and frame.f_code.co_name != "<module>":
      for name, value in frame.f_locals.items():
        x = np.asarray(value)
        bits = next((b for b in range(60) if np.all(np.ldexp(x, b) % 1 == 0)), 60) if x.dtype.kind == "f" else 0
        _, _, high, most = seen.get((frame.f_code.co_name, name), (None, None, 0.0, 0))
        seen[frame.f_code.co_name, name] = x.shape, str(x.dtype), max(high, float(np.abs(x).max(initial=0))), max(most, bits)

  sys.setprofile(watch)  # the only way to see the values inside nested functions without changing the source
  try:
    for xs in program.points(12):
      reference(program.source, xs)
  finally:
    sys.setprofile(None)
  return seen


def _smaller(program: Program) -> Iterator[Program]:
  """Programs with less in them, the ones that drop most first."""
  functions = _functions(program.source)
  if len(program.outputs) > 1:
    *_, last = functions
    for name, kind in zip(_NAME.findall(last[-1])[3:], program.outputs, strict=True):  # after ``return sc.tup(``
      yield replace(program, source=_tidy([*functions[:-1], [*last[:-1], f"  return {name}"]]), outputs=(kind,))
  values = _values(program)
  name_of = [lines[1][4 : lines[1].index("(")] for lines in functions]
  places = [(f, k) for f in reversed(range(len(functions))) for k in reversed(range(2, len(functions[f]) - 1))]
  places = [(f, k) for f, k in places if _ZEROS not in functions[f][k]]

  def zeroed(chosen: list[tuple[int, int]]) -> Program:
    new = [list(lines) for lines in functions]
    for f, k in chosen:
      names = _VALUE.findall(new[f][k].split(" = ", 1)[0])
      if all((name_of[f], name) in values for name in names):
        new[f][k] = "\n".join(f'  {n} = {_ZEROS}{values[name_of[f], n][0]}, "{values[name_of[f], n][1]}"))' for n in names)
    return replace(program, source=_tidy(_functions("\n\n\n".join("\n".join(lines) for lines in new))))

  size = len(places)
  while size:
    for at in range(0, len(places), size):
      yield zeroed(places[at : at + size])
    size //= 2
  for f, k in places:
    targets, text = functions[f][k].strip().split(" = ", 1)
    if text.endswith(").block()"):  # written ``(value).block()``
      yield replace(
        program, source=_tidy([*functions[:f], [*functions[f][:k], f"  {targets} = {text[1:-9]}", *functions[f][k + 1 :]], *functions[f + 1 :]])
      )
    if (name_of[f], targets) not in values:
      continue
    shape, dtype, high, bits = values[name_of[f], targets]
    for other in dict.fromkeys(_NAME.findall(text)):
      known = values.get((name_of[f], other))
      if known and known[:2] == (shape, dtype) and known[2] <= high and known[3] <= bits:  # so that still nothing rounds
        rest = [re.sub(rf"\b{targets}\b", other, line) for line in functions[f][k + 1 :]]
        yield replace(program, source=_tidy([*functions[:f], [*functions[f][:k], *rest], *functions[f + 1 :]]))


def shrink(program: Program, failure: Callable[[Program], str | None], seconds: float = 60) -> Program:
  """A smaller program for which ``failure`` returns the same as for ``program``, found within about ``seconds``."""
  wanted, end = failure(program), time.monotonic() + seconds
  tried = {program.source}
  found = True
  while found:
    found = False
    for candidate in _smaller(program):
      if time.monotonic() > end:
        return program
      if candidate.source not in tried:
        tried.add(candidate.source)
        if failure(candidate) == wanted:
          program, found = candidate, True
          break
  return program
