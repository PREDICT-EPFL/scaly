"""List generated copy and fill sites with their Callgrind instruction counts."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

_ROUTINES = re.compile(r"^__(?:memcpy|memmove|memset)|^(?:memcpy|memmove|memset)")
_FUNCTION = re.compile(r"^(?:static |SCALY_API |int )[^=]*?\b(\w+)\([^;]*\)\s*\{$")
_LOOP = re.compile(r"^\s*for\s*\(")
_LANES = re.compile(r"\b(lanes_\d+)\(")
_ASSIGN = re.compile(r"^\s*(\w+)\[.+?\]\s*=\s*(.+);$")
_ZERO = re.compile(r"(?:\(\w+\)\s*)?[-+]?0(?:\.0+)?[fU]?$")


def costs(path: Path, source: str) -> tuple[Counter[int], Counter[int]]:
  """Follow generated source positions and attribute libc calls through unnamed jump stubs."""
  functions: dict[str, str] = {}
  files: dict[str, str] = {}
  by_line: Counter[int] = Counter()
  edges: Counter[tuple[str, str, int, str]] = Counter()
  file = original_file = caller = callee = ""
  line = 0
  pending = False

  def name(encoded: str, names: dict[str, str]) -> str:
    if not encoded.startswith("("):
      return encoded
    key, _, new = encoded.partition(" ")
    if new:
      names[key] = new
    return names[key]

  for row in path.read_text().splitlines():
    if row.startswith("fl="):
      file = original_file = name(row[3:], files)
    elif row.startswith(("fi=", "fe=")):
      file = name(row[3:], files)
    elif row.startswith(("cfl=", "cfi=")):
      name(row[4:], files)
    elif row.startswith("fn="):
      caller = name(row[3:], functions)
      file, line = original_file, 0
    elif row.startswith("cfn="):
      callee = name(row[4:], functions)
    elif row.startswith("calls="):
      pending = True
    elif row and (row[0].isdigit() or row[0] in "+-*"):
      fields = row.split()
      if len(fields) != 2:
        continue
      position, count = fields
      line = line if position == "*" else line + int(position) if position[0] in "+-" else int(position)
      if pending:
        edges[caller, file, line, callee] += int(count)
        pending = False
      elif file.endswith(source):
        by_line[line] += int(count)
  memory = {callee for _, _, _, callee in edges if _ROUTINES.search(callee)}
  memory.update(caller for caller, _, _, callee in edges if caller.startswith("0x") and callee in memory)
  by_call: Counter[int] = Counter()
  for (_, file, line, callee), count in edges.items():
    if file.endswith(source) and callee in memory:
      by_call[line] += count
  return by_line, by_call


def _load(rhs: str) -> bool:
  """Match a single array load, including subscripts containing other loads."""
  start = rhs.find("[")
  if start < 1 or not rhs[:start].isidentifier():
    return False
  depth = 0
  for i in range(start, len(rhs)):
    if rhs[i] == "[":
      depth += 1
    elif rhs[i] == "]":
      depth -= 1
      if depth == 0:
        return i == len(rhs) - 1
  return False


def audit(source: Path, raw: Path) -> None:
  direct, calls = costs(raw, source.name)
  procedure = ""
  loops: list[tuple[int, int]] = []
  helpers: dict[str, list[tuple[int, str]]] = {}
  sites: list[tuple[str, str, int, int, str]] = []
  lines = source.read_text().splitlines()
  for line, row in enumerate(lines, start=1):
    indent = len(row) - len(row.lstrip())
    if indent == 0 and (match := _FUNCTION.match(row)):
      procedure = match[1]
      loops.clear()
    if row.strip() == "}":
      loops = [(depth, start) for depth, start in loops if depth < indent]
    if _LOOP.match(row):
      loops.append((indent, line))
    if not procedure:
      continue
    if procedure.startswith("lanes_") and not procedure.endswith("_raw"):
      helpers.setdefault(procedure, []).append((line, row))
      continue
    assignment = _ASSIGN.match(row)
    loop = loops[-1][1] if loops else line
    if assignment and loops and (_load(assignment[2]) or _ZERO.fullmatch(assignment[2])):
      kind = "copy" if _load(assignment[2]) else "zero"
      sites.append((procedure, kind, loop, line, row.strip()))
    elif "memset(" in row or "memcpy(" in row:
      sites.append((procedure, "zero" if "memset(" in row else "copy", loop, line, row.strip()))
    else:
      for match in _LANES.finditer(row):
        helper = helpers.get(match[1], [])
        code = "\n".join(text for _, text in helper)
        if "_vec_st(" in code and " b[k] = 0.0;" in code:
          sites.append((procedure, "zero", loop, line, row.strip()))
        elif "_vec_st(" in code and "_vec_ld(" in code and len(helper) <= 5:
          sites.append((procedure, "copy", loop, line, row.strip()))
  print("procedure\tkind\tloop_line\tstore_line\tself_Ir_at_store\tcallee_Ir_at_store\tloop_or_call\tstore_or_call")
  for proc, kind, loop, line, text in sites:
    print(proc, kind, loop, line, direct[line], calls[line], lines[loop - 1].strip(), text, sep="\t")
  grouped = Counter((proc, kind) for proc, kind, _ in {(proc, kind, loop) for proc, kind, loop, _, _ in sites})
  print("\n# Static loops or stand-alone calls by procedure")
  print("# procedure\tcopy\tzero")
  for proc in sorted({proc for proc, _ in grouped}):
    print(proc, grouped[proc, "copy"], grouped[proc, "zero"], sep="\t")
  print("\n# Library copy and fill instructions by generated call site")
  print("# call_line\tcallee_Ir\tsource")
  for line, count in sorted(calls.items()):
    if 0 < line <= len(lines):
      print(line, count, lines[line - 1].strip(), sep="\t")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("work", type=Path)
  args = parser.parse_args()
  audit(next((args.work / "solve").glob("*.c")), args.work / "callgrind.out")
