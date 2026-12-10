"""Build a C32 variant using the same contraction loops with smaller constant index tables."""

import argparse
from pathlib import Path
import re
import shlex
import subprocess

TABLES = tuple(f"k_{n}" for n in (*range(15, 27), *range(30, 42)))


def narrow(source):
  old_bytes = new_bytes = 0
  for table in TABLES:
    decl = re.compile(rf"static const int64_t {table}\[(\d+)\] = \{{([^\n]+)\}};")
    (declaration,) = tuple(decl.finditer(source))
    count, contents = declaration.groups()
    entries = [int(value) for value in contents.split(",")]
    assert len(entries) == int(count) and 0 <= min(entries) <= max(entries) < 2**31
    width = 8 if max(entries) <= 255 else 32
    new_type = f"uint{width}_t"
    old_bytes += 8 * len(entries)
    new_bytes += (width // 8) * len(entries)
    source = source.replace(declaration[0], declaration[0].replace("int64_t", new_type, 1))
    ptr = rf"const int64_t\* {table}(?=[,)])"
    source, replacements = re.subn(ptr, f"const {new_type}* {table}", source)
    assert replacements == 1, (table, replacements)
  print(f"Selected tables: {old_bytes} -> {new_bytes} bytes")
  return source


def build(cell, out):
  out.mkdir()
  kernel, _, link = [shlex.split(line[2:]) for line in (cell / "compile.log").read_text().splitlines() if line.startswith("$ ")]
  source = cell / kernel[kernel.index("-c") + 1]
  modified = out / source.name
  modified.write_text(narrow(source.read_text()))
  obj = out / "kernel.o"
  kernel[kernel.index("-c") + 1] = str(modified)
  kernel[kernel.index("-o") + 1] = str(obj)
  link[link.index("kernel.o")] = str(obj)
  link[link.index("-o") + 1] = str(out / "benchmark")
  with (out / "compile.log").open("w") as log:
    for command in kernel, link:
      print(shlex.join(command), file=log, flush=True)
      subprocess.run(command, cwd=cell, check=True, timeout=180, stdout=log, stderr=subprocess.STDOUT)
  for path in cell.glob("*.bin"):
    (out / path.name).symlink_to(path)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("cell", type=Path)
  parser.add_argument("out", type=Path)
  args = parser.parse_args()
  build(args.cell.resolve(), args.out.resolve())
