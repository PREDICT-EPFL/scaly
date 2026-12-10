"""Attribute post-fusion Chain CPU samples to the stage and its packing."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import subprocess
import sys

from profile_summary import ARITHMETIC, INSTRUCTION


STACK_STORE = re.compile(r",\s*(-?0x[0-9a-f]+)\(%rsp\)$")


def summarize(pair, route):
  profile = pair / route / "profile"
  (source,) = (pair / route / "repeat_1").glob("chain/scaly_*/*.c")
  lines = source.read_text().splitlines()
  start = next(i for i, line in enumerate(lines, 1) if " void lanes_" in line and "double* sphess_gamma_z_z" in line)
  end = lines.index("}", start) + 1
  direct_stores = {i for i in range(start + 1, end) if "sphess_gamma_z_z[" in lines[i - 1].rsplit(" = ", 1)[0]}
  scratch_stores = set()
  if route == "1":
    (scratch,) = set(re.findall(r"\(&(?P<buffer>s\d+)\[\(\(k_\d+\[", "\n".join(lines[start : end - 1])))
    scratch_stores = {i for i in range(start + 1, end) if f"{scratch}[" in lines[i - 1].rsplit(" = ", 1)[0]}
  # Both routes write the same packed output. In Range IR, the address calculation,
  # reads of scratch, and output stores follow the final stage scratch write.
  packing = set(range(max(scratch_stores) + 1, end)) if scratch_stores else direct_stores
  scratch_indices = {i: int(re.findall(r"\[\(\(\((\d+) \*", lines[i - 1])[0]) for i in scratch_stores}
  disassembly = subprocess.check_output(["objdump", "-d", "--no-show-raw-insn", profile / "benchmark"], text=True)
  instructions = {int(address, 16): (mnemonic, operands) for address, mnemonic, operands in INSTRUCTION.findall(disassembly)}
  counts = Counter()
  scratch_bases = Counter()
  for record in json.loads((profile / "profile.json").read_text()):
    samples = record["samples"]
    counts["samples"] += samples
    for frame in record["Symbol"]:
      line = frame["Line"]
      if Path(frame["FileName"]).name == source.name and start <= line < end:
        break
    else:
      continue
    mnemonic, operands = instructions.get(int(record["Address"], 16), ("", ""))
    if route == "1" and line in packing:
      counts["output_packing"] += samples
    elif ARITHMETIC.fullmatch(mnemonic):
      counts["stage_arithmetic"] += samples
    elif mnemonic not in {"lea", "leaq"} and "(%rsp" in operands:
      counts["stage_other_stack"] += samples
      if line in scratch_indices and mnemonic.startswith(("mov", "vmov")) and (match := STACK_STORE.search(operands)):
        scratch_bases[int(match[1], 16) - 8 * scratch_indices[line]] += samples
    elif line in packing:
      counts["output_packing"] += samples
    else:
      counts["stage_other"] += samples
  if scratch_stores:
    # At one lane, every store into the array has the same displacement minus
    # eight bytes per index. Spill stores on the same C lines do not share it.
    (_, stores), (_, runner_up) = scratch_bases.most_common(2)
    assert stores > 2 * runner_up
    counts["stage_scratch_stores"] = stores
    counts["stage_other_stack"] -= stores
  return counts, len(scratch_stores), len(direct_stores)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("output", type=Path)
  args = parser.parse_args()
  categories = ("output_packing", "stage_scratch_stores", "stage_arithmetic", "stage_other_stack", "stage_other")
  table = csv.writer(sys.stdout, lineterminator="\n")
  table.writerow(("masses", "route", "median_ns", "cv", "dispatch_arithmetic", "scratch_store_sites", "output_store_sites", "samples", *categories))
  for masses in (3, 9):
    pair = args.output / "chain" / str(masses)
    timings = json.loads((pair / "timing.json").read_text())
    for route, name in (("0", "default"), ("1", "range")):
      counts, scratch_stores, direct_stores = summarize(pair, route)
      with (pair / route / "sweep.csv").open() as sweep_file:
        (sweep,) = csv.DictReader(sweep_file)
      median = timings["median_ns"][name]
      cv = timings["cv"][route]
      cells = (masses, name, median, cv, sweep["dispatch_arithmetic"], scratch_stores, direct_stores, counts["samples"])
      table.writerow((*cells, *(counts[c] for c in categories)))
