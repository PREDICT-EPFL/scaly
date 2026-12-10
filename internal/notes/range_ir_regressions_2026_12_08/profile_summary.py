"""Count CPU timer samples in selected inlined helpers and arithmetic and stack accesses."""

import argparse
import json
from pathlib import Path
import re
import subprocess

ARITHMETIC = re.compile(r"v?(?:(?:add|sub|mul|div|sqrt)|f(?:n?madd|n?msub)\d{3})(?:sd|pd|ss|ps)$")
INSTRUCTION = re.compile(r"^[ \t]*([0-9a-f]+):[ \t]+([a-z][a-z0-9.]*)[ \t]*([^\n]*)", re.MULTILINE)


def summarize(directory, helpers):
  raw = json.loads((directory / "profile.json").read_text())
  disassembly = subprocess.check_output(["objdump", "-d", "--no-show-raw-insn", directory / "benchmark"], text=True)
  instructions = {int(address, 16): (mnemonic, operands) for address, mnemonic, operands in INSTRUCTION.findall(disassembly)}
  all_samples = selected = arithmetic = stack = 0
  for record in raw:
    samples = record["samples"]
    all_samples += samples
    if helpers.isdisjoint(frame["FunctionName"] for frame in record["Symbol"]):
      continue
    selected += samples
    mnemonic, operands = instructions.get(int(record["Address"], 16), ("", ""))
    if ARITHMETIC.fullmatch(mnemonic):
      arithmetic += samples
    elif mnemonic != "lea" and mnemonic != "leaq" and "(%rsp" in operands:
      stack += samples
  return all_samples, selected, arithmetic, stack


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("profile", type=Path)
  parser.add_argument("helpers", nargs="+")
  args = parser.parse_args()
  total, matched, math, stack = summarize(args.profile, set(args.helpers))
  print(f"{total} samples, {matched} in the helpers ({matched / total:.1%})")
  print(f"{math} on floating-point arithmetic ({math / total:.1%}), {stack} on other stack accesses ({stack / total:.1%})")
