"""Summarize lowering_time.py output and count the sqrt calls in factor_kkt_16_raw of kept C sources.

Run from the repository root with uv run and this script's path, the lowering_time.py output file and,
optionally, the SCALY_SOURCE_DIR it wrote to.
"""

import json
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text()
decoder, at, objects = json.JSONDecoder(), 0, []
while (start := text.find("{", at)) >= 0:
  obj, at = decoder.raw_decode(text, start)
  objects.append(obj)
print(objects[0])
for o in objects[1:]:
  r = o["results"]
  case = o["node"].split("[2-")[1].removesuffix("]")
  default, ranged = o["default"], o["range_ir"]
  print(
    f"{case}: default {default['seconds']:.2f} s {default['c_bytes']:,} B | Range IR {ranged['seconds']:.2f} s {ranged['c_bytes']:,} B"
    f" | ratio {o['wall_ratio']:.2f} | status {r['status']} iterations {r['iterations']} | max |dx| {r['differences']['x']['max_abs_difference']:.2e}"
  )
for source in sorted(Path(sys.argv[2]).glob("*-range.c")) if len(sys.argv) > 2 else ():
  for name, body in re.findall(r"^static inline void (factor_kkt_16\w*_raw)\(.*?\n(.*?)^}", source.read_text(), flags=re.M | re.S):
    print(f"{source.name} {name}: {body.count('sqrt(')} sqrt, {len(body.encode()):,} B")
