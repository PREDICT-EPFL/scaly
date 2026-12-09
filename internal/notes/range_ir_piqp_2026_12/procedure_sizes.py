"""Count bytes in the emitted static procedures of each solve translation unit."""

import re
import sys
from pathlib import Path

PROCEDURE = re.compile(rb"^static inline void (\w+)\([^\n]*\) \{\n.*?^\}\n", re.MULTILINE | re.DOTALL)

for path in map(Path, sys.argv[1:]):
  source = path.read_bytes()
  groups = {"factor_kkt": 0, "kkt_solve": 0, "root": 0, "remaining": len(source)}
  for match in PROCEDURE.finditer(source):
    name = match[1].decode()
    size = len(match[0])
    for group, prefix in (("factor_kkt", "factor_kkt_"), ("kkt_solve", "kkt_solve_"), ("root", "SCALY_KERNEL_")):
      if name.startswith(prefix):
        groups[group] += size
        groups["remaining"] -= size
        break
  print(path.name, len(source), groups)
