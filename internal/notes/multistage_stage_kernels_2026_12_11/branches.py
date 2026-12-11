"""State forwarding and duplicated branches in the C of ``solve``, apart from outlining, from C saved by ``functions.py --save``.

    uv run internal/notes/multistage_stage_kernels_2026_12_11/branches.py FILE.c

Each early return of ``solver.py`` (``_return_if``) is an ``sc.cond``: ``{name}_no`` runs the rest
of the iteration, ``{name}_yes`` only forwards the carry. Main's compiler emits each arm as a named
function and one copy of a function per call site (``refine_step``, ``refine_step_2``, ...): the
script reports the ``_yes`` functions and the bytes of the copies beyond the first. Range IR (#624)
inlines the arms into the kernel as ``if``/``else``: the script reports the ``if`` arms of over
50 kB, the computing ones, and their ``else`` arms, the forwarding.
"""

import collections
import re
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text()
sizes = {m.group(1): len(m.group(0)) for m in re.finditer(r"^(?:static )?[\w ]+?\b(\w+)\([^;{]*\)\s*\{\n.*?^\}\n", src, re.S | re.M)}
print(f"C: {len(src)} bytes")

forwarding = {name: size for name, size in sizes.items() if re.match(r"(first_factorization|numerics|returned)_yes", name)}
if forwarding:
  print(f"forwarding functions: {sum(forwarding.values())} bytes", forwarding)
copies = collections.defaultdict(list)
for name, size in sizes.items():
  copies[re.sub(r"(_\d+)?(_raw)?$", "", re.sub(r"_raw$", "", name))].append(size)
duplicated = sorted(((sum(v) - max(v), base, len(v)) for base, v in copies.items() if len(v) > 1), reverse=True)
print(f"copies beyond the first: {sum(d for d, _, _ in duplicated)} bytes")
for extra, base, count in duplicated[:8]:
  print(f"  {extra:>8} {base} x{count}")

kernel = re.search(r"^[^\n]*SCALY_KERNEL_\w+\([^)]*\)\s*\{\n", src, re.M)
assert kernel is not None
lines = src[kernel.end() :].split("\n")
stack, blocks, pos = [], [], 0
for i, line in enumerate(lines):
  if line.startswith("}"):
    break
  s = line.strip()
  if s.startswith("}"):
    header, start, start_pos = stack.pop()
    blocks.append((header, start, i, pos - start_pos))
  if s.endswith("{"):
    stack.append((s, i, pos))
  pos += len(line) + 1
arms = [(b, next((e for e in blocks if e[1] == b[2] and e[0].startswith("} else")), None)) for b in blocks if b[0].startswith("if ((!s") and b[3] > 50_000]
if arms:
  outermost = [b for b, _ in arms if not any(o[1] < b[1] and b[2] < o[2] for o, _ in arms)]
  print(f"inlined arms: computing {sum(b[3] for b in outermost)} bytes (an arm inside another counted once), forwarding {sum(e[3] for _, e in arms if e)} bytes")
  for b, e in sorted(arms, key=lambda arm: arm[0][1]):
    print(f"  line {b[1]}: if {b[3]}, else {e[3] if e else 0}")
