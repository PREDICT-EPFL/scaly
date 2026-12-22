"""Kernel text bytes and worst-case stack bytes (sum of frames along the deepest static call chain inside the kernel object). usage: sizes.py BUILD..."""
import json, pathlib, re, subprocess, sys
S = pathlib.Path(__file__).resolve().parents[2]


def sizes(name, part=""):
  d = next(p for p in sorted((S / "builds" / name).rglob("build.json")) if part in str(p)).parent; b = json.loads((d / "build.json").read_text())
  text = min(v for k, v in walk(b) if k == "text")
  asm = (d / "kernel.s").read_text(errors="replace"); frame, calls, cur = {}, {}, None
  for line in asm.splitlines():
    if m := re.match(r"^([\w.$]+):", line):
      if not m[1].startswith("."): cur = m[1]; frame[cur] = 0; calls[cur] = set()
    elif cur and (m := re.match(r"\s+sub\s+sp, sp, #(\d+)(?:, lsl #(\d+))?", line)): frame[cur] += int(m[1]) << int(m[2] or 0)
    elif cur and (m := re.match(r"\s+st[pr]\s+.*\[sp, #-(\d+)\]!", line)): frame[cur] += int(m[1])
    elif cur and (m := re.match(r"\s+bl?\s+([\w.$]+)", line)) and not m[1].startswith("."): calls[cur].add(m[1])
  def deep(f, seen=()): return 0 if f not in frame or f in seen else frame[f] + max((deep(g, (*seen, f)) for g in calls[f]), default=0)
  return text, max(map(deep, frame))


def walk(o):
  if isinstance(o, dict):
    for k, v in o.items(): yield k, v; yield from walk(v)


if __name__ == "__main__":
  for n in sys.argv[1:]: t, s = sizes(n); print(f"text {t} stack {s}")
