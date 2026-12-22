"""Hand-edited copies of the frozen TinyMPC C, to estimate headroom of the stopping-test ideas. Diagnostic only."""

from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[2]
CELL = Path("tinympc_safety_filter/solve/scaly/20")
SOURCE = ROOT / "generated/pilot" / CELL
NAME = "safety_filter_nx4_N20_solve.c"

CHAIN = re.compile(r"(acc_\d) = \(\(\(\1 != \1\) \|\| \((v\d+) < \1\)\) \? \1 : \2\);")
START = "    double acc_2 = ((double)(-INFINITY));\n"
END = "    s3[0] = ((((acc_2 < 0.01) && (acc_3 < 0.01)) && ((100.0 * acc_4) < 0.01)) && ((100.0 * acc_5) < 0.01));\n"
PROBE = """    uint8_t probe = 1;
    for (long long p = 0; p < 2; ++p) {
      probe &= (fabs((x0[p] - next_vnew[p])) < 0.01);
      probe &= (fabs((result_u[p] - next_znew[p])) < 0.01);
      probe &= ((100.0 * fabs((next_v[p] - next_vnew[p]))) < 0.01);
      probe &= ((100.0 * fabs((next_z[p] - next_znew[p]))) < 0.01);
    }
    s3[0] = 0;
    if (probe) {
"""


def maximum(text: str) -> str:
  text, count = CHAIN.subn(r"\1 = __builtin_elementwise_maximum(\1, \2);", text)
  assert count == 4, count
  return text


def probe(text: str) -> str:
  assert text.count(START) == 1 and text.count(END) == 1
  head, rest = text.split(START)
  body, tail = rest.split(END)
  return head + PROBE + START + body + END + "    }\n" + tail


for name, edits in {"tiny-base": (), "tiny-max": (maximum,), "tiny-probe": (probe,), "tiny-probe-max": (maximum, probe)}.items():
  target = ROOT / "generated" / name / CELL
  if target.exists():
    shutil.rmtree(target)
  shutil.copytree(SOURCE, target)
  text = (SOURCE / NAME).read_text()
  for edit in edits:
    text = edit(text)
  (target / NAME).write_text(text)
  print(name, len(text))
