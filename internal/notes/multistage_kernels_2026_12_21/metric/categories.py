"""Group the samples of profile.py by what the generated code does, as shares of a solve.

    python categories.py RESULTS/VARIANT

The KKT procedures are cut by line into PIQP's phases, found by the first statement of each
(the stage loop, the last stage, the right-hand side loop and so on). The statements of the
solver's own procedures (the main loop and the bodies of its early returns) are classified by
their text: infinity norms, step-length ratio tests, conditional copies, elementwise updates,
sums. The matrix-vector products and the rest keep their procedure's name.
"""

import collections
import json
import re
import sys
from pathlib import Path


def kkt_phase(proc: str, src: list[str], lo: int) -> str | None:
  """The phase of a statement of factor_kkt or kkt_solve, from the loops that start each phase."""

  def first(pattern: str) -> int:
    for i in range(start[proc], end[proc]):
      if re.search(pattern, src[i - 1]):
        return i
    return 10**9

  if proc.startswith("factor_kkt"):
    stage, last = first(r"for \(long long i_loop = 0"), first(r"for \(long long i_loop_2 = 0")
    return "factor: assemble the KKT blocks" if lo < stage else "factor: stage Cholesky loop" if lo < last else "factor: last stage"
  if proc.startswith("kkt_solve"):
    fwd, last, bwd = first(r"for \(long long i_loop = 0"), first(r"for \(long long i_loop_2 = 0") - 1, first(r"for \(long long i_loop_2 = 0")
    end_bwd = next((i for i in range(bwd + 1, end[proc]) if re.match(r"^  \S", src[i - 1]) and not src[i - 1].startswith("  }")), end[proc])
    rec = end_bwd
    if lo < fwd:
      return "kkt_solve: right-hand side"
    if lo < bwd:
      return "kkt_solve: forward and last-stage substitutions"
    if lo < rec:
      return "kkt_solve: backward substitution"
    return "kkt_solve: recover y and z, and the rest"
  return None


def statement(text: str, first_line: str) -> str:
  if "lanes_" in first_line or ("lanes_" in text and not re.search(r"acc_\d+ = ", text)):
    return "IPM: elementwise vector updates"
  # A serial NaN-safe extremum, or the split form: lane accumulators with a NaN flag, then the
  # exact serial fallback under `if ((nan_k || ...))`.
  nan_safe = re.search(r"acc_\d+ = \(\(\(acc_\d+ != acc_\d+\)", text) or re.search(r"nan_\d+ = \(nan_\d+ \|\|", text)
  if nan_safe and "? (-(" in text:
    return "IPM: step length, min -s/ds (a division per entry)"
  if nan_safe and "fabs(" in text:
    return "IPM: infinity norms max |.| (residuals, convergence)"
  if nan_safe:
    return "IPM: other min/max reductions (any/all tests as max of (double)cond, minima)"
  if re.search(r"acc_\d+ = \(acc_\d+ \+", text):
    return "IPM: sums and dot products"
  body = [x.strip() for x in text.splitlines()[2:] if x.strip() not in ("}", "")]
  if re.match(r"\s*for \(", first_line) and len(body) <= 3 and re.search(r"\] = \(.*\? .*:.*\);$", body[-1] if body else ""):
    return "IPM: conditional copies of the state (x = cond ? a : x)"
  if re.match(r"\s*for \(", first_line):
    return "IPM: other loops"
  return "IPM: scalar statements"


def callee_phase(proc: str) -> str | None:
  """The phase of a procedure factor_kkt calls, from larger M on: the largest Cholesky is the last stage's."""
  if m := re.match(r"cholesky_(\d+)x", proc):
    return "factor: last stage" if int(m.group(1)) == max(cholesky_sizes) else "factor: stage Cholesky loop"
  if proc.startswith("solve_triangular"):
    return "factor: stage Cholesky loop"
  return None


cholesky_sizes: list[int] = [0]
start: dict[str, int] = {}
end: dict[str, int] = {}


def main() -> None:
  v = Path(sys.argv[1])
  prof = json.loads((v / "profile.json").read_text())
  src = next((v / "solve").glob("*_solve.c")).read_text().splitlines()
  for r in prof["regions"]:
    start[r["proc"]] = min(start.get(r["proc"], 10**9), r["lines"][0])
    end[r["proc"]] = max(end.get(r["proc"], 0), r["lines"][1])
  cholesky_sizes.extend(int(m.group(1)) for r in prof["regions"] if (m := re.match(r"cholesky_(\d+)x", r["proc"])))
  total = prof["solve_samples"]
  cat: collections.Counter[str] = collections.Counter()
  for r in prof["regions"]:
    lo, hi = r["lines"]
    proc = r["proc"]
    phase = kkt_phase(proc, src, lo) or callee_phase(proc)
    if phase is None and proc.startswith("eval_"):
      phase = "products by P, A and G (" + proc.split("_")[1] + ")"
    if phase is None and proc.startswith("solve_check_finite"):
      phase = "IPM: check the solve is finite"
    if phase is None:
      phase = statement("\n".join(src[lo - 2 : hi]), src[lo - 1])
    cat[phase] += r["samples"]
  out = {k: n / total for k, n in cat.most_common()}
  (v / "categories.json").write_text(json.dumps(out, indent=1))
  for k, share in out.items():
    print(f"{100 * share:5.1f}%  {k}")


if __name__ == "__main__":
  main()
