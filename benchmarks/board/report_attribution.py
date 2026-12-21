"""Render phase shares, sampler costs and validated solver traces from collected Pi runs."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import struct

from artifacts import read_json, sha256
from attribution import OUT
from symbolize_profile import PHASES, TINY_REDUCTIONS
from trace_rewrite import tiny_counts

CUTS = ("Extrema loops", "Four stopping reductions", *TINY_REDUCTIONS)
SOLVE_US = (101.3, 88.0, 74.7)


def table(header, rows) -> str:
  return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in (header, ("---",) * len(header), *rows)) + "\n"


def interval(hits: int, total: int) -> tuple[float, float]:
  share = hits / total
  z2 = 1.959963984540054**2
  center = (share + z2 / (2 * total)) / (1 + z2 / total)
  half = (z2 * (share * (1 - share) + z2 / (4 * total)) / total) ** 0.5 / (1 + z2 / total)
  return max(0.0, center - half), min(1.0, center + half)


def percentage(hits: int, total: int) -> str:
  low, high = interval(hits, total)
  return f"{100 * hits / total:.2f} [{100 * low:.2f}, {100 * high:.2f}]"


def event_trace(path: Path) -> list:
  return [line.split() for line in path.read_text().splitlines()]


def validated_output(directory: Path, case: str) -> tuple[int, int, str]:
  outputs = [(directory / f"{arm}.bin").read_bytes() for arm in ("baseline", "once", "trace")]
  records = [read_json(directory / f"{arm}.json") for arm in ("baseline", "once", "trace")]
  if any(output != outputs[0] for output in outputs) or any(row["rc"] != 0 or row["input_restores"] for row in records):
    raise ValueError(f"{directory}: output or input immutability mismatch")
  metadata = read_json(OUT / "build" / case / "build.json")["meta"]
  iter_leaf = 9 if case == "tiny" else 11
  iter_offset = sum(leaf["bytes"] for leaf in metadata["outputs"][:iter_leaf])
  status = struct.unpack_from("<i", outputs[0], 0)[0]
  iterations = struct.unpack_from("<i", outputs[0], iter_offset)[0]
  return status, iterations, sha256(directory / "trace.bin")


def tiny_trace(events: list, iterations: int) -> str:
  rows = []
  totals = [0, 0, 0]
  for expected, (event, iteration, *tests, passed, stop) in enumerate(events):
    indices = list(map(int, tests))
    if event != "tiny" or int(iteration) != expected or passed != "".join("1" if index == -1 else "0" for index in indices):
      raise ValueError("first failing indices and original reductions disagree")
    if int(stop) != int(passed == "1111"):
      raise ValueError("original conjunction and original reductions disagree")
    counts = tiny_counts(indices)
    totals = [a + b for a, b in zip(totals, counts, strict=True)]
    rows.append((iteration, *("pass" if index == -1 else index for index in indices), *counts))
  if len(rows) != iterations:
    raise ValueError("iteration leaf and TinyMPC trace length disagree")
  rows.append(("**Total**", "", "", "", "", *totals))
  return table(("Iteration (0-based)", "Primal x", "Primal u", "Dual x", "Dual u", "Current", "Source-order exit", "Two-entry probes"), rows)


def piqp_trace(events: list, iterations: int) -> str:
  rows: list[dict[str, list[list[str]]]] = []
  initial: dict[str, list[list[str]]] = defaultdict(list)
  slot = initial
  for event, *args in events:
    if event == "outer_visit":
      slot = defaultdict(list)
      rows.append(slot)
    slot[event].append(args)
  header = (
    "Visit",
    "Step at entry",
    "Factor attempts",
    "Solve sites (P line)",
    "Refine bodies",
    "Primal (A/R)",
    "Dual (A/R)",
    "Gap (A/R)",
    "Groups P/D/G",
    "First fail",
    "Status eligible",
    "Stall P/D",
    "Cert true P/D",
    "Cert used P/D",
    "Skip P/D",
    "Skip D with primal priority",
    "Step at exit",
  )
  groups = ("pass", "primal", "dual", "gap")
  data = [
    (
      "Init",
      "–",
      len(initial["factor_initial"]),
      ", ".join(call[0] for call in initial["solve_site"]),
      len(initial["refine_visit"]),
      *("–",) * 12,
    )
  ]
  completed = 0
  for row in rows:
    ([visit],) = row["outer_visit"]
    ([entry, primal, dual, gap, group, failure],) = row["stop"]
    ([eligible, pstall, dstall, ptrue, dtrue, pused, dused, pskip, dskip, dpriority],) = row["cert"]
    end = row.get("step_end", [["–"]])[0][0]
    completed += end != "–"
    recomputed = [("1" if "1" in value else "0") for value in (primal, dual, gap)]
    first = next((i for i, decision in enumerate(recomputed, 1) if decision == "0"), 0)
    if "".join(recomputed) != group or first != int(failure) or entry != visit:
      raise ValueError(f"PIQP comparisons or visit numbering disagree at {entry}")
    data.append(
      (
        visit,
        entry,
        len(row["factor_step"]),
        ", ".join(call[0] for call in row["solve_site"]) or "–",
        len(row["refine_visit"]),
        primal,
        dual,
        gap,
        group,
        groups[int(failure)],
        eligible,
        pstall + dstall,
        ptrue + dtrue,
        pused + dused,
        pskip + dskip,
        dpriority,
        end,
      )
    )
  if completed != iterations:
    raise ValueError("iteration leaf and PIQP completed steps disagree")
  counts = Counter(event for event, *_ in events)
  summary = (
    f"{len(rows)} outer visits and {iterations} completed steps. "
    f"{counts['factor_initial']} initial and {counts['factor_step']} in-loop factorization attempts. "
    f"{sum(args[0] in ('2447', '4377', '4513') for event, *args in events if event == 'solve_site')} refinement calls "
    f"and {counts['refine_visit']} refinement body visits.\n\n"
  )
  return summary + table(header, data)


def report(directory: Path) -> tuple[str, bool]:
  result = read_json(directory / "attributed.json")
  case, sample, windows = result["case"], result["sample"], result["windows"]
  counts = {int(period): values for period, values in result["counts"].items()}
  periods = [0, *sorted(period for period in counts if period)]
  tot = {period: sum(window["active"] for window in windows if period == 0 or window["period_us"] == period) for period in periods}
  phases = list(dict.fromkeys([*PHASES[case], *(key for key in counts[0] if key not in CUTS), "Control and ABI", "Library", "Unknown"]))
  sample_report = [f"### {directory.name}\n"]
  rows = []
  for phase in [*phases, *[cut for cut in CUTS if cut in counts[0]]]:
    display = f"*{phase} (cross-cut)*" if phase in CUTS else phase
    rows.append([display, counts[0].get(phase, 0), *(percentage(counts[period].get(phase, 0), tot[period]) for period in periods)])
  sample_report.append(table(("Phase", "Inside hits", "All % [95% interval]", *(f"{p} µs % [95% interval]" for p in periods[1:])), rows))
  leading = sorted(phases, key=lambda phase: counts[0].get(phase, 0), reverse=True)[:3]
  shifts = {
    phase: 100 * (counts[periods[2]].get(phase, 0) / tot[periods[2]] - counts[periods[1]].get(phase, 0) / tot[periods[1]])
    for phase in (*leading, *(cut for cut in CUTS[:2] if cut in counts[0]))
  }
  timings = {
    period: sum(w["solves"] for w in windows if bool(w["period_us"]) == bool(period))
    * 1e9
    / sum(w["elapsed_ns"] for w in windows if bool(w["period_us"]) == bool(period))
    for period in (0, 1)
  }
  overhead = 100 * (1 - timings[1] / timings[0])
  sample_report.append(
    f"Throughput {timings[0]:,.1f} solves/s off and {timings[1]:,.1f} on ({overhead:+.2f}% slowdown). "
    f"The {periods[2]} µs window shares minus {periods[1]} µs were "
    + ", ".join(f"{phase} {shift:+.2f} pp" for phase, shift in shifts.items())
    + ".\n"
  )
  pair_rows = []
  for on in (w for w in windows if w["period_us"]):
    off = next(w for w in windows if not w["period_us"] and w["window"] == on["window"])
    hz = (on["hits"] + on["dropped"]) * 1e9 / on["elapsed_ns"]
    pair_rows.append(
      [
        on["window"],
        on["period_us"],
        on["offset_us"],
        on["active"],
        on["inactive"],
        on["dropped"],
        on["overruns"],
        on["pending"] + on["pending_overruns"],
        f"{hz:.1f}",
        f"{off['solves'] * 1e9 / off['elapsed_ns']:.1f}",
        f"{on['solves'] * 1e9 / on['elapsed_ns']:.1f}",
        f"{on['freq_start_khz']}/{on['freq_end_khz']}",
        *[f"{100 * on['phases'].get(phase, 0) / on['active']:.1f}" for phase in leading],
      ]
    )
  sample_report.append(
    table(
      (
        "Window",
        "Period µs",
        "Offset µs",
        "Inside",
        "Inactive",
        "Dropped",
        "Overruns",
        "Pending",
        "Delivery Hz",
        "Off solves/s",
        "On solves/s",
        "On start/end kHz",
        *(f"{phase} %" for phase in leading),
      ),
      pair_rows,
    )
  )
  if case != "selftest" and all("extrema_compare_hits" in window for window in windows):
    cut = "Four stopping reductions" if case == "tiny" else "Extrema loops"
    compare_rows = []
    for window in (w for w in windows if w["period_us"]):
      added = sum(window["extrema_compare_hits"].values())
      original = window["cross_cuts"].get(cut, 0)
      compare_rows.append([window["window"], window["period_us"], window["active"], original, added, percentage(original + added, window["active"])])
    sample_report.append(f"**{cut}, with line-less compares attributed through the consuming select**\n")
    sample_report.append(table(("Window", "Period µs", "Active", "Original hits", "Added hits", "Corrected % [95% interval]"), compare_rows))
  if case != "selftest":
    sample_report.append(
      table(
        ("C line", "Hits", "Generated text"),
        [(line["line"], line["hits"], "`" + line["text"].replace("|", r"\|") + "`") for line in result["top_lines"]],
      )
    )
    status, iterations, digest = validated_output(directory, case)
    sample_report.append(
      f"Baseline, one-shot untouched and trace outputs matched byte for byte (SHA-256 `{digest}`). ABI return 0, solver status {status}, iterations {iterations}. Inputs matched their snapshots after each solve.\n"
    )
    if case == "tiny":
      share = counts[0].get("Four stopping reductions", 0) / tot[0]
      low, high = interval(counts[0].get("Four stopping reductions", 0), tot[0])
      us = SOLVE_US[sample] / iterations
      sample_report.append(
        f"The four reductions cost an estimated **{share * us:.2f} µs/iteration** [{low * us:.2f}, {high * us:.2f}], using the {SOLVE_US[sample]:.1f} µs baseline solve and {iterations} iterations. "
        f"The standalone probe measured 2.15 µs/iteration.\n"
      )
      sample_report.append(tiny_trace(event_trace(directory / "trace.log"), iterations))
    else:
      sample_report.append(piqp_trace(event_trace(directory / "trace.log"), iterations))
  else:
    ok = [
      interval(counts[0].get(phase, 0), tot[0])[0] <= expected <= interval(counts[0].get(phase, 0), tot[0])[1]
      for phase, expected in (("Loop ×3", 0.75), ("Loop ×1", 0.25))
    ]
    sample_report.append(f"3:1 synthetic calibration {'passed' if all(ok) else 'failed'} using both loops' share of all active hits.\n")
  repeat = max(map(abs, shifts.values())) > 3 or overhead > 5
  if repeat:
    sample_report.append("This run exceeded the preset 3 percentage point period-sensitivity or 5% overhead threshold.\n")
  return "\n".join(sample_report), repeat


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("runs", nargs="+")
  args = parser.parse_args()
  for name in args.runs:
    directory = OUT / "raw" / name
    body, repeat = report(directory)
    (directory / "report.md").write_text(body)
    print(f"{name}: {'repeat threshold exceeded' if repeat else 'within repeat thresholds'}")


if __name__ == "__main__":
  main()
