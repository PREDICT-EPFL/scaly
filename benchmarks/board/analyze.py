"""Check board outputs and summarize whole-pair timing ratios."""

from collections import defaultdict
import csv
from math import exp, log
from pathlib import Path
import random
from statistics import mean, median, quantiles

from artifacts import benchmark_signature, leaf, read_json
from batch import directory


def reference(meta):
  from benchmarks.harness.cell import Rendered
  from benchmarks.registry import CASES
  from scaly.function.model import as_concrete

  case = CASES[meta["case"]]
  fun = as_concrete(case.build(meta["size"]))
  inputs, outputs = benchmark_signature(fun)
  if meta["inputs"] != [dict(name=name, **leaf(typ)) for name, typ, _ in inputs] or meta["outputs"] != [leaf(typ) for typ, _ in outputs]:
    raise ValueError(f"{meta['selector']}: current reference and frozen ABI leaves differ")
  rendered = Rendered(
    meta["symbol"],
    meta["header"],
    (),
    (),
    inputs,
    outputs,
    meta["workspace_bytes"],
    meta["frame_bytes"],
    meta["codegen_settings"]["vector_width"],
    ("", "", ""),
  )
  sample = case.sample(meta["size"], fun)
  if len(sample.inputs) < len(meta["samples"]):
    raise ValueError(f"{meta['selector']}: current reference is missing frozen samples")
  return sample, rendered


def fnv1a64(path: Path) -> str:
  value = 14695981039346656037
  for byte in path.read_bytes():
    value = ((value ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
  return f"{value:016x}"


def numeric(value: str, prefix: str = "") -> int | None:
  try:
    return int(value.removeprefix(prefix), 16 if prefix else 10)
  except ValueError:
    return None


def timing_row(folder: Path, block, record, board: bool):
  measurements, flags, unknown = {}, [], []
  for phase in ("before", "after"):
    fields = dict(line.split("\t", 1) for line in (folder / f"{phase}.tsv").read_text().splitlines())
    measurements.update({f"{key}_{phase}": value for key, value in fields.items()})
    limit = numeric(fields["max_khz"])
    temp = numeric(fields["temp_millic"])
    throttle = numeric(fields["throttled"], "throttled=")
    # The shell reads the frequency while the block's process is not running, so only the harness's own readings count.
    inside = record.get("freq_warm_khz" if phase == "before" else "freq_end_khz", -1)
    for check, treatment in (
      ("frequency", None if inside < 0 or limit is None else inside < limit),
      ("temperature", None if temp is None else temp > 70000),
      ("throttled", None if throttle is None else throttle != 0),
    ):
      if treatment is None:
        unknown.append(f"{check}_{phase}")
      elif treatment:
        flags.append(f"{check}_{phase}")
  if record["major_faults"]:
    flags.append("major_faults")
  # A pinned process is preempted by the timer in nearly every block, so that count separates nothing.
  # Work on another core does show: it shares the L2 cache and slows most calls of a memory-heavy block.
  if median(record["ns"]) > 1.04 * min(record["ns"]):
    flags.append("slow_calls")
  cpus = record["cpu_before"], record["cpu_after"]
  if -1 in cpus:
    unknown.append("cpu")
  if cpus[0] != cpus[1]:
    flags.append("cpu_change")
  if board and any(cpu not in (-1, 3) for cpu in cpus):
    flags.append("wrong_cpu")
  before, after = (numeric(measurements[f"swap_kib_{phase}"]) for phase in ("before", "after"))
  if before is not None and after is not None and before != after:
    flags.append("swap_change")
  return (
    block
    | {key: value for key, value in record.items() if key != "ns"}
    | measurements
    | dict(min_ns=min(record["ns"]), median_ns=median(record["ns"]), max_ns=max(record["ns"]), flags=" ".join(flags), unknown=" ".join(unknown))
  )


def checked(name: str, local: bool):
  from benchmarks.harness.cell import read_outputs

  batch = directory(name)
  payload = batch / "payload"
  manifest = read_json(payload / "manifest.json")
  collected = payload if local else batch / "collected"
  hashes, refs, rows, missing = {}, {}, [], []
  for block in manifest["blocks"]:
    cell, index, arm, identifier = (block[key] for key in ("cell", "sample", "arm", "block"))
    meta = manifest["cells"][cell]["meta"]
    variant = manifest[arm]
    folder = collected / "results" / identifier
    if not folder.is_dir():
      missing.append(identifier)
      continue
    if cell not in refs:
      refs[cell] = reference(meta)
    sample, rendered = refs[cell]
    try:
      record = read_json(folder / "result.json")
      if record["sample"] != index or record["rc"] != 0 or len(record["ns"]) != manifest["calls"] or any(t <= 0 for t in record["ns"]):
        raise ValueError("invalid result record")
      output = folder / "output.bin"
      sample.check(index, read_outputs(output, rendered))
      digest = record["hash"]
      if digest != fnv1a64(output):
        raise ValueError("output bytes do not match the recorded hash")
      if hashes.setdefault((cell, index, variant), digest) != digest:
        raise ValueError("output hash changed across blocks for the same variant and sample")
      row = block | dict(selector=meta["selector"], variant=variant)
      if manifest["calls"]:
        rows.append(timing_row(folder, row, record, not local))
      else:
        rows.append(row | {key: record[key] for key in ("hash", "input_restores", "stack_bytes")})
    except Exception as error:
      raise RuntimeError(f"block {identifier}, {meta['selector']} sample {index}, {variant}: {error}") from error
  print(f"Sample.check and hashes passed for {len(rows)} blocks across {len(hashes)} variant/sample combinations")
  if missing:
    raise ValueError(f"{len(missing)} blocks missing, starting with {', '.join(missing[:8])}")
  return manifest, rows


def interval(logs: list[float], rng: random.Random) -> str:
  if len(logs) < 2:
    return "one pair, no interval"
  bootstrap = [median(rng.choices(logs, k=len(logs))) for _ in range(4000)]
  percentiles = quantiles(bootstrap, n=40, method="inclusive")
  return f"paired 95% bootstrap [{exp(percentiles[0]):.6f}, {exp(percentiles[-1]):.6f}]"


def summarize(name: str, local: bool) -> None:
  manifest, rows = checked(name, local)
  if not manifest["calls"]:
    raise ValueError("validation-only batches have no timings to summarize")
  batch = directory(name)
  with (batch / "blocks.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

  rng = random.Random(manifest["seed"])
  paired = defaultdict(dict)
  groups = defaultdict(list)
  for row in rows:
    paired[row["cell"], row["sample"], row["pair"]][row["arm"]] = row
  for (cell, sample, pair), arms in paired.items():
    baseline, candidate = arms["baseline"], arms["candidate"]
    groups[cell, sample].append((pair, baseline, candidate))
  sizes, families = defaultdict(list), defaultdict(list)
  summary = [f"Candidate / baseline block median (lower is faster), {manifest['candidate']} / {manifest['baseline']}"]
  for (cell, sample), pairs in groups.items():
    meta = manifest["cells"][cell]["meta"]
    summary.append(f"{meta['selector']} sample {sample}")
    logs, clean_logs = [], []
    for pair, baseline, candidate in pairs:
      ratio = candidate["median_ns"] / baseline["median_ns"]
      value = log(ratio)
      logs.append(value)
      disturbance = " ".join(block["flags"] for block in (baseline, candidate)).strip()
      if not disturbance:
        clean_logs.append(value)
      summary.append(
        f"  pair {pair}: {ratio:.6f}, median/min ns baseline {baseline['median_ns']:g}/{baseline['min_ns']}, "
        f"candidate {candidate['median_ns']:g}/{candidate['min_ns']}" + (f", flags {disturbance}" if disturbance else "")
      )
    estimate = median(logs)
    summary.append(
      f"  median {exp(estimate):.6f}, {interval(logs, rng)}, "
      f"pair range [{exp(min(logs)):.6f}, {exp(max(logs)):.6f}], {len(clean_logs)}/{len(logs)} pairs without observed disturbance"
    )
    if clean_logs and len(clean_logs) != len(logs):
      summary.append(f"  observed-undisturbed subset {exp(median(clean_logs)):.6f}, {interval(clean_logs, rng)}")
    sizes[meta["case"].split("/")[0], meta["size"]].append(estimate)
  for (family, size), logs in sorted(sizes.items()):
    value = mean(logs)
    summary.append(f"{family} size {size}: {exp(value):.6f}")
    families[family].append(value)
  for family, logs in sorted(families.items()):
    summary.append(f"{family}: {exp(mean(logs)):.6f}")
  score = mean(mean(logs) for logs in families.values())
  summary.append(f"Overall: {exp(score):.6f} candidate / baseline, {exp(-score):.6f} baseline / candidate")
  summary.append(f"{sum(bool(row['unknown']) for row in rows)}/{len(rows)} blocks have unavailable disturbance readings")
  output = "\n".join(summary) + "\n"
  (batch / "summary.txt").write_text(output)
  print(output, end="")
