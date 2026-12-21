"""Map Pi program counter samples to frozen C phases and summarize by timer window."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import struct

from artifacts import capture, read_json, sha256, write_json
from attribution import OUT, PAYLOAD, llvm

PHASES = {
  "selftest": {"Loop ×3": [(8, 9)], "Loop ×1": [(11, 12)]},
  "tiny": {
    "Backward pass": [(303, 343)],
    "Forward pass": [(344, 379)],
    "Clipping": [(380, 403)],
    "Stopping tests": [(404, 444)],
    "Slack selection": [(445, 458)],
    "Dual update": [(459, 471)],
    "Initialization": [(244, 299)],
    "Exit": [(473, 476), (501, 502)],
  },
  "piqp": {
    "Certificates and selection": [(7358, 7456), (7463, 7478)],
    "Residuals and stopping": [(7457, 7462), (7479, 7583), (6323, 6379), (4617, 4930)],
    "Scaling and assembly": [(6149, 6238), (5251, 5360), (5564, 5600)],
    "Block factorization": [(5361, 5563), (5601, 5842)],
    "Solves and direction recovery": [(4284, 4402), (4472, 4538)],
    "Step, state and regularization": [(4403, 4471), (4539, 4616), (4931, 4996), (6102, 6148), (6290, 6322), (6380, 6386)],
    "Retry and carry copies": [(6240, 6289), (6387, 6400), (6403, 6453), (7588, 7618)],
    "Initialization": [(2287, 3501), (6855, 7354)],
    "Exit": [(7621, 7697), (7772, 7773)],
  },
}
TINY_REDUCTIONS = {
  "Primal x reduction": (405, 415),
  "Primal u reduction": (417, 424),
  "Dual x reduction": (426, 433),
  "Dual u reduction": (435, 442),
}
SHARED = {"eval_A_xn_and_AT_xt_25_raw", "eval_G_xn_and_GT_xt_26_raw", "eval_P_x_24_raw"}
SOLVES = {"kkt_solve_23_raw", "solve_check_finite_4_raw", "solve_refine_4_raw"}
HIT = struct.Struct("<QQQ")


@dataclass(frozen=True)
class Instruction:
  function: str
  opcode: str
  operands: str


def disassemble(executable: Path) -> tuple[dict[int, Instruction], dict[str, int], str]:
  asm = capture([llvm("objdump"), "-d", "--no-show-raw-insn", str(executable)])
  function = ""
  instructions, starts = {}, {}
  for line in asm.splitlines():
    if match := re.fullmatch(r"([0-9a-f]+) <([^>]+)>:", line):
      function = match[2]
      starts[function] = int(match[1], 16)
    elif match := re.match(r"\s*([0-9a-f]+):\s+(\S+)\s*(.*)", line):
      instructions[int(match[1], 16)] = Instruction(function, match[2], match[3])
  return instructions, starts, asm


def live_lr_helpers(instructions: dict[int, Instruction]) -> set[str]:
  accepted = set()
  for name in SHARED:
    body = [ins for ins in instructions.values() if ins.function == name]
    if not body or any(ins.opcode.startswith(("bl", "br")) for ins in body):
      continue
    register_uses = [(ins.opcode, ins.operands) for ins in body if re.search(r"\b[wx]30\b", ins.operands)]
    if not register_uses:
      accepted.add(name)
    elif (
      name == "eval_A_xn_and_AT_xt_25_raw"
      and register_uses == [("str", "x30, [sp, #0x100]"), ("ldr", "x30, [sp, #0x100]")]
      and [(ins.opcode, ins.operands) for ins in body if ins.operands.startswith("sp,")] == [("sub", "sp, sp, #0x110"), ("add", "sp, sp, #0x110")]
    ):
      # The matching stack save and restore seen in the frozen disassembly preserve LR.
      accepted.add(name)
  return accepted


def symbolize(executable: Path, addresses: set[int], source: str) -> dict[int, list[tuple[int, str]]]:
  raw = capture(
    [llvm("symbolizer"), "--inlines", "--output-style=JSON", f"--obj={executable}"],
    input="".join(f"{address:#x}\n" for address in sorted(addresses)),
  )
  out = {}
  for line in raw.splitlines():
    item = json.loads(line)
    out[int(item["Address"], 16)] = [(frame["Line"], frame["FunctionName"]) for frame in item["Symbol"] if Path(frame["FileName"]).name == source]
  if out.keys() != addresses:
    raise ValueError("symbolizer returned a different set of addresses")
  return out


def extrema_lines(lines: list[str]) -> set[int]:
  """Find enclosing reduction loops of the emitted strict max/min recurrence."""
  blocks = []
  result = set()
  for number, line in enumerate(lines, 1):
    if re.match(r"\s*acc(?:_\d+)? = \(\(\(acc(?:_\d+)? != acc(?:_\d+)?\) \|\|", line):
      loops = [start for start in blocks if re.match(r"\s*for \(long long r(?:_\d+)? = ", lines[start - 1])]
      if not loops:
        raise ValueError(f"extrema update outside a reduction loop at {number}")
      result.add(loops[0])
    brace_change = line.count("{") - line.count("}")
    if brace_change == 1:
      blocks.append(number)
    elif brace_change == -1:
      blocks.pop()
    elif brace_change:
      raise ValueError(f"unsupported brace layout at {number}")
  all_lines = set()
  for first in result:
    level = 0
    for last in range(first, len(lines) + 1):
      line = lines[last - 1]
      level += line.count("{") - line.count("}")
      if level == 0:
        all_lines.update(range(first, last + 1))
        break
  return all_lines


def phase_of(case: str, frames: list[tuple[int, str]], function: str) -> str:
  if case == "piqp" and function in SOLVES:
    return "Solves and direction recovery"
  for line, name in frames:
    if name in SOLVES:
      return "Solves and direction recovery"
    for phase, spans in PHASES[case].items():
      if any(first <= line <= last for first, last in spans):
        return phase
  if frames or function.startswith("SCALY_KERNEL_"):
    return "Control and ABI" if any(line for line, _ in frames) else "Unknown"
  if function:
    return "Harness boundary" if function in ("window", "main", "solve") else "Library"
  return "Unknown"


def compare_selects(instructions: dict[int, Instruction], frames: dict[int, list[tuple[int, str]]]) -> dict[int, int]:
  """Follow flags through the frozen fcmp / fccmp / fcsel extrema idiom."""
  selects = {}
  for pc, location in frames.items():
    start = instructions.get(pc)
    if start is None or start.opcode != "fcmp" or (location and location[0][0]):
      continue
    conditional_compare = False
    address = pc + 4
    while (instruction := instructions.get(address)) is not None and instruction.function == start.function:
      if instruction.opcode == "fccmp" and not conditional_compare:
        conditional_compare = True
      elif instruction.opcode not in ("add", "ldr", "ldur"):
        if instruction.opcode == "fcsel" and conditional_compare:
          selects[pc] = address
        break
      address += 4
  return selects


def analyze(directory: Path) -> dict:
  case, sample, *_ = directory.name.split("-")
  build = OUT / "build" / case
  record = read_json(build / "build.json")
  source = record["meta"]["source"]
  executable = PAYLOAD / case / "profile"
  if sha256(executable) != record["profile_sha256"] or sha256(executable) != (directory / "profile.sha256").read_text().split()[0]:
    raise ValueError("profile executable does not match the binary run on the Pi")
  instructions, starts, asm = disassemble(executable)
  (build / "profile.disassembly").write_text(asm)
  helpers = live_lr_helpers(instructions)
  lines = (build / source).read_text().splitlines()
  extrema = extrema_lines(lines)
  windows = [json.loads(line) for line in (directory / "windows.jsonl").read_text().splitlines()]
  hits = list(HIT.iter_unpack((directory / "hits.bin").read_bytes()))
  if len(hits) != sum(w["hits"] for w in windows):
    raise ValueError("sample file and window counts disagree")
  addresses = {pc for pc, _, active in hits if active}
  calls = {}
  for pc, lr, active in set(hits):
    instruction = instructions.get(pc)
    call = instructions.get(lr - 4)
    if active and instruction and instruction.function in helpers and call and call.opcode == "bl":
      if int(call.operands.split()[0], 16) == starts[instruction.function]:
        calls[pc, lr] = lr - 4
  frames = symbolize(executable, addresses | set(calls.values()), source)
  selects = compare_selects(instructions, frames)
  select_frames = symbolize(executable, set(selects.values()), source) if selects else {}
  compare_phases = {}
  for pc, select in selects.items():
    location = select_frames[select]
    if location and location[0][0] in extrema and not any(line in extrema for line, _ in frames[pc]):
      phase = phase_of(case, location, instructions[select].function)
      if case != "tiny" or any(first <= location[0][0] <= last for first, last in TINY_REDUCTIONS.values()):
        compare_phases[pc] = phase
  attributed_sites = Counter()
  unmapped = Counter()
  top_lines = Counter()
  position = 0
  for window in windows:
    count = window["hits"]
    phases, shares, compare_hits = Counter(), Counter(), Counter()
    for pc, lr, active in hits[position : position + count]:
      if not active:
        continue
      function = instructions[pc].function if pc in instructions else ""
      location = frames[pc]
      line = next((line for line, _ in location if line), 0)
      if function in SHARED:
        call = calls.get((pc, lr))
        if call is not None:
          phase = phase_of(case, frames[call], instructions[call].function)
          attributed_sites[call] += 1
        else:
          phase = f"Shared product ({function.split('_')[1]})"
      elif function == "factor_kkt_21_raw" and not line:
        phase = "Block factorization"
      else:
        phase = phase_of(case, location, function)
      phases[phase] += 1
      if pc in compare_phases:
        compare_hits[compare_phases[pc]] += 1
      if line:
        top_lines[line] += 1
      if phase in ("Unknown", "Library", "Control and ABI"):
        unmapped[phase, function, line] += 1
      if any(frame_line in extrema for frame_line, _ in location):
        shares["Extrema loops"] += 1
        if case == "tiny" and phase == "Stopping tests":
          shares["Four stopping reductions"] += 1
          for reduction, (first, last) in TINY_REDUCTIONS.items():
            if any(first <= frame_line <= last for frame_line, _ in location):
              shares[reduction] += 1
              break
    position += count
    if sum(shares[reduction] for reduction in TINY_REDUCTIONS) != shares["Four stopping reductions"]:
      raise ValueError("the individual TinyMPC reductions do not cover the stopping reduction hits")
    if sum(phases.values()) + window["inactive"] != count and not window["dropped"]:
      raise ValueError("active and inactive counts do not match samples")
    window.update(phases=phases, cross_cuts=shares, extrema_compare_hits=compare_hits, active=sum(phases.values()))
  combined = defaultdict(Counter)
  for window in windows:
    if period := window["period_us"]:
      for group in (0, period):
        combined[group].update(window["phases"])
        combined[group].update(window["cross_cuts"])
  result = dict(
    case=case,
    sample=int(sample),
    windows=windows,
    counts=dict(combined),
    top_lines=[dict(line=n, hits=count, text=lines[n - 1].strip()) for n, count in top_lines.most_common(15)],
    helper_call_sites=[dict(pc=hex(pc), hits=count, frames=frames[pc]) for pc, count in attributed_sites.most_common()],
    unmapped=[(*key, count) for key, count in unmapped.most_common()],
  )
  write_json(directory / "attributed.json", result)
  return result


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("runs", nargs="+", help="names of collected runs under attribution/raw")
  for name in parser.parse_args().runs:
    result = analyze(OUT / "raw" / name)
    print(f"{name} -> {result['counts'][0]}")


if __name__ == "__main__":
  main()
