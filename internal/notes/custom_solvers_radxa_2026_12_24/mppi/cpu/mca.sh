#!/bin/bash
# Cycles LLVM's Cortex-A55 model gives one horizon step of each kernel, for clang and gcc code.
for cc in gcc; do
  $cc -O3 -mcpu=cortex-a55 -ffp-contract=fast -DUSE_MCA -S kernels.c -o /tmp/m.s
  python3 - $cc <<'PY'
import re, subprocess, sys
lanes = {"mppi_f64_u2": 4, "mppi_f64_u4": 8, "mppi_f32_u2": 8, "mppi_f32_u3": 12, "mppi_f32_u4": 16, "mppi_f16_u2": 16, "mppi_f16_u3": 24, "mppi_f16_u4": 32}
text = open("/tmp/m.s").read()
for name, n in lanes.items():
  body = re.search(rf"^{name}:[^\n]*\n(.*?)^\s*\.size\s+{name}", text, re.S | re.M)[1]
  loops = re.findall(r"LLVM-MCA-BEGIN(.*?)//\s*LLVM-MCA-END", body, re.S)
  code = "\n".join(l for l in loops[0].splitlines() if re.match(r"\s+[a-z]", l) and not re.match(r"\s+(\.|//|b|cb)", l))
  out = subprocess.run(["llvm-mca", "-mtriple=aarch64", "-mcpu=cortex-a55", "-mattr=+fullfp16", "-iterations=100"], input=code, text=True, capture_output=True)
  m = re.search(r"Total Cycles:\s+(\d+)", out.stdout)
  if not m: print(name, out.stderr[:300]); continue
  c, i = int(m[1]) / 100, code.count("\n") + 1
  mem = len(re.findall(r"\b(ldr|str|ldp|stp|ld1|st1|ldur|stur)\b", code))
  print(f"{sys.argv[1]:6} {name:12} regions {len(loops)} instr {i:4} mem {mem:3} cycles/step {c:6.1f} cycles/sample-step {c/n:5.2f} -> 256x32 rollout {c/n*256*32/1416:6.1f} us")
PY
done
